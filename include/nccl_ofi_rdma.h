/*
 * Copyright (c) 2023-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef NCCL_OFI_RDMA_H_
#define NCCL_OFI_RDMA_H_
#include "config.h"

#include <rdma/fabric.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <deque>
#include <mutex>

#include "nccl_ofi.h"
#include "cm/nccl_ofi_cm.h"
#include "nccl_ofi_ep_addr_list.h"
#include "nccl_ofi_freelist.h"
#include "nccl_ofi_idpool.h"
#include "nccl_ofi_log.h"
#include "nccl_ofi_msgbuff.h"
#include "nccl_ofi_dlist.h"
#include "nccl_ofi_scheduler.h"
#include "nccl_ofi_topo.h"
#include "nccl_ofi_ofiutils.h"
#include "ofi/resource_wrapper.h"
#if HAVE_NVTX_TRACING
#include <nvtx3/nvToolsExt.h>
#endif
#if HAVE_PROFILING
#include "tracing_impl/nccl_ofi_profiler_v1.h"
#endif

/* Maximum number of rails supported. This defines the size of
 * messages exchanged during connection establishment (linear
 * scaling). The default is set to 4 to support 4 different rails per
 * NCCL comm structure. */
#define MAX_NUM_RAILS (4)
static_assert(MAX_NUM_RAILS <= UINT16_MAX);

#define NCCL_OFI_RDMA_CTRL_TYPE_BITS (4)

/*
 * @brief Sentinel flush buffer value stored in gpu memory
 */
#define NCCL_OFI_RDMA_FLUSH_BUFFER_SENTINEL_VAL (0xffffffff)

/*
 * @brief      Number of bits used for the communicator ID
 */
#define NCCL_OFI_RDMA_COMM_ID_BITS (15)

/*
 * @brief      Number of bits used for the sub-receive index in grouped receives
 */
#define NCCL_OFI_RDMA_RECV_IDX_BITS (3)

/* Maximum number of comms open simultaneously. Eventually this will be
   runtime-expandable */
#define NCCL_OFI_RDMA_MAX_COMMS    (1 << NCCL_OFI_RDMA_COMM_ID_BITS)

/* The control mailbox uses the msg_seq_num as the slot to
 * indicate the presence of a control message. In order to avoid the scenario
 * where msg_seq_num = 0(in slot 0) is assumed to be the presence of a valid control message
 * we skip over the first slot for control mailbox the first time and start
 * msg_seq_num from 1 */
#define NCCL_OFI_RDMA_MSG_SEQ_NUM_START (1)

/*
 * @brief	Number of bits used for message sequence number
 *
 * The immediate data associated with an RDMA write operation is 32
 * bits and is divided into three parts, the segment count, the
 * communicator ID, and the message sequence number (msg_seq_num).
 * The data is encoded as follows:
 *
 * | 4-bit segment count | 3-bit recv_idx | 15-bit comm ID | 10-bit msg_seq_num |
 *
 * - Segment count: number of RDMA writes that will be delivered as part of this message
 * - Recv index: sub-receive index within a grouped receive (0 for non-grouped)
 * - Comm ID: the ID for this communicator
 * - Message sequence number: message identifier
 */
#define NCCL_OFI_RDMA_SEQ_BITS     (10)

typedef enum nccl_net_ofi_rdma_req_state {
	NCCL_OFI_RDMA_REQ_CREATED = 0,
	NCCL_OFI_RDMA_REQ_PENDING,
	NCCL_OFI_RDMA_REQ_COMPLETED,
	NCCL_OFI_RDMA_REQ_ERROR,
	NCCL_OFI_RDMA_REQ_INVALID_STATE,
} nccl_net_ofi_rdma_req_state_t;

typedef enum nccl_net_ofi_rdma_req_type {
	/* Write request */
	NCCL_OFI_RDMA_WRITE,
	/* Read request */
	NCCL_OFI_RDMA_READ,
	/* Send request */
	NCCL_OFI_RDMA_SEND,
	/* Receive request */
	NCCL_OFI_RDMA_RECV,
	/* Send close request. */
	NCCL_OFI_RDMA_SEND_CLOSE,
	/* Receive segments request. Subrequest of NCCL_OFI_RDMA_RECV */
	NCCL_OFI_RDMA_RECV_SEGMS,
	/* Eager local copy request. Subrequest of NCCL_OFI_RDMA_RECV */
	NCCL_OFI_RDMA_EAGER_COPY,
	/* Ctrl rx buff post request */
	NCCL_OFI_RDMA_CTRL_RX_BUFF,
	/* Eager rx buff post request */
	NCCL_OFI_RDMA_EAGER_RX_BUFF,
	/* Flush request */
	NCCL_OFI_RDMA_FLUSH,
	/* Invalid type */
	NCCL_OFI_RDMA_INVALID_TYPE,
} nccl_net_ofi_rdma_req_type_t;

enum nccl_ofi_rdma_msg_type {
	NCCL_OFI_RDMA_MSG_CTRL,
	NCCL_OFI_RDMA_MSG_EAGER,
	NCCL_OFI_RDMA_MSG_CLOSE,
	NCCL_OFI_RDMA_MSG_CTRL_NO_COMPLETION,
	NCCL_OFI_RDMA_MSG_INVALID = 15,
	NCCL_OFI_RDMA_MSG_MAX = NCCL_OFI_RDMA_MSG_INVALID,
};

static_assert(NCCL_OFI_RDMA_MSG_MAX <= (0x10),
			  "Out of space in nccl_ofi_rdma_msg_type; must fit in a nibble");

/* This goes on the wire, so we want the datatype
 * size to be fixed.
 */
typedef uint16_t nccl_ofi_rdma_msg_type_t;
/*
 * @brief	Rdma memory registration handle
 *
 * Use function `calloc_rdma_mr_handle(int num_rails, int num_control_rails)' to
 * allocate a RDMA memory registration handle with `num_rails`+`num_control_rails` rails.
 */
class nccl_net_ofi_rdma_mr_handle_t : public nccl_net_ofi_mr_handle_t {
public:
	/**
	 * @brief 	Default constructor
	 *
	 * Every MR handle covers both the data ep rails and the control ep
	 * rails.  With FI_MR_ENDPOINT a single fid_mr may only be bound to
	 * one fid_ep, so we keep separate arrays for ownership and access:
	 *
	 *   mr_data[0..num_rails-1]       — owned fid_mr objects, bound to data ep rails
	 *   mr_ctrl_owned[0..num_ctrl_rails-1] — owned fid_mr objects, bound to ctrl ep
	 *                                        rails (FI_MR_ENDPOINT mode only)
	 *   mr_ctrl[0..num_ctrl_rails-1]  — non-owning view; always populated after
	 *                                    registration:
	 *                                    · FI_MR_ENDPOINT: points into mr_ctrl_owned[]
	 *                                    · non-endpoint-MR: aliases mr_data[] entries
	 *
	 * Using a raw-pointer view for mr_ctrl[] eliminates IO-path conditionals:
	 * callers always use mr_ctrl[rail_id] without checking whether it is populated.
	 */
	nccl_net_ofi_rdma_mr_handle_t(size_t num_rails_arg, size_t num_ctrl_rails_arg)
		: nccl_net_ofi_mr_handle_t(0),
		  num_rails(num_rails_arg),
		  num_ctrl_rails(num_ctrl_rails_arg),
		  base_addr(0)
	{
		mr_ctrl.fill(nullptr);
	}

	/**
	 * @brief	Get MR key for RDMA handle
	 *
	 * 		Return MR key associated with first data mr array element
	 */
	int get_mr_key(uint64_t *mr_key_ptr) override;

	uint16_t num_rails;
	uint16_t num_ctrl_rails;

	/* Owned fid_mr objects, one per data ep rail */
	std::array<ofi_mr_ptr, MAX_NUM_RAILS> mr_data;

	/* Owned fid_mr objects, one per ctrl ep rail (FI_MR_ENDPOINT mode only).
	 * In non-endpoint-MR mode entries beyond num_ctrl_rails remain null. */
	std::array<ofi_mr_ptr, MAX_NUM_RAILS> mr_ctrl_owned;

	/* Non-owning view into either mr_ctrl_owned[] (FI_MR_ENDPOINT) or mr_data[]
	 * (non-endpoint-MR).  Populated up to num_ctrl_rails after reg_mr_on_device(). */
	std::array<struct fid_mr *, MAX_NUM_RAILS> mr_ctrl;

	/* Base address of the registered memory region for offset calculation */
	uintptr_t base_addr;

#if HAVE_PROFILING
	/* Memory type derived from fi_mr_attr.iface at registration time. Cached here so the
	 * profiling interface does not need to classify the buffer on each transfer. */
	nccl_ofi_profile_mem_type_t prof_mem_type = NCCL_OFI_PROFILE_MEM_TYPE_UNKNOWN;
#endif
};

/* @brief Control message Flags
 * Currently a single flag to set receive completion optional
 */
#define NCCL_OFI_RDMA_FLAG_RECV_COMPLETION_OPT (1 << 0)

/* Sentinel tag value indicating a ctrl msg entry has been consumed */
#define NCCL_OFI_CTRL_MSG_TAG_INVALID ((int16_t)-1)

/* Maximum number of outstanding eager messages in the sender queue */
#define NCCL_OFI_MAX_EAGER_PENDING NCCL_NET_MAX_REQUESTS

/* Size of the eager message header prepended to bounce buffer data */
#define NCCL_OFI_EAGER_HEADER_SIZE 8

/*
 * @brief Header prepended to eager message data in the bounce buffer.
 *
 * The sender prepends this header so the receiver can identify which
 * sub-receive (in a grouped receive) the eager data belongs to.
 */
typedef struct nccl_ofi_eager_msg_header {
	uint8_t eager_offset;
	uint8_t prev_batch_count;     /* previous batch's size (only meaningful when eager_offset == 0) */
	/* Per-batch eager sequence number. This counts only eager batches (never
	 * advanced by rendezvous traffic), so combined with the bounded number of
	 * in-flight eager messages it is wrap-safe: two live batches can never
	 * share an eager_seq. It is the sole identity used to chain eager batches. */
	uint16_t eager_seq;
	int32_t tag;
} nccl_ofi_eager_msg_header_t;
static_assert(sizeof(nccl_ofi_eager_msg_header_t) == NCCL_OFI_EAGER_HEADER_SIZE,
		"Wrong size for eager message header");

/*
 * @brief Control message sub-entry
 *
 * Each sub-entry describes one destination buffer within a grouped receive.
 */
typedef struct nccl_net_ofi_ctrl_msg_entry {
	/* Destination buffer offset from base address.
	 * For virtual address mode, base address is 0, so this is the virtual address.
	 * For offset mode, this is the offset from the MR base address. */
	uintptr_t buff_offset;

	/* mr keys to write to the destination buffer.
	* TODO: We are currently burning 32B for the mr_key and this needs to
	* be reduced further to ensure that the control msg write is inlined */
	uint64_t mr_key[MAX_NUM_RAILS];

	/* Destination buffer len */
	uint32_t buff_len;

	/* Tag for matching this sub-entry to the corresponding isend */
	int16_t tag;
	/* The following fields are only meaningful in entries[0] and carry
	 * metadata that applies to the entire control message. */
	uint16_t flags;
	uint16_t num_recvs;
	/* Index of this entry within the grouped receive (0..N-1) */
	uint8_t recv_idx;
	/* Set by sender when this entry has been consumed by either eager or write */
	uint8_t entry_used;
	/* Padding to 64-byte cache line boundary */
	uint8_t pad[10];
	/* Per-entry sequence number for RDMA atomicity verification.
	 * In all entries, this also serves as the ctrl msg ready bit. */
	uint16_t msg_seq_num;
} nccl_net_ofi_ctrl_msg_entry_t;
static_assert(sizeof(nccl_net_ofi_ctrl_msg_entry_t) == 64,
		"Wrong size for RDMA Control message entry");

/*
 * @brief Control messages
 *
 * The control message is a flat array of up to NCCL_OFI_MAX_RECVS entries,
 * each describing one destination buffer in a grouped receive. Common metadata
 * (msg_seq_num, flags, num_recvs) is stored in entries[0]'s pad area.
 * It is used by the receiver to post the control message to the sender.
 *
 * Layout:
 *   [msg_seq_num | flags | num_recvs | padding]  (header, 8 bytes)
 *   [entry 0]                                     (48 bytes)
 *   [entry 1]                                     (48 bytes)
 *   ...
 *   [entry N-1]                                   (48 bytes)
 *   [padding to cache-line alignment]
 */
typedef struct nccl_net_ofi_ctrl_msg {
	/* Flat array of entries. Common metadata (msg_seq_num used as ready
	 * bit, flags, num_recvs) lives in entries[0].pad area. */
	nccl_net_ofi_ctrl_msg_entry_t entries[NCCL_OFI_MAX_RECVS];
} nccl_net_ofi_ctrl_msg_t;
static_assert(sizeof(nccl_net_ofi_ctrl_msg_t) == 64 * NCCL_OFI_MAX_RECVS,
                "Wrong size for RDMA Control message");

static inline size_t nccl_net_ofi_rdma_ctrl_msg_size()
{
	return sizeof(nccl_net_ofi_ctrl_msg_t);
}

/*
 * The ctrl mailbox size is set to 2 * NCCL_OFI_MAX_REQUESTS to ensure that
 * the sender's mailobox is never overwritten. The logic is as follows:
 *
 * When the receiver sends control message 'i' it needs to make sure that the
 * message '(i - 2 * max_requests)' is done on the sender side. This is true because
 * for the receiver to send control message 'i', it needs to finish '(i - max_requests)'
 * on the receiver side. For '(i - max_requests)' to be finished on receiver's side, they
 * must have started on the sender's side, which implies that the sender has completed
 * '(i - 2 * max_requests)' request.
 * The sender uses both the control message and eager ack
 * to mark the send complete, so the receiver only knows when the send has started and
 * uses this information to post the next control message.
 */
#define NCCL_OFI_CTRL_MAILBOX_SIZE (2 * NCCL_OFI_MAX_REQUESTS)

/* Message from receiver to sender indicating sender can close resources */
typedef struct nccl_net_ofi_rdma_close_msg {
	/* Message type, must be NCCL_OFI_RDMA_MSG_CLOSE */
	uint16_t type:NCCL_OFI_RDMA_CTRL_TYPE_BITS;

	/* Count of number of ctrl messages sent by the r_comm */
	uint64_t ctrl_counter;

	/* Comm ID provided by the sender */
	uint32_t send_comm_id;
} nccl_net_ofi_rdma_close_msg_t;

/* Flush data that is populated during a flush operation */
typedef struct nccl_net_ofi_flush_data {
	/* Flag that is expected to be populated to flush sentinel value */
	uint64_t flag;

	/* Padding to align it to cache line size */
	char padding[(NCCL_OFI_DEFAULT_CPU_CACHE_LINE_SIZE - sizeof(uint64_t))/ sizeof(uint8_t)];
} nccl_net_ofi_flush_data_t;

/* For LL/LL128 protocols, eager rx buffers (source of RDMA read operations)
   need to be 128B aligned */
#define EAGER_RX_BUFFER_ALIGNMENT 128

class nccl_net_ofi_rdma_device_t;
class nccl_net_ofi_rdma_domain_t;
class nccl_net_ofi_rdma_ep_t;

/**
 * C++ class encapsulating the MR registration and deregistration callbacks
 * for freelists.  An instance is owned by each communicator or endpoint
 * and passed as the opaque context pointer to the freelist.  The static
 * shims regmr_fn / deregmr_fn cast back to this type, eliminating bare
 * void * opaque usage at call sites.
 */
class freelist_regmr_ep_ctx_t {
public:
	freelist_regmr_ep_ctx_t(nccl_net_ofi_rdma_domain_t *domain_arg,
				nccl_net_ofi_rdma_ep_t *ep_arg)
		: domain(domain_arg), ep(ep_arg) {}

	/**
	 * Register host memory via the domain MR path.
	 *
	 * @param data    Pointer to page-aligned memory region.
	 * @param size    Size of memory region (page-multiple).
	 * @param handle  Receives a heap-allocated freelist_regmr_fn_handle_t *.
	 */
	int regmr(void *data, size_t size, void **handle);

	/** Deregister memory that was registered via regmr(). */
	static int deregmr(void *handle);

	/** C-style shim matching nccl_ofi_freelist_regmr_fn; pass to freelist constructors. */
	static int regmr_fn(void *opaque, void *data, size_t size, void **handle)
	{
		return static_cast<freelist_regmr_ep_ctx_t *>(opaque)->regmr(data, size, handle);
	}

	/** C-style shim matching nccl_ofi_freelist_deregmr_fn; pass to freelist constructors. */
	static int deregmr_fn(void *handle)
	{
		return deregmr(handle);
	}

private:
	nccl_net_ofi_rdma_domain_t *domain;
	nccl_net_ofi_rdma_ep_t    *ep;      /* nullptr when no ep binding needed */
};

class nccl_net_ofi_rdma_device_rail_t;
class nccl_net_ofi_rdma_domain_rail_t;
class nccl_net_ofi_rdma_ep_rail_t;

class nccl_net_ofi_rdma_req;
class nccl_net_ofi_rdma_send_comm;
class nccl_net_ofi_rdma_recv_comm;

/*
 * @brief	Per-sub-receive metadata within a grouped receive
 */
typedef struct rdma_req_recv_sub {
	/* Destination buffer */
	void *dst_buff;
	/* Destination length */
	size_t dst_len;
	/* Mr handle for destination buffer */
	nccl_net_ofi_rdma_mr_handle_t *dest_mr_handle;
	/* Tag for matching to corresponding isend */
	int tag;
	/* Completed size for this sub-receive */
	size_t recv_size;
	/* Number of segments completed for this sub-receive */
	int ncompls;
	/* Total expected segments for this sub-receive */
	int total_segms;
	/* Flag indicating if this request was consumed */
	bool consumed;
	/* (Eager) pointer to eager local copy request for this sub-recv */
	nccl_net_ofi_rdma_req *eager_copy_req;
} rdma_req_recv_sub_t;

/**
 * @brief	RDMA context - handles CQ completions for RDMA protocol requests
 */
class nccl_net_ofi_rdma_context : public nccl_net_ofi_context {
public:
	int handle_cq_entry(nccl_net_ofi_ep_t &ep, struct fi_cq_entry *cq_entry,
			    uint16_t rail_id) REQUIRES(ep.ep_lock) override;
	int handle_error_entry(nccl_net_ofi_ep_t &ep, struct fid_cq *cq,
			       struct fi_cq_err_entry *err_entry,
			       uint16_t rail_id) REQUIRES(ep.ep_lock) override;
	nccl_net_ofi_rdma_req *get_req(uint16_t rail_id);
};

/* needed to make cpp_container_of() happy */
struct nccl_net_ofi_rdma_req_ctx_list {
public:
	nccl_net_ofi_rdma_context& operator[](size_t pos) {return ctx[pos]; }
	nccl_net_ofi_rdma_context ctx[MAX_NUM_RAILS];
};

/*
 * @brief	RDMA request
 *
 * Requests are only accessed with the owning endpoint's ep_lock held.
 */
class nccl_net_ofi_rdma_req : public nccl_net_ofi_req {
public:
	virtual ~nccl_net_ofi_rdma_req() = default;

	int test(int *done, int *size_p) override;

	nccl_net_ofi_rdma_req_ctx_list ctx;

	/* Associated Comm object */
	nccl_net_ofi_comm *comm;

	/* Associated Device ID */
	int dev_id;

	/* Message sequence number */
	uint16_t msg_seq_num;

	/* Number of arrived request completions */
	int ncompls;

	/* Size of completed request */
	size_t size;

#if HAVE_PROFILING
	uint64_t req_start_time;
	uint64_t seg_start_time[MAX_NUM_RAILS];
	uint64_t first_seg_complete_time;
	uint64_t last_seg_complete_time;
#endif

	/* State of request */
	nccl_net_ofi_rdma_req_state_t state;

	/* Backpointer to freelist element */
	nccl_ofi_freelist::fl_entry *elem;

	/* Deinitialzie and free request. This function returns error
	 * in cases where cleanup fails. This function may also return
	 * error if the owner of the request has to deallocate the
	 * request by its own. */
	virtual int free(bool dec_inflight_reqs) = 0;

	/* Return the request type enum value for this subclass.  Used
	 * only for logging and tracing: dispatch is handled through the
	 * per-type virtual methods above, not through the enum value.
	 * The value is set once at construction by the subclass and is
	 * read directly from a private const field, so this getter is
	 * non-virtual and trivially inlinable. */
	nccl_net_ofi_rdma_req_type_t get_type() const { return req_type; }

	/* Post this request to the network.  Each subclass overrides this
	 * to perform the type-specific libfabric post operation. */
	virtual int post() = 0;

	/* Post this request to the network, and if the post fails with
	 * -FI_EAGAIN, push the request onto the endpoint's pending requests
	 * queue so it can be retried later.  Returns 0 on success (including
	 * the queued case), or a negative errno on other errors.
	 *
	 * This is the common post-with-retry entry point for both send and
	 * receive direction callers.  The pending queue lives on the
	 * endpoint, so it works for send_comm and recv_comm requests alike.
	 *
	 * ep must be this request's endpoint (this->comm->ep), and the
	 * caller must hold its ep_lock.  It is typed as the base endpoint
	 * because nccl_net_ofi_rdma_ep_t is incomplete here. */
	int post_with_pending_retry(nccl_net_ofi_ep_t &ep) REQUIRES(ep.ep_lock);

	/* Handle a libfabric CQ completion for this request.  The
	 * dispatcher in handle_cq_entry strips off the FI_RECV path
	 * (which goes through rx-buffer handling) and forwards every
	 * other completion to this method, passing the libfabric
	 * completion flags so the subclass can branch on FI_SEND vs
	 * FI_WRITE vs FI_READ as needed.  rail_id identifies which
	 * libfabric rail produced the completion.
	 *
	 * Subclasses override this and switch on comp_flags internally.
	 * The base class implementation logs a warning and returns
	 * -EINVAL: it is only reached when a completion arrives on a
	 * request type that has no corresponding override (which would
	 * indicate a programming error).
	 *
	 * ep is the endpoint whose CQ is being polled; the caller holds
	 * its ep_lock. */
	virtual int handle_completion(nccl_net_ofi_ep_t &ep, uint64_t comp_flags,
				      uint16_t rail_id) REQUIRES(ep.ep_lock);

protected:
	/* Subclasses construct via this constructor, supplying their
	 * concrete type tag.  The base class stores it in a private
	 * const field so get_type() is a non-virtual field read. */
	explicit nccl_net_ofi_rdma_req(nccl_net_ofi_rdma_req_type_t type);

	const nccl_net_ofi_rdma_req_type_t req_type;
};

/*
 * @brief	Send communicator rail
 *
 * Communicator rail encapsulates data of a communicator for a
 * specific rail.
 */
typedef struct nccl_net_ofi_rdma_send_comm_rail {
	/* Fabric address of remote endpoint */
	fi_addr_t remote_addr;

	/* Pointer to libfabric endpoint of corresponding rdma
	 * endpoint rail */
	struct fid_ep *local_ep;
} nccl_net_ofi_rdma_send_comm_rail_t;

/*
 * @brief	Entry in the sender-side eager queue
 */
typedef struct nccl_ofi_eager_queue_entry {
	nccl_net_ofi_rdma_req *req;
	int tag;
	uint8_t eager_offset;
} nccl_ofi_eager_queue_entry_t;

/*
 * @brief	RDMA send communicator
 *
 * Rails and control rails are fixed-size arrays of MAX_NUM_RAILS.
 * The constructor allocates a page-aligned control mailbox.
 */
class nccl_net_ofi_rdma_send_comm : public nccl_net_ofi_send_comm {
public:
	nccl_net_ofi_rdma_send_comm();
	~nccl_net_ofi_rdma_send_comm() override;

    int regMr(nccl_ofi_mr_ckey_ref ckey, int type, void **mhandle) override;
    int deregMr(nccl_net_ofi_mr_handle_t *mhandle) override;
    int send(void *data, size_t size, int tag, nccl_net_ofi_mr_handle_t *mhandle, nccl_net_ofi_req **req) override;
    int close() override;
    int write(void* src, size_t size, void* src_mhandle, uint64_t dest, uint64_t mr_key, nccl_net_ofi_req **req) override;
    int write_inline(void* src, size_t size, uint64_t dest, uint64_t mr_key, nccl_net_ofi_req **request) override;

    nccl_net_ofi_rdma_ep_t *get_ep() const;
    nccl_net_ofi_rdma_send_comm_rail_t *get_data_rail(uint16_t rail_id);
    bool drain_sender_eager_queue();

	uint64_t num_inflight_reqs;
	uint64_t num_inflight_writes;

	nccl_ofi_freelist *nccl_ofi_reqs_fl;

	/* Comm ID provided by the local endpoint */
	uint32_t local_comm_id;

	/* Comm ID provided by remote endpoint */
	uint32_t remote_comm_id;

#if HAVE_PROFILING
	/* The rank of the remote endpoint (for profiling) */
	uint32_t remote_rank;
	/* The device id of the remote endpoint (for profiling) */
	uint32_t remote_dev_id;
#endif

	uint16_t next_msg_seq_num;

	/* For grouped receives: how many sends remain for the current msg_seq_num */
	uint16_t group_sends_remaining;
	/* Total num_recvs for the current group (0 = not in a group) */
	uint16_t group_num_recvs;
	/* Bitmask of tags used in the current group */
	uint32_t group_tag_used;

	/* Eager queue: outstanding eager sends awaiting ctrl msg resolution */
	nccl_ofi_eager_queue_entry_t eager_queue[NCCL_OFI_MAX_EAGER_PENDING];
	uint8_t eager_queue_head;
	uint8_t eager_queue_tail;
	uint8_t eager_queue_count;
	/* Next eager offset to assign */
	uint8_t eager_offset_next;
	/* Size of the previous (closed) eager batch, written to the header of the
	 * next batch's off==0 send so the receiver can confirm batch completion. */
	uint8_t prev_eager_batch_count;
	/* Per-batch eager sequence number. cur_eager_seq is the batch currently
	 * being assembled; eager_seq_next is the value for the next new batch.
	 * Counts only eager batches, so it is never overrun by rendezvous traffic;
	 * combined with the bounded eager inflight it is wrap-safe. */
	uint16_t cur_eager_seq{};
	uint16_t eager_seq_next{};
	/* Freelist of eager header buffers */
	nccl_ofi_freelist *eager_hdr_fl;
	/* Registration context for eager_hdr_fl. Freed in send_comm_destroy(). */
	freelist_regmr_ep_ctx_t *eager_hdr_regmr_ctx = nullptr;

	/* Number of rails */
	uint16_t num_rails;
	/* Number of control rails */
	uint16_t num_control_rails;

#if HAVE_NVTX_TRACING
	nvtxDomainHandle_t nvtx_domain[NCCL_OFI_N_NVTX_DOMAIN_PER_COMM];
#endif

	bool received_close_message;
	/* Counters for total sent and received control messages */
	uint64_t n_ctrl_received;
	uint64_t n_ctrl_expected;

	bool comm_active;

	/* Fixed-size array of communicator data rails */
	std::array<nccl_net_ofi_rdma_send_comm_rail_t, MAX_NUM_RAILS> data_rails;
	/* Fixed-size array of control communicator rails */
	std::array<nccl_net_ofi_rdma_send_comm_rail_t, MAX_NUM_RAILS> control_rails;

	/* Connect manager send connector */
	nccl_ofi_cm_send_connector *connector;

	/* Pointer to the sender's control mailbox (page-aligned) */
	nccl_net_ofi_ctrl_msg_t *ctrl_mailbox;

	/* Sender's control mailbox mr_handle */
	nccl_net_ofi_rdma_mr_handle_t *ctrl_mr_handle;
};

/*
 * @brief	Receive communicator rail
 *
 * Communicator rail encapsulates data of a communicator for a
 * specific rail.
 */
typedef struct nccl_net_ofi_rdma_recv_comm_rail {
	/* Fabric address of remote endpoint */
	fi_addr_t remote_addr;

	/* Pointer to libfabric endpoint of corresponding rdma
	 * endpoint rail */
	struct fid_ep *local_ep;

	/* Libfabric address of local endpoint used for flushing */
	fi_addr_t local_addr;
} nccl_net_ofi_rdma_recv_comm_rail_t;

/* Metadata about dummy flush buffer */
typedef struct nccl_net_ofi_rdma_flush_buffer {
	/* Base buffer ptr allocated by cuda */
	void *buffer_base;
	/* Buffer ptr aligned to page size, derived by rounding up base buffer */
	void *buffer;
	size_t size;
	/* Memory registration handle of the local buffer */
	nccl_net_ofi_rdma_mr_handle_t *mr_handle;
} nccl_net_ofi_rdma_flush_buffer_t;

/*
 * @brief	RDMA receive communicator
 *
 * Rails and control rails are fixed-size arrays of MAX_NUM_RAILS.
 * The constructor allocates a page-aligned control mailbox.
 */
/*
 * @brief	Entry in the receiver-side eager arrival queue
 */
typedef struct nccl_ofi_recv_eager_entry {
	nccl_ofi_dlist_node link;  /* intrusive list node */
	nccl_net_ofi_rdma_req *rx_buff_req;
	uint16_t msg_seq_num;         /* recv target seq (immediate data), for msgbuff lookup */
	uint8_t eager_offset;
	uint8_t prev_batch_count;     /* from header, only meaningful when eager_offset == 0 */
	uint16_t eager_seq;           /* from header: this batch's eager sequence (chain identity) */
	int32_t tag;
	size_t recv_len;  /* payload length (excluding header) */
	bool handled;     /* true = data copied, awaiting removal at front */
#if HAVE_PROFILING
	uint64_t eager_recv_time;  /* Time of receive eager (for profiling) */
#endif
} nccl_ofi_recv_eager_entry_t;

/*
 * @brief	Message sequence number bitmask for immediate data
 */
#define MSG_SEQ_NUM_MASK (((uint64_t)1 << NCCL_OFI_RDMA_SEQ_BITS) - 1)

inline bool seq_before(uint16_t a, uint16_t b)
{
	uint16_t diff = (a - b) & MSG_SEQ_NUM_MASK; return diff > (MSG_SEQ_NUM_MASK >> 1);
}

/* Wrap-aware "a precedes b" for the 16-bit eager sequence. Correct as long as
 * the number of in-flight eager batches stays below 2^15, which is guaranteed
 * by NCCL's inflight limit (<= NCCL_OFI_MAX_EAGER_PENDING). */
inline bool eager_seq_before(uint16_t a, uint16_t b)
{
	return (int16_t)(a - b) < 0;
}

inline bool eager_entry_less(const nccl_ofi_recv_eager_entry_t *a,
			    const nccl_ofi_recv_eager_entry_t *b)
{
	if (a->eager_seq != b->eager_seq)
		return eager_seq_before(a->eager_seq, b->eager_seq);
	return a->eager_offset < b->eager_offset;
}

/*
 * @brief	Decide whether an eager entry is the next in sequence and can be
 *		processed by the receiver eager drain.
 *
 * Eager batches are chained by a dedicated per-batch eager sequence number
 * (eager_seq) that advances only for eager batches. Because the number of
 * in-flight eager messages is bounded (NCCL inflight limit /
 * NCCL_OFI_MAX_EAGER_PENDING) and that bound is far below the 16-bit eager_seq
 * range, two live batches can never share an eager_seq -- so the chain is
 * wrap-safe regardless of how much rendezvous traffic flows in between.
 * Factored out as a pure function so it can be unit tested without a comm.
 *
 * @param	has_processed	whether any eager batch has been processed yet
 * @param	last_eager_seq	eager_seq of the last processed batch
 * @param	last_offset	eager_offset of the last processed entry
 * @param	entry		candidate entry at the front of the chain
 */
inline bool eager_entry_can_process(bool has_processed,
				    uint16_t last_eager_seq,
				    uint8_t last_offset,
				    const nccl_ofi_recv_eager_entry_t *entry)
{
	if (!has_processed) {
		/* First eager batch on this comm: eager_seq starts at 0. */
		return (entry->eager_offset == 0) && (entry->eager_seq == 0);
	} else if (entry->eager_offset == 0) {
		/* New batch start: must be the next eager_seq (contiguous, wrap-safe),
		 * and the previous batch must be complete (its last offset ==
		 * prev_batch_count - 1). */
		return (entry->eager_seq == (uint16_t)(last_eager_seq + 1))
		    && (last_offset == entry->prev_batch_count - 1);
	} else {
		/* Continuation: the next offset of the same (eager_seq) batch. The
		 * eager_seq match is what rejects a new batch's offset>0 that arrives
		 * before its offset==0. */
		return (entry->eager_seq == last_eager_seq)
		    && (last_offset == entry->eager_offset - 1);
	}
}

inline void recv_eager_sorted_insert(nccl_ofi_dlist *list,
				     nccl_ofi_recv_eager_entry_t *entry)
{
	nccl_ofi_dlist_node *pos = list->head.prev;
	while (pos != &list->head) {
		nccl_ofi_recv_eager_entry_t *existing =
			nccl_ofi_dlist_entry(pos, &nccl_ofi_recv_eager_entry_t::link);
		if (!eager_entry_less(entry, existing))
			break;
		pos = pos->prev;
	}
	entry->link.prev = pos;
	entry->link.next = pos->next;
	pos->next->prev = &entry->link;
	pos->next = &entry->link;
}

class nccl_net_ofi_rdma_recv_comm : public nccl_net_ofi_recv_comm {
public:
	nccl_net_ofi_rdma_recv_comm();
	~nccl_net_ofi_rdma_recv_comm() override;

    int regMr(nccl_ofi_mr_ckey_ref ckey, int type, void **mhandle) override;
    int deregMr(nccl_net_ofi_mr_handle_t *mhandle) override;
    int recv(int n, void **data, size_t *sizes, int *tags, nccl_net_ofi_mr_handle_t **mhandles, nccl_net_ofi_req **req) override;
    int flush(int n, void **data, int *sizes, nccl_net_ofi_mr_handle_t **mhandles, nccl_net_ofi_req **req) override;
    int close() override;
    int read(void* dest, size_t size, void* dest_mhandle, uint64_t src, uint64_t mr_key, nccl_net_ofi_req **req) override;

    nccl_net_ofi_rdma_ep_t *get_ep() const;
    nccl_net_ofi_rdma_recv_comm_rail_t *get_data_rail(uint16_t rail_id);
    nccl_net_ofi_rdma_recv_comm_rail_t *get_control_rail(uint16_t rail_id);
    int allocate_recv_req(nccl_net_ofi_rdma_device_t *device,
				int dev_id_arg, uint16_t msg_seq_num, int num_recvs,
				void **buffs, size_t *sizes, int *tags,
				nccl_net_ofi_rdma_mr_handle_t **buff_mr_handles,
				nccl_net_ofi_rdma_req **ret_req,
				bool recv_completion_optional);
	/* The eager methods below take this communicator's endpoint, and
	 * the caller must hold its ep_lock.  It is typed as the base
	 * endpoint because nccl_net_ofi_rdma_ep_t is incomplete here. */
	int drain_recv_eager_queue(nccl_net_ofi_ep_t &comm_ep) REQUIRES(comm_ep.ep_lock);
	int handle_eager_recv(nccl_net_ofi_ep_t &comm_ep, uint16_t msg_seq_num,
			      nccl_net_ofi_rdma_req *rx_buff_req, uint16_t rail_id)
		REQUIRES(comm_ep.ep_lock);
	int eager_match_recv(nccl_net_ofi_rdma_req *recv_req, int32_t eager_tag);
	int eager_copy_to_sub_recv(nccl_net_ofi_ep_t &comm_ep, nccl_net_ofi_rdma_req *recv_req,
				   nccl_net_ofi_rdma_req *rx_buff_req, int sub_idx)
		REQUIRES(comm_ep.ep_lock);

	/* CM receiver for connection establishment */
	nccl_ofi_cm_receiver *receiver;

	uint64_t num_inflight_reqs;

	/**
	 * Number of outstanding flush requests that have been marked as completed
	 * without getting a completion event
	 */
	uint64_t num_pending_flush_comps;

	nccl_ofi_freelist *nccl_ofi_reqs_fl;

	/* Comm ID provided by the local endpoint */
	uint32_t local_comm_id;

	/* Comm ID provided by remote endpoint */
	uint32_t remote_comm_id;

#if HAVE_PROFILING
	/* Remote end point rank (for profiling) */
	uint32_t remote_rank;
	/* The device id of the remote endpoint (for profiling) */
	uint32_t remote_dev_id;
#endif

	uint16_t next_msg_seq_num;

	nccl_ofi_msgbuff *msgbuff;

	/* Free list to track control buffers, for sending RDMA control messages */
	nccl_ofi_freelist *ctrl_buff_fl;

	/* Free list to track host flush buffers, for sending flush messages */
	nccl_ofi_freelist *flush_buff_fl;

	/* Context shared by ctrl_buff_fl and flush_buff_fl registration callbacks.
	 * Freed in recv_comm_destroy(). */
	freelist_regmr_ep_ctx_t *comm_buff_regmr_ctx = nullptr;

#if HAVE_NVTX_TRACING
	nvtxDomainHandle_t nvtx_domain[NCCL_OFI_N_NVTX_DOMAIN_PER_COMM];
#endif
	/* Receiver-side eager queue: arrived eager messages pending resolution.
	 * Can be more than NCCL_OFI_MAX_EAGER_PENDING since sender can complete these (see control message)
	 * and continue sending before they arrive at the receiver
	*/
	nccl_ofi_dlist recv_eager_list;
	nccl_ofi_recv_eager_entry_t recv_eager_pool[NCCL_OFI_CTRL_MAILBOX_SIZE];
	nccl_ofi_dlist recv_eager_free;
	/* Last processed eager batch's coordinates (chain identity) */
	uint16_t last_eager_seq{};
	uint8_t last_eager_offset;
	bool has_processed_eager;
	/* Current recv seq being filled by the drain */
	uint16_t eager_drain_recv_seq;
	/* Last completed recv seq */
	uint16_t last_completed_seq;

	nccl_net_ofi_rdma_req *send_close_req;

	/* Counters for total sent and received control messages */
	uint64_t n_ctrl_sent;
	uint64_t n_ctrl_delivered;

	/* Number of rails */
	uint16_t num_rails;
	/* Number of control rails */
	uint16_t num_control_rails;

	bool comm_active;

	/* Fixed-size array of communicator data rails */
	std::array<nccl_net_ofi_rdma_recv_comm_rail_t, MAX_NUM_RAILS> data_rails;
	/* Fixed-size array of control communicator rails */
	std::array<nccl_net_ofi_rdma_recv_comm_rail_t, MAX_NUM_RAILS> control_rails;

	/* Pointer to Local control mailbox and mr_handle.
	* Receiver will populate a slot in its ctrl mailbox to indicate the
	* presence of a control message. The contents of this slot will then be
	* written to the control mailbox on the sender side using
	* remote_mailbox_addr (page-aligned) */
	nccl_net_ofi_ctrl_msg_t *ctrl_mailbox;
	nccl_net_ofi_rdma_mr_handle_t *ctrl_mr_handle;

	/* Addr and key of remote control mailbox */
	uint64_t remote_mailbox_addr;
	std::array<uint64_t, MAX_NUM_RAILS> remote_mr_key;
};
/*
 * RDMA request subclasses, one per request type.  Each subclass owns
 * its type-specific data struct as a named member.  Access goes
 * through the get_*_data() helpers below, which static_cast to the
 * subclass and return a pointer to the member.
 */

class rdma_send_req : public nccl_net_ofi_rdma_req {
public:
	/* Typed accessor for the associated send_comm.  Concentrates the
	 * downcast from the base nccl_net_ofi_comm * here so the rest of
	 * the subclass stays type-clean.  Asserted in debug builds. */
	inline nccl_net_ofi_rdma_send_comm *get_send_comm() const { return static_cast<nccl_net_ofi_rdma_send_comm *>(this->comm); }
	rdma_send_req() : nccl_net_ofi_rdma_req(NCCL_OFI_RDMA_SEND) {}

	/* True for eager messages */
	bool eager;
	/* True if ctrl msg was received - Only valid if eager=true */
	bool eager_ctrl_msg_received;
	/* Remote destination buffer offset from base address */
	uintptr_t remote_buff_offset;
	/* Remote buffer length */
	uint64_t remote_len;
	/* Remote MR key */
	uint64_t remote_mr_key[MAX_NUM_RAILS];
	/* Write immediate data */
	uint64_t wdata;
	/* Application-provided local src/dst buffer */
	void *buff;
	/* Length of application-provided buffer */
	size_t buff_len;
	/* Memory region descriptors associated to `buff' */
	nccl_net_ofi_rdma_mr_handle_t *buff_mr_handle;
	/* Tag for matching to the correct sub-entry in a grouped receive ctrl msg */
	int tag;
	/* Eager offset within the sender's eager queue (only for eager sends) */
	uint8_t eager_offset;
	/* Freelist entry for the eager header buffer (returned on send completion) */
	nccl_ofi_freelist::fl_entry *eager_hdr_fl_entry;
	/* Sub-receive index within a grouped receive (encoded in immediate data) */
	uint8_t recv_idx;
	/* Previous batch's size (written to the header for an off==0 send) */
	uint8_t prev_batch_count;
	/* This batch's eager sequence number (chain identity). Counts only
	 * eager batches, so it is wrap-safe against rendezvous traffic. */
	uint16_t eager_seq;
	/* Schedule used to transfer this request. We save the pointer to
	 * reference it when transferring the request over network. */
	nccl_net_ofi_schedule_t *schedule;
	/* Total number of completions. Expect one completion for receiving the
	 * control message and one completion for each send segment. */
	int total_num_compls;
	/* Number of rails where we have successfully posted the network xfer.
	 * Used mostly when the network xfer is sliced across multiple rails */
	uint16_t xferred_rail_id;
	/* 
	 * Flag to indicate target side early completion, so that sender side
	 * uses the corresponding RMA write operation.
	 * True to use fi_write instead of fi_writedata in send() 
	 */
	bool no_target_completion;
#if HAVE_NVTX_TRACING
	nvtxRangeId_t trace_id;
	nvtxRangeId_t seg_trace_id[MAX_NUM_RAILS];
#endif
#if HAVE_PROFILING
	/* Start time/size of eager and fi_write/data per rail (for profiling) */
	uint64_t eager_start_time;
	uint64_t fi_write_start_time[MAX_NUM_RAILS];
	size_t send_size;
#endif

	int free(bool dec_inflight_reqs) override;
	int post() override;
	int handle_completion(nccl_net_ofi_ep_t &ep, uint64_t comp_flags,
			      uint16_t rail_id) REQUIRES(ep.ep_lock) override;

private:
	/* Post the eager-send path: prepend the eager header and send the
	 * [header][payload] message on a single rail.  Factored out of
	 * post(), which dispatches here when this->eager is set. */
	int post_eager(nccl_net_ofi_rdma_send_comm *s_comm,
		       nccl_net_ofi_xfer_info_t *xfer_info);
};

class rdma_recv_req : public nccl_net_ofi_rdma_req {
public:
	inline nccl_net_ofi_rdma_recv_comm *get_recv_comm() const { return static_cast<nccl_net_ofi_rdma_recv_comm *>(this->comm); }
	rdma_recv_req() : nccl_net_ofi_rdma_req(NCCL_OFI_RDMA_RECV) {}

	/* Number of sub-receives in this grouped receive */
	int num_recvs;
	/* Per-sub-receive metadata */
	rdma_req_recv_sub_t recvs[NCCL_OFI_MAX_RECVS];
	/* Pointer to receive segments child request */
	nccl_net_ofi_rdma_req *recv_segms_req;
	/* Total number of completions. Expect one send ctrl
	 * completion and one completion that indicates that all
	 * segments have arrived.
	 *
	 * For eager messages, the second completion will be received
	 * when the local read into the destination buffer is complete */
	int total_num_compls;
#if HAVE_NVTX_TRACING
	nvtxRangeId_t trace_id;
	nvtxRangeId_t write_ctrl_trace_id;
#endif
#if HAVE_PROFILING
	/* Control message request write start time (for profiling). */
	uint64_t ctrl_req_start_time = 0;
#endif

	int free(bool dec_inflight_reqs) override;
	int post() override;
	int handle_completion(nccl_net_ofi_ep_t &ep, uint64_t comp_flags,
			      uint16_t rail_id) REQUIRES(ep.ep_lock) override;
	void write_completion_size(int *size_p);
};

class rdma_flush_req : public nccl_net_ofi_rdma_req {
public:
	inline nccl_net_ofi_rdma_recv_comm *get_recv_comm() const { return static_cast<nccl_net_ofi_rdma_recv_comm *>(this->comm); }
	rdma_flush_req() : nccl_net_ofi_rdma_req(NCCL_OFI_RDMA_FLUSH) {}

	/* Buffer to read flush data from */
	void *data;
	/* MR handles for the data buffer */
	nccl_net_ofi_rdma_mr_handle_t *mr_handle;
	/* Pointer to allocated buffer from freelist */
	nccl_ofi_freelist::fl_entry *flush_fl_elem;
	/* Total number of completions. Expect completions from all NIC rail */
	int total_num_compls;

	int free(bool dec_inflight_reqs) override;
	int post() override;
	int handle_completion(nccl_net_ofi_ep_t &ep, uint64_t comp_flags,
			      uint16_t rail_id) REQUIRES(ep.ep_lock) override;
	bool check_if_already_complete(int *size_p);
};

class rdma_rma_op_req : public nccl_net_ofi_rdma_req {
public:
	enum class direction { WRITE, READ };
	explicit rdma_rma_op_req(direction d)
		: nccl_net_ofi_rdma_req(d == direction::WRITE ? NCCL_OFI_RDMA_WRITE : NCCL_OFI_RDMA_READ),
		  dir(d) {}

	/* Remote destination buffer address */
	uint64_t remote_buff;
	/* Remote MR key */
	uint64_t remote_mr_key;
	/* Application-provided local src/dst buffer */
	void *buff;
	/* Length of application-provided buffer */
	size_t buff_len;
	/* First rail descriptor from memory registration of `buff' */
	void *desc;
	/* Additional flags */
	uint64_t flags;
	/* Total number of completions. Expect one completion for receiving the
	 * control message and one completion for each send segment. */
	int total_num_compls;
	/* Number of rails where we have successfully posted the network xfer.
	 * Used mostly when the network xfer is sliced across multiple rails */
	uint16_t xferred_rail_id;

	const direction dir;
	/* RMA write requests use a send_comm; reads use a recv_comm.
	 * Callers pick the appropriate accessor based on dir. */
	inline nccl_net_ofi_rdma_send_comm *get_send_comm() const { return static_cast<nccl_net_ofi_rdma_send_comm *>(this->comm); }
	inline nccl_net_ofi_rdma_recv_comm *get_recv_comm() const { return static_cast<nccl_net_ofi_rdma_recv_comm *>(this->comm); }
	int free(bool dec_inflight_reqs) override;
	int post() override;
	int handle_completion(nccl_net_ofi_ep_t &ep, uint64_t comp_flags,
			      uint16_t rail_id) REQUIRES(ep.ep_lock) override;
};

class rdma_rx_buff_req : public nccl_net_ofi_rdma_req {
public:
	enum class kind { CTRL, EAGER };
	explicit rdma_rx_buff_req(kind k)
		: nccl_net_ofi_rdma_req(k == kind::CTRL ? NCCL_OFI_RDMA_CTRL_RX_BUFF : NCCL_OFI_RDMA_EAGER_RX_BUFF),
		  rx_kind(k) {}

	/* Rx buffer freelist item */
	nccl_ofi_freelist::fl_entry *rx_buff_fl_elem;
	/* Length of rx buffer */
	size_t buff_len;
	/* Length of received data */
	size_t recv_len;
	/*
	 * Keeps tracks of Rail ID which is used to post the rx buffer.
	 * This is useful for re-posting the buffer on the same rail
	 * when it gets completed.
	 */
	nccl_net_ofi_rdma_ep_rail_t *rail;
	/*
	 * Back-pointer to associated endpoint
	 */
	nccl_net_ofi_rdma_ep_t *ep;

	const kind rx_kind;
	int free(bool dec_inflight_reqs) override;
	int post() override;
};

#if HAVE_PROFILING
/* Helper for getting the MR handle of an rx (bounce) buffer request. */
nccl_net_ofi_rdma_mr_handle_t *nccl_ofi_prof_get_rx_buff_mr_handle(nccl_net_ofi_rdma_req *rx_buff_req);
#endif

class rdma_send_close_req : public nccl_net_ofi_rdma_req {
public:
	/* The receive side originates the close handshake (sends a
	 * close control message to the sender), so this request is
	 * associated with a recv_comm. */
	inline nccl_net_ofi_rdma_recv_comm *get_recv_comm() const { return static_cast<nccl_net_ofi_rdma_recv_comm *>(this->comm); }
	rdma_send_close_req() : nccl_net_ofi_rdma_req(NCCL_OFI_RDMA_SEND_CLOSE) {}

	/* Pointer to the allocated control buffer from freelist */
	nccl_ofi_freelist::fl_entry *ctrl_fl_elem;
	/* Schedule used to transfer the close buffer. We save the
	 * pointer to reference it when transferring the buffer over
	 * network. */
	nccl_net_ofi_schedule_t *ctrl_schedule;

	int free(bool dec_inflight_reqs) override;
	int post() override;
	int handle_completion(nccl_net_ofi_ep_t &ep, uint64_t comp_flags,
			      uint16_t rail_id) REQUIRES(ep.ep_lock) override;
};

class rdma_eager_copy_req : public nccl_net_ofi_rdma_req {
public:
	inline nccl_net_ofi_rdma_recv_comm *get_recv_comm() const { return static_cast<nccl_net_ofi_rdma_recv_comm *>(this->comm); }
	rdma_eager_copy_req() : nccl_net_ofi_rdma_req(NCCL_OFI_RDMA_EAGER_COPY) {}

	/* Pointer to rx buffer containing eager data */
	nccl_net_ofi_rdma_req *eager_rx_buff_req;
	/* Pointer to recv parent request */
	nccl_net_ofi_rdma_req *recv_req;
	/* Sub-receive index within grouped receive (0 for single recv) */
	int sub_recv_idx;

	int free(bool dec_inflight_reqs) override;
	int post() override;
	int handle_completion(nccl_net_ofi_ep_t &ep, uint64_t comp_flags,
			      uint16_t rail_id) REQUIRES(ep.ep_lock) override;
};

class rdma_recv_segms_req : public nccl_net_ofi_rdma_req {
public:
	inline nccl_net_ofi_rdma_recv_comm *get_recv_comm() const { return static_cast<nccl_net_ofi_rdma_recv_comm *>(this->comm); }
	rdma_recv_segms_req() : nccl_net_ofi_rdma_req(NCCL_OFI_RDMA_RECV_SEGMS) {}

	/* Pointer to recv parent request */
	nccl_net_ofi_rdma_req *recv_req;

	int free(bool dec_inflight_reqs) override;
	int post() override;
};

/* Maximum size across all request subclasses.  Used as the freelist
 * element size so that any subclass can be placement-new'd into any
 * slot. */
static constexpr size_t rdma_req_max_subclass_size = std::max({
	sizeof(rdma_send_req),
	sizeof(rdma_recv_req),
	sizeof(rdma_flush_req),
	sizeof(rdma_rma_op_req),
	sizeof(rdma_rx_buff_req),
	sizeof(rdma_send_close_req),
	sizeof(rdma_eager_copy_req),
	sizeof(rdma_recv_segms_req)
});

/*
 * Rdma endpoint name
 *
 * Length of the name is limited to `MAX_EP_ADDR`.
 */
typedef struct nccl_ofi_rdma_ep_name {
	char ep_name[MAX_EP_ADDR];
	size_t ep_name_len;
} nccl_ofi_rdma_ep_name_t;

/*
 * @brief	Message storing rail endpoint addresses for connection establishment
 *
 * Connect message is send from sender to receiver side to provide
 * connection information.
 */
typedef struct nccl_ofi_rdma_connection_info {
	/* Number of rails */
	uint16_t num_rails;
	uint16_t num_control_rails;

	/* A comm identitifer that uniquely identifies the comm on the sender
	   side. The receiver must use this ID when sending messages to sender */
	uint32_t comm_id;
#if HAVE_PROFILING
	/* The rank id (for profiling) */
	uint32_t rank;
	/* The device id of the sending side (for profiling). Uses the padding before ep_names, so
	 * the message size is unchanged. */
	uint32_t dev_id;
#endif

	/* Arrays of `MAX_NUM_RAILS` `nccl_ofi_rdma_ep_name_t`
	 * structs. The member `num_rails` and `num_control_rails` indicate
	 * the number of entries that are in use. */
	nccl_ofi_rdma_ep_name_t control_ep_names[MAX_NUM_RAILS];
	nccl_ofi_rdma_ep_name_t ep_names[MAX_NUM_RAILS];

	/* Ctrl mailbox addr and its mr_key */
	uint64_t ctrl_addr;
	uint64_t ctrl_mr_key[MAX_NUM_RAILS];

} nccl_ofi_rdma_connection_info_t;
/* Since this is a message on the wire, check that it has the expected size */
#if HAVE_PROFILING
/* NOTE: for profiling usage, all ranks must be built with profiling enabled. 
 * A rank with profiling enabled cannot talk to another without profiling 
 * enabled, and vice versa. */
static_assert(sizeof(nccl_ofi_rdma_connection_info_t) == 568,
			  "Wrong size for RDMA connect message");
#else
static_assert(sizeof(nccl_ofi_rdma_connection_info_t) == 560,
			  "Wrong size for RDMA connect message");
#endif

class nccl_net_ofi_rdma_listen_comm : public nccl_net_ofi_listen_comm {
public:
	int accept(nccl_net_ofi_recv_comm **recv_comm) override;
	int close() override;

	/* Associated listener from connection manager */
	nccl_ofi_cm_listener *listener;

	/* Communicator created while accept routine is executed */
	nccl_net_ofi_rdma_recv_comm *r_comm;

	/* Stage of connection establishment on listen side */
	nccl_ofi_comm_stage_t stage;
};

class nccl_net_ofi_rdma_domain_rail_t {
public:
	/* Default constructor */
	nccl_net_ofi_rdma_domain_rail_t() = default;

	/* Move constructor and assignment */
	nccl_net_ofi_rdma_domain_rail_t(nccl_net_ofi_rdma_domain_rail_t&&) = default;
	nccl_net_ofi_rdma_domain_rail_t& operator=(nccl_net_ofi_rdma_domain_rail_t&&) = default;

	/* Delete copy operations since smart pointers are non-copyable */
	nccl_net_ofi_rdma_domain_rail_t(const nccl_net_ofi_rdma_domain_rail_t&) = delete;
	nccl_net_ofi_rdma_domain_rail_t& operator=(const nccl_net_ofi_rdma_domain_rail_t&) = delete;

	uint16_t rail_id;

	/* Access domain handles */
	ofi_domain_ptr domain;
};

class nccl_net_ofi_rdma_domain_t : public nccl_net_ofi_domain_t {
public:
	/**
	 * @brief	Default constructor.
	 * 
	 * Calls base domain class constructor, sets up RDMA domain resources like domain
	 * rails, endpoint address list, and flush buffer.
	 */	
	nccl_net_ofi_rdma_domain_t(nccl_net_ofi_rdma_device_t *domain_args,
				   unsigned int domain_key = 0);

	inline ofi_domain_ptr *get_ofi_domain_for_cm() override
	{
		assert(num_rails > 0);
		return &domain_rails[0].domain;
	}

	inline ofi_domain_ptr &get_ofi_domain(uint16_t rail_id) override
	{
		assert(rail_id < num_rails);
		return domain_rails[rail_id].domain;
	}

	inline uint16_t get_ofi_num_rails() const override
	{
		return num_rails;
	}

	inline nccl_net_ofi_rdma_device_t *rdma_domain_get_device() const;

	inline nccl_net_ofi_rdma_domain_rail_t *rdma_domain_get_rail(uint16_t rail_id)
	{
		assert(rail_id < num_rails);
		return &domain_rails[rail_id];
	}

	/* Caller must hold the device lock */
	std::shared_ptr<nccl_net_ofi_ep_t> create_endpoint() override;

	/**
	 * @brief	Register memory region on RDMA domain
	 *
	 * @param	ckey
	 *		MR cache key reference
	 * @param	type
	 *		Type of MR
	 * @param	opt_mr_flags
	 *		Optional libfabric MR flags for this registration, applied only
	 *		where the domain allows them (filter_mr_flags()). 0 means none.
	 *		Currently the only such flag is OFI_NCCL_EFA_MR_RELAXED_ORDERING;
	 *		new flags are enabled via nccl_ofi_ofiutils_mr_flag_mask().
	 *
	 * @return	Memory registration handle
	 */
	int reg_mr(nccl_ofi_mr_ckey_ref ckey,
		   int type,
		   nccl_net_ofi_rdma_ep_t *ep,
		   nccl_net_ofi_rdma_mr_handle_t **mhandle,
		   uint64_t opt_mr_flags);

	/**
	 * @brief	Register memory region on RDMA endpoint
	 *
	 * When a process executes the fork() syscall, all process memory pages
	 * are marked as CoW (copy-on-write) such that the virtual pages are
	 * read-only on both parent and child processes and when one of them
	 * writes to a page, a page-fault is triggered which cause OS to copy the
	 * page to a new physical page and change virtual page to be mapped to
	 * the new physical page with writable access.
	 *
	 * In order for MRs to properly be used as device DMA source/target,
	 * their physical pages must be pinned. In order to avoid changing MRs
	 * physical pages after a fork(), rdma-core historically
	 * madvice(MADV_DONTFORK) their buffers. fork() handles memory pages
	 * marked with MADV_DONTFORK by keeping them writable on parent and
	 * providing new zeroed physical pages on child.
	 *
	 * This assumes that the content of a page marked with MADV_DONTFORK is
	 * not used by the child. However, this assumption is wrong when a MR do
	 * not cover the entire page, because the remainder of the page may
	 * contain content that the child intends to use. Which may lead to
	 * various hard to debug issues in the child process (e.g. memory
	 * corruption on CRT heap).
	 *
	 * To address this issue, kernel 5.15 introduced copy-on-fork support to
	 * not require userspace to mark any memory page MADV_DONTFORK but
	 * instead kernel copy the content of pinned memory pages from parent to
	 * child immediately when fork() is executed.
	 *
	 * In attempt to avoid this issue in old kernels without copy-on-fork,
	 * we enlarge our MRs to cover full memory pages and assert that this
	 * is the case to avoid introducing such hard to debug issues in the
	 * future. Note that we can only do this though on internal MRs and
	 * NCCL is still allowed to register MRs which do not cover full
	 * memory pages.
	 *
	 * It's worth emphasizing that registering a MR which does not cover a
	 * full memory page on a kernel without copy-on-fork won't necessarily
	 * result in an issue. Because fork() may never be executed, or an
	 * execve() may immediately be executed after fork() such that the above
	 * mentioned issue is not encountered.
	 *
	 * @param	data
	 *		Pointer to MR. MR must be aligned to system memory page size.
	 * @param	size
	 *		Size of MR. Size must be a multiple of system memory page size.
	 * @param	type
	 *		Type of MR
	 * @param	opt_mr_flags
	 *		Optional libfabric MR flags for this registration, applied only
	 *		where the domain allows them (filter_mr_flags()). 0 means none.
	 *		Currently the only such flag is OFI_NCCL_EFA_MR_RELAXED_ORDERING;
	 *		new flags are enabled via nccl_ofi_ofiutils_mr_flag_mask().
	 *
	 * @return	Memory registration handle
	 */
	int reg_internal_mr(void *data,
			    size_t size, int type,
			    nccl_net_ofi_rdma_ep_t *ep,
			    nccl_net_ofi_rdma_mr_handle_t **mhandle,
			    uint64_t opt_mr_flags);

#if HAVE_DECL_FI_MR_DMABUF
	int reg_internal_mr_dma_buf(void *data,
				int fd, uint64_t offset, size_t size, int type,
				nccl_net_ofi_rdma_ep_t *ep,
				nccl_net_ofi_rdma_mr_handle_t **mhandle,
				uint64_t opt_mr_flags);
#endif
	/**
	 * @brief	Deregister memory region
	 *
	 * @param	mr_handle
	 *		Memory registration handle
	 *
	 * @return	0 on success
	 *		non-zero on error
	 */
	int dereg_mr(nccl_net_ofi_rdma_mr_handle_t *mr_handle);

	uint16_t num_rails;
	std::array<nccl_net_ofi_rdma_domain_rail_t, MAX_NUM_RAILS> domain_rails;

	/* List of endpoints and set of addresses they have connections to */
	nccl_ofi_ep_addr_list_t ep_addr_list;

protected:
	/**
	 * @brief	RDMA domain destructor.
	 *
	 * Cleans up RDMA domain resources (ep_table).
	 */		
	~nccl_net_ofi_rdma_domain_t() override;

private:
	int reg_mr_on_device(nccl_ofi_mr_ckey_ref ckey,
			     int type,
			     nccl_net_ofi_rdma_ep_t *ep,
			     nccl_net_ofi_rdma_mr_handle_t **mhandle,
			     uint64_t opt_mr_flags);

	/**
	 * @brief	Bind and enable a memory region on an endpoint
	 *
	 * Calls fi_mr_bind followed by fi_mr_enable on the given MR and endpoint.
	 *
	 * @param	mr
	 *		The memory region to bind and enable
	 * @param	ofi_ep
	 *		The endpoint to bind the MR to
	 * @param	rail_id
	 *		Rail index, used only for diagnostic messages
	 * @param	rail_type
	 *		Human-readable rail type string (e.g. "data" or "ctrl"),
	 *		used only for diagnostic messages
	 *
	 * @return	0 on success
	 *		non-zero on error
	 */
	int mr_bind_and_enable(struct fid_mr *mr,
			       struct fid_ep *ofi_ep,
			       uint16_t rail_id,
			       const char *rail_type);

	/**
	 * @brief	Deregister memory region without acquiring memory region cache lock
	 *
	 * @param	mr_handle
	 *		Memory registration handle
	 *
	 * @return	0 on success
	 *		non-zero on error
	 */
	int dereg_mr_no_lock(nccl_net_ofi_rdma_mr_handle_t *mr_handle);

	/**
	 * @brief	The implementation of deregistering memory region
	 *
	 * @param	mr_handle
	 *		Memory registration handle
	 */
	void dereg_mr_on_device(nccl_net_ofi_rdma_mr_handle_t *mr_handle);
};

class nccl_net_ofi_rdma_cq_rail_t {
public:
	/* Default constructor */
	nccl_net_ofi_rdma_cq_rail_t() = default;

	/* Move constructor and assignment */
	nccl_net_ofi_rdma_cq_rail_t(nccl_net_ofi_rdma_cq_rail_t&&) = default;
	nccl_net_ofi_rdma_cq_rail_t& operator=(nccl_net_ofi_rdma_cq_rail_t&&) = default;

	/* Delete copy operations since smart pointers are non-copyable */
	nccl_net_ofi_rdma_cq_rail_t(const nccl_net_ofi_rdma_cq_rail_t&) = delete;
	nccl_net_ofi_rdma_cq_rail_t& operator=(const nccl_net_ofi_rdma_cq_rail_t&) = delete;

	uint16_t rail_id;

	/* Completion Queue handle */
	ofi_cq_ptr cq;
};

/*
 * @brief	Endpoint rail
 *
 * Endpoint rail encapsulates data of an endpoint for a
 * specific rail.
 */
class nccl_net_ofi_rdma_ep_rail_t {
public:
	/* Default constructor */
	nccl_net_ofi_rdma_ep_rail_t() = default;

	/* Endpoint rails should never be copied or moved as they live in
	 * place inside their endpoint. */
	nccl_net_ofi_rdma_ep_rail_t(const nccl_net_ofi_rdma_ep_rail_t&) = delete;
	nccl_net_ofi_rdma_ep_rail_t& operator=(const nccl_net_ofi_rdma_ep_rail_t&) = delete;
	nccl_net_ofi_rdma_ep_rail_t(nccl_net_ofi_rdma_ep_rail_t&&) = delete;
	nccl_net_ofi_rdma_ep_rail_t& operator=(nccl_net_ofi_rdma_ep_rail_t&&) = delete;

	uint16_t rail_id;

	/* Address vector handle */
	ofi_av_ptr av;

	/* Local libfabric endpoint handle */
	ofi_ep_ptr ofi_ep;

	/* Name of local libfabric endpoint */
	char local_ep_name[MAX_EP_ADDR];

	/* Length of local_ep_name */
	size_t local_ep_name_len;

	/*
	 * Rx buffer management. Protected by the endpoint's ep_lock.
	 */

	/* Number of rx buffers posted */
	size_t num_rx_buff_posted;
	/* Minimum posted rx buffers (see RDMA_MIN_POSTED_BOUNCE_BUFFERS) */
	size_t min_rx_buff_posted;
	/* Maximum posted rx buffers (see RDMA_MAX_POSTED_BOUNCE_BUFFERS) */
	size_t max_rx_buff_posted;

	/* True if this rail posts control (ctrl) rx buffers; false for data (eager) */
	bool is_ctrl = false;

	/* Allocate a receive buffer request for this rail (eager or ctrl) */
	nccl_net_ofi_rdma_req* (*rx_buff_req_alloc)(nccl_net_ofi_rdma_ep_t *ep,
						      nccl_net_ofi_rdma_ep_rail_t *rail);
};

/**
 * @brief	Flush buffer owned by an RDMA endpoint
 *
 * Owns the endpoint's flush buffer allocation (GPU memory, or host memory
 * for Neuron) and its memory registration, and releases both when it is
 * destroyed. Populated by nccl_net_ofi_rdma_ep_t::alloc_and_reg_flush_buff().
 */
class nccl_net_ofi_rdma_ep_flush_buffer_t : public nccl_net_ofi_rdma_flush_buffer_t {
public:
	nccl_net_ofi_rdma_ep_flush_buffer_t() : nccl_net_ofi_rdma_flush_buffer_t() {}
	~nccl_net_ofi_rdma_ep_flush_buffer_t();

	nccl_net_ofi_rdma_ep_flush_buffer_t(const nccl_net_ofi_rdma_ep_flush_buffer_t &) = delete;
	nccl_net_ofi_rdma_ep_flush_buffer_t &operator=(const nccl_net_ofi_rdma_ep_flush_buffer_t &) = delete;

	/* Domain that mr_handle is registered with */
	nccl_net_ofi_rdma_domain_t *domain = nullptr;
};

/**
 * @brief	RDMA Endpoint
 *
 * RDMA endpoint implements the nccl_net_ofi_ep_t interface
 * for the rdma protocol that uses libfabric's fi_tsend and
 * fi_trecv for communication.
 */
class nccl_net_ofi_rdma_ep_t : public nccl_net_ofi_ep_t {
public:
	/**
	 * @brief	Default constructor.
	 * 
	 * Calls base endpoint class constructor, sets up endpoint rails and freelists.
	 * Reuses CQ from parent endpoint if provided. This is added to support
	 * ep_per_rComm feature where every rComm creates its own endpoint but shares
	 * CQ from lComm.
	 */
	nccl_net_ofi_rdma_ep_t(std::shared_ptr<nccl_net_ofi_rdma_domain_t> domain);

	/**
	 * @brief	Destructor.
	 * 
	 * Overrides base endpoint class virtual destructor. Deletes the
	 * connection manager and the rest of the endpoint's resources are
	 * released by its members' destructors.
	 */
	~nccl_net_ofi_rdma_ep_t() override;

	int listen(nccl_net_ofi_conn_handle_t *handle,
		   nccl_net_ofi_listen_comm **listen_comm) override;

	/**
	 * @brief	Execute the connect functionality from listen/connect/accept
	 *		connection establishment
	 *
	 * The connect functionality does the following: (a) create send communicator
	 * (b) call CM connect() operation to send connect message to remote and receive
	 * for the connect response message, and (e) calls finish_connect.
	 *
	 * The `finish_connect' method completes the initialization of the remaining
	 * communicator rails using the received connect response message.
	 */
	int connect(nccl_net_ofi_conn_handle_t *handle,
		    nccl_net_ofi_send_comm **send_comm,
		    int trafficClass) override;

	/**
	 * Destroy an incomplete send communicator left in a connection handle.
	 * This is used when connection setup is aborted before connect() returns
	 * ownership to its caller.
	 */
	int abort_connect(nccl_net_ofi_conn_handle_t *handle);

	/* Returns a raw pointer for downcasting to the transport-specific
	 * domain type. Safe because the ep holds shared_ptr<domain>,
	 * so the domain is alive as long as the ep exists. */
	inline nccl_net_ofi_rdma_domain_t *rdma_endpoint_get_domain() const
	{
		return static_cast<nccl_net_ofi_rdma_domain_t *>(domain.get());
	}

	inline nccl_net_ofi_rdma_device_t *rdma_endpoint_get_device() const
	{
		return rdma_endpoint_get_domain()->rdma_domain_get_device();
	}

	/**
	 * @brief Return endpoint rail with index `rail_id`
	 */
	inline nccl_net_ofi_rdma_ep_rail_t *rdma_endpoint_get_rail(uint16_t rail_id)
	{
		assert(rail_id < num_rails);
		return &rails[rail_id];
	}

	/**
	 * @brief Return control endpoint rail with index `rail_id`
	 */
	inline nccl_net_ofi_rdma_ep_rail_t *rdma_endpoint_get_control_rail(uint16_t rail_id)
	{
		assert(rail_id < num_control_rails);
		return &control_rails[rail_id];
	}

	/**
	 * @brief Return whether a control message should use FI_INJECT.
	 */
	inline bool use_inline_control_write(size_t ctrl_msg_len) const
	{
		return ctrl_msg_len <= max_control_write_inline_size;
	}

	/**
	 * @brief Return cq rail with index `rail_id`
	 */
	inline nccl_net_ofi_rdma_cq_rail_t *rdma_endpoint_get_cq_rail(uint16_t rail_id)
	{
		assert(rail_id < num_rails);
		return &cq_rails[rail_id];
	}

	/**
	 * @brief Return completion queue associated with this endpoint for CM to use.
	 * 	  Return the one from the leading NIC
	 */
	inline ofi_cq_ptr &get_ofi_cq_for_cm() override
	{
		assert(num_rails > 0);
		return cq_rails[0].cq;
	}

	/**
	 * Post all rx buffers for a rail if we don't have enough
	 */
	int check_post_rx_buffers_rail(nccl_net_ofi_rdma_ep_rail_t *rail) REQUIRES(ep_lock);

	/**
	 * @brief	Re-post a rx buffer that has not yet been removed from active
	 * 		count
	 */
	int repost_rx_buff(nccl_net_ofi_rdma_req *rx_buff_req) REQUIRES(ep_lock);

	/**
	 * @brief	Decrement the number of rx buffers posted for the rail
	 *		corresponding to rx_buff_req
	 */
	int decrease_rx_buff_cnt(nccl_net_ofi_rdma_ep_rail_t *rail) REQUIRES(ep_lock);

	/**
	 * Attempt to post all requests in the pending requests queue.
	 *
	 * Requests are put in the pending reqs queue when the network is busy, i.e., a
	 * Libfabric operation returns FI_EAGAIN.
	 *
	 * @return zero on success, negative errno value on non-success.
	 */
	int process_pending_reqs() REQUIRES(ep_lock);

	/**
	 * @brief	Push a request onto this endpoint's pending requests queue.
	 *
	 * Used by both the initial failure path
	 * (nccl_net_ofi_rdma_req::post_with_pending_retry) and the retry
	 * loop (process_pending_reqs).
	 *
	 * @param	push_front
	 *		true pushes to the front (the retry loop keeps the same
	 *		request at the head for the next call); false pushes to
	 *		the back (FIFO for fresh failures)
	 */
	void enqueue_pending(nccl_net_ofi_rdma_req *req, bool push_front) REQUIRES(ep_lock);

	/**
	 * @brief	Process completion entries for the given completion queue.
	 *		This also updates several request fileds like size, status, etc
	 *
	 * @return	0, on success
	 *		error, on others
	 */
	template <typename func>
	int ofi_process_cq(func done_check) REQUIRES(ep_lock);

	int ofi_process_cq() REQUIRES(ep_lock);

	int handle_rx_eagain(nccl_net_ofi_rdma_ep_rail_t *rail,
			     nccl_net_ofi_rdma_req *req,
			     size_t num_buffs_failed) REQUIRES(ep_lock);

	int post_rx_buffs_on_rail(nccl_net_ofi_rdma_ep_rail_t *rail) REQUIRES(ep_lock);

	/**
	 * @brief	Post rx buffers for all rails until each is at max
	 */
	int post_rx_buffs() REQUIRES(ep_lock);

	/**
	 * Checks the given ep's pending completions queue. If non-empty, calls ofi_process_cq
	 *
	 * @return	zero on success
	 * 		-EIO, error from ofi_process_cq
	 * 		-EAGAIN, the queue is still non-empty after this call
	 */
	int process_cq_if_pending() REQUIRES(ep_lock);

	/**
	 * @brief	Populate connect response message with endpoint names
	 *
	 * @param	dev_id
	 *		Device ID
	 *
	 * @return	Connect response message
	 */
	void prepare_conn_resp(nccl_net_ofi_rdma_recv_comm *r_comm,
			       int dev_id,
			       nccl_ofi_rdma_connection_info_t *conn_resp);

	/**
	 * @brief	Allocate and initialize connection information
	 *
	 * Allocate connect message. Set endpoint names for each rail.
	 *
	 * @param	dev_id
	 *		Device ID
	 * @param	handle
	 *		Handle received from remote
	 */
	void prepare_send_connect_message(uint32_t local_comm_id,
						nccl_net_ofi_ctrl_msg_t *ctrl_msg,
						nccl_net_ofi_rdma_mr_handle_t *ctrl_msg_mr_handle,
					  	nccl_ofi_rdma_connection_info_t *conn_msg);

	/**
	 * Abort an endpoint when a communicator using it still has inflight requests
	 *
	 * This function will
	 * 1. Close the OFI resources (ep, av) associated with the endpoint
	 * 2. Mark the associated domain as inactive to prevent further use of domain
	 *    resources, such as completion queue
	 *
	 * After this function returns, the endpoint will still have non-OFI resources
	 * allocated (freelists, rx requests, etc.), but will not be usable. The
	 * endpoint is destroyed when the last shared_ptr to it is dropped.
	 */
	void rdma_endpoint_abort();

	/**
	 * @brief	Creates send communication for a peer
	 *
	 * Allocate and Initialize send communicator and its resources; Only
	 * the first communicator control rail is initialized. Use function
	 * init_send_comm_rails() to initialize the remaining communicator
	 * rails.
	 *
	 * @param	s_comm
	 *
	 * @return	Initialized send communicator object, on success
	 * 		NULL, others
	 * @return	0, success
	 * 		error, others
	 *
	 */
	int create_send_comm(nccl_net_ofi_rdma_send_comm **s_comm);

	/* Number of rails */
	uint16_t num_rails;

	/* Number of control rails */
	uint16_t num_control_rails;

	/*
	 * The members below own the endpoint's resources and release them in
	 * their destructors, which run in reverse declaration order, also when
	 * the constructor throws. The declaration order therefore matters:
	 * the scheduler goes first, then the flush buffer and rx buffer
	 * freelists (and their MRs), then the endpoint rails, and the CQs that
	 * the endpoints are bound to go last. Closing MRs before the endpoints
	 * is what FI_MR_ENDPOINT providers require. The connection manager is
	 * the exception: it is held by pointer and deleted by the destructor.
	 */

	/* Array of `num_rails` cq rails */
	std::array<nccl_net_ofi_rdma_cq_rail_t, MAX_NUM_RAILS> cq_rails = {};

	/* Array of `num_rails` endpoint rails */
	std::array<nccl_net_ofi_rdma_ep_rail_t, MAX_NUM_RAILS> rails = {};

	/* Array of `num_control_rails` endpoint rails */
	std::array<nccl_net_ofi_rdma_ep_rail_t, MAX_NUM_RAILS> control_rails = {};

	/* Pending requests queue */
	std::deque<nccl_net_ofi_rdma_req *> pending_reqs_queue GUARDED_BY(ep_lock);

	/* Context passed to the freelist MR registration callback for rx buffer freelists.
	 * In FI_MR_ENDPOINT mode its ep is this endpoint, so newly registered MRs
	 * are bound and enabled against it; otherwise ep is nullptr.
	 * Declared before the freelists, which keep a pointer to it. */
	freelist_regmr_ep_ctx_t rx_buff_regmr_ctx;
	/* Free list of ctrl rx buffers. Created empty; filled in init_rx_buffers(). */
	nccl_ofi_freelist ctrl_rx_buff_fl;
	/* Free list of eager rx buffers. Created empty; filled in init_rx_buffers(). */
	nccl_ofi_freelist eager_rx_buff_fl;
	/* Free list of rx buffer requests */
	nccl_ofi_freelist rx_buff_reqs_fl;
	/* Flush buffer for this endpoint and its MR. Set in init_rx_buffers(). */
	nccl_net_ofi_rdma_ep_flush_buffer_t flush_buff;
	/* Size of ctrl rx buffers */
	size_t ctrl_rx_buff_size;
	/* Size of eager rx buffers.  Will be -1 if eager is entirely
	 * disabled. */
	ssize_t eager_rx_buff_size;
	/* max size of eager messages.  This is only separate from
	 * eager_rx_buff_size because the EFA provider incorrectly throws an
	 * EINVAL when posting 0 byte rx buffers.  To work around that,
	 * eager_rx_buff_size will either be -1 or positive (but not zero) and
	 * eager_send_size is the comparison that should be used for deciding
	 * whether a message is eligible for eager.  eager_send_size will never
	 * be larger than eager_rx_buff_size.  Will be -1 if eager is entirely
	 * disabled.
	 */
	ssize_t eager_send_size;

	/**
	 * Associated connection manager
	 *
	 * TODO: make cm a direct member once nccl_ofi_connection_manager can
	 * safely be initialized in the endpoint constructor. Currently cm can't
	 * be initialized in the endpoint constructor initializer list since it
	 * expects the endpoint passed in as an argument to have already
	 * initialized Libfabric and ID pool resources. As well, cm can't be
	 * initialized at the end of the endpoint constructor since
	 * nccl_ofi_connection_manager doesn't have a default constructor.
	 */
	nccl_ofi_connection_manager *cm = nullptr;

	/* Message scheduler */
	nccl_net_ofi_threshold_scheduler scheduler;

protected:
	/* Maximum RMA inject size supported by the control endpoint. */
	size_t max_control_write_inline_size = 0;

	/**
	 * @brief	Initialize rx buffer data of endpoint
	 *
	 * @return	0, on success
	 *		non-zero, on error
	 */
	int init_rx_buffers();

	/**
	 * @brief	Allocate and register a buffer used to flush RDMA operations.
	 *
	 * Allocates a GPU (or host, for Neuron) flush buffer into @p fb and
	 * registers it as an MR via the domain.  In FI_MR_ENDPOINT mode the
	 * MR is bound and enabled on this endpoint; otherwise it is a
	 * domain-scoped registration.  The resulting MR handle is written to
	 * @p mr_out.
	 *
	 * @param	dev_id		Device ID (used in error messages)
	 * @param	fb		Flush-buffer struct to populate
	 * @param	mr_out		Receives the registered MR handle
	 *
	 * @return	0, on success
	 * 		error, on others
	 */
	int alloc_and_reg_flush_buff(int dev_id,
				     nccl_net_ofi_rdma_flush_buffer_t &fb,
				     nccl_net_ofi_rdma_mr_handle_t *&mr_out);

	/**
	 * @brief	Initialize libfabric resources of endpoint rails
	 */
	int init_rail_ofi_resources(nccl_net_ofi_rdma_device_t *device,
				    nccl_net_ofi_rdma_domain_t *domain);

	/**
	 * @brief	Release libfabric resources of rdma endpoint
	 */
	void release_rdma_ep_resources(int dev_id);

	int ep_rail_init(int dev_id, uint16_t rail_id,
			 nccl_net_ofi_rdma_device_rail_t *dev_rail,
			 nccl_net_ofi_rdma_domain_rail_t *domain_rail,
			 nccl_net_ofi_rdma_ep_rail_t *ep_rail,
			 nccl_net_ofi_rdma_cq_rail_t *cq_rail,
			 bool is_control);
};

/*
 * @brief	Device rail
 *
 * Deivice rail encapsulates data of an endpoint for a
 * specific rail.
 */
class nccl_net_ofi_rdma_device_rail_t {
public:
	/* Default constructor */
	nccl_net_ofi_rdma_device_rail_t() = default;

	/* Move constructor and assignment */
	nccl_net_ofi_rdma_device_rail_t(nccl_net_ofi_rdma_device_rail_t&&) = default;
	nccl_net_ofi_rdma_device_rail_t& operator=(nccl_net_ofi_rdma_device_rail_t&&) = default;

	/* Delete copy operations since smart pointers are non-copyable */
	nccl_net_ofi_rdma_device_rail_t(const nccl_net_ofi_rdma_device_rail_t&) = delete;
	nccl_net_ofi_rdma_device_rail_t& operator=(const nccl_net_ofi_rdma_device_rail_t&) = delete;

	/* NIC info */
	struct fi_info *info;

	/* Fabric handle */
	ofi_fabric_ptr fabric;
};

class nccl_net_ofi_rdma_plugin_t : public nccl_net_ofi_plugin_t {
public:
	/**
	 * @brief	Default RDMA plugin constructor
	 */
	nccl_net_ofi_rdma_plugin_t(struct fi_info *provider_list, nccl_ofi_topo_t *global_topo);

	/**
	 * @brief	Default RDMA plugin destructor
	 */
	~nccl_net_ofi_rdma_plugin_t() override;

	int complete_init() override;
};

/*
 * @brief	RDMA Device
 *
 * Device implementation of the RDMA protocol
 *
 * RDMA device implements the nccl_net_ofi_device_t interface for
 * the rdma protocol that uses libfabric's fi_tsend and fi_trecv
 * for communication. Internally, the rdma device maintains
 * rdma endpoints that are per thread to avoid contention over the
 * endpoint's libfabric resources. Access to endpoints is protected via
 * locks and the lifetime of resouces is maintained with a reference
 * counter.
 */
class nccl_net_ofi_rdma_device_t : public nccl_net_ofi_device_t {
public:
	/**
	 * @brief	Default RDMA transport constructor.
	 * 
	 * Calls base device class constructor, sets up RDMA device resources like device
	 * rails, array of open communicators, and an idpool.
	 */
	nccl_net_ofi_rdma_device_t(nccl_net_ofi_plugin_t *plugin,
				   int dev_id,
				   struct fi_info *info_list,
				   const nccl_ofi_topo_t *topo);

	int get_properties(nccl_ofi_properties_t *props) const override;

	inline struct fi_info *get_ofi_info_for_cm() const override
	{
		assert(!device_rails.empty());
		return device_rails[0].info;
	}

	inline struct fi_info *get_ofi_info(uint16_t rail_id) const override
	{
		assert(!this->device_rails.empty());
		assert(rail_id < num_rails);
		return device_rails[rail_id].info;
	}

	/**
	 * @brief	Return RDMA transport plugin
	 */
	inline const nccl_net_ofi_rdma_plugin_t *rdma_device_get_plugin() const
	{
		return static_cast<const nccl_net_ofi_rdma_plugin_t*>(plugin);
	}

	/**
	 * @brief	Return device rail with index `rail_id`
	 */
	inline nccl_net_ofi_rdma_device_rail_t *rdma_device_get_rail(uint16_t rail_id)
	{
		assert(!this->device_rails.empty());
		assert(rail_id < num_rails);
		return &device_rails[rail_id];
	}

	/**
	 * @brief	Get endpoint communicator with given ID
	 */
	inline nccl_net_ofi_comm *rdma_device_get_comm(uint32_t local_comm_id) const
	{
		assert(local_comm_id < NCCL_OFI_RDMA_MAX_COMMS);
		assert(local_comm_id < num_comm_ids);
		return comms[local_comm_id];
	}

	/**
	 * @brief	Set endpoint communicator with given ID
	 */
	inline void rdma_device_set_comm(uint32_t local_comm_id,
					 nccl_net_ofi_comm *comm)
	{
		assert(local_comm_id < NCCL_OFI_RDMA_MAX_COMMS);
		assert(local_comm_id < num_comm_ids);
		comms[local_comm_id] = comm;
	}

	/**
	 * @brief	Get endpoint send communicator with given ID
	 */
	inline nccl_net_ofi_rdma_send_comm *rdma_device_get_send_comm(uint32_t local_comm_id) const
	{
		auto s_comm = static_cast<nccl_net_ofi_rdma_send_comm *>
			(rdma_device_get_comm(local_comm_id));
		if (OFI_UNLIKELY(s_comm == nullptr)) {
			/* Received a ctrl message for a non-existent send comm */
			return nullptr;
		}
		assert(s_comm->type == NCCL_NET_OFI_SEND_COMM);
		return s_comm;
	}

	/**
	 * @brief	Get endpoint recv communicator with given comm_id
	 */
	inline nccl_net_ofi_rdma_recv_comm *rdma_device_get_recv_comm(uint32_t local_comm_id) const
	{
		auto r_comm = static_cast<nccl_net_ofi_rdma_recv_comm *>
			(rdma_device_get_comm(local_comm_id));
		if (OFI_UNLIKELY(r_comm == nullptr)) {
			/* Received a message for a non-existent recv comm */
			return nullptr;
		}
		assert(r_comm->type == NCCL_NET_OFI_RECV_COMM);
		return r_comm;
	}

	/* Number of rails */
	uint16_t num_rails;

	/* Maximum number of supported communicator IDs */
	uint32_t num_comm_ids;

	/* Whether the provider supports mixed host/device iovecs,
	 * eager support requires this */
	bool eager_support = false;

	/* ID pool */
	nccl_ofi_idpool_t comm_idpool;

#if HAVE_NVTX_TRACING
	nvtxDomainHandle_t nvtx_domain[MAX_NUM_RAILS];
#endif

protected:
	/**
	 * @brief	RDMA device destructor.
	 *
	 * Cleans up RDMA device resources (domains, NVTX, OFI resources).
	 */	
	~nccl_net_ofi_rdma_device_t() override;

	nccl_net_ofi_domain_t *create_domain(unsigned int domain_key = 0) override;

	/**
	 * @brief	Allocates and initializes various libfabric resources to make rdma
	 *		device ready for endpoint creation.
	 */
	int device_prepare_for_connection();

	/**
	 * @brief	Release libfabric resources of device
	 */
	void release_device_ofi_resources();

	/**
	 * @brief	Allocates and initialises various libfabric resources like
	 *		fabric and domain to make device rail ready for rail creation.
	 */
	static int init_device_rail_ofi_resources(nccl_net_ofi_rdma_device_rail_t *rail_dev);

	/**
	 * @brief	Allocate device rail array and store duplicates of libfabric NIC info structs.
	 *
	 * @param	info_list
	 *		NIC info list for which device rails are created
	 * @param	num_infos
	 *		Length of list
	 *
	 * @return	Return 0 on success, non-0 on failure.
	 */
	int create_device_rail_array(struct fi_info *info_list, int num_infos);

	/* Array of 'num_rails' device rails */
	std::vector<nccl_net_ofi_rdma_device_rail_t> device_rails;

	/* Array of open comms associated with this device. This is needed for fast
	   lookup of comms in the RDMA protocol. */
	std::vector<nccl_net_ofi_comm *> comms;
};

/*
 * @brief	Initialize plugin with rdma protocol structures
 */
int nccl_net_ofi_rdma_init(const char *provider_filter,
			   nccl_net_ofi_plugin_t **plugin_p,
			   bool *found_multi_rail,
			   nccl_ofi_topo_t *topo);

inline nccl_net_ofi_rdma_device_t *nccl_net_ofi_rdma_domain_t::rdma_domain_get_device() const
{
	return static_cast<nccl_net_ofi_rdma_device_t *>(device);
}

#endif // End NCCL_OFI_RDMA_H_
