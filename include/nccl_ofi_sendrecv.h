/*
 * Copyright (c) 2023-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef NCCL_OFI_SENDRECV_H_
#define NCCL_OFI_SENDRECV_H_

#include <rdma/fabric.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "cm/nccl_ofi_cm.h"
#include "nccl_ofi.h"
#include "nccl_ofi_freelist.h"
#include "nccl_ofi_log.h"
#include "ofi/resource_wrapper.h"

/*
 * SENDRECV devices have one or more rails (NICs).  A physical device has one
 * rail and exchanges master's legacy connect message.  A virtual device,
 * created by makeVDevice, has one rail per backing NIC; its communicators use
 * STRIPE with a virtual peer and fall back to SINGLE_RAIL on rail 0 otherwise.
 */

/* This is the initial value of mr_key. At key deregisteration time,
 * it is used to validate if a key was generated and needed to be freed or not.
 */
#define MR_KEY_INIT_VALUE FI_KEY_NOTAVAIL

/* Maximum number of NICs fused into one SENDRECV virtual device */
#define SENDRECV_MAX_NUM_RAILS (4)
static_assert(SENDRECV_MAX_NUM_RAILS <= NCCL_OFI_MAX_VDEV_DEVS);

static constexpr size_t SENDRECV_STRIPE_ALIGNMENT = 128;

/*
 * STRIPE tag, from bit 0 up: COMM_ID(31) | CNT(2) | IDX(2) | SEQ(6) | STRIPE(1) | CTRL(1).
 * CNT holds the stripe count minus one so four rails fit in two bits.
 * CTRL/STRIPE: 1/0 head, 0/1 data stripe.  SINGLE_RAIL uses the raw COMM_ID.
 */
static constexpr unsigned SENDRECV_TAG_COMM_ID_BITS = 31;
static constexpr unsigned SENDRECV_TAG_CNT_BITS = 2;
static constexpr unsigned SENDRECV_TAG_IDX_BITS = 2;
static constexpr unsigned SENDRECV_TAG_SEQ_BITS = 6;
static constexpr unsigned SENDRECV_TAG_CNT_SHIFT = SENDRECV_TAG_COMM_ID_BITS;
static constexpr unsigned SENDRECV_TAG_IDX_SHIFT = SENDRECV_TAG_CNT_SHIFT + SENDRECV_TAG_CNT_BITS;
static constexpr unsigned SENDRECV_TAG_SEQ_SHIFT = SENDRECV_TAG_IDX_SHIFT + SENDRECV_TAG_IDX_BITS;
static constexpr unsigned SENDRECV_TAG_STRIPE_SHIFT = SENDRECV_TAG_SEQ_SHIFT + SENDRECV_TAG_SEQ_BITS;
static constexpr unsigned SENDRECV_TAG_CTRL_SHIFT = SENDRECV_TAG_STRIPE_SHIFT + 1;
static constexpr unsigned SENDRECV_TAG_WIDTH = SENDRECV_TAG_CTRL_SHIFT + 1;
static constexpr uint64_t SENDRECV_TAG_COMM_ID_MASK = (1ULL << SENDRECV_TAG_COMM_ID_BITS) - 1;
static constexpr uint64_t SENDRECV_TAG_SEQ_MASK = (1ULL << SENDRECV_TAG_SEQ_BITS) - 1;
static constexpr uint64_t SENDRECV_TAG_MASK_IDX = ((1ULL << SENDRECV_TAG_IDX_BITS) - 1)
						  << SENDRECV_TAG_IDX_SHIFT;
static constexpr uint64_t SENDRECV_TAG_MASK_CNT = ((1ULL << SENDRECV_TAG_CNT_BITS) - 1)
						  << SENDRECV_TAG_CNT_SHIFT;
static constexpr uint64_t SENDRECV_TAG_MASK_SEQ = SENDRECV_TAG_SEQ_MASK << SENDRECV_TAG_SEQ_SHIFT;
static_assert(SENDRECV_MAX_NUM_RAILS <= (1u << SENDRECV_TAG_IDX_BITS),
	      "IDX and CNT must address every rail");

/* A window of half the SEQ space keeps SEQ unique among outstanding messages. */
static constexpr uint64_t SENDRECV_SEQ_SPACE = 1ULL << SENDRECV_TAG_SEQ_BITS;
static constexpr uint64_t SENDRECV_WINDOW_SIZE = SENDRECV_SEQ_SPACE / 2;

inline uint64_t sendrecv_make_tag(bool ctrl, bool stripe, uint64_t seq, uint16_t idx,
				  uint16_t cnt_minus_one, uint32_t comm_id)
{
	return (static_cast<uint64_t>(ctrl) << SENDRECV_TAG_CTRL_SHIFT) |
	       (static_cast<uint64_t>(stripe) << SENDRECV_TAG_STRIPE_SHIFT) |
	       ((seq & SENDRECV_TAG_SEQ_MASK) << SENDRECV_TAG_SEQ_SHIFT) |
	       ((static_cast<uint64_t>(idx) << SENDRECV_TAG_IDX_SHIFT) & SENDRECV_TAG_MASK_IDX) |
	       ((static_cast<uint64_t>(cnt_minus_one) << SENDRECV_TAG_CNT_SHIFT) &
		SENDRECV_TAG_MASK_CNT) |
	       (comm_id & SENDRECV_TAG_COMM_ID_MASK);
}

inline uint64_t sendrecv_tag_seq(uint64_t tag)
{
	return (tag >> SENDRECV_TAG_SEQ_SHIFT) & SENDRECV_TAG_SEQ_MASK;
}

/* Messages sharing a SEQ share their rails, so FI_ORDER_SAS matches them in send order. */
inline uint16_t sendrecv_primary_rail(uint64_t seq, uint16_t num_rails)
{
	return static_cast<uint16_t>(seq % num_rails);
}

/* Sender and receiver derive the same layout from the message size alone. */
struct sendrecv_stripe_schedule {
	uint16_t count = 0;
	size_t chunk = 0;
};

inline sendrecv_stripe_schedule sendrecv_make_stripe_schedule(size_t size, uint16_t num_rails,
							      size_t min_stripe_size)
{
	sendrecv_stripe_schedule schedule;
	if (num_rails == 0)
		return schedule;

	/* A zero-byte message still carries one (empty) data operation. */
	if (size == 0) {
		schedule.count = 1;
		return schedule;
	}

	size_t count = 1;
	if (min_stripe_size != 0)
		count = std::min<size_t>(1 + (size - 1) / min_stripe_size, num_rails);

	size_t average = 1 + (size - 1) / count;
	size_t chunk = ((average + SENDRECV_STRIPE_ALIGNMENT - 1) / SENDRECV_STRIPE_ALIGNMENT) *
		       SENDRECV_STRIPE_ALIGNMENT;
	/* Alignment can leave trailing stripes empty, so recount from the chunk. */
	schedule.count = static_cast<uint16_t>(1 + (size - 1) / chunk);
	schedule.chunk = chunk;
	return schedule;
}

inline size_t sendrecv_stripe_offset(const sendrecv_stripe_schedule &schedule, uint16_t index)
{
	return static_cast<size_t>(index) * schedule.chunk;
}

inline size_t sendrecv_stripe_length(const sendrecv_stripe_schedule &schedule, size_t size,
				     uint16_t index)
{
	return std::min(schedule.chunk, size - sendrecv_stripe_offset(schedule, index));
}

/* Admits a message only while fewer than SENDRECV_WINDOW_SIZE earlier ones are unreclaimed. */
class sendrecv_window {
public:
	bool admit() const { return next_index_ - oldest_unreclaimed_ < SENDRECV_WINDOW_SIZE; }

	uint64_t take() { return next_index_++; }

	void complete(uint64_t index)
	{
		assert(index >= oldest_unreclaimed_ && index < next_index_);
		done_ |= 1u << slot(index);
		while ((done_ & (1u << slot(oldest_unreclaimed_))) != 0) {
			done_ &= ~(1u << slot(oldest_unreclaimed_));
			oldest_unreclaimed_++;
		}
	}

	uint64_t next_index() const { return next_index_; }
	uint64_t oldest_unreclaimed() const { return oldest_unreclaimed_; }

private:
	static unsigned slot(uint64_t index)
	{
		return static_cast<unsigned>(index & (SENDRECV_WINDOW_SIZE - 1));
	}

	static_assert(SENDRECV_WINDOW_SIZE <= 32, "done bitmap holds 32 slots");
	uint64_t next_index_ = 0;
	uint64_t oldest_unreclaimed_ = 0;
	uint32_t done_ = 0;
};

/*
 * Connection protocol
 *
 * Physical devices exchange the legacy nccl_ofi_connection_info_t (72 bytes).
 * A virtual listener sets NCCL_OFI_CM_HANDLE_FORMAT_FLAG in its handle; a
 * virtual sender sends the extended sendrecv_conn_msg only to such a
 * listener.  The response always uses the format of the request.
 */
static constexpr uint32_t SENDRECV_CONN_MSG_MAGIC = 0x56535246; /* "FRSV" */
static constexpr uint16_t SENDRECV_CONN_MSG_VERSION = 1;

enum class sendrecv_mode : uint16_t {
	SINGLE_RAIL = 0,
	STRIPE = 2,
	/* Connect-response only: the listener refused the request */
	REJECT = 3,
};

struct sendrecv_conn_ep_name {
	char ep_name[MAX_EP_ADDR];
	uint64_t ep_name_len;
};

struct sendrecv_conn_msg {
	uint32_t magic;
	uint16_t version;
	/* Size of this message in bytes */
	uint16_t length;
	uint16_t mode;
	uint16_t num_rails;
	/* Receiver-allocated COMM_ID; 0 in the request */
	uint32_t comm_id;
	/* STRIPE only: both peers recompute stripe layouts from this, so it must match */
	uint64_t min_stripe_size;
	sendrecv_conn_ep_name ep_names[SENDRECV_MAX_NUM_RAILS];
};
static_assert(offsetof(sendrecv_conn_msg, mode) == 8);
static_assert(offsetof(sendrecv_conn_msg, comm_id) == 12);
static_assert(offsetof(sendrecv_conn_msg, min_stripe_size) == 16);
static_assert(offsetof(sendrecv_conn_msg, ep_names) == 24);
static_assert(sizeof(sendrecv_conn_msg) == 280, "Wrong size for SENDRECV extended connect message");

/* Decoded connect or connect-response message.  Legacy messages decode to one SINGLE_RAIL rail. */
struct sendrecv_conn_info {
	bool legacy = false;
	sendrecv_mode mode = sendrecv_mode::SINGLE_RAIL;
	uint16_t num_rails = 0;
	/* COMM_ID, or the legacy tag */
	uint64_t comm_id = 0;
	uint64_t min_stripe_size = 0;
	std::array<nccl_ofi_addr, SENDRECV_MAX_NUM_RAILS> ep_names = {};
};

struct sendrecv_negotiated {
	sendrecv_mode mode;
	uint16_t num_rails;
};

/**
 * @brief	Fill the header of an extended connect message
 */
void sendrecv_conn_msg_init(sendrecv_conn_msg *msg, sendrecv_mode mode, uint16_t num_rails,
			    uint32_t comm_id, uint64_t min_stripe_size);

/**
 * @brief	Validate and decode a received connect or connect-response message
 *
 * A 72-byte message is legacy.  Anything else must be an extended message
 * with the expected magic, a supported version, a length equal to the
 * received size, a known mode, a valid rail count and endpoint name lengths,
 * and (for STRIPE) the local minimum stripe size.
 *
 * @return	0 on success, -EPROTO if the message is invalid
 */
int sendrecv_conn_msg_decode(const void *data, size_t size, bool is_response,
			     uint64_t local_min_stripe_size, sendrecv_conn_info *info);

/**
 * @brief	Receiver-side mode and rail-count decision for a valid request
 */
sendrecv_negotiated sendrecv_conn_negotiate(uint16_t local_num_rails,
					    const sendrecv_conn_info &request);

/**
 * @brief	Check that a decoded response may be adopted by the sender
 *
 * @return	0 if it may, -ECONNREFUSED if the listener rejected the request,
 *		-EPROTO otherwise
 */
int sendrecv_conn_resp_check(bool legacy_request, uint16_t local_num_rails,
			     const sendrecv_conn_info &response);

/**
 * @brief	Split per-GPU NIC groups into fusion groups of 2 to SENDRECV_MAX_NUM_RAILS
 *
 * Groups larger than SENDRECV_MAX_NUM_RAILS are split into near-equal chunks;
 * groups (and chunks) of one are omitted.
 */
std::vector<std::vector<int>> sendrecv_fusion_split_groups(
	const std::vector<std::vector<int>> &groups);

/**
 * @brief	Format fusion groups of device names as an NCCL_NET_FORCE_MERGE value
 */
std::string sendrecv_fusion_force_merge_value(const std::vector<std::vector<std::string>> &groups);

/**
 * @brief	Whether a NIC can carry a STRIPE rail
 *
 * @param	reason	Set to a description when the NIC is unsuitable
 */
bool sendrecv_vdevice_rail_supported(const struct fi_info *info, const char **reason);


typedef enum nccl_net_ofi_sendrecv_req_state {
	NCCL_OFI_SENDRECV_REQ_CREATED = 0,
	NCCL_OFI_SENDRECV_REQ_PENDING,
	NCCL_OFI_SENDRECV_REQ_COMPLETED,
	NCCL_OFI_SENDRECV_REQ_ERROR,
} nccl_net_ofi_sendrecv_req_state_t;

typedef enum nccl_net_ofi_sendrecv_req_direction {
	NCCL_OFI_SENDRECV_INVALID_DIRECTION = 0,
	NCCL_OFI_SENDRECV_SEND = 1,
	NCCL_OFI_SENDRECV_RECV,
} nccl_net_ofi_sendrecv_req_direction_t;

class nccl_net_ofi_sendrecv_mr_handle_t : public nccl_net_ofi_mr_handle_t {
public:
	/**
	 * @brief	Default constructor
	 */
	nccl_net_ofi_sendrecv_mr_handle_t(uint64_t mr_key_arg)
		: nccl_net_ofi_mr_handle_t(mr_key_arg)
	{}

	/**
	 * @brief	Get MR key for SENDRECV handle
	 *
	 * 		Return MR key of the rail 0 registration
	 */
	int get_mr_key(uint64_t *mr_key_ptr) override;

	inline void *desc(uint16_t rail) const
	{
		return mr[rail] ? fi_mr_desc(mr[rail].get()) : nullptr;
	}

	/* Number of rails this MR is registered on */
	uint16_t num_rails = 0;

	/* Registration against each rail's domain; all share one key */
	std::array<ofi_mr_ptr, SENDRECV_MAX_NUM_RAILS> mr;
};

/* Forward declarations needed for comm factory methods */
class nccl_net_ofi_sendrecv_device_t;
class nccl_net_ofi_sendrecv_domain_t;
class nccl_net_ofi_sendrecv_ep_t;
class nccl_net_ofi_sendrecv_plugin_t;
class nccl_net_ofi_sendrecv_req;
class nccl_net_ofi_sendrecv_recv_comm;
class sendrecv_comm_state;

/**
 * @brief	SendRecv context - handles the CQ completion of one operation of a request
 */
class nccl_net_ofi_sendrecv_context : public nccl_net_ofi_context {
public:
	int handle_cq_entry(struct fi_cq_entry *cq_entry, uint16_t rail_id) override;
	int handle_error_entry(struct fid_cq *cq, struct fi_cq_err_entry *err_entry,
			       uint16_t rail_id) override;

	nccl_net_ofi_sendrecv_req *req = nullptr;
	uint16_t rail = 0;
	/* Posted receives are cancelled when a STRIPE communicator closes or fails */
	bool recv_op = false;
	bool posted = false;
	bool cancelled = false;
};

/* One STRIPE Libfabric operation, posted immediately or queued after -FI_EAGAIN */
struct sendrecv_post_op {
	enum kind_t { SEND, SEND_HEAD, RECV, READ } kind = SEND;
	uint16_t rail = 0;
	void *buffer = nullptr;
	size_t length = 0;
	void *desc = nullptr;
	fi_addr_t addr = FI_ADDR_UNSPEC;
	uint64_t tag = 0;
	uint64_t cq_data = 0;
	uint64_t remote_addr = 0;
	uint64_t remote_key = 0;
	struct fi_context2 *context = nullptr;
	/* Null for head receives, which belong to no request */
	nccl_net_ofi_sendrecv_context *req_ctx = nullptr;
	bool *posted_flag = nullptr;
	/* A posted STRIPE head releases the stripes of its message */
	bool releases_stripes = false;
};

/* A STRIPE send is a head plus one operation per rail */
static constexpr size_t SENDRECV_MAX_REQ_OPS = SENDRECV_MAX_NUM_RAILS + 1;

class nccl_net_ofi_sendrecv_req : public nccl_net_ofi_req {
public:
	int test(int *done, int *size_p) override;

	inline bool all_ops_done() const
	{
		return posting_complete && completed_ops == num_ops;
	}

	inline bool finished() const
	{
		return all_ops_done() && (state == NCCL_OFI_SENDRECV_REQ_COMPLETED ||
					  state == NCCL_OFI_SENDRECV_REQ_ERROR);
	}

	/* Associated Comm object */
	nccl_net_ofi_comm *comm = nullptr;

	/* Associated communicator state */
	sendrecv_comm_state *owner = nullptr;

	/* One context per Libfabric operation; index 0 is the head of a STRIPE send */
	std::array<nccl_net_ofi_sendrecv_context, SENDRECV_MAX_REQ_OPS> ctx;

	/* Associated Device ID */
	int dev_id = -1;

	/* Number of receives associated with request */
	int num_recvs = 0;

	/* Bytes sent, or bytes received so far */
	size_t size = 0;

	/* State of request */
	nccl_net_ofi_sendrecv_req_state_t state = NCCL_OFI_SENDRECV_REQ_CREATED;

	/* Direction of request */
	nccl_net_ofi_sendrecv_req_direction_t direction = NCCL_OFI_SENDRECV_INVALID_DIRECTION;

	/* Backpointer to freelist elem (for cleanup) */
	nccl_ofi_freelist::fl_entry *elem = nullptr;

	uint16_t num_ops = 0;
	uint16_t completed_ops = 0;
	bool posting_complete = false;

	/* STRIPE window index; flush and SINGLE_RAIL requests are not windowed */
	uint64_t msg_idx = 0;
	bool windowed = false;

	/* Send-side STRIPE plan, posted once the head has been posted */
	void *data = nullptr;
	size_t length = 0;
	nccl_net_ofi_sendrecv_mr_handle_t *mr = nullptr;
	uint16_t primary_rail = 0;
	sendrecv_stripe_schedule schedule;
	bool stripes_released = false;
};

/*
 * State and operations shared by send and receive communicators.
 * Unless noted otherwise, callers hold the endpoint lock.
 */
class sendrecv_comm_state {
public:
	explicit sendrecv_comm_state(bool is_send_arg)
		: is_send(is_send_arg)
	{}

	/* Releases the request freelist */
	virtual ~sendrecv_comm_state();

	inline bool striped() const
	{
		return mode == sendrecv_mode::STRIPE;
	}

	/* Allocate a request; it counts as inflight only once posted */
	nccl_net_ofi_sendrecv_req *alloc_req(nccl_net_ofi_comm *comm,
					     nccl_net_ofi_sendrecv_req_direction_t direction);

	/* Allocate, count, and track a request for the STRIPE machinery */
	nccl_net_ofi_sendrecv_req *start_req(nccl_net_ofi_comm *comm,
					     nccl_net_ofi_sendrecv_req_direction_t direction,
					     bool windowed);

	void free_req(nccl_net_ofi_sendrecv_req *req, bool dec_inflight_reqs);

	/* Post the operation, or queue it behind earlier -FI_EAGAIN work on its rail */
	void submit(const sendrecv_post_op &op);
	void drain_retry();

	/* Every finished operation, successful or not, passes through here */
	void op_done(nccl_net_ofi_sendrecv_context *ctx, bool failed);

	/* Any STRIPE error fails the communicator: queued work is dropped, receives cancelled */
	void fail();

	/* STRIPE operations posted for the communicator that have not completed */
	size_t outstanding() const;

	/*
	 * Wait until nothing posted for the communicator (or against mr) is
	 * outstanding.  Caller does not hold the endpoint lock.  Returns false
	 * if the wait stalled or failed; the caller must then abort the endpoint.
	 */
	bool quiesce();
	bool mr_quiesce(const nccl_net_ofi_sendrecv_mr_handle_t *mr);

	nccl_net_ofi_sendrecv_ep_t *endpoint = nullptr;
	const bool is_send;

	/* Negotiated transfer mode and rail count */
	sendrecv_mode mode = sendrecv_mode::SINGLE_RAIL;
	uint16_t num_rails = 1;

	/* Receiver-allocated COMM_ID: STRIPE tag field, or the raw SINGLE_RAIL tag */
	uint64_t tag = 0;
	std::array<fi_addr_t, SENDRECV_MAX_NUM_RAILS> remote_addrs = {};
	uint64_t min_stripe_size = 0;

	sendrecv_window window;
	std::array<std::deque<sendrecv_post_op>, SENDRECV_MAX_NUM_RAILS> retry;
	std::vector<nccl_net_ofi_sendrecv_req *> active_reqs;

	nccl_ofi_freelist *nccl_ofi_reqs_fl = nullptr;
	uint64_t num_inflight_reqs = 0;

	bool fatal = false;
	bool closing = false;

protected:
	/* Log fi_cancel() failures; each context is cancelled at most once */
	void cancel(uint16_t rail, struct fi_context2 *ofi_ctx, bool *cancelled);

	/* Drop queued work, fail requests without a head, and cancel posted receives */
	void abandon();

	virtual void release_stripes(nccl_net_ofi_sendrecv_req *req) {}
	virtual void abandon_heads() {}
	virtual size_t outstanding_heads() const { return 0; }

private:
	void post_result(const sendrecv_post_op &op, ssize_t rc);
};


class nccl_net_ofi_sendrecv_send_comm : public nccl_net_ofi_send_comm,
					public sendrecv_comm_state {
public:
	nccl_net_ofi_sendrecv_send_comm();

	/* Releases the CM connector */
	~nccl_net_ofi_sendrecv_send_comm() override;

	int regMr(nccl_ofi_mr_ckey_ref ckey, int type, void **mhandle) override;
	int deregMr(nccl_net_ofi_mr_handle_t *mhandle) override;
	int send(void *data, size_t size, int tag, nccl_net_ofi_mr_handle_t *mhandle,
		 nccl_net_ofi_req **req) override;
	int close() override;

	// RMA operations not supported for SendRecv protocol
	int write(void *src, size_t size, void *src_mhandle, uint64_t dest, uint64_t mr_key,
		  nccl_net_ofi_req **req) override
	{
		NCCL_OFI_WARN("RMA write operations are not supported for SendRecv protocol");
		return -ENOTSUP;
	}

	int write_inline(void *src, size_t size, uint64_t dest, uint64_t mr_key,
			 nccl_net_ofi_req **request) override
	{
		NCCL_OFI_WARN("RMA write_inline operations are not supported for SendRecv protocol");
		return -ENOTSUP;
	}

	/* Adopt the receiver's decision from the connect response */
	int process_conn_resp(const void *data, size_t size);

	nccl_ofi_cm_send_connector *connector = nullptr;

	/* The request used the legacy format, so the response must too */
	bool legacy_request = true;

protected:
	void release_stripes(nccl_net_ofi_sendrecv_req *req) override;

private:
	int send_single_rail(void *data, size_t size, nccl_net_ofi_sendrecv_mr_handle_t *mr_handle,
			     nccl_net_ofi_req **base_req);
	int send_stripe(void *data, size_t size, nccl_net_ofi_sendrecv_mr_handle_t *mr_handle,
			nccl_net_ofi_req **base_req);
};


/* A STRIPE head that has arrived but is not yet dispatched */
struct sendrecv_head_slot {
	bool valid = false;
	uint64_t length = 0;
};

/* A STRIPE irecv() still waiting for its head */
struct sendrecv_pending_recv {
	nccl_net_ofi_sendrecv_req *req = nullptr;
	void *buffer = nullptr;
	size_t size = 0;
	nccl_net_ofi_sendrecv_mr_handle_t *mr = nullptr;
};

/* Context of the head receive posted for one SEQ */
class sendrecv_head_ctx : public nccl_net_ofi_context {
public:
	int handle_cq_entry(struct fi_cq_entry *cq_entry, uint16_t rail_id) override;
	int handle_error_entry(struct fid_cq *cq, struct fi_cq_err_entry *err_entry,
			       uint16_t rail_id) override;

	nccl_net_ofi_sendrecv_recv_comm *comm = nullptr;
	uint16_t seq = 0;
	bool posted = false;
	bool cancelled = false;
};

/* Metadata about dummy flush buffer */
typedef struct nccl_net_ofi_sendrecv_flush_buffer {
	void *host_buffer;
	/* Bytes read per rail */
	size_t size;
	/* One page per endpoint rail */
	size_t allocation_size;
	/* Memory registration handle of the local buffer */
	nccl_net_ofi_sendrecv_mr_handle_t *mr_handle;
} nccl_net_ofi_sendrecv_flush_buffer_t;

class nccl_net_ofi_sendrecv_recv_comm : public nccl_net_ofi_recv_comm,
					public sendrecv_comm_state {
public:
	nccl_net_ofi_sendrecv_recv_comm();

	/* Releases the CM receiver and the flush buffer */
	~nccl_net_ofi_sendrecv_recv_comm() override;

	/**
	 * @brief	Factory method to create the receive communicator for a validated request
	 *
	 * Allocates the COMM_ID, inserts the peer's addresses for the
	 * negotiated rails, and posts STRIPE head receives.
	 */
	static nccl_net_ofi_sendrecv_recv_comm *create(nccl_net_ofi_sendrecv_ep_t *ep_arg,
						       const sendrecv_conn_info &request,
						       int *error);

	int regMr(nccl_ofi_mr_ckey_ref ckey, int type, void **mhandle) override;
	int deregMr(nccl_net_ofi_mr_handle_t *mhandle) override;
	int recv(int n, void **data, size_t *sizes, int *tags,
		 nccl_net_ofi_mr_handle_t **mhandles, nccl_net_ofi_req **req) override;
	int flush(int n, void **data, int *sizes, nccl_net_ofi_mr_handle_t **mhandles,
		  nccl_net_ofi_req **req) override;
	int close() override;

	// RMA operations not supported for SendRecv protocol
	int read(void *dest, size_t size, void *dest_mhandle, uint64_t src, uint64_t mr_key,
		 nccl_net_ofi_req **req) override
	{
		NCCL_OFI_WARN("RMA read operations are not supported for SendRecv protocol");
		return -ENOTSUP;
	}

	/* Post the head receive that matches the next message with this SEQ */
	void post_head_recv(uint16_t seq);

	/* Match arrived heads to irecv() calls strictly in message order */
	void dispatch_heads();

	std::array<sendrecv_head_slot, SENDRECV_SEQ_SPACE> head_slots;
	std::array<sendrecv_pending_recv, SENDRECV_SEQ_SPACE> pending_recvs;
	std::array<sendrecv_head_ctx, SENDRECV_SEQ_SPACE> head_recvs;
	uint64_t next_dispatch = 0;

	nccl_net_ofi_sendrecv_flush_buffer_t flush_buff = {};

	nccl_ofi_cm_receiver *receiver = nullptr;

protected:
	void abandon_heads() override;
	size_t outstanding_heads() const override;

private:
	int alloc_and_reg_flush_buff();
	int recv_single_rail(void *buffer, size_t size, nccl_net_ofi_sendrecv_mr_handle_t *mr_handle,
			     nccl_net_ofi_req **base_req);
	int recv_stripe(void *buffer, size_t size, nccl_net_ofi_sendrecv_mr_handle_t *mr_handle,
			nccl_net_ofi_req **base_req);
	int flush_single_rail(void *data, nccl_net_ofi_sendrecv_mr_handle_t *mr_handle,
			      nccl_net_ofi_req **base_req);
	int flush_stripe(void *data, int size, nccl_net_ofi_sendrecv_mr_handle_t *mr_handle,
			 nccl_net_ofi_req **base_req);
};


class nccl_net_ofi_sendrecv_listen_comm : public nccl_net_ofi_listen_comm {
public:
	~nccl_net_ofi_sendrecv_listen_comm() override;

	int accept(nccl_net_ofi_recv_comm **recv_comm) override;
	int close() override;

	/* Saves temporary state when creating receive communicator object */
	save_comm_state_t state = {};

	nccl_ofi_cm_listener *listener = nullptr;

	/* A rejected connection keeps only the receiver delivering its reject response */
	nccl_ofi_cm_receiver *reject_receiver = nullptr;

private:
	/* Reject teardown: neither calls close() nor takes the endpoint lock */
	int finish_reject();
};


/*
 * Domain - container for the libfabric domain of each rail, which is the
 * threading boundary for most Libfabric providers, given how the util cq
 * implementation works.
 */
class nccl_net_ofi_sendrecv_domain_t : public nccl_net_ofi_domain_t {
public:
	nccl_net_ofi_sendrecv_domain_t(nccl_net_ofi_sendrecv_device_t *device_arg,
				       unsigned int domain_key = 0);

	inline ofi_domain_ptr *get_ofi_domain_for_cm() override
	{
		return &domain_rails[0];
	}

	inline ofi_domain_ptr &get_ofi_domain(uint16_t rail_id = 0) override
	{
		assert(rail_id < num_rails);
		return domain_rails[rail_id];
	}

	inline uint16_t get_ofi_num_rails() const override
	{
		return num_rails;
	}

	inline nccl_net_ofi_sendrecv_device_t *sendrecv_domain_get_device() const;

	/* Caller must hold the device lock */
	std::shared_ptr<nccl_net_ofi_ep_t> create_endpoint() override;

	const uint16_t num_rails;

	/* Access domain of each rail */
	std::array<ofi_domain_ptr, SENDRECV_MAX_NUM_RAILS> domain_rails;

protected:
	/**
	 * @brief	SENDRECV domain destructor.
	 *
	 * Cleans up SENDRECV domain resources (ep_table).
	 */
	~nccl_net_ofi_sendrecv_domain_t();
};


/* Libfabric resources of one endpoint rail */
struct nccl_net_ofi_sendrecv_ep_rail {
	ofi_av_ptr av;
	ofi_ep_ptr ofi_ep;
	ofi_cq_ptr cq;
	nccl_ofi_addr local_name = {};
	/* Own address in av, the origin of flush reads */
	fi_addr_t self_addr = FI_ADDR_UNSPEC;
};

/**
 * @brief	Sendrecv Endpoint
 *
 * Sendrecv endpoint implements the nccl_net_ofi_ep_t interface
 * for the sendrecv protocol that uses libfabric's fi_tsend and
 * fi_trecv for communication, with one Libfabric endpoint per rail.
 */
class nccl_net_ofi_sendrecv_ep_t : public nccl_net_ofi_ep_t {
public:
	/**
	 * @brief	Default constructor.
	 *
	 * Calls base endpoint class constructor, sets up per-rail endpoint resources.
	 */
	nccl_net_ofi_sendrecv_ep_t(std::shared_ptr<nccl_net_ofi_sendrecv_domain_t> domain_arg);

	int listen(nccl_net_ofi_conn_handle_t *handle,
		   nccl_net_ofi_listen_comm **listen_comm) override;

	int connect(nccl_net_ofi_conn_handle_t *handle,
		    nccl_net_ofi_send_comm **send_comm,
		    int trafficClass) override;

	/* Returns a raw pointer for downcasting to the transport-specific
	 * domain type. Safe because the ep holds shared_ptr<domain>,
	 * so the domain is alive as long as the ep exists. */
	inline nccl_net_ofi_sendrecv_domain_t *sendrecv_endpoint_get_domain() const
	{
		return static_cast<nccl_net_ofi_sendrecv_domain_t *>(domain.get());
	}

	inline nccl_net_ofi_sendrecv_device_t *sendrecv_endpoint_get_device() const
	{
		return sendrecv_endpoint_get_domain()->sendrecv_domain_get_device();
	}

	/**
	 * @brief Return completion queue associated with this endpoint for CM to use.
	 */
	inline ofi_cq_ptr &get_ofi_cq_for_cm() override
	{
		return rails[0].cq;
	}

	/* Whether this endpoint belongs to a virtual device */
	bool is_virtual() const;

	/* Poll the CQ of every rail.  Caller holds ep_lock. */
	int process_cq();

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
	void sendrecv_endpoint_abort();

	/* Last COMM_ID handed out to a receive communicator */
	uint64_t tag;

	/* copy of device's max_tag to reading device information */
	uint64_t max_tag;

	const uint16_t num_rails;
	std::array<nccl_net_ofi_sendrecv_ep_rail, SENDRECV_MAX_NUM_RAILS> rails;

	/**
	 * Connection manager for this domain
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

	/**
	 * @brief	Destructor.
	 *
	 * Cleans up SENDRECV endpoint resources (OFI endpoint, AV, CM).
	 */
	~nccl_net_ofi_sendrecv_ep_t() override;
};


class nccl_net_ofi_sendrecv_plugin_t : public nccl_net_ofi_plugin_t {
public:
	/**
	 * @brief	Default SENDRECV plugin constructor
	 */
	nccl_net_ofi_sendrecv_plugin_t(size_t num_devices,
				       struct fi_info *provider_list_arg,
				       const nccl_ofi_topo_t *topo_arg)
		: nccl_net_ofi_plugin_t(num_devices, topo_arg),
		  provider_list(provider_list_arg)
	{}

	/**
	 * @brief	Default SENDRECV plugin destructor
	 */
	~nccl_net_ofi_sendrecv_plugin_t() override;

	int complete_init() override;

	/* Virtual devices are offered unless NIC_DUP_CONNS duplicates provider entries */
	bool supports_vdevices() const override;

	int make_vdevice(const std::vector<int> &backing_devs, int *dev_id) override;

	/**
	 * @brief	Check that the physical devices can be fused into one virtual device
	 *
	 * @param	infos	Set to the NIC info of each backing device on success
	 * @return	0, or -EINVAL with a warning naming the reason
	 */
	int validate_vdevice(const std::vector<int> &backing_devs,
			     std::vector<struct fi_info *> *infos) const;

	struct fi_info *provider_list;

private:
	/* Set NCCL_NET_FORCE_MERGE to fuse the NICs closest to each GPU */
	void configure_auto_fusion();
};


/* Libfabric resources of one device rail */
struct nccl_net_ofi_sendrecv_device_rail {
	/* Owned copy of the NIC's info */
	struct fi_info *info = nullptr;
	ofi_fabric_ptr fabric;
};

/**
 * @brief	Sendrecv Device
 *
 * Device implementation of the Sendrecv protocol
 *
 * Sendrecv device implements the nccl_net_ofi_device_t interface for
 * the sendrecv protocol that uses libfabric's fi_tsend and fi_trecv
 * for communication. Internally, the sendrecv device maintains
 * sendrecv endpoints that are per thread to avoid contention over the
 * endpoint's libfabric resources. Access to endpoints is protected via
 * locks and the lifetime of resouces is maintained with a reference
 * counter.
 */
class nccl_net_ofi_sendrecv_device_t : public nccl_net_ofi_device_t {
public:
	/**
	 * @brief	Physical device over one NIC
	 */
	nccl_net_ofi_sendrecv_device_t(nccl_net_ofi_plugin_t *plugin_arg,
				       int device_id,
				       struct fi_info *info_arg);

	/**
	 * @brief	Virtual device over the given physical devices
	 *
	 * @param	infos	NIC info of each backing device, in backing order (copied)
	 */
	nccl_net_ofi_sendrecv_device_t(nccl_net_ofi_plugin_t *plugin_arg,
				       int device_id,
				       const std::vector<int> &backing_devs_arg,
				       const std::vector<struct fi_info *> &infos);

	int get_properties(nccl_ofi_properties_t *props) const override;

	inline struct fi_info *get_ofi_info_for_cm() const override
	{
		return info;
	}

	inline struct fi_info *get_ofi_info(uint16_t rail_id = 0) const override
	{
		assert(rail_id < num_rails);
		return device_rails[rail_id].info;
	}

	inline const nccl_net_ofi_sendrecv_plugin_t *sendrecv_device_get_plugin() const
	{
		return static_cast<const nccl_net_ofi_sendrecv_plugin_t*>(plugin);
	}

	inline bool is_virtual() const
	{
		return !backing_devs.empty();
	}

	/* Rail 0 provider (alias of device_rails[0].info) */
	struct fi_info *info = nullptr;

	/* Maximum supported tag ID */
	uint64_t max_tag;

	/* Provider name. Device did not obtain ownership. */
	char *prov_name = nullptr;

	const uint16_t num_rails;

	/* Physical device IDs of a virtual device, in rail order; empty for a physical device */
	const std::vector<int> backing_devs;

	std::array<nccl_net_ofi_sendrecv_device_rail, SENDRECV_MAX_NUM_RAILS> device_rails;

protected:
	/**
	 * @brief	SENDRECV device destructor.
	 *
	 * Cleans up SENDRECV device resources (domains, fi_info).
	 */
	~nccl_net_ofi_sendrecv_device_t() override;

	nccl_net_ofi_domain_t *create_domain(unsigned int domain_key = 0) override;

	/**
	 * @brief	Allocates and initialises various libfabric resources like
	 *		fabric and domain to make sendrecv device ready for endpoint creation.
	 */
	int sendrecv_device_prepare_for_connection();
private:
	void init_rails(const std::vector<struct fi_info *> &infos);
	int get_virtual_properties(nccl_ofi_properties_t *props) const;
};


/*
 * @brief	Initialize plugin with sendrecv protocol structures
 */
int nccl_net_ofi_sendrecv_init(const char *provider_filter,
			       nccl_net_ofi_plugin_t **plugin_p,
			       const nccl_ofi_topo_t *topo);


inline nccl_net_ofi_sendrecv_device_t *nccl_net_ofi_sendrecv_domain_t::sendrecv_domain_get_device() const
{
	return static_cast<nccl_net_ofi_sendrecv_device_t *>(device);
}

#endif // End NCCL_OFI_SENDRECV_H_
