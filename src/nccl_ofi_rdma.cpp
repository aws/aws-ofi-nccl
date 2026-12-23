/*
 * Copyright (c) 2023-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */
#include "config.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <thread>

#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>
#include <pthread.h>
#include <stdlib.h>

#include "nccl_ofi.h"
#include "nccl_ofi_log.h"
#if HAVE_CUDA
#include "nccl_ofi_cuda.h"
#elif HAVE_ROCM
#include "nccl_ofi_rocm.h"
#endif
#include "nccl_ofi_environ.h"
#include "nccl_ofi_ep_addr_list.h"
#include "nccl_ofi_param.h"
#include "nccl_ofi_rdma.h"
#include "nccl_ofi_math.h"
#include "nccl_ofi_tracepoint.h"
#include "nccl_ofi_scheduler.h"
#include "nccl_ofi_topo.h"
#include "nccl_ofi_memcheck.h"
#include "nccl_ofi_ofiutils.h"
#include "nccl_ofi_platform.h"
#include "nccl_ofi_pthread.h"
#include "nccl_ofi_dmabuf.h"
#include "nccl_ofi_mr.h"

/* Message buffer size -- maximum span of simultaneous inflight messages */
#define NCCL_OFI_RDMA_MSGBUFF_SIZE 256

/*
 * @brief	Number of bits used for number of segments value
 */
#define NUM_NUM_SEG_BITS ((uint64_t)4)

/*
 * @brief	Communicator ID bitmask
 */
#define COMM_ID_MASK               (((uint64_t)1 << NCCL_OFI_RDMA_COMM_ID_BITS) - 1)

/*
 * @brief	Signifier for an invalid Communicator ID
 */
#define COMM_ID_INVALID            (COMM_ID_MASK)

/*
 * @brief	Number of segments bitmask for immediate data
 */
#define MSG_NUM_SEG_MASK (((uint64_t)1 << NUM_NUM_SEG_BITS) - 1)

/*
 * @brief	Sub-receive index bitmask for immediate data
 */
#define MSG_RECV_IDX_MASK (((uint64_t)1 << NCCL_OFI_RDMA_RECV_IDX_BITS) - 1)

/*
 * @brief	Extract communicator ID from write completion immediate data
 *
 * The immediate data bit format is documented in the definition of NCCL_OFI_RDMA_SEQ_BITS
 */
#define GET_COMM_ID_FROM_IMM(data) (((data) >> NCCL_OFI_RDMA_SEQ_BITS) & COMM_ID_MASK)

/*
 * @brief	Extract message sequence number from write completion immediate data
 *
 * The immediate data bit format is documented in the definition of NCCL_OFI_RDMA_SEQ_BITS
 */
#define GET_SEQ_NUM_FROM_IMM(data) ((data) & MSG_SEQ_NUM_MASK)

/*
 * @brief	Extract number of segments from write completion immediate data
 *
 * The immediate data bit format is documented in the definition of NCCL_OFI_RDMA_SEQ_BITS
 */
#define GET_NUM_SEG_FROM_IMM(data) (((data) >> (NCCL_OFI_RDMA_SEQ_BITS + NCCL_OFI_RDMA_COMM_ID_BITS + NCCL_OFI_RDMA_RECV_IDX_BITS)) & MSG_NUM_SEG_MASK)

/*
 * @brief	Extract sub-receive index from write completion immediate data
 */
#define GET_RECV_IDX_FROM_IMM(data) (((data) >> (NCCL_OFI_RDMA_SEQ_BITS + NCCL_OFI_RDMA_COMM_ID_BITS)) & MSG_RECV_IDX_MASK)

/*
 * @brief	Build write completion immediate data from comm ID, message seq
 *		number and number of segments used to transfer RDMA write
 *
 * The immediate data bit format is documented in the definition of NCCL_OFI_RDMA_SEQ_BITS
 */
#define GET_RDMA_WRITE_IMM_DATA(comm_id, seq, recv_idx, nseg) \
	((seq) | ((comm_id) << NCCL_OFI_RDMA_SEQ_BITS) | \
	 ((recv_idx) << (NCCL_OFI_RDMA_SEQ_BITS + NCCL_OFI_RDMA_COMM_ID_BITS)) | \
	 ((nseg) << (NCCL_OFI_RDMA_SEQ_BITS + NCCL_OFI_RDMA_COMM_ID_BITS + NCCL_OFI_RDMA_RECV_IDX_BITS)))

/*
 * Return value from some functions indicating that the communicator is
 * ready to destroy
 */
#define COMM_READY_TO_DESTROY 1


/**
 * Check if endpoint is active
 * If parent endpoint exists, check its status instead because the
 * check is for CQ state which is owned by the parent endpoint
 * Caller is assumed to hold the endpoint lock
 */
#define CHECK_ENDPOINT_ACTIVE(endpoint, fn_name) \
	if (OFI_UNLIKELY(!endpoint->ep_active)) { \
		NCCL_OFI_WARN("Called " fn_name " on request with inactive endpoint"); \
		return -EINVAL; \
	} \


/** Global variables **/

/* List of comms undergoing deferred cleanup */
static std::deque<nccl_net_ofi_rdma_send_comm*> *s_comm_cleanup_list = NULL;
static std::deque<nccl_net_ofi_rdma_recv_comm*> *r_comm_cleanup_list = NULL;
static pthread_mutex_t comm_cleanup_list_lock = PTHREAD_MUTEX_INITIALIZER;
/* Number of open (not finalizing) send and recv comms */
static int num_open_comms = 0;

/* Maximum size of inline RMA write operations */
static size_t max_write_inline_size = 0;
static bool is_max_write_inline_size_initialized = false;

/* Pointer to flush sentinel */
static uint64_t* flush_sentinel;
static ssize_t flush_sentinel_size;

static bool early_completion = false;

/* Function prototypes */
static int send_progress(nccl_net_ofi_rdma_req *req);

static int receive_progress(nccl_net_ofi_rdma_req *req, bool add_to_pending);

static int post_rx_buffer(nccl_net_ofi_rdma_req *req,
			      nccl_net_ofi_rdma_ep_rail_t *ep_rail,
			      bool set_fi_more);

static nccl_net_ofi_rdma_req *allocate_req(nccl_ofi_freelist *fl);

static inline int free_base_req(uint64_t *num_inflight_reqs,
				nccl_ofi_freelist *nccl_ofi_reqs_fl,
				nccl_net_ofi_rdma_req *req,
				bool dec_inflight_reqs);

static inline int check_post_rx_buff_req(nccl_net_ofi_rdma_req *rx_buff_req);


/*
 * Get the message type from an unsolicited receive.
 *
 * The caller must first verify that the completion contains at least one
 * byte. The wire type occupies the low four bits of the first byte on the
 * supported little-endian platforms.
 */
static inline nccl_ofi_rdma_msg_type_t rx_get_msg_type
	(rdma_req_rx_buff_data_t *rx_buff_data)
{
	const uint8_t *data =
		(const uint8_t *)rx_buff_data->rx_buff_fl_elem->ptr;
	return (nccl_ofi_rdma_msg_type_t)(data[0] &
		((1U << NCCL_OFI_RDMA_CTRL_TYPE_BITS) - 1));
}

/**
 * Get close message from send_close_data
 */
static nccl_net_ofi_rdma_close_msg_t *rdma_send_close_get_msg
	(rdma_req_send_close_data_t *send_close_data)
{
	return (nccl_net_ofi_rdma_close_msg_t *)send_close_data->ctrl_fl_elem->ptr;
}


nccl_net_ofi_rdma_ep_t *nccl_net_ofi_rdma_send_comm::get_ep()
{
	return (nccl_net_ofi_rdma_ep_t *)this->ep.get();
}

/*
 * Insert a raw address into this rail's AV once and reuse the canonical
 * mapping for subsequent communicators. Callers hold the endpoint lock.
 */
int nccl_net_ofi_rdma_ep_rail_t::av_insert(const void *addr, size_t addr_len,
					   fi_addr_t *fi_addr)
{
	if (OFI_UNLIKELY(addr == nullptr || fi_addr == nullptr ||
			 addr_len == 0 || addr_len > MAX_EP_ADDR)) {
		NCCL_OFI_WARN("Invalid endpoint address length %zu (maximum %d)",
			      addr_len, MAX_EP_ADDR);
		return -EINVAL;
	}

	for (const auto &entry : this->av_addr_cache) {
		if (entry.addr_len == addr_len &&
		    memcmp(entry.addr, addr, addr_len) == 0) {
			*fi_addr = entry.fi_addr;
			return 0;
		}
	}

	int ret = fi_av_insert(this->av.get(), addr, 1, fi_addr, 0, nullptr);
	if (OFI_UNLIKELY(ret != 1)) {
		NCCL_OFI_WARN("Unable to insert address into address vector: %s",
			      fi_strerror(-ret));
		return ret < 0 ? ret : -EIO;
	}

	av_addr_cache_entry entry = {};
	memcpy(entry.addr, addr, addr_len);
	entry.addr_len = addr_len;
	entry.fi_addr = *fi_addr;
	this->av_addr_cache.push_back(entry);

	return 0;
}

/*
 * @brief Return receive communicator control rail with index `rail_id`
 */
nccl_net_ofi_rdma_recv_comm_rail_t *nccl_net_ofi_rdma_recv_comm::get_control_rail(uint16_t rail_id)
{
	assert(rail_id < this->num_control_rails);
	return &this->control_rails[rail_id];
}

nccl_net_ofi_rdma_ep_t *nccl_net_ofi_rdma_recv_comm::get_ep()
{
	return (nccl_net_ofi_rdma_ep_t *)this->ep.get();
}

/*
 * @brief Return send communicator rail with index `rail_id`
 */
nccl_net_ofi_rdma_send_comm_rail_t *nccl_net_ofi_rdma_send_comm::get_data_rail(uint16_t rail_id)
{
	assert(rail_id < this->num_rails);
	return &this->data_rails[rail_id];
}

/*
 * @brief Return receive communicator rail with index `rail_id`
 */
nccl_net_ofi_rdma_recv_comm_rail_t *nccl_net_ofi_rdma_recv_comm::get_data_rail(uint16_t rail_id)
{
	assert(rail_id < this->num_rails);
	return &this->data_rails[rail_id];
}


/*
 * @brief	Write topology to NCCL topology file
 *
 * This function writes a NCCL topology file to a memfd file, and
 * sets environment variable `NCCL_TOPO_FILE` to the
 * filename path of topology file.
 *
 * @param	topo
 *		hwloc topology. May be NULL
 * @param	0, on success
 *		non-zero, on error
 */
static int write_topo_file(const nccl_ofi_topo_t *topo)
{
	int ret = 0;
	int topo_fd = -1;
	FILE *file = NULL;

	/**
	 * If `NCCL_TOPO_FILE` is already set, don't set it again.
	 *
	 * Note about forking behavior: in some Python applications, after calling
	 * plugin init, the process will fork(). This `NCCL_TOPO_FILE` environment
	 * variable, as well as the file descriptor it refers to, will be copied
	 * to the child process, and will continue to point to a valid topology
	 * file until the child process exits.
	 */
	if (getenv("NCCL_TOPO_FILE")) {
		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET,
			      "NCCL_TOPO_FILE environment variable is already set to %s",
			      getenv("NCCL_TOPO_FILE"));
		goto exit;
	}

	/* Create file descriptor */
	topo_fd = memfd_create("ofi_nccl_topo", 0);
	if (topo_fd == -1) {
		NCCL_OFI_WARN("Failed to create anonymous topology file. ERROR: %s",
			      strerror(errno));
		ret = -errno;
		goto exit;
	}

	/* Open file from file descriptor */
	file = fdopen(topo_fd, "w");
	if (file == NULL) {
		NCCL_OFI_WARN("Failed to open NCCL topology file using file descriptor. ERROR %s",
			      strerror(errno));
		ret = -errno;
		close(topo_fd);
		goto exit;
	}

	ret = nccl_ofi_topo_write(topo, file);
	if (ret) {
		NCCL_OFI_WARN("Failed to write NCCL topology using file descriptor. RC: %d", ret);
		goto error;
	}

	/* Flush buffered writes to file. We don't close the file here so that
	   the underlying descriptor remains open, which we will reference
	   in `NCCL_TOPO_FILE`. */
	if (fflush(file) == EOF) {
		NCCL_OFI_WARN("Unable to flush NCCL topology file. ERROR: %s",
			      strerror(errno));
		ret = -errno;
		goto error;
	}

	char filename[32];
	if (snprintf(filename, sizeof(filename), "/proc/self/fd/%d", topo_fd) < 0) {
		NCCL_OFI_WARN("Error preparing topology file name");
		ret = -EIO;
		goto error;
	}

	/* Set topology file path environment variable `NCCL_TOPO_FILE` */
	env_manager::getInstance().insert_envvar("NCCL_TOPO_FILE", filename, true);

	goto exit;

error:
	if (file) {
		fclose(file);
	}

exit:
	return ret;
}

/*
 * @brief	Set memory registration request attributes
 *
 * @param	mr_key	Memory registration key
 * @param	ckey	ckey representing base address and attributes
 * @param	flags	Output registration flags (optional)
 * @param	type	Pointer type
 * @param	mr_attr	Output attribute structure
 *
 * @return	0 on success, negative error code on failure
 */ 
static int set_mr_req_attr(uint64_t mr_key,
			   nccl_ofi_mr_ckey_ref ckey, uint64_t *flags,
			   int type, struct fi_mr_attr *mr_attr)
{
	int ret = 0;
	mr_attr->access = FI_SEND | FI_RECV;

	/* Add FI_WRITE (source of fi_write) and FI_REMOTE_WRITE (target of fi_write) 
	   for RDMA send/recv buffers */
	mr_attr->access |= (FI_WRITE | FI_REMOTE_WRITE);
	/* Add FI_READ (destination buffer for RMA read) and FI_REMOTE_READ
	   (source buffer for RMA read) for buffers of both eager mode and flush. */
	mr_attr->access |= (FI_READ | FI_REMOTE_READ);
	nccl_ofi_mr_ckey_fill_mr_attrs(ckey, mr_attr, flags);

	switch (type) {
	case NCCL_PTR_HOST:
		mr_attr->iface = FI_HMEM_SYSTEM;
		break;
#if HAVE_GPU
	case NCCL_PTR_CUDA:
		#if HAVE_CUDA
			mr_attr->iface = FI_HMEM_CUDA;
		#elif HAVE_ROCM
			mr_attr->iface = FI_HMEM_ROCR;
		#else
			NCCL_OFI_WARN("Invalid Device Interface");
			goto exit;
		#endif

		/* Get GPU device ID */
		ret = nccl_net_ofi_get_gpu_device_for_addr(
			(void*)nccl_ofi_mr_ckey_baseaddr(ckey),
			&mr_attr->device.cuda);
		if (OFI_UNLIKELY(ret != 0)) {
			goto exit;
		}
		break;
#endif
#if HAVE_NEURON
	case NCCL_PTR_NEURON:
		mr_attr->iface = FI_HMEM_NEURON;
		/*
		 * Store a sentinel; libfabric requires this to be initialized Libfabric
		 * requires the device.neuron field to be set for Neuron HMEM, but the EFA
		 * provider does not use the value.  Store an invalid device id sentinel to
		 * both follow the Libfabric spec and cause an error if a provider uses the
		 * value in the future.
		 */
		mr_attr->device.neuron = -1;
		break;
#endif
	default:
		ret = -EINVAL;
		goto exit;
	}

	mr_attr->requested_key = mr_key;

 exit:
	return ret;
}


/*
 * @brief	Calculate length of libfabric NIC info list
 */
static inline size_t ofi_info_list_length(struct fi_info *info_list)
{
	size_t length = 0;

	while (info_list) {
		info_list = info_list->next;
		++length;
	}

	return length;
}


int nccl_net_ofi_rdma_device_t::get_properties(nccl_ofi_properties_t *props)
{
	int ret;
	const nccl_net_ofi_rdma_plugin_t *plugin_ptr = this->rdma_device_get_plugin();
	assert(plugin_ptr != nullptr);

	/* Retrieve NIC properties of first rail */
	struct fi_info *info = this->device_rails[0].info;
	size_t num_devices = plugin_ptr->get_num_devices();

	ret = plugin_ptr->nccl_net_ofi_info_properties(info, this->dev_id, num_devices, props);

	/* Scale speed by the total number of rails. Assume that all
	 * reails have the same speed. */
	if (ret == 0) {
		props->port_speed *= plugin_ptr->get_topo()->max_group_size;
		static_assert(NCCL_OFI_RDMA_COMM_ID_BITS < 31,
					  "NCCL_OFI_RDMA_COMM_ID_BITS must be less than 31 so max_communicators fits in an integer");
		static_assert(NCCL_OFI_RDMA_SEQ_BITS + NCCL_OFI_RDMA_COMM_ID_BITS + NCCL_OFI_RDMA_RECV_IDX_BITS + NUM_NUM_SEG_BITS == 32,
					  "Immediate data fields must sum to 32 bits");
		static_assert(NCCL_OFI_MAX_RECVS <= (1 << NCCL_OFI_RDMA_RECV_IDX_BITS),
					  "NCCL_OFI_MAX_RECVS must fit in RECV_IDX_BITS");
		props->max_communicators = NCCL_OFI_RDMA_MAX_COMMS;
		this->eager_support = props->eager_support;
	} else {
		return ret;
	}

	props->rma_supported = 1;
	assert(is_max_write_inline_size_initialized);
	props->max_write_inline_size = max_write_inline_size;

	/* 
	 * Actual max transfer size is the min size between the interface and
	 * libfabric's data transfer layer
	 * 
	 * ext-net v9 API interfaces updated the sizes to size_t type. But sizes in
	 * the actual plugin implementations are using int type, thus the max
	 * max for interface is INT_MAX
	 * TODO: Update the plugin implementations to use size_t type for sizes and
	 * use more accurate max value here
	 */
	props->max_p2p_bytes = std::min(static_cast<size_t>(INT_MAX), props->max_p2p_bytes);
	props->max_coll_bytes = std::min(static_cast<size_t>(INT_MAX), props->max_coll_bytes);
	return ret;
}

/*
 * @brief	Return rx data struct of rx request
 */
static inline rdma_req_rx_buff_data_t *get_rx_buff_data(nccl_net_ofi_rdma_req *req) {
	assert((req->type == NCCL_OFI_RDMA_CTRL_RX_BUFF) ||
	       (req->type == NCCL_OFI_RDMA_EAGER_RX_BUFF));
	return &req->rx_buff_data;
}

/*
 * @brief	Return write inline struct of write request
 */
static inline rdma_req_rma_op_data_t *req_get_rma_op_data(nccl_net_ofi_rdma_req *req,
	nccl_net_ofi_rdma_req_type_t type) {
	assert(req->type == type);
	return &req->rma_op_data;
}

/*
 * @brief	Return send data struct of send request
 */
static inline rdma_req_send_data_t *get_send_data(nccl_net_ofi_rdma_req *req) {
	assert(req->type == NCCL_OFI_RDMA_SEND);
	return &req->send_data;
}

/*
 * @brief	Return recv data struct of recv request
 */
static inline rdma_req_recv_data_t *get_recv_data(nccl_net_ofi_rdma_req *req) {
	assert(req->type == NCCL_OFI_RDMA_RECV);
	return &req->recv_data;
}

/*
 * @brief	Return send close data struct of send close request
 */
static inline rdma_req_send_close_data_t *req_get_send_close_data(nccl_net_ofi_rdma_req *req) {
	assert(req->type == NCCL_OFI_RDMA_SEND_CLOSE);
	return &req->send_close_data;
}

/*
 * @brief	Return eager local copy data struct of request
 */
static inline rdma_req_eager_copy_data_t *get_eager_copy_data(nccl_net_ofi_rdma_req *req) {
	assert(req->type == NCCL_OFI_RDMA_EAGER_COPY);
	return &req->eager_copy_data;
}

/*
 * @brief	Return receive segments data struct of receive segments request
 */
static inline rdma_req_recv_segms_data_t *get_recv_segms_data(nccl_net_ofi_rdma_req *req) {
	assert(req->type == NCCL_OFI_RDMA_RECV_SEGMS);
	return &req->recv_segms_data;
}

/*
 * @brief	Return flush data struct of flush request
 */
static inline rdma_req_flush_data_t *get_flush_data(nccl_net_ofi_rdma_req *req) {
	assert(req->type == NCCL_OFI_RDMA_FLUSH);
	return &req->flush_data;
}

/*
 * @brief	Set state of request and potential parent requests to error
 *
 * @param	req
 *		The request
 */
static inline void set_request_state_to_error(nccl_net_ofi_rdma_req *req)
{
	req->state = NCCL_OFI_RDMA_REQ_ERROR;

	/* Set state of parent requests to error as well */
	if (req->type == NCCL_OFI_RDMA_RECV_SEGMS) {
		rdma_req_recv_segms_data_t *recv_segms_data = get_recv_segms_data(req);
		recv_segms_data->recv_req->state = NCCL_OFI_RDMA_REQ_ERROR;
	}
}

/*
 * @brief 	Increment request completions of main requests and set request
 *		state to completed if total number of completions is reached
 *
 * Note that the request state is only updated if the request state
 * does not track an error already.
 *
 * This function is guarded by the request lock.
 *
 * To update the state of subrequests, use the subrequest specific
 * update functions.
 *
 * @param	recv_data
 *		The recv data
 * @param	size
 *		Size of the completion
 * @return	0, on success
 *		non-zero, on error
 */
static inline int inc_recv_seg_completion(rdma_req_recv_data_t *recv_data, size_t size);

static inline int inc_req_completion(nccl_net_ofi_rdma_req *req,
				     size_t size, int total_ncompls)
{
	int ret = 0;
	int ncompls;
	nccl_net_ofi_mutex_lock(&req->req_lock);

	req->size += size;
	ncompls = ++(req->ncompls);

	/* Set state to completed if all completions arrived but avoid
	 * overriding the state in case of previous errors */
	if (ncompls == total_ncompls &&
	    OFI_LIKELY(req->state != NCCL_OFI_RDMA_REQ_ERROR)) {
		req->state = NCCL_OFI_RDMA_REQ_COMPLETED;

		/* Trace this completion */
		NCCL_OFI_TRACE_COMPLETIONS(req->dev_id, req->type, req, req);
	}

	nccl_net_ofi_mutex_unlock(&req->req_lock);

	return -ret;
}

/*
 * @brief	Set eager copy request to completed
 *
 * Set eager copy ctrl request to completed. Furthermore, increment
 * completions of parent request (receive request).
 *
 * Modifications of the eager copy request are guarded by the eager copy req's
 * lock.  Modifications of the receive request are guarded by the receive
 * request's lock.
 *
 * @param	req
 *		Eager copy request
 *		size
 *		Size of received eager data
 * @return	0, on success
 *		non-zero, on error
 */
static inline int set_eager_copy_completed(nccl_net_ofi_rdma_req *req)
{
	assert(req->type == NCCL_OFI_RDMA_EAGER_COPY);
	int ret = 0;
	rdma_req_eager_copy_data_t *eager_copy_data = get_eager_copy_data(req);
	nccl_net_ofi_rdma_req *recv_req = eager_copy_data->recv_req;
	rdma_req_recv_data_t *recv_data = get_recv_data(recv_req);

	nccl_net_ofi_mutex_lock(&req->req_lock);

	/* Set send ctrl request completed */
	req->ncompls = 1;
	req->state = NCCL_OFI_RDMA_REQ_COMPLETED;

	nccl_net_ofi_mutex_unlock(&req->req_lock);

	/* Get size of received data */
	rdma_req_rx_buff_data_t *rx_buff_data = get_rx_buff_data(eager_copy_data->eager_rx_buff_req);
	size_t size = rx_buff_data->recv_len;

	/* Check posted count and re-post rx buffer if needed */
	ret = check_post_rx_buff_req(eager_copy_data->eager_rx_buff_req);
	if (ret != 0) {
		NCCL_OFI_WARN("Failed call to check_post_rx_buff_req");
		return ret;
	}

	/* Record per-sub-receive size for eager completion */
	recv_data->recvs[eager_copy_data->sub_recv_idx].recv_size += size;
	/* Add completion to parent request */
	if (recv_data->num_recvs > 1) {
		ret = inc_recv_seg_completion(recv_data, size);
	} else {
		ret = inc_req_completion(recv_req, size, recv_data->total_num_compls);
	}

	return ret;
}

/*
 * @brief Set control write for receive request to completed
 *
 * Control write for receive request is completed so increment
 * completions.
 *
 * Modifications of the send control request are guarded by the send
 * control request's lock.  Modifications of the receive request are
 * guarded by the receive request's lock.
 *
 * @param	req
 *		Receive request
 * @return	0, on success
 *		non-zero, on error
 */
static inline int set_write_ctrl_completed(nccl_net_ofi_rdma_req *req)
{
	assert(req->type == NCCL_OFI_RDMA_RECV);
	rdma_req_recv_data_t *recv_data = get_recv_data(req);

	assert(req->comm->type == NCCL_NET_OFI_RECV_COMM);
	nccl_net_ofi_rdma_recv_comm *r_comm =
		(nccl_net_ofi_rdma_recv_comm *)req->comm;

	r_comm->n_ctrl_delivered += 1;

	/* Add completion to receive request */
	return inc_req_completion(req, 0, recv_data->total_num_compls);
}

/*
 * @brief	Increment segment completions of receive segment request
 *
 * Increment segment completions of receive segment request. In case
 * all segments arrived, increment completions of parent request
 * (receive request).
 *
 * Modifications of the receive segment request are guarded by the
 * receive segment request's lock.  Modifications of the receive
 * request are guarded by the receive request's lock.
 *
 * @param	req
 *		Receive request
 * @param	size
 *		Size of the completed segment
 * @param	total_nsegms
 *		Total number of expected segments
 * @return	0, on success
 *		non-zero, on error
 */
static inline int inc_recv_seg_completion(rdma_req_recv_data_t *recv_data,
					  size_t size)
{
	int ret = 0;
	bool segms_received;
	nccl_net_ofi_rdma_req *req = recv_data->recv_segms_req;
	assert(req->type == NCCL_OFI_RDMA_RECV_SEGMS);

	nccl_net_ofi_mutex_lock(&req->req_lock);

	rdma_req_recv_segms_data_t *recv_segms_data = get_recv_segms_data(req);

	/* Sum up segment sizes */
	req->size += size;
	/* Sum up number of segments */
	req->ncompls++;

	/* The arrival of the last sub req is treated as a single
	 * request completion of the parent request */
	segms_received = (req->ncompls == recv_data->num_recvs);

	/* Mark receive segments request and receive request as completed */
	if (segms_received) {
		/* recv_segms_data already available from outer scope */
		nccl_net_ofi_rdma_req *recv_req = recv_segms_data->recv_req;

		/* Total number of completions have arrived */
		req->state = NCCL_OFI_RDMA_REQ_COMPLETED;

		/* Release lock of receive segment request before
		 * receive request is set to completed to avoid
		 * unlocking receive segment request after it has been
		 * freed in `test()` */
		nccl_net_ofi_mutex_unlock(&req->req_lock);
		
		/* Add completion to parent request */
		ret = inc_req_completion(recv_req, req->size, recv_data->total_num_compls);
	} else {
		nccl_net_ofi_mutex_unlock(&req->req_lock);
	}

	return ret;
}

static inline int update_send_data_from_remote(nccl_net_ofi_rdma_send_comm *s_comm,
				 nccl_net_ofi_rdma_req *req)
{
	nccl_net_ofi_rdma_ep_t *ep = (nccl_net_ofi_rdma_ep_t *)s_comm->ep.get();
	assert(ep != NULL);

	nccl_net_ofi_rdma_device_t *device = ep->rdma_endpoint_get_device();
	nccl_net_ofi_scheduler *scheduler = ep->scheduler;

	rdma_req_send_data_t *send_data = get_send_data(req);
	uint16_t slot = req->msg_seq_num % NCCL_OFI_CTRL_MAILBOX_SIZE;

	/* Find the ctrl msg entry matching this send's tag */
	nccl_net_ofi_ctrl_msg_t *ctrl = &s_comm->ctrl_mailbox[slot];
	nccl_net_ofi_ctrl_msg_entry_t *entry = NULL;
	if (ctrl->entries[0].num_recvs <= 1) {
		entry = &ctrl->entries[0];
		send_data->recv_idx = 0;
	} else {
		for (uint16_t i = 0; i < ctrl->entries[0].num_recvs; i++) {
			if (ctrl->entries[i].tag == send_data->tag && !ctrl->entries[i].entry_used) {
				entry = &ctrl->entries[i];
				send_data->recv_idx = entry->recv_idx;
				break;
			}
		}
	}
	if (OFI_UNLIKELY(entry == NULL)) {
		NCCL_OFI_WARN("No ctrl msg entry found for tag %d in slot %u (num_recvs=%u)",
			       send_data->tag, slot, ctrl->entries[0].num_recvs);
		return -EINVAL;
	}

	send_data->remote_buff_offset = entry->buff_offset;
	send_data->remote_len = entry->buff_len;

	for (uint16_t rail_id = 0; rail_id != ep->num_rails; ++rail_id) {
		send_data->remote_mr_key[rail_id] = entry->mr_key[rail_id];
	}

	/* Mark entry as consumed so it won't match again */
	entry->entry_used = 1;

	/* If recv buffer is smaller than send buffer, we reduce the size of the send req */
	nccl_net_ofi_mutex_lock(&req->req_lock);
	if (send_data->remote_len < send_data->buff_len) {
		NCCL_OFI_TRACE(NCCL_NET, "Remote recv buffer (%zu) smaller than send buffer (%zu)",
			       send_data->remote_len, send_data->buff_len);
		req->size = send_data->remote_len;
		send_data->buff_len = send_data->remote_len;
	}
	nccl_net_ofi_mutex_unlock(&req->req_lock);

	send_data->schedule = scheduler->get_schedule(send_data->buff_len, device->num_rails);
	if (OFI_UNLIKELY(send_data->schedule == NULL)) {
		return -EINVAL;
	}

	/* Set expected number of completions */
	send_data->total_num_compls = send_data->schedule->num_xfer_infos;

	send_data->wdata =
		GET_RDMA_WRITE_IMM_DATA(s_comm->remote_comm_id, req->msg_seq_num, send_data->recv_idx, send_data->schedule->num_xfer_infos);

	if (s_comm->ctrl_mailbox[slot].entries[0].flags & NCCL_OFI_RDMA_FLAG_RECV_COMPLETION_OPT)
		send_data->no_target_completion = true;
	return 0;
}


int nccl_net_ofi_rdma_ep_t::check_post_rx_buffers_rail(nccl_net_ofi_rdma_ep_rail_t *rail)
{
	/* Not taking lock here since we are only reading a value.
	   If needed, post_rx_buffs_on_rail will take the lock. */
	if (rail->num_rx_buff_posted < rail->min_rx_buff_posted) {
		return this->post_rx_buffs_on_rail(rail);
	}

	return 0;
}


int nccl_net_ofi_rdma_ep_t::repost_rx_buff(nccl_net_ofi_rdma_req *rx_buff_req)
{
	int ret = 0;

	/* First, repost this rx buffer */
	ret = send_progress(rx_buff_req);
	if (ret == -FI_EAGAIN) {
		/* Add to pending reqs queue */
		nccl_net_ofi_mutex_lock(&this->pending_reqs_lock);
		this->pending_reqs_queue.push_back(rx_buff_req);
		nccl_net_ofi_mutex_unlock(&this->pending_reqs_lock);
		NCCL_OFI_TRACE_PENDING_INSERT(rx_buff_req);

		return 0;
	} else if (OFI_UNLIKELY(ret != 0)) {
		return ret;
	}

	rdma_req_rx_buff_data_t *rx_buff_data = get_rx_buff_data(rx_buff_req);

	/* Next, check the posted count and post more buffers if needed. */
	return this->check_post_rx_buffers_rail(rx_buff_data->rail);
}


int nccl_net_ofi_rdma_ep_t::decrease_rx_buff_cnt(nccl_net_ofi_rdma_ep_rail_t *rail)
{
	nccl_net_ofi_mutex_lock(&rail->rx_buff_mutex);

	assert(rail->num_rx_buff_posted > 0);
	rail->num_rx_buff_posted--;

	nccl_net_ofi_mutex_unlock(&rail->rx_buff_mutex);

	return this->check_post_rx_buffers_rail(rail);
}

static inline int free_eager_copy_req(nccl_net_ofi_rdma_req *req, bool dec_inflight_reqs)
{
	assert(req->type == NCCL_OFI_RDMA_EAGER_COPY);

	nccl_net_ofi_rdma_recv_comm *r_comm =
		(nccl_net_ofi_rdma_recv_comm *)req->comm;

	return free_base_req(&r_comm->num_inflight_reqs, r_comm->nccl_ofi_reqs_fl,
			     req, dec_inflight_reqs);
}

static inline int alloc_eager_copy_req(nccl_net_ofi_rdma_req *recv_req, nccl_net_ofi_rdma_recv_comm *r_comm, int sub_recv_idx,
				       nccl_net_ofi_rdma_req *rx_buff_req)
{
	nccl_net_ofi_rdma_req *eager_copy_req = allocate_req(r_comm->nccl_ofi_reqs_fl);
	if (eager_copy_req == NULL) {
		NCCL_OFI_WARN("Failed to allocate eager_copy_req");
		return -ENOMEM;
	}

	eager_copy_req->comm = r_comm;
	eager_copy_req->dev_id = recv_req->dev_id;
	eager_copy_req->type = NCCL_OFI_RDMA_EAGER_COPY;
	eager_copy_req->msg_seq_num = recv_req->msg_seq_num;

	rdma_req_eager_copy_data_t *eager_copy_data = get_eager_copy_data(eager_copy_req);
	eager_copy_data->recv_req = recv_req;
	eager_copy_data->eager_rx_buff_req = rx_buff_req;
	eager_copy_data->sub_recv_idx = sub_recv_idx;
	assert(get_rx_buff_data(rx_buff_req)->recv_len != 0);

	get_recv_data(recv_req)->recvs[sub_recv_idx].eager_copy_req = eager_copy_req;

	return 0;
}

/*
 * @brief Try to resolve a single eager entry against a recv request.
 *
 * For single recv: always matches (copies to recvs[0]).
 * For grouped recv: matches if tag matches an unsatisfied sub-recv.
 *
 * Returns the sub-recv index on match, -1 on no match.
 */
int nccl_net_ofi_rdma_recv_comm::eager_match_recv(nccl_net_ofi_rdma_req *recv_req, int32_t eager_tag)
{
	rdma_req_recv_data_t *recv_data = get_recv_data(recv_req);
	for (int i = 0; i < recv_data->num_recvs; i++) {
		if ((!recv_data->recvs[i].consumed) && (recv_data->recvs[i].tag == eager_tag)) {
			recv_data->recvs[i].consumed = true;
			return i;
		}
	}
	return -1;
}

/*
 * @brief Initiate eager copy for a specific sub-recv.
 *
 * For sub_idx == 0, uses the existing eager_copy_req path.
 * For sub_idx > 0, we complete via inc_recv_seg_completion.
 */
int nccl_net_ofi_rdma_recv_comm::eager_copy_to_sub_recv(
				  nccl_net_ofi_rdma_req *recv_req,
				  nccl_net_ofi_rdma_req *rx_buff_req,
				  int sub_idx)
{
	rdma_req_recv_data_t *recv_data = get_recv_data(recv_req);
	rdma_req_rx_buff_data_t *rx_buff_data = get_rx_buff_data(rx_buff_req);

	if (rx_buff_data->recv_len == 0) {
		/* Zero-sized: repost buffer and complete */
		int ret = check_post_rx_buff_req(rx_buff_req);
		if (ret != 0) return ret;
		if (recv_data->num_recvs > 1) {
			return inc_recv_seg_completion(recv_data, 0);
		} else {
			return inc_req_completion(recv_req, 0, recv_data->total_num_compls);
		}
	}

	if (sub_idx == 0 && recv_data->num_recvs <= 1) {
		/* Single recv: use existing eager_copy_req path */
		int ret = alloc_eager_copy_req(recv_req, this, sub_idx, rx_buff_req);
		if (ret != 0) return ret;
		return receive_progress(recv_data->recvs[sub_idx].eager_copy_req, true);
	}

	/* Multi-recv sub: do inline fi_read to the sub-recv buffer.
	 * We reuse the eager_copy mechanism but target recvs[sub_idx]. */
	/* For now, use recvs[0] eager_copy_req path for sub_idx 0,
	 * and for sub_idx > 0, allocate a separate eager copy.
	 * The eager_copy_req in recv_data is only for the legacy single path.
	 * For grouped, we complete via recv_segms. */
	int ret = alloc_eager_copy_req(recv_req, this, sub_idx, rx_buff_req);
	if (ret != 0) return ret;
	return receive_progress(recv_data->recvs[sub_idx].eager_copy_req, true);
}

/*
 * @brief Drain the receiver-side ordered eager queue.
 *
 * Processes eager entries in offset order against posted recv requests.
 * - Single recv: consume one entry, advance seq.
 * - Grouped recv: rotate queue matching tags. Non-matches pushed back.
 *   Once group fully satisfied (by eager + writes), advance seq.
 *   Stops if group is not fully satisfied by eager alone (writes will finish it).
 */
int nccl_net_ofi_rdma_recv_comm::drain_recv_eager_queue()
{
	bool skipping = false;
	uint16_t tmp_last_eager_seq = this->last_eager_seq;
	uint8_t tmp_last_offset = this->last_eager_offset;
	bool tmp_has_processed = this->has_processed_eager;
	uint16_t tmp_drain_recv_seq = this->eager_drain_recv_seq;

	nccl_ofi_dlist_node *node;
	nccl_ofi_dlist_for_each_safe(&this->recv_eager_list, node) {
		nccl_ofi_recv_eager_entry_t *entry =
			nccl_ofi_dlist_entry(node, &nccl_ofi_recv_eager_entry_t::link);

		/* Check if this entry is the next in sequence (wrap-safe via eager_seq) */
		bool can_process = eager_entry_can_process(tmp_has_processed, tmp_last_eager_seq,
							   tmp_last_offset, entry);

		if (!can_process)
			break;

		/* Advance temp tracking */
		tmp_last_eager_seq = entry->eager_seq;
		tmp_last_offset = entry->eager_offset;
		tmp_has_processed = true;

		/* If already handled, just remove from front (if not skipping) or skip */
		if (entry->handled) {
			if (!skipping) {
				node->remove();
				this->recv_eager_free.push_back(&entry->link);
				this->last_eager_seq = entry->eager_seq;
				this->last_eager_offset = entry->eager_offset;
				this->has_processed_eager = true;
				this->eager_drain_recv_seq = tmp_drain_recv_seq;
			}
			continue;
		}

		if (entry->eager_offset == 0)
			tmp_drain_recv_seq = entry->msg_seq_num;

		/* Find the target recv */
		uint16_t recv_seq = tmp_drain_recv_seq;
		bool resolved = false;
		while (!resolved) {
			void *elem;
			nccl_ofi_msgbuff_elemtype_t elem_type;
			nccl_ofi_msgbuff_status_t stat;
			nccl_ofi_msgbuff_result_t mb_res = this->msgbuff->retrieve(
				recv_seq, &elem, &elem_type, &stat);
			if (mb_res != NCCL_OFI_MSGBUFF_SUCCESS || elem_type != NCCL_OFI_MSGBUFF_REQ) {
				if ((entry->eager_offset > 0) && (recv_seq == this->last_completed_seq)) {
					recv_seq = (recv_seq + 1) & MSG_SEQ_NUM_MASK;
					continue;
				} else {
					break;  /* recv not posted yet */
				}
			}

			nccl_net_ofi_rdma_req *recv_req = (nccl_net_ofi_rdma_req *)elem;
			rdma_req_recv_data_t *recv_data = get_recv_data(recv_req);
			int sub_idx = eager_match_recv(recv_req, entry->tag);
			if (sub_idx >= 0) {
				this->eager_copy_to_sub_recv(recv_req, entry->rx_buff_req, sub_idx);
				entry->handled = true;
				bool all_consumed = true;
				for (int i = 0; i < recv_data->num_recvs; i++) {
					if (!recv_data->recvs[i].consumed) {
						all_consumed = false;
						break;
					}
				}
				if (all_consumed) {
					tmp_drain_recv_seq =
						(tmp_drain_recv_seq + 1) & MSG_SEQ_NUM_MASK;
				}
				resolved = true;
			} else {
				recv_seq = (recv_seq + 1) & MSG_SEQ_NUM_MASK;
				continue;
			}
		}

		if (!resolved) {
			/* Can't resolve this entry, enter skipping mode */
			skipping = true;
			continue;
		}

		/* Successfully handled */
		if (!skipping) {
			node->remove();
			this->recv_eager_free.push_back(&entry->link);
			this->last_eager_seq = entry->eager_seq;
			this->last_eager_offset = entry->eager_offset;
			this->has_processed_eager = true;
			this->eager_drain_recv_seq = tmp_drain_recv_seq;
		}
	}
	return 0;
}

/**
 * @brief	Handle receiving an RDMA eager message.
 */
int nccl_net_ofi_rdma_recv_comm::handle_eager_recv(
					     uint16_t msg_seq_num,
					     nccl_net_ofi_rdma_req *rx_buff_req)
{
	int ret;
	nccl_net_ofi_rdma_ep_t *local_ep = (nccl_net_ofi_rdma_ep_t *)this->ep.get();

	/* Decrease rx buffer count. It will be incremented again when reposting */
	ret = local_ep->decrease_rx_buff_cnt(get_rx_buff_data(rx_buff_req)->rail);
	if (ret != 0) {
		return ret;
	}

	/* Parse eager header from the bounce buffer */
	rdma_req_rx_buff_data_t *rx_data = get_rx_buff_data(rx_buff_req);
	nccl_ofi_eager_msg_header_t *eager_hdr =
		(nccl_ofi_eager_msg_header_t *)rx_data->rx_buff_fl_elem->ptr;
	uint8_t eager_offset = eager_hdr->eager_offset;
	int32_t eager_tag = eager_hdr->tag;
	uint8_t prev_batch_count = eager_hdr->prev_batch_count;
	uint16_t eager_seq = eager_hdr->eager_seq;
	/* Adjust recv_len to exclude header */
	rx_data->recv_len -= NCCL_OFI_EAGER_HEADER_SIZE;

	/* Always enqueue in sorted order and drain */
	if (this->recv_eager_free.empty()) {
		NCCL_OFI_WARN("Receiver eager queue full");
		return -ENOMEM;
	}

	nccl_ofi_dlist_node *free_node = this->recv_eager_free.pop_front();
	nccl_ofi_recv_eager_entry_t *new_entry =
		nccl_ofi_dlist_entry(free_node, &nccl_ofi_recv_eager_entry_t::link);
	new_entry->rx_buff_req = rx_buff_req;
	new_entry->msg_seq_num = msg_seq_num;
	new_entry->eager_offset = eager_offset;
	new_entry->tag = eager_tag;
	new_entry->prev_batch_count = prev_batch_count;
	new_entry->eager_seq = eager_seq;
	new_entry->recv_len = rx_data->recv_len;
	new_entry->handled = false;
	recv_eager_sorted_insert(&this->recv_eager_list, new_entry);

	ret = this->drain_recv_eager_queue();

	return ret;
}

static int finish_connect(nccl_net_ofi_rdma_send_comm *s_comm);

static int handle_close_msg_recv(nccl_net_ofi_rdma_req *rx_buff_req,
				 uint16_t rail_id, fi_addr_t src_addr)
{
	assert(rx_buff_req->type == NCCL_OFI_RDMA_CTRL_RX_BUFF);

	rdma_req_rx_buff_data_t *rx_buff_data = get_rx_buff_data(rx_buff_req);
	nccl_net_ofi_rdma_ep_t *ep = rx_buff_data->ep;
	nccl_net_ofi_rdma_device_t *device = ep->rdma_endpoint_get_device();

	/* Length was validated by the caller before any CLOSE field is read. */
	nccl_net_ofi_rdma_close_msg_t *close_msg =
		(nccl_net_ofi_rdma_close_msg_t *)rx_buff_data->rx_buff_fl_elem->ptr;

	nccl_net_ofi_rdma_send_comm *s_comm =
		device->rdma_device_get_send_comm(close_msg->send_comm_id);
	if (OFI_UNLIKELY(s_comm == nullptr)) {
		return -ENOENT;
	}

	/* fi_addr_t values are relative to the receiving rail's AV.  The
	 * communicator's expected address is in its own endpoint's AV, so a
	 * completion received on another endpoint must not be source-checked
	 * against it, even when the numeric addresses happen to collide. */
	if (OFI_UNLIKELY(s_comm->ep.get() != ep)) {
		return -EACCES;
	}

	return s_comm->accept_close_message(close_msg, rail_id, src_addr,
					    !ofi_nccl_disable_close_message(),
					    ep->source_auth_active);
}

/*
 * Drop a rejected receive completion and repost its RX buffer exactly once.
 * Rejected packets must not propagate into CQ progress errors.
 */
static int drop_rx_buff(nccl_net_ofi_rdma_ep_t *ep, nccl_net_ofi_rdma_req *rx_buff_req,
			uint16_t rail_id, const char *reason, uint64_t detail,
			fi_addr_t src_addr)
{
	uint64_t drops = ep->dropped_rx_packets.fetch_add(1, std::memory_order_relaxed) + 1;

	if (drops == 1 || (drops % 1024) == 0) {
		NCCL_OFI_WARN("Dropped rx packet: %s (rail %u, src %llu, detail %llu, total %llu)",
			      reason, rail_id, (unsigned long long)src_addr,
			      (unsigned long long)detail, (unsigned long long)drops);
	}

	int ret = ep->repost_rx_buff(rx_buff_req);
	if (OFI_UNLIKELY(ret != 0)) {
		NCCL_OFI_WARN("Failed to repost dropped rx buffer: %d", ret);
	}
	return ret;
}

/**
 * @brief	Handle receiving a rx buffer message. These are:
 * 		eager messages (r_comm) or unsolicited CLOSE messages (s_comm).
 *
 * All malformed, unknown, and unauthenticated packets are dropped and
 * their RX buffers are reposted. Only genuine internal/repost errors are
 * returned to CQ processing.
 */
static inline int handle_rx_buff_recv(nccl_net_ofi_rdma_device_t *device,
				      uint16_t rail_id,
				      struct fi_cq_data_entry *cq_entry,
				      nccl_net_ofi_rdma_req *rx_buff_req,
				      bool has_remote_cq_data,
				      fi_addr_t src_addr)
{
	if (OFI_UNLIKELY(rx_buff_req == nullptr)) {
		NCCL_OFI_WARN("RECV event had NULL ctx!");
		return -EINVAL;
	}

	rdma_req_rx_buff_data_t *rx_buff_data = get_rx_buff_data(rx_buff_req);
	nccl_net_ofi_rdma_ep_t *ep = rx_buff_data->ep;
	nccl_net_ofi_rdma_ep_rail_t *rx_rail = rx_buff_data->rail;

	if (OFI_UNLIKELY(cq_entry->len > rx_buff_data->buff_len)) {
		return drop_rx_buff(ep, rx_buff_req, rail_id, "length exceeds RX buffer",
				    cq_entry->len, src_addr);
	}

	rx_buff_data->recv_len = cq_entry->len;

	if (rx_rail->is_ctrl) {
		/* Control rails carry only unsolicited CLOSE receives. */
		if (OFI_UNLIKELY(has_remote_cq_data ||
				 rx_buff_req->type != NCCL_OFI_RDMA_CTRL_RX_BUFF)) {
			return drop_rx_buff(ep, rx_buff_req, rail_id,
					    "control/data rail or CQ-data mismatch", 0, src_addr);
		}

		/* Do not read the type nibble for an empty completion. */
		if (OFI_UNLIKELY(cq_entry->len < 1)) {
			return drop_rx_buff(ep, rx_buff_req, rail_id, "short control message",
					    cq_entry->len, src_addr);
		}

		nccl_ofi_rdma_msg_type_t msg_type = rx_get_msg_type(rx_buff_data);
		if (OFI_UNLIKELY(msg_type != NCCL_OFI_RDMA_MSG_CLOSE)) {
			return drop_rx_buff(ep, rx_buff_req, rail_id,
					    "unexpected control message type", msg_type, src_addr);
		}

		/* The exact-length check is a runtime check in NDEBUG builds. */
		if (OFI_UNLIKELY(cq_entry->len != sizeof(nccl_net_ofi_rdma_close_msg_t))) {
			return drop_rx_buff(ep, rx_buff_req, rail_id,
					    "invalid CLOSE length", cq_entry->len, src_addr);
		}

		int ret = handle_close_msg_recv(rx_buff_req, rail_id, src_addr);
		if (OFI_UNLIKELY(ret != 0)) {
			nccl_net_ofi_rdma_close_msg_t *close_msg =
				(nccl_net_ofi_rdma_close_msg_t *)rx_buff_data->rx_buff_fl_elem->ptr;
			return drop_rx_buff(ep, rx_buff_req, rail_id,
					    "unauthenticated or invalid CLOSE",
					    close_msg->send_comm_id, src_addr);
		}

		/* Accepted CLOSE is reposted by the dispatcher. */
		return ep->repost_rx_buff(rx_buff_req);
	}

	/* Data rails carry only EAGER receives with remote CQ data. */
	if (OFI_UNLIKELY(!has_remote_cq_data ||
			 rx_buff_req->type != NCCL_OFI_RDMA_EAGER_RX_BUFF)) {
		return drop_rx_buff(ep, rx_buff_req, rail_id,
				    "data/control rail or CQ-data mismatch", 0, src_addr);
	}

	if (OFI_UNLIKELY(cq_entry->len < NCCL_OFI_EAGER_HEADER_SIZE)) {
		return drop_rx_buff(ep, rx_buff_req, rail_id, "short EAGER message",
				    cq_entry->len, src_addr);
	}

	uint32_t comm_id = GET_COMM_ID_FROM_IMM(cq_entry->data);
	nccl_net_ofi_rdma_recv_comm *r_comm = device->rdma_device_get_recv_comm(comm_id);
	if (OFI_UNLIKELY(r_comm == nullptr)) {
		return drop_rx_buff(ep, rx_buff_req, rail_id,
				    "EAGER for unknown receive comm", comm_id, src_addr);
	}

	/* As with CLOSE, the source address belongs to the receiving
	 * endpoint's AV and cannot authenticate a communicator on a different
	 * endpoint. */
	if (OFI_UNLIKELY(r_comm->ep.get() != ep)) {
		return drop_rx_buff(ep, rx_buff_req, rail_id,
				    "EAGER for receive comm on another endpoint",
				    comm_id, src_addr);
	}

	if (OFI_UNLIKELY(rail_id >= r_comm->num_rails)) {
		return drop_rx_buff(ep, rx_buff_req, rail_id,
				    "EAGER rail out of range", comm_id, src_addr);
	}

	fi_addr_t expected_addr = r_comm->data_rails[rail_id].remote_addr;
	if (ep->source_auth_active &&
	    OFI_UNLIKELY(src_addr == FI_ADDR_NOTAVAIL ||
			 expected_addr == FI_ADDR_NOTAVAIL ||
			 src_addr != expected_addr)) {
		return drop_rx_buff(ep, rx_buff_req, rail_id,
				    "EAGER source mismatch", comm_id, src_addr);
	}

	NCCL_OFI_TRACE_EAGER_RECV(r_comm->dev_id, rail_id, r_comm,
				  GET_SEQ_NUM_FROM_IMM(cq_entry->data));

	/* Accepted EAGER transfers RX-buffer ownership to the recv comm. */
	return r_comm->handle_eager_recv(GET_SEQ_NUM_FROM_IMM(cq_entry->data),
					 rx_buff_req);
}

/**
 * @brief	Get request associated with RDMA write immediate data
 * 
 * @param	ep, to look up r_comm from ID encoded in data
 * @param	data, the immediate data
 */
static inline nccl_net_ofi_rdma_req *get_req_from_imm_data
	(nccl_net_ofi_rdma_device_t *device, uint64_t data)
{
	uint32_t comm_id = GET_COMM_ID_FROM_IMM(data);
	nccl_net_ofi_rdma_recv_comm *r_comm = device->rdma_device_get_recv_comm(comm_id);
	if (OFI_UNLIKELY(r_comm == nullptr)) {
		/* Received write-immediate completion for non-existent recv
		   communicator. This should never happen, since the domain
		   should have been invalidated in this case */
		NCCL_OFI_WARN("Received write-immediate message for non-existent r_comm (%u)",
			      comm_id);
		return nullptr;
	}

	uint16_t msg_seq_num = GET_SEQ_NUM_FROM_IMM(data);
	void *elem;
	nccl_ofi_msgbuff_elemtype_t type;
	nccl_ofi_msgbuff_status_t stat;

	nccl_ofi_msgbuff_result_t mb_res = r_comm->msgbuff->retrieve(
		msg_seq_num, &elem, &type, &stat);
	if (OFI_UNLIKELY(mb_res != NCCL_OFI_MSGBUFF_SUCCESS)) {
		/* Unexpected: we don't have a msgbuff entry corresponding to this message*/
		NCCL_OFI_WARN("Unexpected status (%d) for message %hu", (int)stat, msg_seq_num);
		return NULL;
	}

	if (OFI_UNLIKELY(type != NCCL_OFI_MSGBUFF_REQ)) {
		NCCL_OFI_WARN("Unexpected type (%d) for message %hu", (int)type, msg_seq_num);
		return NULL;
	}
	return (nccl_net_ofi_rdma_req *)elem;
}

/**
 * @brief	Handle completion for a remote write event
 */
static inline int handle_write_comp(struct fi_cq_data_entry *cq_entry, nccl_net_ofi_rdma_device_t *device, uint16_t rail_id)
{
	int ret;

	nccl_net_ofi_rdma_req *req = get_req_from_imm_data(device, cq_entry->data);
	if (!req) {
		return -EINVAL;
	}
	assert(req->type == NCCL_OFI_RDMA_RECV);

	rdma_req_recv_data_t *recv_data = get_recv_data(req);

	uint64_t total_segms = GET_NUM_SEG_FROM_IMM(cq_entry->data);
	uint8_t recv_idx = GET_RECV_IDX_FROM_IMM(cq_entry->data);

	/* Accumulate per-sub-receive size and ncompls for grouped receives */
	recv_data->recvs[recv_idx].recv_size += cq_entry->len;
	recv_data->recvs[recv_idx].total_segms = total_segms;
	recv_data->recvs[recv_idx].ncompls++;

	/* Only when entire sub recv completed, update parent req */
	if (recv_data->recvs[recv_idx].ncompls == (int)total_segms) {
		ret = inc_recv_seg_completion(recv_data, recv_data->recvs[recv_idx].recv_size);
		if (OFI_UNLIKELY(ret != 0)) {
			return ret;
		}
	}

	NCCL_OFI_TRACE_RECV_SEGMENT_COMPLETE(req->dev_id, rail_id, req->comm, cq_entry->len, req, req->msg_seq_num);

	return 0;
}

/**
 * @brief	Handle completion for a flush request
 */
static inline int handle_flush_comp(nccl_net_ofi_rdma_req *req)
{
	int ret = 0;


#if HAVE_NEURON
	rdma_req_flush_data_t *flush_data = get_flush_data(req);
	ret = inc_req_completion(req, 0, flush_data->total_num_compls);
#endif

#if HAVE_GPU

	rdma_req_flush_data_t *flush_data = get_flush_data(req);
	int num_completions = ++(req->ncompls);
	/* Check if the number of completions is equal to total completions
	 * and if the req has not errored.
	 */
	if (num_completions == flush_data->total_num_compls &&
		OFI_LIKELY(req->state != NCCL_OFI_RDMA_REQ_ERROR)) {

		NCCL_OFI_TRACE_COMPLETIONS(req->dev_id, req->type, req, req);

		/* If the state is already marked complete (before getting the completion event),
		 * decrement num_pending_flush_comps to indicate we've received the completion
		 * event. Otherwise, test() has not yet been called on the request, so only
		 * update request state.
		 */
		if (req->state == NCCL_OFI_RDMA_REQ_COMPLETED) {
			auto *r_comm = reinterpret_cast<nccl_net_ofi_rdma_recv_comm *>(req->comm);
			r_comm->num_pending_flush_comps--;
			req->free(true);
		} else {
			req->state = NCCL_OFI_RDMA_REQ_COMPLETED;
		}
	}
#endif

	return ret;
}

static const char *req_state_str(nccl_net_ofi_rdma_req_state_t state)
{
	switch(state) {
	case NCCL_OFI_RDMA_REQ_CREATED:
		return "CREATED";
	case NCCL_OFI_RDMA_REQ_PENDING:
		return "PENDING";
	case NCCL_OFI_RDMA_REQ_COMPLETED:
		return "COMPLETED";
	case NCCL_OFI_RDMA_REQ_ERROR:
		return "ERROR";
	case NCCL_OFI_RDMA_REQ_INVALID_STATE:
		return "INVALID";
	default:
		return "unknown";
	}
	return "unknown";
}

static const char *req_type_str(nccl_net_ofi_rdma_req_type_t type)
{
	switch(type) {
	case NCCL_OFI_RDMA_WRITE:
		return "WRITE";
	case NCCL_OFI_RDMA_READ:
		return "READ";
	case NCCL_OFI_RDMA_SEND:
		return "SEND";
	case NCCL_OFI_RDMA_RECV:
		return "RECV";
	case NCCL_OFI_RDMA_SEND_CLOSE:
		return "SEND_CLOSE";
	case NCCL_OFI_RDMA_RECV_SEGMS:
		return "RECV_SEGMS";
	case NCCL_OFI_RDMA_EAGER_RX_BUFF:
		return "EAGER_RX_BUFF";
	case NCCL_OFI_RDMA_CTRL_RX_BUFF:
		return "CTRL_RX_BUFF";
	case NCCL_OFI_RDMA_FLUSH:
		return "FLUSH";
	case NCCL_OFI_RDMA_EAGER_COPY:
		return "EAGER_COPY";
	case NCCL_OFI_RDMA_INVALID_TYPE:
		return "INVALID";
	default:
		return "unknown";
	}
	return "unknown";
}

/*
 * @brief	Print NCCL OFI request information
 */
static const char *nccl_net_ofi_req_str(nccl_net_ofi_rdma_req *req)
{
	static char buf[256];
	snprintf(buf, sizeof(buf), "{ dev: %d, size: %zu, state: %s, type: %s }",
		 req->dev_id,
		 req->size,
		 req_state_str(req->state),
		 req_type_str(req->type)
		);
	return buf;
}

static int post_rdma_ctrl(nccl_net_ofi_rdma_req *req);

static int post_close_msg(nccl_net_ofi_rdma_req *req);

static int post_flush_req(nccl_net_ofi_rdma_req *req);

static int post_eager_copy(nccl_net_ofi_rdma_req *req);


nccl_net_ofi_rdma_req *nccl_net_ofi_rdma_context::get_req(uint16_t rail_id)
{
	/* To find the request, we need to find the
	 * start of the context array.  Since the
	 * sender will always use its rail_id for the
	 * ctx array index, we can do the same.
	 */
	nccl_net_ofi_rdma_context *start = this - rail_id;
	nccl_net_ofi_rdma_req_ctx_list *ctx_list = (nccl_net_ofi_rdma_req_ctx_list*)start;
	return cpp_container_of(ctx_list, &nccl_net_ofi_rdma_req::ctx);
}


/*
 * @brief	Processes completion entries from CQ
 *
 * @return	0, on success
 *		error, on others
 */
int nccl_net_ofi_rdma_context::handle_cq_entry_with_src(struct fi_cq_entry *cq_entry_base,
						fi_addr_t src_addr, uint16_t rail_id)
{
	int ret = 0;
	auto cq_entry = reinterpret_cast<fi_cq_data_entry *>(cq_entry_base);
	uint64_t comp_flags = cq_entry->flags;

	rdma_req_send_data_t *send_data = NULL;
	rdma_req_rma_op_data_t *rma_op_data = NULL;

	/* The context for these operations is req. */
	nccl_net_ofi_rdma_req *req = this->get_req(rail_id);
	if (OFI_UNLIKELY(req == NULL)) {
		NCCL_OFI_WARN("Completion with unexpected NULL op_context");
		return -EINVAL;
	}

	/**
	 * Types of completions:
	 * 1. SEND: connect, connect response, or control message
	 * 2. RECV w/o immediate data: connect, connect response, or control message
	 * 3. RECV w/ immediate data: eager message
	 * 5. Local-initiated write: send operation, RMA write, or RMA write inline
	 * 6. READ: flush, eager copy, or RMA read
	 */

	if (comp_flags & FI_SEND) {
		/* Send completions */

		if (req->type == NCCL_OFI_RDMA_SEND) {
			/* Eager message send completion */
			NCCL_OFI_TRACE_EAGER_SEND_COMPLETE(req->dev_id, rail_id, req->comm, req->msg_seq_num, req);
			send_data = get_send_data(req);
			assert(send_data->eager);
			/* Return eager header buffer to freelist */
			if (send_data->eager_hdr_fl_entry) {
				nccl_net_ofi_rdma_send_comm *sc = (nccl_net_ofi_rdma_send_comm *)req->comm;
				sc->eager_hdr_fl->entry_free(send_data->eager_hdr_fl_entry);
				send_data->eager_hdr_fl_entry = nullptr;
			}

			ret = inc_req_completion(req, 0, send_data->total_num_compls);
		} else if (req->type == NCCL_OFI_RDMA_SEND_CLOSE) {
			ret = inc_req_completion(req, sizeof(nccl_net_ofi_rdma_close_msg_t), 1);
		} else {
			NCCL_OFI_WARN("Send completion from unexpected request type %d", req->type);
			ret = -EINVAL;
		}
	} else if (comp_flags & FI_RECV) {

		nccl_net_ofi_rdma_device_t *device =
		get_rx_buff_data(req)->ep->rdma_endpoint_get_device();
		/* Receive completions */
		ret = handle_rx_buff_recv(device, rail_id, cq_entry, req,
					  comp_flags & FI_REMOTE_CQ_DATA, src_addr);

	} else if (comp_flags & FI_WRITE) {
		switch (req->type) {
		case NCCL_OFI_RDMA_SEND: {
			/* Local-initiated write of send operation is complete */
			NCCL_OFI_TRACE_SEND_WRITE_SEG_COMPLETE(req->dev_id, rail_id, req->comm, req->msg_seq_num,
								req);

			send_data = get_send_data(req);
			ret = inc_req_completion(req, 0, send_data->total_num_compls);
			break;
		}
		case NCCL_OFI_RDMA_WRITE: {
			/* Local-initiated RMA write is complete */

			rma_op_data = req_get_rma_op_data(req, NCCL_OFI_RDMA_WRITE);
			ret = inc_req_completion(req, 0, rma_op_data->total_num_compls);
			break;
		}
		case NCCL_OFI_RDMA_RECV: {
			/* Recv ctrl message write completion */
			NCCL_OFI_TRACE_WRITE_CTRL_END(req->dev_id, rail_id, req->comm, req, req->msg_seq_num);
			ret = set_write_ctrl_completed(req);
			break;
		}
		case NCCL_OFI_RDMA_READ:
		case NCCL_OFI_RDMA_SEND_CLOSE:
		case NCCL_OFI_RDMA_RECV_SEGMS:
		case NCCL_OFI_RDMA_EAGER_COPY:
		case NCCL_OFI_RDMA_CTRL_RX_BUFF:
		case NCCL_OFI_RDMA_EAGER_RX_BUFF:
		case NCCL_OFI_RDMA_FLUSH:
		case NCCL_OFI_RDMA_INVALID_TYPE:
		default:
			NCCL_OFI_WARN("Write complete from unexpected request type!");
			ret = -EINVAL;
		}
	} else if (comp_flags & FI_READ) {
		switch (req->type) {
		case NCCL_OFI_RDMA_FLUSH: {
			/* fi_read flush is complete */
			ret = handle_flush_comp(req);
			break;
		}
		case NCCL_OFI_RDMA_EAGER_COPY: {
			ret = set_eager_copy_completed(req);
			break;
		}
		case NCCL_OFI_RDMA_READ: {
			/* Local-initiated RMA read is complete */

			rma_op_data = req_get_rma_op_data(req, NCCL_OFI_RDMA_READ);
			ret = inc_req_completion(req, 0, rma_op_data->total_num_compls);
			break;
		}
		case NCCL_OFI_RDMA_SEND:
		case NCCL_OFI_RDMA_WRITE:
		case NCCL_OFI_RDMA_RECV:
		case NCCL_OFI_RDMA_SEND_CLOSE:
		case NCCL_OFI_RDMA_RECV_SEGMS:
		case NCCL_OFI_RDMA_CTRL_RX_BUFF:
		case NCCL_OFI_RDMA_EAGER_RX_BUFF:
		case NCCL_OFI_RDMA_INVALID_TYPE:
		default:
			NCCL_OFI_WARN("Read complete from unexpected request type!");
			ret = -EINVAL;
		}
	} else {
		NCCL_OFI_WARN("Unexpected comp_flags on cq event 0x%016" PRIX64, comp_flags);
		ret = -EINVAL;
	}

	return ret;
}


int nccl_net_ofi_rdma_context::handle_cq_entry(struct fi_cq_entry *cq_entry,
					      uint16_t rail_id)
{
	return handle_cq_entry_with_src(cq_entry, FI_ADDR_NOTAVAIL, rail_id);
}


static inline int rdma_process_completions(struct fi_cq_data_entry *cq_entry,
					   fi_addr_t *src_addrs,
					   uint64_t num_cqes,
					   nccl_net_ofi_rdma_device_t *device,
					   uint16_t rail_id)
{
	int ret = 0;

	for (uint64_t comp_idx = 0; comp_idx < num_cqes; comp_idx++) {
		struct fi_context2 *op_ctx =
				static_cast<struct fi_context2 *>(cq_entry[comp_idx].op_context);

		if (cq_entry[comp_idx].flags & FI_REMOTE_WRITE) {
			ret = handle_write_comp(&cq_entry[comp_idx], device, rail_id);
			if (ret != 0) {
				return ret;
			}

			continue;
		}

		/* For all other completion types, op_ctx should be a valid
		   pointer */
		if (OFI_UNLIKELY(op_ctx == NULL)) {
			NCCL_OFI_WARN("Invalid request context provided");
			return -EINVAL;
		}

		nccl_net_ofi_context *ctx = cpp_container_of(op_ctx,
							     &nccl_net_ofi_context::ofi_ctx);

		ret = ctx->handle_cq_entry_with_src(reinterpret_cast<struct fi_cq_entry *>(&cq_entry[comp_idx]),
					    src_addrs[comp_idx], rail_id);
		if (ret != 0) {
			NCCL_OFI_WARN("Context progress failed: %d", ret);
			return ret;
		}
	}

	return 0;
}


/*
 * @brief	Process error completion entries from the CQ error queue
 *
 * @return	0, on success
 *		error, on others
 */
int nccl_net_ofi_rdma_context::handle_error_entry(struct fid_cq *cq,
						  struct fi_cq_err_entry *err_entry,
						  uint16_t rail_id)
{
	nccl_net_ofi_rdma_req *req = NULL;

	req = this->get_req(rail_id);
	assert(req);

	PlatformManager::get_global().get_platform().log_cq_error(req, cq, err_entry,
								  nccl_net_ofi_req_str(req));

	if ((req->type == NCCL_OFI_RDMA_CTRL_RX_BUFF) ||
		(req->type == NCCL_OFI_RDMA_EAGER_RX_BUFF)) {
		/* A rx buffer receive failed -- this is an internal error so bail out */
		NCCL_OFI_WARN("Fatal: rx buffer recv completed with error");
	} else {
		/* Move user-facing request to error state */
		set_request_state_to_error(req);
	}

	/*
	 * Libfabric error codes directly map to ISO C errno values for standard
	 * error codes up to FI_ERRNO_OFFSET, and libfabric-specific error codes
	 * beyond. nccl_net_ofi_retval_translate() will figure out
	 * how to deal with these, so it is safe to pass up the err as-is.
	 * However, any special-handling for prov_errno should be handled here.
	 */
	return -(err_entry->err);
}


static inline void *rdma_req_get_ofi_context(nccl_net_ofi_rdma_req *req, uint16_t rail_id)
{
	return static_cast<void *>(&(req->ctx[rail_id].ofi_ctx));
}


static int post_rma_read(nccl_net_ofi_rdma_req *req)
{
	rdma_req_rma_op_data_t *rma_op_data = req_get_rma_op_data(req, NCCL_OFI_RDMA_READ);
	nccl_net_ofi_rdma_recv_comm *r_comm = (nccl_net_ofi_rdma_recv_comm *)req->comm;
	uint16_t rail_id = 0;
	nccl_net_ofi_rdma_recv_comm_rail_t *comm_rail = r_comm->get_data_rail(rail_id);

	ssize_t rc;
	/* Post RMA read */
	rc = fi_read(comm_rail->local_ep, rma_op_data->buff,
		      rma_op_data->buff_len, rma_op_data->desc,
		      comm_rail->remote_addr,
		      rma_op_data->remote_buff,
		     rma_op_data->remote_mr_key, rdma_req_get_ofi_context(req, rail_id));

	if ((rc != 0) && (rc != -FI_EAGAIN)) {
		NCCL_OFI_WARN("fi_read failed; RC: %zd, Error: %s",
			      rc, fi_strerror(-rc));
	}

	return rc;
}

/*
 * Progress a request associated with recv
 *
 * Post request associated with a receive. If `add_to_pending` is true
 * and request could not be posted due to FI_EAGAIN, add request to
 * pending requests queue.
 *
 * @param add_to_pending	whether to add to pending reqs queue on EAGAIN
 * @return 			0, if request is successfully posted or added to pending requests queue
 *	   			negative errno, otherwise
 */
static int receive_progress(nccl_net_ofi_rdma_req *req, bool add_to_pending)
{
	int rc = 0;
	switch (req->type) {
		case NCCL_OFI_RDMA_EAGER_COPY:
			rc = post_eager_copy(req);
			break;
		case NCCL_OFI_RDMA_RECV:
			rc = post_rdma_ctrl(req);
			break;
		case NCCL_OFI_RDMA_SEND_CLOSE:
			rc = post_close_msg(req);
			break;
		case NCCL_OFI_RDMA_FLUSH:
			rc = post_flush_req(req);
			break;
		case NCCL_OFI_RDMA_READ: // Post RMA read
			rc = post_rma_read(req);
			break;
		case NCCL_OFI_RDMA_WRITE:
		case NCCL_OFI_RDMA_SEND:
		case NCCL_OFI_RDMA_RECV_SEGMS:
		case NCCL_OFI_RDMA_CTRL_RX_BUFF:
		case NCCL_OFI_RDMA_EAGER_RX_BUFF:
		case NCCL_OFI_RDMA_INVALID_TYPE:
		default:
			NCCL_OFI_WARN("Unexpected type: %d", req->type);
			return -EINVAL;
	}
	if (rc == -FI_EAGAIN && add_to_pending) {
		nccl_net_ofi_rdma_recv_comm *r_comm = (nccl_net_ofi_rdma_recv_comm *)req->comm;
		/* Extract ep */
		nccl_net_ofi_rdma_ep_t *ep = (nccl_net_ofi_rdma_ep_t *)r_comm->ep.get();
		/* Place in pending requests queue for next try */
		nccl_net_ofi_mutex_lock(&ep->pending_reqs_lock);
		ep->pending_reqs_queue.push_back(req);
		nccl_net_ofi_mutex_unlock(&ep->pending_reqs_lock);
		rc = 0;

		NCCL_OFI_TRACE_PENDING_INSERT(req);
	}

	return rc;
}


int nccl_net_ofi_rdma_ep_t::process_pending_reqs()
{
	int rc = 0;

	while (true) {
		nccl_net_ofi_rdma_req *req = NULL;
		nccl_net_ofi_mutex_lock(&this->pending_reqs_lock);
		if (!this->pending_reqs_queue.empty()) {
			req = this->pending_reqs_queue.front();
			this->pending_reqs_queue.pop_front();
		}
		nccl_net_ofi_mutex_unlock(&this->pending_reqs_lock);
		if (req == NULL) { break; }

		switch (req->type) {
			case NCCL_OFI_RDMA_WRITE:
			case NCCL_OFI_RDMA_SEND:
			case NCCL_OFI_RDMA_CTRL_RX_BUFF:
			case NCCL_OFI_RDMA_EAGER_RX_BUFF:
				rc = send_progress(req);
				break;
			case NCCL_OFI_RDMA_READ:
			case NCCL_OFI_RDMA_EAGER_COPY:
			case NCCL_OFI_RDMA_RECV:
			case NCCL_OFI_RDMA_FLUSH:
				rc = receive_progress(req, false);
				break;
			case NCCL_OFI_RDMA_RECV_SEGMS:
			case NCCL_OFI_RDMA_SEND_CLOSE:
			case NCCL_OFI_RDMA_INVALID_TYPE:
			default:
				NCCL_OFI_WARN("Unexpected type: %d", req->type);
				return -EINVAL;
		}

		if ((rc != 0) && (rc != -FI_EAGAIN)) {
			NCCL_OFI_WARN("Unable to post request; RC: %d", rc);
			break;
		} else if (rc == -FI_EAGAIN) {
			/* Put the request in the front of the queue and try again later */
			nccl_net_ofi_mutex_lock(&this->pending_reqs_lock);
			this->pending_reqs_queue.push_front(req);
			nccl_net_ofi_mutex_unlock(&this->pending_reqs_lock);
			rc = 0;
			break;
		}
		NCCL_OFI_TRACE_PENDING_REMOVE(req);
	}
	return rc;
}


static inline int rdma_process_error_entry(struct fi_cq_err_entry *err_entry, struct fid_cq *cq,
					   uint16_t rail_id)
{
	if (err_entry->flags & FI_REMOTE_WRITE) {
		/* On some providers (including EFA), we cannot rely on the cq data
		   being valid for an error completion. So don't try to get a request
		   here. */
		NCCL_OFI_WARN("Remote write completed with error. RC: %d. Flags: %ld. Error: %d (%s). Completed length: %ld",
			      err_entry->err, err_entry->flags, err_entry->prov_errno,
			      fi_cq_strerror(cq, err_entry->prov_errno, err_entry->err_data, NULL, 0),
			      (long)err_entry->len);
		return -EIO;
	}

	/* For all other completion types, op_ctx should be a valid
	   pointer */
	struct fi_context2 *op_ctx = static_cast<struct fi_context2 *>(err_entry->op_context);
	if (OFI_UNLIKELY(op_ctx == NULL)) {
		NCCL_OFI_WARN("Invalid request context provided");
		return -EINVAL;
	}

	nccl_net_ofi_context *ctx = cpp_container_of(op_ctx,
						     &nccl_net_ofi_context::ofi_ctx);

	return ctx->handle_error_entry(cq, err_entry, rail_id);
}


static ssize_t ofi_process_cq_rail(nccl_net_ofi_rdma_device_t *device, nccl_net_ofi_rdma_cq_rail_t *rail)
{
	struct fi_cq_data_entry cqe_buffers[cq_read_count];
	fi_addr_t cqe_src_addrs[cq_read_count];
	ssize_t rc = 0;
	int ret = 0;

	/* Receive completions for the given endpoint */
	rc = fi_cq_readfrom(rail->cq.get(), cqe_buffers, cq_read_count, cqe_src_addrs);
	if (rc > 0) {
		ret = rdma_process_completions(cqe_buffers, cqe_src_addrs, rc, device,
					       rail->rail_id);
		if (OFI_UNLIKELY(ret != 0)) {
			return static_cast<ssize_t>(ret);
		}

		return rc;
	} else if (OFI_UNLIKELY(rc == -FI_EAVAIL)) {
		/*
		 * On call to fi_cq_readerr, Libfabric requires some members of
		 * err_entry to be zero-initialized or point to valid data.  For
		 * simplicity, just zero out the whole struct.
		 */
		struct fi_cq_err_entry err_entry = { };

		rc = fi_cq_readerr(rail->cq.get(), &err_entry, 0);
		if (OFI_UNLIKELY(rc == -FI_EAGAIN)) {
			/*
			 * Error not available yet.
			 * fi_cq_read will keep returning -FI_EAVAIL so just bail out and try again later.
			 */
			return 0;
		} else if (OFI_UNLIKELY(rc < 0)) {
			NCCL_OFI_WARN("Unable to read from fi_cq_readerr. RC: %zd. Error: %s",
				      rc, fi_strerror(-rc));
			return rc;
		}

		ret = rdma_process_error_entry(&err_entry, rail->cq.get(), rail->rail_id);
		return static_cast<ssize_t>(ret);
	} else if (rc == -FI_EAGAIN) {
		return 0;
	} else {
		NCCL_OFI_WARN("Unable to retrieve completion queue entries. RC: %zd, ERROR: %s",
			      rc, fi_strerror(-rc));
		return rc;
	}
}


template <typename func>
int nccl_net_ofi_rdma_ep_t::ofi_process_cq(func done_check)
{
	int ret;
	ssize_t loop_count;
	ssize_t total_count = 0;

	nccl_net_ofi_rdma_domain_t *domain_ptr = rdma_endpoint_get_domain();
	nccl_net_ofi_rdma_device_t *device = domain_ptr->rdma_domain_get_device();

	do {
		loop_count = 0;

		for (uint16_t rail_id = 0; rail_id != this->num_rails; ++rail_id) {
			nccl_net_ofi_rdma_cq_rail_t *rail = this->rdma_endpoint_get_cq_rail(rail_id);

			ssize_t count = ofi_process_cq_rail(device, rail);
			if (count < 0) {
				return static_cast<int>(count);
			}

			loop_count += count;
		}

		total_count += loop_count;
	} while (loop_count > 0 && !done_check());

	/* Process any pending requests */
	ret = this->process_pending_reqs();
	if (OFI_UNLIKELY(ret != 0 && ret != -FI_EAGAIN)) {
		NCCL_OFI_WARN("Failed call to process_pending_reqs: %d", ret);
		return ret;
	}

	return static_cast<int>(total_count);
}


int nccl_net_ofi_rdma_ep_t::ofi_process_cq()
{
	return ofi_process_cq([]() -> bool { return false; });
}


/*
 * @brief	Zero out rdma request
 */
static inline void zero_nccl_ofi_req(nccl_net_ofi_rdma_req *req)
{
	req->comm = NULL;

	req->dev_id = -1;
	req->size = 0;

	req->state = NCCL_OFI_RDMA_REQ_CREATED;

	/* Mrail zero-out */
	req->ncompls = 0;

	req->type = NCCL_OFI_RDMA_INVALID_TYPE;
}

/*
 * @brief	Free request by returning request back into freelist
 */
static inline int free_base_req(uint64_t *num_inflight_reqs,
					 nccl_ofi_freelist *nccl_ofi_reqs_fl,
					 nccl_net_ofi_rdma_req *req,
					 bool dec_inflight_reqs)
{
	int ret = 0;
	nccl_ofi_freelist::fl_entry *elem = NULL;
	
	if (OFI_UNLIKELY(req == NULL)) {
		ret = -EINVAL;
		NCCL_OFI_WARN("Provided null request for cleanup");
		goto exit;
	}

	/* Update free list */
	if (OFI_UNLIKELY(nccl_ofi_reqs_fl == NULL)) {
		ret = -EINVAL;
		NCCL_OFI_WARN("Comm for device does not have valid free list");
		goto exit;
	}

	elem = req->elem;

	nccl_ofi_reqs_fl->entry_free(elem);

	/* Reduce inflight commands */
	if (OFI_LIKELY(dec_inflight_reqs == true) && (num_inflight_reqs != NULL))
		(*num_inflight_reqs)--;

 exit:
	return ret;
}

/*
 * @brief	Free write request
 */
static inline int free_write_req(nccl_net_ofi_rdma_req *req,
				 bool dec_inflight_reqs)
{
	assert(req->type == NCCL_OFI_RDMA_WRITE);
	nccl_net_ofi_rdma_send_comm *s_comm =
		(nccl_net_ofi_rdma_send_comm *)req->comm;
	return free_base_req(&s_comm->num_inflight_reqs, s_comm->nccl_ofi_reqs_fl,
			req, dec_inflight_reqs);
}

/*
 * @brief	Free read request
 */
static inline int free_read_req(nccl_net_ofi_rdma_req *req,
				bool dec_inflight_reqs)
{
	assert(req->type == NCCL_OFI_RDMA_READ);
	nccl_net_ofi_rdma_recv_comm *r_comm =
		(nccl_net_ofi_rdma_recv_comm *)req->comm;

	return free_base_req(&r_comm->num_inflight_reqs, r_comm->nccl_ofi_reqs_fl,
			req, dec_inflight_reqs);
}

/*
 * @brief	Free send request
 */
static inline int free_send_req(nccl_net_ofi_rdma_req *req,
					 bool dec_inflight_reqs)
{
	assert(req->type == NCCL_OFI_RDMA_SEND);
	nccl_net_ofi_rdma_send_comm *s_comm =
		(nccl_net_ofi_rdma_send_comm *)req->comm;
	rdma_req_send_data_t *send_data;

	send_data = get_send_data(req);

	if (!send_data->eager && dec_inflight_reqs) {
		/* free is going to be called inside of test(), which will
		   happen in a time when NCCL guarantees no other thread will
		   be accessing the communicator.  So no mutex protections are
		   required if we do it here.  Better would be to do this as
		   soon as we get the CQE for this request, but that would
		   require atomics or locks, which isn't worth it today.  But
		   if we ever refactor the locking strategy, we should revisit
		   this. */
		(s_comm->num_inflight_writes)--;
	}

	if (send_data->schedule) {
		nccl_net_ofi_rdma_ep_t *ep = (nccl_net_ofi_rdma_ep_t *)s_comm->ep.get();
		assert(ep != NULL);
		nccl_net_ofi_release_schedule(ep->scheduler, send_data->schedule);
		send_data->schedule = NULL;
	}

	return free_base_req(&s_comm->num_inflight_reqs, s_comm->nccl_ofi_reqs_fl,
			req, dec_inflight_reqs);
}

/*
 * @brief	Free receive request
 */
static inline int free_recv_req(nccl_net_ofi_rdma_req *req,
					 bool dec_inflight_reqs)
{
	assert(req->type == NCCL_OFI_RDMA_RECV);
	int ret = 0;
	nccl_net_ofi_rdma_recv_comm *r_comm =
		(nccl_net_ofi_rdma_recv_comm *)req->comm;
	rdma_req_recv_data_t *recv_data = get_recv_data(req);
	nccl_net_ofi_rdma_req *recv_segms_req = recv_data->recv_segms_req;
	if (recv_segms_req) {
		ret = recv_segms_req->free(false);
		if (ret) {
			NCCL_OFI_WARN("Failed to free receive request");
			return ret;
		}
	}

	/* Free eager copy requests for all sub-receives */
	for (int i = 0; i < recv_data->num_recvs; i++) {
		if (recv_data->recvs[i].eager_copy_req) {
			ret = recv_data->recvs[i].eager_copy_req->free(false);
			if (ret) {
				NCCL_OFI_WARN("Failed to free eager copy request");
				return ret;
			}
		}
	}

	return free_base_req(&r_comm->num_inflight_reqs, r_comm->nccl_ofi_reqs_fl,
			     req, dec_inflight_reqs);
}

/*
 * @brief	Free receive segments request
 */
static inline int free_recv_segms_req(nccl_net_ofi_rdma_req *req,
					      bool dec_inflight_reqs)
{
	assert(req->type == NCCL_OFI_RDMA_RECV_SEGMS);
	nccl_net_ofi_rdma_recv_comm *r_comm =
		(nccl_net_ofi_rdma_recv_comm *)req->comm;

	return free_base_req(&r_comm->num_inflight_reqs, r_comm->nccl_ofi_reqs_fl,
			     req, dec_inflight_reqs);
}

/*
 * @brief	Free send close request
 */
static inline int free_send_close_req(nccl_net_ofi_rdma_req *req,
					      bool dec_inflight_reqs)
{
	assert(req->type == NCCL_OFI_RDMA_SEND_CLOSE);
	nccl_net_ofi_rdma_recv_comm *r_comm =
		(nccl_net_ofi_rdma_recv_comm *)req->comm;
	rdma_req_send_close_data_t *send_close_data = req_get_send_close_data(req);

	if (send_close_data->ctrl_schedule) {
		nccl_net_ofi_rdma_ep_t *ep = (nccl_net_ofi_rdma_ep_t *)r_comm->ep.get();
		assert(ep != NULL);
		nccl_net_ofi_release_schedule(ep->scheduler, send_close_data->ctrl_schedule);
		send_close_data->ctrl_schedule = NULL;
	}

	if (send_close_data->ctrl_fl_elem) {
		r_comm->ctrl_buff_fl->entry_free(send_close_data->ctrl_fl_elem);
		send_close_data->ctrl_fl_elem = NULL;
	}

	return free_base_req(&r_comm->num_inflight_reqs, r_comm->nccl_ofi_reqs_fl,
			     req, dec_inflight_reqs);
}


/*
 * @brief	Free flush request
 */
static inline int free_flush_req(nccl_net_ofi_rdma_req *req,
					  bool dec_inflight_reqs)
{
	assert(req->type == NCCL_OFI_RDMA_FLUSH);
	nccl_net_ofi_rdma_recv_comm *r_comm =
		(nccl_net_ofi_rdma_recv_comm *)req->comm;

	rdma_req_flush_data_t *flush_data = get_flush_data(req);

	// Free flush buffer
	if (flush_data->flush_fl_elem) {
		r_comm->flush_buff_fl->entry_free(flush_data->flush_fl_elem);
		flush_data->flush_fl_elem = NULL;
	}
	return free_base_req(&r_comm->num_inflight_reqs, r_comm->nccl_ofi_reqs_fl,
			req, dec_inflight_reqs);
}


static inline int eager_rx_buff_req_free(nccl_net_ofi_rdma_req *req,
					   bool dec_inflight_reqs)
{
	assert(!dec_inflight_reqs);
	rdma_req_rx_buff_data_t *rx_buff_data = get_rx_buff_data(req);
	nccl_net_ofi_rdma_ep_t *ep = rx_buff_data->ep;

	assert(ep->eager_rx_buff_size > 0);

	/* Free buffer */
	if (rx_buff_data->rx_buff_fl_elem) {
		ep->eager_rx_buff_fl->entry_free(rx_buff_data->rx_buff_fl_elem);
	}
	return free_base_req(NULL, ep->rx_buff_reqs_fl, req, false);
}

static inline nccl_net_ofi_rdma_req *eager_rx_buff_req_alloc(nccl_net_ofi_rdma_ep_t *ep,
							       nccl_net_ofi_rdma_ep_rail_t *rail)
{
	nccl_net_ofi_rdma_req *req = allocate_req(ep->rx_buff_reqs_fl);
	if (!req) return NULL;

	assert(ep->eager_rx_buff_size > 0);

	req->comm = NULL;
	req->type = NCCL_OFI_RDMA_EAGER_RX_BUFF;
	req->dev_id = ep->rdma_endpoint_get_device()->dev_id;

	rdma_req_rx_buff_data_t *rx_buff_data = get_rx_buff_data(req);

	nccl_ofi_freelist::fl_entry *rx_buff_fl_elem =
		ep->eager_rx_buff_fl->entry_alloc();
	if (!rx_buff_fl_elem) {
		NCCL_OFI_WARN("Failed to allocate rx_buff_fl_elem");
		req->free(false);
		return NULL;
	}
	assert(NCCL_OFI_IS_PTR_ALIGNED(rx_buff_fl_elem->ptr, EAGER_RX_BUFFER_ALIGNMENT));

	rx_buff_data->rx_buff_fl_elem = rx_buff_fl_elem;
	rx_buff_data->buff_len = ep->eager_rx_buff_size;
	rx_buff_data->rail = rail;
	rx_buff_data->ep = ep;
	return req;
}

static inline int ctrl_rx_buff_req_free(nccl_net_ofi_rdma_req *req,
					bool dec_inflight_reqs)
{
	assert(!dec_inflight_reqs);
	rdma_req_rx_buff_data_t *rx_buff_data = get_rx_buff_data(req);
	nccl_net_ofi_rdma_ep_t *ep = rx_buff_data->ep;
	/* Free buffer */
	if (rx_buff_data->rx_buff_fl_elem) {
		ep->ctrl_rx_buff_fl->entry_free(rx_buff_data->rx_buff_fl_elem);
	}
	return free_base_req(NULL, ep->rx_buff_reqs_fl, req, false);
}

static inline nccl_net_ofi_rdma_req *ctrl_rx_buff_req_alloc(nccl_net_ofi_rdma_ep_t *ep,
							      nccl_net_ofi_rdma_ep_rail_t *rail)
{
	nccl_net_ofi_rdma_req *req = allocate_req(ep->rx_buff_reqs_fl);
	if (!req) return NULL;

	req->comm = NULL;
	req->type = NCCL_OFI_RDMA_CTRL_RX_BUFF;
	req->dev_id = ep->rdma_endpoint_get_device()->dev_id;

	rdma_req_rx_buff_data_t *rx_buff_data = get_rx_buff_data(req);

	nccl_ofi_freelist::fl_entry *rx_buff_fl_elem =
		ep->ctrl_rx_buff_fl->entry_alloc();
	if (!rx_buff_fl_elem) {
		NCCL_OFI_WARN("Failed to allocate rx_buff_fl_elem");
		req->free(false);
		return NULL;
	}

	rx_buff_data->rx_buff_fl_elem = rx_buff_fl_elem;
	rx_buff_data->buff_len = ep->ctrl_rx_buff_size;
	rx_buff_data->rail = rail;
	rx_buff_data->ep = ep;
	return req;
}


int nccl_net_ofi_rdma_ep_t::handle_rx_eagain(nccl_net_ofi_rdma_ep_rail_t *rail,
					     nccl_net_ofi_rdma_req *req,
					     size_t num_buffs_failed)
{
	/* Add to pending reqs queue */
	nccl_net_ofi_mutex_lock(&this->pending_reqs_lock);
	this->pending_reqs_queue.push_back(req);
	nccl_net_ofi_mutex_unlock(&this->pending_reqs_lock);
	NCCL_OFI_TRACE_PENDING_INSERT(req);

	nccl_net_ofi_mutex_lock(&rail->rx_buff_mutex);

	assert(rail->num_rx_buff_posted >= num_buffs_failed);
	rail->num_rx_buff_posted -= num_buffs_failed;

	nccl_net_ofi_mutex_unlock(&rail->rx_buff_mutex);

	return 0;
}


int nccl_net_ofi_rdma_ep_t::post_rx_buffs_on_rail(nccl_net_ofi_rdma_ep_rail_t *rail)
{
	int ret = 0;

	nccl_net_ofi_mutex_lock(&rail->rx_buff_mutex);

	size_t buffers_needed = rail->max_rx_buff_posted -
				rail->num_rx_buff_posted;
	rail->num_rx_buff_posted = rail->max_rx_buff_posted;

	nccl_net_ofi_mutex_unlock(&rail->rx_buff_mutex);

	/* Post all the rx buffers we need */
	for (size_t i = 0; i < buffers_needed; ++i) {
		bool is_last_req = (i == (buffers_needed - 1));
		nccl_net_ofi_rdma_req *req =
			rail->rx_buff_req_alloc(this, rail);
		if (!req) {
			NCCL_OFI_WARN("Failed to allocate rx_buff req");
			return -ENOMEM;
		}

		/* Only set FI_MORE on reqs that aren't the last
		 * requ.  Note that any reqs reposted through
		 * handle_rx_eagain() are posted without FI_MORE,
		 * so we don't have to handle that case.
		 */
		ret = post_rx_buffer(req, rail, !is_last_req);
		if (ret == -FI_EAGAIN) {
			/* Update posted count */
			/* We failed to post num_buffs_failed buffers that we promised above */
			size_t num_buffs_failed = buffers_needed - i - 1;
			ret = this->handle_rx_eagain(rail, req, num_buffs_failed);
			if (ret != 0) return ret;

			break;
		} else if (ret != 0) {
			NCCL_OFI_WARN("Failed call to send_progress: %d", ret);
			return ret;
		}
	}

	return ret;
}


int nccl_net_ofi_rdma_ep_t::post_rx_buffs()
{
	int ret = 0;
	nccl_net_ofi_rdma_ep_rail_t *rail;

	for (uint16_t rail_id = 0; rail_id < this->num_rails; ++rail_id) {
		rail = this->rdma_endpoint_get_rail(rail_id);
		ret = this->post_rx_buffs_on_rail(rail);
		if (ret != 0) {
			NCCL_OFI_WARN("Failed call to post_rx_buffs_on_rail");
			goto exit;
		}
	}

	for (uint16_t rail_id = 0; rail_id < this->num_control_rails; ++rail_id) {
		rail = this->rdma_endpoint_get_control_rail(rail_id);
		ret = this->post_rx_buffs_on_rail(rail);
		if (ret != 0) {
			NCCL_OFI_WARN("Failed call to post_rx_buffs_on_rail(control_rail)");
			goto exit;
		}
	}

exit:
	return ret;
}

/*
 * @brief	Initialize communicator rails of send communicator
 *
 * This function initializes communicator rail of the send
 * communicator using remote endpoint information provided by a remote
 * endpoint names array. Only communicator rails that have not been
 * initialized yet are initialized.
 *
 * @param	s_comm
 *		Send communicator
 * @param	ep
 *		Valid endpoint
 * @param	dev_id
 *		Device ID
 * @param	remote_ep_names
 *		Array of `num_remote_rails` libfabric endpoint names of remote
 * @param	num_remote_rails
 *		Number of libfabric endpoint names of remote.
 *		The number of remote rails is expected to match the number of
 *		communicator rails of the send communicator.
 *
 * @return	0, success
 * 		error, others
 */
static int init_send_comm_rails(nccl_net_ofi_rdma_send_comm *s_comm,
					 nccl_net_ofi_rdma_ep_t *ep, int dev_id,
					 const nccl_ofi_rdma_ep_name_t *remote_ep_names,
					 int num_remote_rails,
					 const nccl_ofi_rdma_ep_name_t *remote_control_ep_names,
					 int num_remote_control_rails)
{
	int ret = 0;
	nccl_net_ofi_rdma_send_comm_rail_t *comm_rail;
	nccl_net_ofi_rdma_ep_rail_t *ep_rail;
	const nccl_ofi_rdma_ep_name_t *remote_rdma_ep_name;

	for (uint16_t rail_id = 0; rail_id < s_comm->num_control_rails; ++rail_id) {
		comm_rail = &s_comm->control_rails[rail_id];
		ep_rail = ep->rdma_endpoint_get_control_rail(rail_id);
		remote_rdma_ep_name = &remote_control_ep_names[rail_id];

		comm_rail->local_ep = ep_rail->ofi_ep.get();

		/* Insert remote EP address to AV. Validate the wire length and
		 * reuse the canonical mapping for this rail. */
		ret = ep_rail->av_insert(remote_rdma_ep_name->ep_name,
					 remote_rdma_ep_name->ep_name_len,
					 &comm_rail->remote_addr);
		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("Unable to insert remote address into address vector "
				      "for device %d. RC: %s",
				      dev_id, fi_strerror(-ret));
			return ret;
		}
	}

	for (uint16_t rail_id = 0; rail_id < s_comm->num_rails; ++rail_id) {
		comm_rail = &s_comm->data_rails[rail_id];
		ep_rail = ep->rdma_endpoint_get_rail(rail_id);
		remote_rdma_ep_name = &remote_ep_names[rail_id];

		comm_rail->local_ep = ep_rail->ofi_ep.get();

		/* Insert remote EP address to AV. Validate the wire length and
		 * reuse the canonical mapping for this rail. */
		ret = ep_rail->av_insert(remote_rdma_ep_name->ep_name,
					 remote_rdma_ep_name->ep_name_len,
					 &comm_rail->remote_addr);
		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("Unable to insert remote address into address vector "
				      "for device %d. RC: %s",
				      dev_id, fi_strerror(-ret));
			return ret;
		}
	}

	return 0;
}

/*
 * @brief	Execute second part of the connect functionality from listen/connect/accept
 *		connection establishment
 *
 * Initialize communicator rails `1..num_rails-1'. set communicator
 * connection state to true.
 *
 * This method is to be called after the connect response message
 * associated with the send communicator has been received, extracted
 * from the completion queue, and marked as completed.
 *
 * @brief	s_comm
 *		Send communicator
 * @return	0, on success
 *		-EINVAL, on other
 */
static int finish_connect(nccl_net_ofi_rdma_send_comm *s_comm)
{
	int ret = 0;
	auto data_pair = s_comm->connector->get_conn_resp_msg_data();
	assert(data_pair.second == sizeof(nccl_ofi_rdma_connection_info_t));
	auto conn_resp = static_cast<const nccl_ofi_rdma_connection_info_t *>
		(data_pair.first);

	nccl_net_ofi_rdma_ep_t *ep = NULL;
	nccl_net_ofi_rdma_device_t *device = NULL;

	/* Validate endpoint */
	ep = (nccl_net_ofi_rdma_ep_t *)s_comm->ep.get();
	if (OFI_UNLIKELY(ep == NULL)) {
		NCCL_OFI_WARN("Invalid endpoint provided");
		return -EINVAL;
	}

	/* Retrieve and validate device */
	device = ep->rdma_endpoint_get_device();
	if (OFI_UNLIKELY(device == NULL)) {
		NCCL_OFI_WARN("Invalid device provided");
		return -EINVAL;
	}
	int dev_id = device->dev_id;

	if (conn_resp->num_rails != ep->num_rails) {
		NCCL_OFI_WARN("Unexpected number of remote rails for dev %d. Expected %i but got %i",
			      dev_id, ep->num_rails,
			      conn_resp->num_rails);
		return -EINVAL;
	}

	if (conn_resp->num_control_rails != ep->num_control_rails) {
		NCCL_OFI_WARN("Unexpected number of remote control rails for dev %d. Expected %i but got %i",
			      dev_id, ep->num_control_rails,
			      conn_resp->num_control_rails);
		return -EINVAL;
	}

	/* Validate received comm ID */
	if (OFI_UNLIKELY(conn_resp->comm_id >= device->num_comm_ids)) {
		NCCL_OFI_WARN("Received an invalid communicator ID %u for device %d", conn_resp->comm_id,
						dev_id);
		return -EINVAL;
	}

	/* Set remote comm ID to remote recv comm ID */
	s_comm->remote_comm_id = conn_resp->comm_id;

	/* Initialize rails `1...num_rails-1' */
	s_comm->peer_addresses_valid = false;
	ret = init_send_comm_rails(s_comm, ep, dev_id,
				   conn_resp->ep_names,
				   conn_resp->num_rails,
				   conn_resp->control_ep_names,
				   conn_resp->num_control_rails);
	if (ret != 0) {
		return ret;
	}

	/* All peer addresses are now installed and authenticated CLOSE
	 * source comparison is valid for this communicator. */
	s_comm->peer_addresses_valid = true;

	return 0;
}

static inline uint64_t* get_flush_buffer_for_rail(void *ptr, uint16_t rail_id){
	nccl_net_ofi_flush_data *fl_data = (nccl_net_ofi_flush_data *)ptr;
	return &(fl_data[rail_id].flag);
}


#if HAVE_GPU
static inline bool has_flush_completed(nccl_net_ofi_rdma_req *req)
{
	rdma_req_flush_data_t *flush_data = get_flush_data(req);
	nccl_net_ofi_comm *base_comm = req->comm;
	nccl_net_ofi_rdma_ep_t *ep = (nccl_net_ofi_rdma_ep_t *)base_comm->ep.get();

	/* Check if the flush bufffer is populated across ep rails */
	for (uint16_t rail_id = 0; rail_id < ep->num_rails; rail_id++) {
		uint64_t *flush_ptr = get_flush_buffer_for_rail(flush_data->flush_fl_elem->ptr, rail_id);
		/* We check for only the first 8B since that should ensure the read is done */
		if (READ_ONCE(*flush_ptr) != flush_sentinel[0]) {
			return false;
		}
	}

	return true;
}
#endif


/*
 * @brief Check the contents of the control mailbox to check if the
 * control message has arrived or not
 */
static inline bool has_ctrl_msg(nccl_net_ofi_rdma_send_comm* s_comm, uint16_t seq_num, int tag, bool ignore_tag_match)
{
	uint16_t slot = seq_num % NCCL_OFI_CTRL_MAILBOX_SIZE;
	uint16_t expected = (uint16_t)(seq_num & MSG_SEQ_NUM_MASK);
	if (READ_ONCE(s_comm->ctrl_mailbox[slot].entries[0].msg_seq_num) != expected) {
		return false;
	}

	// create barrier point so that no code which depends on a valid
	// control message is hoisted above the msg_seq_num check
	std::atomic_thread_fence(std::memory_order_acquire);

	nccl_net_ofi_ctrl_msg_t *ctrl = &s_comm->ctrl_mailbox[slot];
	/* Grouped receive: verify per-entry seq nums and find matching tag */
	for (uint16_t i = 0; i < ctrl->entries[0].num_recvs; i++) {
		if (READ_ONCE(ctrl->entries[i].msg_seq_num) != expected) {
			return false;
		}
		if (ctrl->entries[i].entry_used == 1) {
			continue;
		}
		if (ignore_tag_match || (ctrl->entries[i].tag == tag)) {
			return true;
		}
	}
	return false;
}

/*
 * @brief Get the buff len of a given msg_seq_num from the control mailbox
 */
static inline uint32_t get_ctrl_msg_buff_len(nccl_net_ofi_rdma_send_comm* s_comm, uint16_t seq_num, int tag)
{
	uint16_t slot = seq_num % NCCL_OFI_CTRL_MAILBOX_SIZE;
	nccl_net_ofi_ctrl_msg_t *ctrl = &s_comm->ctrl_mailbox[slot];
	if (ctrl->entries[0].num_recvs <= 1) {
		return ctrl->entries[0].buff_len;
	}
	for (uint16_t i = 0; i < ctrl->entries[0].num_recvs; i++) {
		if (ctrl->entries[i].tag == tag) {
			return ctrl->entries[i].buff_len;
		}
	}
	return 0;
}

/*
 * @brief Update the eager send request
 * Increment completion for eager sends if the control message has been received
 * Update request size if the recv buffer is small than the send
 */

static inline int update_send_request(nccl_net_ofi_rdma_send_comm* s_comm, nccl_net_ofi_rdma_req *req)
{
	int ret = 0;
	rdma_req_send_data_t *send_data = get_send_data(req);

	if (s_comm->eager_queue_count > 0)
		s_comm->drain_sender_eager_queue();

	/* Only increment completion if the send has completed */
	if (send_data->eager && send_data->eager_ctrl_msg_received && req->ncompls > 0) {
		send_data->remote_len = get_ctrl_msg_buff_len(s_comm, req->msg_seq_num, send_data->tag);
		if (send_data->remote_len < send_data->buff_len) {
			NCCL_OFI_TRACE(NCCL_NET,
				       "Remote recv buffer (%zu) smaller than send buffer (%zu) in eager send",
				       send_data->remote_len, send_data->buff_len);
			req->size = send_data->remote_len;
			send_data->buff_len = send_data->remote_len;
		}

		ret = inc_req_completion(req, 0, send_data->total_num_compls);
		if (ret != 0) {
			NCCL_OFI_WARN("Failed to increase completion count for eager send request");
			return ret;
		}
	}

	return ret;
}


int nccl_net_ofi_rdma_req::test(int *done, int *size_p)
{
	int ret = 0;
	*done = 0;
	assert(this->type == NCCL_OFI_RDMA_WRITE ||
	       this->type == NCCL_OFI_RDMA_READ ||
	       this->type == NCCL_OFI_RDMA_SEND ||
	       this->type == NCCL_OFI_RDMA_RECV ||
	       this->type == NCCL_OFI_RDMA_FLUSH);

	/* Retrieve and validate comm */
	nccl_net_ofi_comm *base_comm = this->comm;
	assert(base_comm != NULL);

	/* Retrieve and validate endpoint */
	nccl_net_ofi_rdma_ep_t *ep = (nccl_net_ofi_rdma_ep_t *)base_comm->ep.get();
	assert(ep != NULL);

	std::lock_guard eplock(ep->ep_lock);

	CHECK_ENDPOINT_ACTIVE(ep, "test");

	/* If the current request is not complete and not errored out,
	* check if it is a flush(only if cuda) and the corresponding read is complete
	* If not, process more completions since they could result in the
	* request getting completed.
	*/
	if (this->state != NCCL_OFI_RDMA_REQ_COMPLETED
		&& OFI_LIKELY(this->state != NCCL_OFI_RDMA_REQ_ERROR)) {
#if HAVE_GPU
		if (this->type == NCCL_OFI_RDMA_FLUSH) {
			/*
			 * Check if the flush is complete and mark it as complete
			 * if the host buffers have been populated with the sentinel value.
			 * Increment num_pending_flush_comps to indicate we are still waiting,
			 * on the request's completion event. The request will be freed once
			 * all completions are processed.
			 */
			if (has_flush_completed(this))
			{
				this->state = NCCL_OFI_RDMA_REQ_COMPLETED;
				size_t req_size = this->size;

				if (size_p) {
					*size_p = req_size;
				}

				auto *r_comm = reinterpret_cast<nccl_net_ofi_rdma_recv_comm *>(this->comm);
				r_comm->num_pending_flush_comps++;
				*done = 1;
				goto exit;
			}
		}
#endif
		ret = ep->ofi_process_cq([this]() -> bool {
			return (this->state == NCCL_OFI_RDMA_REQ_COMPLETED);
		});
		if (OFI_UNLIKELY(ret < 0)) {
			goto exit;
		}

		/* In case of eager sends if the control message has not arrived
		 * when the message was being sent, we do not increase the
		 * number of completions. To ensure that the request is marked
		 * complete, we check for the control message being received
		 * here and increase the number of completions if it has.
		 * Also update the message size if required
		*/
		if (this->type == NCCL_OFI_RDMA_SEND) {
			ret = update_send_request((nccl_net_ofi_rdma_send_comm *)base_comm, this);
			if (ret != 0) {
				goto exit;
			}
		}
		ret = 0;
	}

	/* Determine whether the request has finished without error and free if done */
	if (OFI_LIKELY(this->state == NCCL_OFI_RDMA_REQ_COMPLETED)) {

		size_t req_size;
		nccl_net_ofi_mutex_lock(&this->req_lock);

		req_size = this->size;

		nccl_net_ofi_mutex_unlock(&this->req_lock);

		if (size_p) {
			if (this->type == NCCL_OFI_RDMA_RECV) {
				rdma_req_recv_data_t *local_recv_data = get_recv_data(this);
				if (local_recv_data->num_recvs > 1) {
					for (int i = 0; i < local_recv_data->num_recvs; i++) {
						size_p[i] = local_recv_data->recvs[i].recv_size;
					}
				} else {
					*size_p = req_size;
				}
			} else {
				*size_p = req_size;
			}
		}
		/* Mark as done */
		*done = 1;

		if (this->type == NCCL_OFI_RDMA_RECV) {
			/* Mark as complete in message buffer */
			nccl_ofi_msgbuff *msgbuff = ((nccl_net_ofi_rdma_recv_comm *)base_comm)->msgbuff;

			nccl_ofi_msgbuff_status_t stat;
			nccl_ofi_msgbuff_result_t mb_res = msgbuff->complete(this->msg_seq_num, &stat);
			if (OFI_UNLIKELY(mb_res != NCCL_OFI_MSGBUFF_SUCCESS)) {
				NCCL_OFI_WARN("Invalid result of msgbuff_complete for msg %hu", this->msg_seq_num);
				ret = -EINVAL;
				goto exit;
			}
			auto *r_comm = reinterpret_cast<nccl_net_ofi_rdma_recv_comm *>(this->comm);
			r_comm->last_completed_seq = this->msg_seq_num;
		}

		if (this->type == NCCL_OFI_RDMA_SEND) {
			NCCL_OFI_TRACE_SEND_END(this->dev_id, base_comm, this);
		} else if (this->type == NCCL_OFI_RDMA_RECV) {
			NCCL_OFI_TRACE_RECV_END(this->dev_id, base_comm, this);
		}

		this->free(true);
	} else if (OFI_UNLIKELY(this->state == NCCL_OFI_RDMA_REQ_ERROR)) {
		ret = -EINVAL;
		goto exit;
	}

 exit:
	return ret;
}


int nccl_net_ofi_rdma_req::free(bool dec_inflight_reqs)
{
	switch (this->type) {
	case NCCL_OFI_RDMA_WRITE:
		return free_write_req(this, dec_inflight_reqs);
	case NCCL_OFI_RDMA_READ:
		return free_read_req(this, dec_inflight_reqs);
	case NCCL_OFI_RDMA_SEND:
		return free_send_req(this, dec_inflight_reqs);
	case NCCL_OFI_RDMA_RECV:
		return free_recv_req(this, dec_inflight_reqs);
	case NCCL_OFI_RDMA_SEND_CLOSE:
		return free_send_close_req(this, dec_inflight_reqs);
	case NCCL_OFI_RDMA_RECV_SEGMS:
		return free_recv_segms_req(this, dec_inflight_reqs);
	case NCCL_OFI_RDMA_EAGER_COPY:
		return free_eager_copy_req(this, dec_inflight_reqs);
	case NCCL_OFI_RDMA_CTRL_RX_BUFF:
		return ctrl_rx_buff_req_free(this, dec_inflight_reqs);
	case NCCL_OFI_RDMA_EAGER_RX_BUFF:
		return eager_rx_buff_req_free(this, dec_inflight_reqs);
	case NCCL_OFI_RDMA_FLUSH:
		return free_flush_req(this, dec_inflight_reqs);
	default:
		NCCL_OFI_WARN("Unexpected request type: %d", this->type);
		return -EINVAL;
	}
}


void nccl_net_ofi_rdma_domain_t::dereg_mr_on_device(nccl_net_ofi_rdma_mr_handle_t *mr_handle)
{
	if (OFI_UNLIKELY(mr_handle == NULL)) {
		return;
	}

	if (this->mr_rkey_pool->get_size() != 0) {
		this->mr_rkey_pool->free_id(mr_handle->mr_key);
	}

	delete mr_handle;
}


int nccl_net_ofi_rdma_domain_t::dereg_mr(nccl_net_ofi_rdma_mr_handle_t *mr_handle)
{
	if (OFI_UNLIKELY(mr_handle == NULL)) {
		return 0;
	}

	if (this->mr_cache) {
		std::lock_guard cache_guard(this->mr_cache_lock);

		/*
		* Depending on the number of references on this handle and the cache
		* itself, this call would either just decrement the refcnt, or delete
		* the entry for this handle.
		*/
		int ret = this->mr_cache->del_entry(mr_handle);
		if (OFI_UNLIKELY(ret < 0)) {
			NCCL_OFI_WARN("Failed to delete MR cache entry");
		} else if (ret == 0) {
			/* Entry must not be deregistered */
			return ret;
		}
	}

	dereg_mr_on_device(mr_handle);
	return 0;
}

int nccl_net_ofi_rdma_domain_t::dereg_mr_no_lock(nccl_net_ofi_rdma_mr_handle_t *mr_handle)
{
	if (OFI_UNLIKELY(mr_handle == NULL)) {
		return 0;
	}

	if (this->mr_cache) {
		/*
		* Depending on the number of references on this handle and the cache
		* itself, this call would either just decrement the refcnt, or delete
		* the entry for this handle.
		*/
		int ret = this->mr_cache->del_entry(mr_handle);
		if (OFI_UNLIKELY(ret < 0)) {
			NCCL_OFI_WARN("Failed to delete MR cache entry");
		} else if (ret == 0) {
			/* Entry must not be deregistered */
			return ret;
		}
	}

	dereg_mr_on_device(mr_handle);
	return 0;
}


int nccl_net_ofi_rdma_domain_t::mr_bind_and_enable(struct fid_mr *mr,
						   struct fid_ep *ofi_ep,
						   uint16_t rail_id,
						   const char *rail_type)
{
	int ret = fi_mr_bind(mr, &ofi_ep->fid, 0);
	if (ret != 0) {
		NCCL_OFI_WARN("fi_mr_bind (%s rail %u) failed: rc=%d, error=%s",
			      rail_type, rail_id, ret, fi_strerror(-ret));
		return ret;
	}

	ret = fi_mr_enable(mr);
	if (ret != 0) {
		NCCL_OFI_WARN("fi_mr_enable failed on %s rail %u with rc=%d, error=%s",
			      rail_type, rail_id, ret, fi_strerror(-ret));
		return ret;
	}

	return 0;
}


int nccl_net_ofi_rdma_domain_t::reg_mr_on_device(nccl_ofi_mr_ckey_ref ckey,
						 int type,
						 nccl_net_ofi_rdma_ep_t *ep,
						 nccl_net_ofi_rdma_mr_handle_t **mhandle)
{
	int ret = 0;
	struct fi_mr_attr mr_attr = {};
	uint64_t regattr_flags = 0;
	nccl_ofi_idpool_t *key_pool = this->mr_rkey_pool;

	*mhandle = NULL;

	/* Allocate rdma memory registration handle.
	 *
	 * In FI_MR_ENDPOINT mode (ep != nullptr) a separate fid_mr is registered
	 * for each ctrl ep rail, so nctrl = ep->num_control_rails.
	 *
	 * In non-endpoint-MR mode (ep == nullptr) a single domain-level fid_mr is
	 * shared across all rails.  We still size mr_ctrl[] to num_rails and alias
	 * each entry to the corresponding mr_data[] entry so that IO-path callers
	 * can always use mr_ctrl[rail_id] unconditionally, without checking
	 * whether the vector is populated. */
	uint16_t nctrl = ep ? ep->num_control_rails
	                    : static_cast<uint16_t>(num_rails);
	auto *ret_handle = new nccl_net_ofi_rdma_mr_handle_t(num_rails, nctrl);

	if (key_pool->get_size() != 0) {
		auto key = key_pool->allocate_id();
		if (OFI_UNLIKELY(key == FI_KEY_NOTAVAIL)) {
			NCCL_OFI_WARN("MR key allocation failed");
			ret = -ENOMEM;
			goto error;
		}
		ret_handle->mr_key = static_cast<uint64_t>(key);
	}

	/* Create memory registration request */
	ret = set_mr_req_attr(ret_handle->mr_key, ckey, &regattr_flags, type, &mr_attr);
	if (OFI_UNLIKELY(ret != 0)) {
		NCCL_OFI_WARN("Could not set registration request attributes, dev: %d",
			      this->rdma_domain_get_device()->dev_id);
		goto error;
	}

	/* Register and bind memory on each data rail */
	for (uint16_t rail_id = 0; rail_id != num_rails; ++rail_id) {
		nccl_net_ofi_rdma_domain_rail_t *domain_rail = this->rdma_domain_get_rail(rail_id);

		auto mr_result = nccl_ofi_ofiutils_mr_regattr(domain_rail->domain,
							      &mr_attr,
							      regattr_flags);
		if (OFI_UNLIKELY(mr_result.is_failure())) {
			NCCL_OFI_WARN("Could not register memory on data rail %u with flag %lu",
				      rail_id, regattr_flags);
			ret = mr_result.error_code;
			goto error;
		}
		ret_handle->mr_data[rail_id] = std::move(mr_result.resource);

		if (ep != nullptr) {
			nccl_net_ofi_rdma_ep_rail_t *ep_rail = ep->rdma_endpoint_get_rail(rail_id);
			struct fid_ep *ofi_ep = ep_rail->ofi_ep.get();
			ret = mr_bind_and_enable(ret_handle->mr_data[rail_id].get(), ofi_ep,
						 rail_id, "data");
			if (ret != 0) goto error;
		}
	}

	if (ep != nullptr) {
		/* FI_MR_ENDPOINT: register a separate fid_mr per ctrl rail, bind it
		 * to the ctrl ep, and point mr_ctrl[] at the owned objects. */
		for (uint16_t rail_id = 0; rail_id != nctrl; ++rail_id) {
			nccl_net_ofi_rdma_domain_rail_t *domain_rail = this->rdma_domain_get_rail(rail_id);

			auto mr_result = nccl_ofi_ofiutils_mr_regattr(domain_rail->domain,
								      &mr_attr,
								      regattr_flags);
			if (OFI_UNLIKELY(mr_result.is_failure())) {
				NCCL_OFI_WARN("Could not register memory on ctrl rail %u with flag %lu",
					      rail_id, regattr_flags);
				ret = mr_result.error_code;
				goto error;
			}
			ret_handle->mr_ctrl_owned[rail_id] = std::move(mr_result.resource);

			nccl_net_ofi_rdma_ep_rail_t *ctrl_rail = ep->rdma_endpoint_get_control_rail(rail_id);
			struct fid_ep *ctrl_ofi_ep = ctrl_rail->ofi_ep.get();
			ret = mr_bind_and_enable(ret_handle->mr_ctrl_owned[rail_id].get(), ctrl_ofi_ep,
						 rail_id, "ctrl");
			if (ret != 0) goto error;

			ret_handle->mr_ctrl[rail_id] = ret_handle->mr_ctrl_owned[rail_id].get();
		}
	} else {
		/* Non-endpoint-MR: the domain-level fid_mr is valid for all rails.
		 * Alias mr_ctrl[i] to mr_data[i] so IO-path callers need no conditional. */
		for (uint16_t rail_id = 0; rail_id != nctrl; ++rail_id) {
			ret_handle->mr_ctrl[rail_id] = ret_handle->mr_data[rail_id].get();
		}
	}

	/* Store base address of registered memory region for offset calculations.
	 * For virtual address mode, base_addr is 0 so offset equals the virtual address.
	 * For offset mode, base_addr is the actual buffer address. */
	ret_handle->base_addr = virt_addr_mr ? 0 : nccl_ofi_mr_ckey_baseaddr(ckey);

	*mhandle = ret_handle;
	return 0;

error:
	(void) dereg_mr_no_lock(ret_handle);
	return ret;
}


int nccl_net_ofi_rdma_domain_t::reg_mr(nccl_ofi_mr_ckey_ref ckey,
				       int type,
				       nccl_net_ofi_rdma_ep_t *ep,
				       nccl_net_ofi_rdma_mr_handle_t **mhandle)
{
	int ret = 0;
	nccl_net_ofi_rdma_mr_handle_t *ret_handle = NULL;
	*mhandle = NULL;

	if (this->mr_cache) {
		/*
		 * MR cache is locked between lookup and insert, to be sure we
		 * insert a missing entry.
		 */
		std::lock_guard cache_guard(this->mr_cache_lock);

		ret_handle = static_cast<nccl_net_ofi_rdma_mr_handle_t *>(
			this->mr_cache->lookup_entry(ckey, endpoint_mr));
		if (ret_handle) {
			/* Cache hit */
			*mhandle = ret_handle;
			return ret;
		}
		/* Cache miss */

		ret = this->reg_mr_on_device(ckey, type, ep, &ret_handle);
		if (OFI_UNLIKELY(ret != 0)) {
			return ret;
		}

		ret = this->mr_cache->insert_entry(ckey,
						     endpoint_mr,
						     ret_handle);
		if (OFI_UNLIKELY(ret != 0)) {
			if (this->dereg_mr_no_lock(ret_handle) != 0) {
				NCCL_OFI_WARN("Error de-registering MR");
			}
			return ret;
		}
	} else {
		ret = this->reg_mr_on_device(ckey, type, ep, &ret_handle);
		if (OFI_UNLIKELY(ret != 0)) {
			return ret;
		}
	}

	*mhandle = ret_handle;
	return ret;
}


int nccl_net_ofi_rdma_domain_t::reg_internal_mr(void *data,
					size_t size, int type,
					nccl_net_ofi_rdma_ep_t *ep,
					nccl_net_ofi_rdma_mr_handle_t **mhandle)
{
	assert(system_page_size > 0);
	assert(NCCL_OFI_IS_PTR_ALIGNED(data, system_page_size));
	assert(NCCL_OFI_IS_ALIGNED(size, system_page_size));

	const nccl_ofi_mr_ckey_t ckey = nccl_ofi_mr_ckey_mk_vec(data, size, ep);
	return this->reg_mr(&ckey, type, ep, mhandle);
}

#if HAVE_DECL_FI_MR_DMABUF
int nccl_net_ofi_rdma_domain_t::reg_internal_mr_dma_buf(void *data,
					int fd, uint64_t offset, size_t size, int type,
					nccl_net_ofi_rdma_ep_t *ep,
					nccl_net_ofi_rdma_mr_handle_t **mhandle)
{
	assert(NCCL_OFI_IS_PTR_ALIGNED(data, system_page_size));
	assert(NCCL_OFI_IS_ALIGNED(size, system_page_size));

	const nccl_ofi_mr_ckey_t ckey = nccl_ofi_mr_ckey_mk_dmabuf(fd, offset, size, data, ep);
	return this->reg_mr(&ckey, type, ep, mhandle);
}
#endif

int nccl_net_ofi_rdma_send_comm::regMr(nccl_ofi_mr_ckey_ref ckey,
                                       int type_param, void **mhandle)
{
	nccl_net_ofi_rdma_ep_t *endpoint = (nccl_net_ofi_rdma_ep_t *)this->ep.get();
    nccl_net_ofi_rdma_domain_t *domain = endpoint->rdma_endpoint_get_domain();
	assert(domain != NULL);

	std::lock_guard domain_lock(domain->domain_lock);

	return domain->reg_mr(ckey,
			      type_param,
			      endpoint_mr ? endpoint : nullptr,
			      (nccl_net_ofi_rdma_mr_handle_t **)mhandle);
}

int nccl_net_ofi_rdma_recv_comm::regMr(nccl_ofi_mr_ckey_ref ckey,
							       int type_param, void **mhandle)
{
	nccl_net_ofi_rdma_ep_t *endpoint = (nccl_net_ofi_rdma_ep_t *)this->ep.get();
	nccl_net_ofi_rdma_domain_t *domain = endpoint->rdma_endpoint_get_domain();
	assert(domain != NULL);

	std::lock_guard domain_lock(domain->domain_lock);

	return domain->reg_mr(ckey,
			      type_param,
			      endpoint_mr ? endpoint : nullptr,
			      (nccl_net_ofi_rdma_mr_handle_t **)mhandle);
}

typedef struct {
	nccl_net_ofi_rdma_mr_handle_t *mr_handle;
	nccl_net_ofi_rdma_domain_t *domain;
} freelist_regmr_fn_handle_t;

/**
 * C++ class encapsulating the MR registration and deregistration callbacks
 * for freelists.  An instance is heap-allocated per communicator or endpoint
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
	int regmr(void *data, size_t size, void **handle)
	{
		nccl_net_ofi_rdma_mr_handle_t *mr_handle;

		freelist_regmr_fn_handle_t *freelist_handle =
			(freelist_regmr_fn_handle_t *)malloc(sizeof(freelist_regmr_fn_handle_t));
		if (!freelist_handle) {
			NCCL_OFI_WARN("Failed to allocate memory for freelist handle");
			return -ENOMEM;
		}

		int ret = domain->reg_internal_mr(data, size, NCCL_PTR_HOST, ep, &mr_handle);
		if (ret != 0) {
			NCCL_OFI_WARN("Failed call to reg_mr: %d", ret);
			free(freelist_handle);
			return -EIO;
		}

		freelist_handle->mr_handle = mr_handle;
		freelist_handle->domain = domain;
		*handle = static_cast<void *>(freelist_handle);
		return 0;
	}

	/** Deregister memory that was registered via regmr(). */
	static int deregmr(void *handle)
	{
		freelist_regmr_fn_handle_t *freelist_handle =
			static_cast<freelist_regmr_fn_handle_t *>(handle);
		assert(freelist_handle);
		int ret = freelist_handle->domain->dereg_mr(freelist_handle->mr_handle);
		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("Failed call to dereg_mr");
			return -EIO;
		}
		free(freelist_handle);
		return 0;
	}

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

int nccl_net_ofi_rdma_recv_comm::deregMr(nccl_net_ofi_mr_handle_t *mhandle)
{
	/* Retrieve and validate endpoint */
	nccl_net_ofi_rdma_ep_t *endpoint = (nccl_net_ofi_rdma_ep_t *)this->ep.get();
	assert(endpoint != NULL);

	nccl_net_ofi_rdma_domain_t *domain = endpoint->rdma_endpoint_get_domain();
	assert(domain != NULL);

	nccl_net_ofi_rdma_mr_handle_t *mr_handle = (nccl_net_ofi_rdma_mr_handle_t *)mhandle;
	return domain->dereg_mr(mr_handle);
}

/*
 * @brief	Assign an allocated rdma request buffer
 */
static inline nccl_net_ofi_rdma_req *allocate_req(nccl_ofi_freelist *fl)
{
	assert(fl != NULL);

	nccl_ofi_freelist::fl_entry *elem = fl->entry_alloc();
	if (OFI_UNLIKELY(elem == NULL)) {
		NCCL_OFI_WARN("No freelist items available");
		return NULL;
	}

	nccl_net_ofi_rdma_req *req = (nccl_net_ofi_rdma_req*)elem->ptr;
	assert(req);

	req->elem = elem;

	/* Zero out buffer */
	zero_nccl_ofi_req(req);

	return req;
}

/**
 * @brief	Allocate a new recv req from freelist
 */
static inline int insert_recv_segms_req(
				nccl_net_ofi_rdma_recv_comm *r_comm,
				nccl_net_ofi_rdma_device_t *device,
				int dev_id, uint16_t msg_seq_num, int num_recvs,
				nccl_net_ofi_rdma_req *recv_req)
{
	/* Allocate recv segms request */
	nccl_net_ofi_rdma_req *recv_segms_req = allocate_req(r_comm->nccl_ofi_reqs_fl);
	if (OFI_UNLIKELY(recv_segms_req == NULL)) {
		NCCL_OFI_WARN("Unable to get NCCL OFI receive segments request for device %d",
						dev_id);
		return -ENOENT;
	}

	/* Init receive segments request */
	recv_segms_req->comm = r_comm;
	recv_segms_req->dev_id = dev_id;
	recv_segms_req->type = NCCL_OFI_RDMA_RECV_SEGMS;
	recv_segms_req->msg_seq_num = msg_seq_num;

	rdma_req_recv_segms_data_t *recv_segms_data = get_recv_segms_data(recv_segms_req);
	recv_segms_data->recv_req = recv_req;

	rdma_req_recv_data_t *recv_data = get_recv_data(recv_req);
	recv_data->recv_segms_req = recv_segms_req;

	return 0;
}

/**
 * @brief	Allocate a new recv req from freelist
 */
int nccl_net_ofi_rdma_recv_comm::allocate_recv_req(
				nccl_net_ofi_rdma_device_t *device,
				int dev_id_arg, uint16_t msg_seq_num, int num_recvs,
				void **buffs, size_t *sizes, int *tags,
				nccl_net_ofi_rdma_mr_handle_t **buff_mr_handles,
				nccl_net_ofi_rdma_req **ret_req,
				bool recv_completion_optional)
{
	int ret = 0;
	int i;
	rdma_req_recv_data_t *recv_data;

	/* Allocate receive request */
	nccl_net_ofi_rdma_req *req = allocate_req(this->nccl_ofi_reqs_fl);
	if (OFI_UNLIKELY(req == NULL)) {
		NCCL_OFI_WARN("Unable to get NCCL OFI receive request for device %d",
						dev_id_arg);
		return -EINVAL;
	}

	/* Init receive request */
	req->comm = this;
	req->dev_id = dev_id_arg;
	req->type = NCCL_OFI_RDMA_RECV;
	req->msg_seq_num = msg_seq_num;

	recv_data = get_recv_data(req);
	/* In the case of early completion, only expect the completion for control msg itself */
	recv_data->total_num_compls = recv_completion_optional ? 1 : 2;
	recv_data->num_recvs = num_recvs;
	for (i = 0; i < num_recvs; i++) {
		recv_data->recvs[i].dst_buff = buffs[i];
		recv_data->recvs[i].dst_len = sizes[i];
		recv_data->recvs[i].dest_mr_handle = (nccl_net_ofi_rdma_mr_handle_t *)buff_mr_handles[i];
		recv_data->recvs[i].tag = tags[i];
		recv_data->recvs[i].recv_size = 0;
		recv_data->recvs[i].ncompls = 0;
		recv_data->recvs[i].total_segms = 0;
		recv_data->recvs[i].eager_copy_req = NULL;
		recv_data->recvs[i].consumed = false;
	}

	ret = insert_recv_segms_req(this, device, dev_id_arg, msg_seq_num, num_recvs, req);
	if (ret) {
		NCCL_OFI_WARN("Failed to insert receive segments request into recv request");
		return ret;
	}

	/* Update receiver's control mailbox slot */
	uint16_t slot = req->msg_seq_num % NCCL_OFI_CTRL_MAILBOX_SIZE;
	/* Zero the slot first, then populate. msg_seq_num is written last as the ready bit. */
	memset(&this->ctrl_mailbox[slot], 0, sizeof(nccl_net_ofi_ctrl_msg_t));
	this->ctrl_mailbox[slot].entries[0].num_recvs = num_recvs;
	if (recv_completion_optional) {
		this->ctrl_mailbox[slot].entries[0].flags |= NCCL_OFI_RDMA_FLAG_RECV_COMPLETION_OPT;
	}

	/* Populate all entries */
	for (i = 0; i < num_recvs; i++) {
		nccl_net_ofi_ctrl_msg_entry_t *entry = &this->ctrl_mailbox[slot].entries[i];
		nccl_net_ofi_rdma_mr_handle_t *mr_h = (nccl_net_ofi_rdma_mr_handle_t *)buff_mr_handles[i];
		entry->buff_offset = (uintptr_t)buffs[i] - mr_h->base_addr;
		entry->buff_len = sizes[i];
		entry->tag = tags[i];
		entry->recv_idx = i;
		entry->entry_used = 0;
		entry->msg_seq_num = req->msg_seq_num & MSG_SEQ_NUM_MASK;
		for (uint16_t rail_id = 0; rail_id < this->num_rails; rail_id++) {
			uint64_t rkey = fi_mr_key(mr_h->mr_data[rail_id].get());
			if (rkey == FI_KEY_NOTAVAIL) {
				NCCL_OFI_WARN("RDMA write buffers should be pre-registered");
				return -ENOENT;
			}
			entry->mr_key[rail_id] = rkey;
		}
	}

	*ret_req = req;

	return 0;
}

static inline int insert_rdma_recv_req_into_msgbuff(nccl_net_ofi_rdma_recv_comm *r_comm,
	bool eager, nccl_net_ofi_rdma_req **ret_req)
{
	nccl_net_ofi_rdma_req *req = *ret_req;
	nccl_ofi_msgbuff_status_t msg_stat;
	nccl_ofi_msgbuff_result_t mb_res;

	if (eager) {
		/*
		 * There is already a buffer entry in the message buffer, so
		 * replace it with a request.
		 */
		mb_res = r_comm->msgbuff->replace(
					req->msg_seq_num, req,
					NCCL_OFI_MSGBUFF_REQ,
					&msg_stat);
		if (OFI_UNLIKELY(mb_res != NCCL_OFI_MSGBUFF_SUCCESS)) {
			NCCL_OFI_WARN("Unexpected result of nccl_ofi_msgbuff_replace for msg %hu",
				      req->msg_seq_num);
			return -EINVAL;
		}
	} else {
		/* Try inserting the new request */
		mb_res = r_comm->msgbuff->insert( req->msg_seq_num, req,
						 NCCL_OFI_MSGBUFF_REQ, &msg_stat);

		if (OFI_UNLIKELY((mb_res == NCCL_OFI_MSGBUFF_INVALID_IDX) &&
				 (msg_stat == NCCL_OFI_MSGBUFF_INPROGRESS))) {
			/* Unlikely: an eager message was received on another
			   thread. Return NULL and let NCCL call recv again. */
			req->free(false);
			*ret_req = NULL;
		} else if (OFI_UNLIKELY(mb_res != NCCL_OFI_MSGBUFF_SUCCESS)) {
			NCCL_OFI_WARN("Unexpected result of nccl_ofi_msgbuff_insert for msg %hu",
				      req->msg_seq_num);
			return -EINVAL;
		}
	}
	return 0;
}


int nccl_net_ofi_rdma_ep_t::process_cq_if_pending()
{
	/* Process the CQ if there are any pending requests */
	nccl_net_ofi_mutex_lock(&this->pending_reqs_lock);
	bool is_deque_empty = this->pending_reqs_queue.empty();
	nccl_net_ofi_mutex_unlock(&this->pending_reqs_lock);
	if (!is_deque_empty) {
		int ret = this->ofi_process_cq();
		if (ret < 0) {
			return ret;
		}
		nccl_net_ofi_mutex_lock(&this->pending_reqs_lock);
		is_deque_empty = this->pending_reqs_queue.empty();
		nccl_net_ofi_mutex_unlock(&this->pending_reqs_lock);
		if (!is_deque_empty) {
			/* Network is still busy. */
			return -EAGAIN;
		}
	}
	return 0;
}

int nccl_net_ofi_rdma_recv_comm::recv(int n, void **buffers,
                         			  size_t *sizes, int *tags, 
									  nccl_net_ofi_mr_handle_t **mhandles, 
									  nccl_net_ofi_req **base_req)
{
	int ret = 0;
	nccl_net_ofi_rdma_req *req = NULL;
	rdma_req_recv_data_t *recv_data = NULL;
	nccl_net_ofi_rdma_ep_t *endpoint = NULL;
	nccl_net_ofi_rdma_device_t *device = NULL;
	int device_id = 0;
	nccl_net_ofi_rdma_mr_handle_t **mr_handles = (nccl_net_ofi_rdma_mr_handle_t **)mhandles;
	uint16_t msg_seq_num = 0;
	bool eager = false;
	int i;
	bool recv_completion_optional = false;

	if (early_completion && *base_req == (void *)NCCL_NET_OPTIONAL_RECV_COMPLETION) {
		recv_completion_optional = true;
	}

	if (this->comm_active == false) {
		NCCL_OFI_WARN("Called irecv on inactive communicator");
		ret = -EINVAL;
		return ret;
	}

	/* Since the control mailbox is 2 * NCCL_OFI_MAX_REQUESTS in size this check ensures
	 * that the receiver only has NCCL_OFI_MAX_REQUESTS pending at any point
	 * in time and the sender control mailbox for a request that is not complete will
	 * never be overwritten */
	if (OFI_UNLIKELY(this->num_inflight_reqs == NCCL_OFI_MAX_REQUESTS)) {
		ret = -ENOSPC;
		NCCL_OFI_WARN("Can not support more than %d inflight requests",
			      NCCL_OFI_MAX_REQUESTS);
		return ret;
	}

	device_id = this->dev_id;

	endpoint = (nccl_net_ofi_rdma_ep_t *)this->ep.get();
	assert(endpoint != NULL);

	device = endpoint->rdma_endpoint_get_device();
	assert(device != NULL);

	std::lock_guard eplock(endpoint->ep_lock);

	CHECK_ENDPOINT_ACTIVE(endpoint, "recv");

	ret = endpoint->process_cq_if_pending();
	if (ret == -EAGAIN) {
		/* Network is still busy. Return NULL to NCCL. */
		*base_req = NULL;
		ret = 0;
		goto error;
	}
	if (ret != 0) {
		goto error;
	}

	msg_seq_num = this->next_msg_seq_num;

	eager = false;
	void *elem;
	nccl_ofi_msgbuff_elemtype_t elem_type;
	nccl_ofi_msgbuff_status_t msg_stat;
	nccl_ofi_msgbuff_result_t mb_res;

	mb_res = this->msgbuff->retrieve( msg_seq_num, &elem,
					   &elem_type, &msg_stat);
	if (mb_res == NCCL_OFI_MSGBUFF_SUCCESS) {

		if (elem_type == NCCL_OFI_MSGBUFF_REQ) {
			/* Shouldn't happen: duplicate request */
			NCCL_OFI_WARN("Duplicate request in message buffer for msg %hu", msg_seq_num);
			ret = -EINVAL;
			goto error;
		} else if (OFI_LIKELY(elem_type == NCCL_OFI_MSGBUFF_BUFF)) {
			/* This is an eager message */
			eager = true;
		} else {
			NCCL_OFI_WARN("Invalid type in msg buff");
			ret = -EINVAL;
			goto error;
		}
	} else if ((mb_res == NCCL_OFI_MSGBUFF_INVALID_IDX) &&
		   (msg_stat == NCCL_OFI_MSGBUFF_NOTSTARTED)) {
		/* Allocate a new req */
	} else {
		NCCL_OFI_WARN("Message %hu has invalid status.", msg_seq_num);
		ret = -EINVAL;
		goto error;
	}

	/* NCCL versions prior to 2.24 require special handling for 0 byte
	 * messages when using user buffer registration.  NCCL passes the base
	 * pointer from the user buffer, but passes the registration from the
	 * channel buffer, to avoid an MR cache lookup.  This is fine with
	 * InfiniBand, where the spec says the SGE is not used for a 0 byte
	 * message, but is a problem for EFA, which validates the pointer / MR
	 * even for a 0 byte transfer.
	 *
	 * To handle this case, we use the flush buffer (note we still move 0
	 * bytes of data, we just need a valid SGE) instead of the provided base
	 * pointer and MR
	 */
	for (i = 0 ; i < n ; i++) {
		if (sizes[i] == 0) {
			buffers[i] = endpoint->flush_buff.buffer;
			mr_handles[i] = endpoint->flush_buff_mr_handle;
		}
	}

	ret = this->allocate_recv_req(device, device_id, msg_seq_num,
					n, buffers, sizes, tags,
					mr_handles, &req, recv_completion_optional);
	if (ret != 0) {
		goto error;
	}

	recv_data = get_recv_data(req);

	if (eager) {
		nccl_net_ofi_rdma_req *rx_buff_req = (nccl_net_ofi_rdma_req *)elem;
		rdma_req_rx_buff_data_t *rx_buff_data = get_rx_buff_data(rx_buff_req);
		if (rx_buff_data->recv_len == 0) {
			/* Special case for zero-sized messages */
			ret = check_post_rx_buff_req(rx_buff_req);
			if (ret != 0) {
				NCCL_OFI_WARN("Failed call to check_post_rx_buff_req");
				return ret;
			}
			recv_data->recvs[0].eager_copy_req = NULL;
		} else {
			ret = alloc_eager_copy_req(req, this, 0, rx_buff_req);
			if (ret != 0) {
				goto error;
			}
		}
	}

	ret = insert_rdma_recv_req_into_msgbuff(this, eager, &req);
	if (ret != 0 || req == NULL) {
		goto free_req;
	}

	/* At this point, we've successfully inserted a new request, so update the num inflight. */
	(this->num_inflight_reqs)++;

	NCCL_OFI_TRACE_RECV(device_id, this, sizes[0], req, base_req, n);

	/* Send ctrl msg */
	this->n_ctrl_sent += 1;
	ret = receive_progress(req, true);
	if (OFI_UNLIKELY(ret != 0)) {
		/* TODO: Remove req from message buffer */
		goto error;
	}

	if (eager) {
		if (recv_data->recvs[0].eager_copy_req == NULL) {
			/* If we don't need to do eager copy, this recv is already complete */
			ret = inc_req_completion(req, 0, recv_data->total_num_compls);
			if (ret != 0) {
				goto error;
			}
		} else {
			/* Post eager copy */
			ret = receive_progress(recv_data->recvs[0].eager_copy_req, true);
			if (ret != 0) {
				NCCL_OFI_WARN("Failed to issue eager read");
				/* TODO: Remove req from message buffer */
				goto error;
			}
		}
	}

	/* Return request to NCCL */
	*base_req = (nccl_net_ofi_req *)req;
	/* Increment next_msg_seq_num for next call */
	this->next_msg_seq_num = (this->next_msg_seq_num + 1) & MSG_SEQ_NUM_MASK;

	/* Drain receiver eager queue: new recv() may unblock pending eager messages */
	if (!this->recv_eager_list.empty()) {
		int drain_ret = this->drain_recv_eager_queue();
		if (drain_ret != 0) {
			ret = drain_ret;
			goto error;
		}
	}

	goto exit;

 free_req:
 error:
	if (req)
		req->free(false);
	*base_req = NULL;
 exit:
	return ret;
}

/*
 * @brief	Allocate and register a buffer used to flush RDMA operations.
 *
 * See header for full documentation.
 */
int nccl_net_ofi_rdma_ep_t::alloc_and_reg_flush_buff(int dev_id,
						      nccl_net_ofi_rdma_flush_buffer_t &fb,
						      nccl_net_ofi_rdma_mr_handle_t *&mr_out)
{
	int ret = 0;
	nccl_net_ofi_rdma_mr_handle_t *mr_handle = NULL;
	nccl_net_ofi_rdma_domain_t *rdma_domain = this->rdma_endpoint_get_domain();

#if HAVE_NEURON || HAVE_GPU
	nccl_net_ofi_rdma_ep_t *bind_ep = endpoint_mr ? this : nullptr;
#endif

#if HAVE_NEURON
	int rc;
	NCCL_OFI_TRACE(NCCL_NET, "Registering buffer for flush operations");

	fb.size = NCCL_OFI_FLUSH_SIZE;
	assert(NCCL_OFI_FLUSH_SIZE <= system_page_size);
	ret = nccl_net_ofi_alloc_mr_buffer(system_page_size, &(fb.buffer));
	if (OFI_UNLIKELY(ret != 0)) {
		NCCL_OFI_WARN("Unable to allocate flush buffer (%d)", ret);
		return ret;
	}

	/* make sure flush destination address does not overflow beyond host buffer */
	assert(((NCCL_OFI_DEFAULT_CPU_CACHE_LINE_SIZE * this->num_rails) + fb.size) <= system_page_size);

	ret = rdma_domain->reg_internal_mr(fb.buffer, system_page_size,
				NCCL_PTR_HOST, bind_ep, &mr_handle);
	if (OFI_UNLIKELY(ret != 0)) {
		NCCL_OFI_WARN("Could not register dummy buffer for flush, dev: %d",
                             dev_id);
		rc = nccl_net_ofi_dealloc_mr_buffer(fb.buffer,
						system_page_size);
		if (rc != 0) {
			NCCL_OFI_WARN("Unable to deallocate flush buffer (%d)", rc);
		}
		fb.buffer = MAP_FAILED;
	}
#endif

#if HAVE_GPU
	{
		int rc;
		NCCL_OFI_TRACE(NCCL_NET, "Registering buffer in GPU for flush operations");

		/*
		 * We allocate twice the system page size since GPU memory
		 * allocation does not guarantee page alignment.  Post
		 * allocation we calculate the page-aligned ptr and perform
		 * memory registration on it.
		 */
		fb.size = 2 * system_page_size;
		ret = nccl_net_ofi_gpu_mem_alloc(&(fb.buffer_base), fb.size);
		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("Unable to allocate flush buffer (%d)", ret);
			return ret;
		}

		/* Calculate the ptr aligned to system page size */
		fb.buffer = (void *)NCCL_OFI_ROUND_UP((uintptr_t)fb.buffer_base,
							system_page_size);

		/* Copy flush sentinel value into aligned ptr of gpu buffer */
		ret = nccl_net_ofi_gpu_mem_copy_host_to_device(fb.buffer, flush_sentinel,
							       NCCL_OFI_DEFAULT_CPU_CACHE_LINE_SIZE);
		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("Unable to copy sentinel value to gpu flush buffer (%d)", ret);
			rc = nccl_net_ofi_gpu_mem_free(fb.buffer_base);
			if (rc != 0) {
				NCCL_OFI_WARN("Unable to deallocate flush buffer (%d)", rc);
			}
			fb.buffer_base = nullptr;
			return ret;
		}

#if HAVE_DECL_FI_MR_DMABUF
		/*
		 * If dma buf is viable and supported then register the flush
		 * dummy buffer using dma buf for provider access.
		 */
		{
			nccl_net_ofi_rdma_device_t *dev = rdma_domain->rdma_domain_get_device();
			struct fi_info *nic_prov = dev->get_ofi_info_for_cm();

			if (nccl_ofi_dmabuf_viable_and_supported(nic_prov)) {
				size_t offset = 0;
				int fd;

				ret = nccl_net_ofi_gpu_get_dma_buf_fd(fb.buffer,
								      system_page_size,
								      &fd, &offset);
				if (OFI_UNLIKELY(ret != 0)) {
					NCCL_OFI_WARN("Unable to retrieve flush buffer fd (%d)", ret);
					rc = nccl_net_ofi_gpu_mem_free(fb.buffer_base);
					if (rc != 0) {
						NCCL_OFI_WARN("Unable to deallocate flush buffer (%d)", rc);
					}
					fb.buffer_base = nullptr;
					return ret;
				}

				NCCL_OFI_TRACE(NCCL_NET, "Registering flush buffer using DMA BUF fd: %d offset: %ld", fd, offset);

				ret = rdma_domain->reg_internal_mr_dma_buf(fb.buffer, fd, offset,
								    system_page_size,
								    NCCL_PTR_CUDA,
								    bind_ep, &mr_handle);
				close(fd);
			} else {
				ret = rdma_domain->reg_internal_mr(fb.buffer, system_page_size,
							    NCCL_PTR_CUDA, bind_ep, &mr_handle);
			}
		}
#else
		ret = rdma_domain->reg_internal_mr(fb.buffer, system_page_size,
					    NCCL_PTR_CUDA, bind_ep, &mr_handle);
#endif

		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("Could not register dummy buffer for flush, dev: %d", dev_id);
			rc = nccl_net_ofi_gpu_mem_free(fb.buffer_base);
			if (rc != 0) {
				NCCL_OFI_WARN("Unable to deallocate flush buffer (%d)", rc);
			}
			fb.buffer_base = nullptr;
			fb.buffer      = MAP_FAILED;
		}
	}
#endif

	mr_out = mr_handle;
	return ret;
}

nccl_net_ofi_rdma_recv_comm::~nccl_net_ofi_rdma_recv_comm() {
	if (this->ctrl_mailbox) {
		free(this->ctrl_mailbox);
	}
}


static int recv_comm_destroy(nccl_net_ofi_rdma_recv_comm *r_comm)
{
	nccl_net_ofi_rdma_device_t *device = NULL;
	int ret = 0;

	/* Retrieve and validate endpoint */
	nccl_net_ofi_rdma_ep_t *ep = r_comm->get_ep();
	if (OFI_UNLIKELY(ep == NULL)) {
		ret = -EINVAL;
		NCCL_OFI_WARN("Invalid endpoint provided");
		return ret;
	}

	device = ep->rdma_endpoint_get_device();
	assert(device != NULL);

	if (r_comm->receiver != nullptr) {
		delete r_comm->receiver;
		r_comm->receiver = nullptr;
	}

	if (r_comm->send_close_req != NULL) {
		ret = r_comm->send_close_req->free(false);
		if (ret != 0) {
			return ret;
		}
	}

	nccl_net_ofi_rdma_domain_t *domain = ep->rdma_endpoint_get_domain();
	assert(domain != NULL);

	/* Deregister mr for control messages */
	domain->dereg_mr(r_comm->ctrl_mr_handle);

	delete r_comm->ctrl_buff_fl;
	delete r_comm->flush_buff_fl;
	delete r_comm->comm_buff_regmr_ctx;
	r_comm->comm_buff_regmr_ctx = nullptr;
	delete r_comm->nccl_ofi_reqs_fl;

	delete r_comm->msgbuff;

	/* Destroy domain */
#if HAVE_NVTX_TRACING
	if (ofi_nccl_nvtx_trace_dimension() == NVTX_TRACE_DIMENSION::PER_COMM) {
		for (int i = 0; i < NCCL_OFI_N_NVTX_DOMAIN_PER_COMM; ++i) {
			nvtxDomainDestroy(r_comm->nvtx_domain[i]);
		}
	}
#endif

	/* Not strictly necessary, but why leave dangling pointers? */
	device->rdma_device_set_comm(r_comm->local_comm_id, NULL);

	/* Release communicator ID */
	device->comm_idpool.free_id(r_comm->local_comm_id);

	delete r_comm;

	return ret;
}

/**
 * Insert req for sending send_close message into the recv comm's send_close_req
 * member
 */
static inline int recv_comm_insert_send_close_req(nccl_net_ofi_rdma_recv_comm *r_comm)
{
	nccl_net_ofi_rdma_req *send_close_req = allocate_req(r_comm->nccl_ofi_reqs_fl);
	if (OFI_UNLIKELY(send_close_req == NULL)) {
		return -ENOMEM;
	}

	send_close_req->comm = r_comm;
	send_close_req->dev_id = r_comm->dev_id;
	send_close_req->type = NCCL_OFI_RDMA_SEND_CLOSE;
	send_close_req->msg_seq_num = 0; /* Unimportant */

	rdma_req_send_close_data_t *send_close_data = req_get_send_close_data(send_close_req);

	/* For simplicity (since close messages aren't perf-critical), set
	   schedule to NULL. All close messages will be sent over rail 0. */
	send_close_data->ctrl_schedule = NULL;

	/*
	 * Set up send close message
	 */
	send_close_data->ctrl_fl_elem = r_comm->ctrl_buff_fl->entry_alloc();
	if (send_close_data->ctrl_fl_elem == NULL) {
		NCCL_OFI_WARN("Call to nccl_ofi_freelist_entry_alloc failed");
		send_close_req->free(false);
		return -ENOMEM;
	}

	nccl_net_ofi_rdma_close_msg_t *close_msg = rdma_send_close_get_msg(send_close_data);

	close_msg->type = NCCL_OFI_RDMA_MSG_CLOSE;
	close_msg->ctrl_counter = r_comm->n_ctrl_delivered;
	close_msg->send_comm_id = r_comm->remote_comm_id;

	r_comm->send_close_req = send_close_req;
	return 0;
}


/**
 * Make progress on a closing recv communicator
 *
 * @param r_comm: the communicator to progress
 * @return: COMM_READY_TO_DESTROY (1) if the recv comm is ready to be destroyed
 *          0 if the recv comm is not ready to be destroyed
 *          negative errno code on error
 */
static inline int progress_closing_recv_comm(
		nccl_net_ofi_rdma_recv_comm *r_comm, bool block_for_close,
		std::chrono::steady_clock::time_point deadline)
{
	nccl_net_ofi_rdma_ep_t *ep = (nccl_net_ofi_rdma_ep_t *)
		r_comm->ep.get();

	std::lock_guard eplock(ep->ep_lock);
	if (!ep->ep_active) {
		/**
		 * If the endpoint is not active, no need to send the
		 * close message. Just destroy the communicator
		 * immediately.
		 */
		return COMM_READY_TO_DESTROY;
	}

	/* A blocking last-communicator close must return to the deadline check even
	 * under a continuous completion stream. Non-blocking closes make one bounded
	 * pass per rail per communicator. */
	auto done_check = [block_for_close, deadline]() -> bool {
		return !block_for_close ||
		       std::chrono::steady_clock::now() >= deadline;
	};
	int ret = ep->ofi_process_cq(done_check);
	if (ret < 0) {
		return ret;
	}

	/**
	 * Do not destroy the recv comm until all flush requests that were marked as
	 * completed before getting completion events finish their completions.
	 */
	if (r_comm->num_pending_flush_comps > 0) {
		return 0;
	}

	/* If close message is not enabled, do not send the close message;
	   destroy the communicator immediately */
	if (ofi_nccl_disable_close_message() == 1) {
		return COMM_READY_TO_DESTROY;
	}
	if (r_comm->send_close_req == NULL) {
		/* Waiting for all ctrls to complete */
		uint64_t n_ctrl_sent = r_comm->n_ctrl_sent;
		bool all_ctrl_msgs_delivered =
			(r_comm->n_ctrl_delivered == n_ctrl_sent);

		if (all_ctrl_msgs_delivered) {
			/* Send close message, only if we sent any control
			   messages. Otherwise, destroy the recv comm
			   immediately */
			/* TODO: this workaround will not be needed with the new
			   CM code when data_progress_auto is true */
			if (n_ctrl_sent == 0) {
				return COMM_READY_TO_DESTROY;
			}

			ret = recv_comm_insert_send_close_req(r_comm);
			if (ret != 0) {
				return ret;
			}

			ret = receive_progress(r_comm->send_close_req, true);
			if (ret != 0) {
				return ret;
			}
		}

	} else /* (r_comm->send_close_req != NULL) */ {

		/* Waiting for close message delivery */
		nccl_net_ofi_mutex_lock(&r_comm->send_close_req->req_lock);
		nccl_net_ofi_rdma_req_state_t state = r_comm->send_close_req->state;
		nccl_net_ofi_mutex_unlock(&r_comm->send_close_req->req_lock);

		if (state == NCCL_OFI_RDMA_REQ_ERROR) {
			NCCL_OFI_WARN("Send close message complete with error");
			return -EIO;

		} else if (state == NCCL_OFI_RDMA_REQ_COMPLETED) {
			/* Ready to destroy */
			return COMM_READY_TO_DESTROY;
		}
	}

	return 0;
}


/**
 * Iterate the list of r_comm's that are pending cleanup, make progress
 * on each one, and destroy resources if the close message and required
 * control messages have been delivered.
 *
 * This function is non-blocking.
 *
 * Note: caller must own the comm_cleanup_list_lock when calling
 * this function
 */
static int recv_comm_process_all_finalizing(
		bool block_for_close, std::chrono::steady_clock::time_point deadline)
{
	int ret = 0;

	for (auto it = r_comm_cleanup_list->begin(); it != r_comm_cleanup_list->end();) {

		nccl_net_ofi_rdma_recv_comm *r_comm = *it;

		/* Once the close deadline expires, return to comm_close_handler() so it
		 * can abort and drain. Do not start another communicator's CQ pass. */
		if (block_for_close && std::chrono::steady_clock::now() >= deadline) {
			break;
		}

		ret = progress_closing_recv_comm(r_comm, block_for_close, deadline);
		if (ret < 0) {
			goto exit;
		}

		if (ret == COMM_READY_TO_DESTROY) {
			it = r_comm_cleanup_list->erase(it);
			ret = recv_comm_destroy(r_comm);
			if (ret != 0) {
				goto exit;
			}
		} else {
			++it;
		}
	}

exit:
	return ret;
}

nccl_net_ofi_rdma_send_comm::~nccl_net_ofi_rdma_send_comm() {
	if (this->ctrl_mailbox) {
		free(this->ctrl_mailbox);
	}
}

static int send_comm_destroy(nccl_net_ofi_rdma_send_comm *s_comm)
{
	int ret = 0;

	if (s_comm->connector != nullptr) {
		delete s_comm->connector;
		s_comm->connector = nullptr;
	}

	/* Release request freelist */
	delete s_comm->nccl_ofi_reqs_fl;

	nccl_net_ofi_rdma_ep_t *ep = (nccl_net_ofi_rdma_ep_t *)s_comm->ep.get();
	nccl_net_ofi_rdma_device_t *device = ep->rdma_endpoint_get_device();
	device->rdma_device_set_comm(s_comm->local_comm_id, NULL);

	nccl_net_ofi_rdma_domain_t *domain = ep->rdma_endpoint_get_domain();
	assert(domain != NULL);

	/* Deregister control mailbox */
	domain->dereg_mr(s_comm->ctrl_mr_handle);

	/* Eager header freelist is cleaned up in destructor */
	delete s_comm->eager_hdr_fl;
	delete s_comm->eager_hdr_regmr_ctx;
	s_comm->eager_hdr_regmr_ctx = nullptr;

	/* Release communicator ID */
	device->comm_idpool.free_id(s_comm->local_comm_id);

	/* Destroy domain */
#if HAVE_NVTX_TRACING
	if (ofi_nccl_nvtx_trace_dimension() == NVTX_TRACE_DIMENSION::PER_COMM) {
		for (int i = 0; i < NCCL_OFI_N_NVTX_DOMAIN_PER_COMM; ++i) {
			nvtxDomainDestroy(s_comm->nvtx_domain[i]);
		}
	}
#endif

	delete s_comm;

	return ret;
}


/**
 * Make progress on a closing send communicator
 *
 * @param s_comm: the communicator to progress
 * @return: COMM_READY_TO_DESTROY (1) if the send comm is ready to be destroyed
 *          0 if the send comm is not ready to be destroyed
 *          negative errno code on error
 */
static inline int progress_closing_send_comm(
		nccl_net_ofi_rdma_send_comm *s_comm, bool block_for_close,
		std::chrono::steady_clock::time_point deadline)
{
	/* If close message is not enabled, do not wait for the close message;
	   destroy the communicator immediately */
	if (ofi_nccl_disable_close_message() == 1) {
		return COMM_READY_TO_DESTROY;
	}

	nccl_net_ofi_rdma_ep_t *ep = (nccl_net_ofi_rdma_ep_t *)
		s_comm->ep.get();

	std::lock_guard eplock(ep->ep_lock);
	if (!ep->ep_active) {
		/**
		 * If the endpoint is not active, no need to wait for the
		 * close message. Just destroy the communicator
		 * immediately.
		 */
		return COMM_READY_TO_DESTROY;
	}

	auto done_check = [block_for_close, deadline]() -> bool {
		return !block_for_close ||
		       std::chrono::steady_clock::now() >= deadline;
	};
	int ret = ep->ofi_process_cq(done_check);
	if (ret < 0) {
		return ret;
	}

	/**
	 * We claim the send communicator is safe to destroy if one of
	 * the following is true:
	 *
	 * 1. We have received the close message from the receiver, and
	 *    have received all control messages that were sent by the
	 *    receiver
	 * 2. We did not receive any control messages from the receiver.
	 *    In this case, we assume that the receive communicator was
	 *    never established, and we will never receive a close
	 *    message.
	 */
	bool ready_to_destroy = ((s_comm->received_close_message) ?
				 (s_comm->n_ctrl_received >= s_comm->n_ctrl_expected) :
				 (s_comm->n_ctrl_received == 0));

	return ready_to_destroy ? COMM_READY_TO_DESTROY : 0;
}


/**
 * Iterate the list of s_comm's that are pending cleanup, make progress
 * on each one, and destroy resources if the close message and required
 * control messages have been received.
 *
 * This function is non-blocking.
 *
 * Note: caller must own the comm_cleanup_list_lock when calling
 * this function
 */
static int send_comm_process_all_finalizing(
		bool block_for_close, std::chrono::steady_clock::time_point deadline)
{
	int ret = 0;

	for (auto it = s_comm_cleanup_list->begin(); it != s_comm_cleanup_list->end();) {

		nccl_net_ofi_rdma_send_comm *s_comm = *it;

		if (block_for_close && std::chrono::steady_clock::now() >= deadline) {
			break;
		}

		ret = progress_closing_send_comm(s_comm, block_for_close, deadline);
		if (ret < 0) {
			goto exit;
		}

		if (ret == COMM_READY_TO_DESTROY) {
			it = s_comm_cleanup_list->erase(it);

			ret = send_comm_destroy(s_comm);
			if (ret != 0) {
				goto exit;
			}
		} else {
			++it;
		}

	}

exit:
	return ret;
}

/**
 * Abort endpoints whose close handshake did not complete by the deadline and
 * drain their communicators from the cleanup lists.
 *
 * Caller must own comm_cleanup_list_lock and must not hold any endpoint lock.
 */
static int abort_and_drain_close_comms(void)
{
	NCCL_OFI_WARN("Timed out waiting for RDMA close handshake; "
		      "aborting pending endpoints and draining cleanup");

	std::vector<nccl_net_ofi_rdma_ep_t *> endpoints;
	for (auto *s_comm : *s_comm_cleanup_list) {
		auto *ep = static_cast<nccl_net_ofi_rdma_ep_t *>(s_comm->ep.get());
		if (ep != nullptr &&
		    std::find(endpoints.begin(), endpoints.end(), ep) == endpoints.end()) {
			endpoints.push_back(ep);
		}
	}
	for (auto *r_comm : *r_comm_cleanup_list) {
		auto *ep = static_cast<nccl_net_ofi_rdma_ep_t *>(r_comm->ep.get());
		if (ep != nullptr &&
		    std::find(endpoints.begin(), endpoints.end(), ep) == endpoints.end()) {
			endpoints.push_back(ep);
		}
	}

	/* rdma_endpoint_abort() takes ep_lock internally. Do not call it while
	 * holding any endpoint lock. */
	for (auto *ep : endpoints) {
		ep->rdma_endpoint_abort();
	}

	/* Aborted endpoints take the existing inactive-endpoint cleanup paths.
	 * Keep draining even if one destroy reports an error, then return the
	 * timeout to the caller. */
	int cleanup_ret = 0;
	while (!s_comm_cleanup_list->empty() || !r_comm_cleanup_list->empty()) {
		size_t before = s_comm_cleanup_list->size() +
			r_comm_cleanup_list->size();
		int ret;

		ret = recv_comm_process_all_finalizing(false, {});
		if (ret != 0) {
			cleanup_ret = ret;
		}
		ret = send_comm_process_all_finalizing(false, {});
		if (ret != 0) {
			cleanup_ret = ret;
		}

		size_t after = s_comm_cleanup_list->size() +
			r_comm_cleanup_list->size();
		if (after == before) {
			NCCL_OFI_WARN("Cleanup made no progress after close timeout");
			break;
		}
	}

	if (cleanup_ret != 0) {
		NCCL_OFI_WARN("Cleanup after close timeout returned %d", cleanup_ret);
	}

	return -ETIMEDOUT;
}

/**
 * To be called on every send or recv comm close. Processes all pending
 * comms, and blocks for completion on the last comm close
 *
 * Note: caller must own the comm_cleanup_list_lock when calling
 * this function
 */
static int comm_close_handler(void)
{
	int ret = 0;
	const bool blocking = (num_open_comms == 0);
	std::chrono::steady_clock::time_point deadline;

	if (blocking) {
		int timeout_ms = ofi_nccl_close_timeout_ms();
		if (OFI_UNLIKELY(timeout_ms <= 0)) {
			NCCL_OFI_WARN("OFI_NCCL_CLOSE_TIMEOUT_MS must be positive; using %d ms",
				      NCCL_OFI_DEFAULT_CLOSE_TIMEOUT_MS);
			timeout_ms = NCCL_OFI_DEFAULT_CLOSE_TIMEOUT_MS;
		}
		deadline = std::chrono::steady_clock::now() +
			   std::chrono::milliseconds(timeout_ms);
	}

	while (!(s_comm_cleanup_list->empty()) ||
	       !(r_comm_cleanup_list->empty())) {

		ret = recv_comm_process_all_finalizing(blocking, deadline);
		if (ret != 0) {
			return ret;
		}

		/* Bound close-time CQ work even when completions are always
		 * available. Check the deadline between communicator types so a
		 * flood cannot postpone the abort and cleanup below. */
		if (blocking && std::chrono::steady_clock::now() >= deadline) {
			return abort_and_drain_close_comms();
		}

		ret = send_comm_process_all_finalizing(blocking, deadline);
		if (ret != 0) {
			return ret;
		}

		/* This function is only blocking on last comm close */
		if (!blocking) {
			break;
		}

		if (s_comm_cleanup_list->empty() &&
		    r_comm_cleanup_list->empty()) {
			break;
		}

		if (std::chrono::steady_clock::now() >= deadline) {
			return abort_and_drain_close_comms();
		}

		/* Avoid a busy spin while waiting for the final close handshake. */
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}

	return ret;
}

void nccl_net_ofi_rdma_ep_t::rdma_endpoint_abort()
{
	nccl_net_ofi_rdma_domain_t *domain_ptr = this->rdma_endpoint_get_domain();
	int dev_id = domain_ptr->get_device()->dev_id;

	std::lock_guard eplock(this->ep_lock);

	this->release_rdma_ep_resources(dev_id);
	this->invalidate();
}

/**
 * Close recv communicator. This function will add the given communicator
 * to the deferred close list. When pending close actions (send_close message
 * and all outstanding control messages) complete, the communicator and
 * underlying resources will be destroyed.
 *
 * This function is blocking when the last open send/recv communicator in the
 * process is closed. Otherwise, it is non-blocking.
 *
 * To directly free the communicator resources, use recv_comm_destroy.
 */
int nccl_net_ofi_rdma_recv_comm::close()
{
	int ret = 0;

	/* If there are still requests in-flight (pending completions) that are not
	 * flush requests that we marked as complete in "test" before getting the completion
	 * event, we need to also close the endpoint and invalidate the domain */
	if (this->num_inflight_reqs > 0 && this->num_inflight_reqs > this->num_pending_flush_comps) {
		NCCL_OFI_WARN("Closing recv_comm %p with inflight requests. Invalidating domain",
			      this);

		auto *endpoint = this->get_ep();
		endpoint->rdma_endpoint_abort();
	}

	this->comm_active = false;

	nccl_net_ofi_mutex_lock(&comm_cleanup_list_lock);

	/* Defer cleanup until we deliver all outstanding control messages
	   and deliver the close message */
	r_comm_cleanup_list->push_back(this);

	assert(num_open_comms > 0);
	num_open_comms--;
	ret = comm_close_handler();

	nccl_net_ofi_mutex_unlock(&comm_cleanup_list_lock);

	return ret;
}

static int rdma_comm_alloc_flush_req(nccl_net_ofi_rdma_recv_comm *r_comm,
					void *buff,
					nccl_net_ofi_rdma_mr_handle_t *buff_mr_handle,
					nccl_net_ofi_rdma_req **ret_req)
{
	nccl_net_ofi_rdma_ep_t *ep = (nccl_net_ofi_rdma_ep_t *)r_comm->ep.get();
	int dev_id = r_comm->dev_id;
	rdma_req_flush_data_t *flush_data = NULL;
	*ret_req = NULL;

	/* Allocate NCCL OFI request */
	nccl_net_ofi_rdma_req *req = allocate_req(r_comm->nccl_ofi_reqs_fl);
	if (OFI_UNLIKELY(req == NULL)) {
		NCCL_OFI_WARN("Unable to get NCCL OFI request for device %d",
			      dev_id);
		return -ENOMEM;
	}
	req->comm = r_comm;
	req->dev_id = dev_id;
	req->type = NCCL_OFI_RDMA_FLUSH;

	flush_data = get_flush_data(req);
	flush_data->data = buff;
	flush_data->mr_handle = buff_mr_handle;
	flush_data->flush_fl_elem = r_comm->flush_buff_fl->entry_alloc();
	if (OFI_UNLIKELY(flush_data->flush_fl_elem == NULL)) {
		NCCL_OFI_WARN("Unable to get allocate flush buffer for device %d", dev_id);
		return -ENOMEM;
	}

	/* Zero out the flush buffer contents*/
	for (uint16_t rail_id = 0; rail_id < ep->num_rails; rail_id++) {
		uint64_t *val = get_flush_buffer_for_rail(flush_data->flush_fl_elem->ptr, rail_id);
		WRITE_ONCE(*val, 0);
	}

	flush_data->total_num_compls = ep->num_rails;

	*ret_req = req;

	return 0;
}

int nccl_net_ofi_rdma_recv_comm::flush(int n, void **buffers,
                                   	   int *sizes, nccl_net_ofi_mr_handle_t **mhandles,
                                   	   nccl_net_ofi_req **base_req)
{
	int ret = 0;
	int flush_n = 0;
	bool network_busy = false;
	nccl_net_ofi_rdma_ep_t *endpoint = this->get_ep();

	std::lock_guard eplock(endpoint->ep_lock);

	CHECK_ENDPOINT_ACTIVE(endpoint, "flush");

	nccl_net_ofi_rdma_req *req = NULL;
	ssize_t rc = 0;
	nccl_net_ofi_rdma_mr_handle_t **mr_handles = (nccl_net_ofi_rdma_mr_handle_t **)mhandles;

	if (OFI_UNLIKELY(this->num_inflight_reqs == NCCL_OFI_MAX_REQUESTS)) {
		ret = -ENOSPC;
		NCCL_OFI_WARN("Can not support more than %d inflight requests",
			      NCCL_OFI_MAX_REQUESTS);
		goto error;
	}

	/* Process any pending requests */
	network_busy = false;
	rc = endpoint->process_cq_if_pending();
	if (rc == -EAGAIN) {
		/* Network is still busy. */
		network_busy = true;
	} else if (rc != 0) {
		ret = rc;
		goto error;
	}

	if (ofi_nccl_gdr_flush_disable() || support_gdr == GDR_UNSUPPORTED)
		goto exit;

#if HAVE_GPU
	if (cuda_flush) {
		ret = nccl_net_ofi_gpu_flush_gpudirect_rdma_writes();
		if (ret != 0) {
			NCCL_OFI_WARN("Error performing GPU GDR flush");
		}
		goto exit;
	}
#endif

	/*
	 * Find the non-zero request for which we will issue flush.
	 * A single operation can flush all request at once.
	 */
	flush_n = -1;
	for (int recv_n = 0; recv_n < n; recv_n++) {
		if (sizes[recv_n] != 0) {
			flush_n = recv_n;
			break;
		}
	}

	if (flush_n == -1) {
		/*
		 * Flush is an expensive operation. So, don't send fi_read for
		 * 0-sized messages. Since, NCCL issues flush for every irecv(),
		 * we guarantee to sync data to GPU even without it.
		 */
		goto exit;
	}

	ret = rdma_comm_alloc_flush_req(this, buffers[flush_n], mr_handles[flush_n], &req);
	if (OFI_UNLIKELY(ret != 0)) {
		goto error;
	}

	NCCL_OFI_TRACE_FLUSH(req, base_req);

	if (!network_busy) {
		rc = receive_progress(req, true);
		if (OFI_UNLIKELY(rc != 0)) {
			NCCL_OFI_WARN("Call to receive_progress failed: %zu", rc);
			ret = rc;
			goto error;
		}
	} else {
		/* Add to pending reqs queue */
		nccl_net_ofi_mutex_lock(&endpoint->pending_reqs_lock);
		endpoint->pending_reqs_queue.push_back(req);
		nccl_net_ofi_mutex_unlock(&endpoint->pending_reqs_lock);
		ret = 0;
		NCCL_OFI_TRACE_PENDING_INSERT(req);
	}

	(this->num_inflight_reqs)++;

	*base_req = req;

	return ret;

 error:
	if (req)
		req->free(false);
 exit:
	*base_req = NULL;
	return ret;
}

/*
 * @brief	Allocate a RDMA receive communicator with `num_rails' rails using `calloc()'
 *
 * @param	num_rails
 *		The number of rails of the allocated receive communicator
 * @param	num_control_rails
 *		The number of control rails of the allocated receive communicator
 * @return	communicator, on success
 *		NULL, on error
 */
/*
 * @brief	Construct a RDMA receive communicator
 *
 * Allocates a page-aligned control mailbox. All other members are
 * zero-initialized via default member initializers. Rails and
 * control rails are fixed-size arrays sized to MAX_NUM_RAILS.
 */
nccl_net_ofi_rdma_recv_comm::nccl_net_ofi_rdma_recv_comm()
{
	receiver = nullptr;
	num_inflight_reqs = 0;
	num_pending_flush_comps = 0;
	nccl_ofi_reqs_fl = nullptr;
	local_comm_id = 0;
	remote_comm_id = 0;
	next_msg_seq_num = 0;
	msgbuff = nullptr;
	ctrl_buff_fl = nullptr;
	flush_buff_fl = nullptr;
	send_close_req = nullptr;
	n_ctrl_sent = 0;
	n_ctrl_delivered = 0;
	num_rails = 0;
	num_control_rails = 0;
	comm_active = false;
	data_rails = {};
	control_rails = {};
	ctrl_mailbox = nullptr;
	ctrl_mr_handle = nullptr;
	remote_mailbox_addr = 0;
	/* Initialize eager entry pool as free list */
	for (int i = 0; i < NCCL_OFI_CTRL_MAILBOX_SIZE; i++) {
		recv_eager_free.push_back(&recv_eager_pool[i].link);
	}
	has_processed_eager = false;
	last_eager_seq = 0;
	last_eager_offset = 0;
	eager_drain_recv_seq = NCCL_OFI_RDMA_MSG_SEQ_NUM_START;
	last_completed_seq = NCCL_OFI_RDMA_MSG_SEQ_NUM_START - 1;
	remote_mr_key = {};

	const size_t ctrl_mailbox_raw_size = sizeof(nccl_net_ofi_ctrl_msg_t) * NCCL_OFI_CTRL_MAILBOX_SIZE;
	const size_t ctrl_mailbox_size = NCCL_OFI_ROUND_UP(ctrl_mailbox_raw_size, system_page_size);
	ctrl_mailbox = (nccl_net_ofi_ctrl_msg_t *)aligned_alloc(system_page_size, ctrl_mailbox_size);
	if (OFI_UNLIKELY(!ctrl_mailbox)) {
		NCCL_OFI_WARN("Unable to allocate receive communicator control mailbox");
		throw std::runtime_error("Unable to allocate receive communicator control mailbox");
	}
	memset(ctrl_mailbox, 0, ctrl_mailbox_size);
}

static void init_rma_op_req(nccl_net_ofi_rdma_req *req,
			    nccl_net_ofi_comm *comm,
			    void *buff, size_t size,
			    void *desc,
			    uint64_t remote_buff,
			    uint64_t remote_mr_key,
			    uint64_t flags,
			    nccl_net_ofi_rdma_req_type_t req_type)
{
	req->comm = comm;
	req->dev_id = comm->dev_id;
	req->type = req_type;
	req->size = size;

	rdma_req_rma_op_data_t *rma_op_data = req_get_rma_op_data(req, req_type);
	rma_op_data->remote_buff = remote_buff;
	rma_op_data->remote_mr_key = remote_mr_key;
	rma_op_data->xferred_rail_id = 0;
	rma_op_data->buff = buff;
	rma_op_data->buff_len = size;
	rma_op_data->desc = desc;
	rma_op_data->flags = flags;

	/* Set expected number of completions */
	rma_op_data->total_num_compls = 1;
}

static int alloc_rdma_read_req(nccl_net_ofi_rdma_recv_comm *r_comm,
			       nccl_net_ofi_rdma_ep_t *ep,
			       void *buff, size_t size,
			       nccl_net_ofi_rdma_mr_handle_t *buff_mr_handle,
			       uint64_t remote_buff,
			       uint64_t remote_mr_key,
			       nccl_net_ofi_rdma_req **ret_req)
{
	uint64_t flags = 0;
	struct fid_mr *rail_mr_handle = buff_mr_handle->mr_data[0].get();
	void *desc = fi_mr_desc(rail_mr_handle);
	*ret_req = NULL;

	/* Allocate NCCL OFI request */
	nccl_net_ofi_rdma_req *req = allocate_req(r_comm->nccl_ofi_reqs_fl);
	if (OFI_UNLIKELY(req == NULL)) {
		NCCL_OFI_WARN("Unable to get NCCL OFI request for device");
		return -ENOMEM;
	}

	init_rma_op_req(req, r_comm, buff, size, desc, remote_buff,
			remote_mr_key, flags, NCCL_OFI_RDMA_READ);

	*ret_req = req;

	return 0;
}

/**
 * @brief	Read data using RMA. This "interface function" is called, indirectly, from
 *       	the application
 */

int nccl_net_ofi_rdma_recv_comm::read(void* dest, size_t size, void* mhandle,
                    				  uint64_t src, uint64_t mr_key, nccl_net_ofi_req ** base_req)
{
	int ret = 0;
	nccl_net_ofi_rdma_mr_handle_t *mr_handle = (nccl_net_ofi_rdma_mr_handle_t *)mhandle;
	nccl_net_ofi_rdma_req *req = NULL;
	nccl_net_ofi_rdma_ep_t *endpoint = NULL;

	if (this->comm_active == false) {
		NCCL_OFI_WARN("Called iread on inactive communicator");
		*base_req = NULL;
		return -EINVAL;
	}

	/* Support only NCCL_OFI_MAX_REQUESTS inflight requests. */
	if (OFI_UNLIKELY(this->num_inflight_reqs == NCCL_OFI_MAX_REQUESTS)) {
		ret = -EINVAL;
		NCCL_OFI_WARN("Can not support more than %d inflight requests",
			      NCCL_OFI_MAX_REQUESTS);
		*base_req = NULL;
		return ret;
	}

	endpoint = (nccl_net_ofi_rdma_ep_t *)this->ep.get();
	assert(endpoint != NULL);

	std::lock_guard eplock(endpoint->ep_lock);

	CHECK_ENDPOINT_ACTIVE(endpoint, "read");

	ret = endpoint->process_cq_if_pending();
	if (ret == -EAGAIN) {
		/* Network is still busy. Return NULL to NCCL. */
		*base_req = NULL;
		ret = 0;
		goto error;
	} else if (ret != 0) {
		goto error;
	}

	ret = alloc_rdma_read_req(this, endpoint, dest,
				  size, mr_handle, src, mr_key, &req);
	if (OFI_UNLIKELY(ret != 0)) {
		goto error;
	}

	/*
	 * At this point, we've successfully inserted a new request,
	 * so update the num inflight
	 */
	(this->num_inflight_reqs)++;

	NCCL_OFI_TRACE_READ(req, base_req);

	/* Try posting RMA read */

	ret = receive_progress(req, true);
	if (ret != 0) {
		NCCL_OFI_WARN("Failed to issue eager read");
		/* TODO: Remove req from message buffer */
		goto error;
	}

	/* Return request to NCCL */
	*base_req = req;

	goto exit;

 error:
	if (req)
		req->free(false);
	*base_req = NULL;
 exit:
	return ret;
}


nccl_net_ofi_rdma_req::nccl_net_ofi_rdma_req()
{
}


// TODO: Templatize freelist and eliminate this wrapper function. 
/**
 * Freelist callback to initialize new RDMA request type
 */
static int rdma_fl_req_entry_init(void *entry)
{
	// Use placement new to call constructor and initialize vtable
	auto req = new (entry) nccl_net_ofi_rdma_req();
	assert(req);
	zero_nccl_ofi_req(req);

	/* Initialize mutex for request access */
	int ret = nccl_net_ofi_mutex_init(&req->req_lock, NULL);
	if (ret != 0) {
		NCCL_OFI_WARN("Unable to initialize mutex");
		return ret;
	}

	return ret;
}


// TODO: Templatize freelist to eliminate this wrapper function.
/**
 * Freelist callback to finalize RDMA request
 */
static void rdma_fl_req_entry_fini(void *entry)
{
	nccl_net_ofi_rdma_req *req = static_cast<nccl_net_ofi_rdma_req *>(entry);
	assert(req);
	nccl_net_ofi_mutex_destroy(&req->req_lock);
}


/*
 * @brief	Allocate and setup receive communicator object for a peer. This
 * 		prepares plugin to receive messages from the given peer.
 *
 * @param	l_comm
 *		Valid listen communicator object
 * @param	device
 *		rdma device
 * @param	ep
 *		rdma endpoint
 * @param	conn_msg
 *		Connect information received from peer
 *
 * @return	Receive communicator object, on success
 * 		NULL, on error
 */
static nccl_net_ofi_rdma_recv_comm *prepare_recv_comm(nccl_net_ofi_rdma_domain_t *domain,
							nccl_net_ofi_rdma_ep_t *l_comm_ep,
							const nccl_ofi_rdma_connection_info_t *conn_msg)
{
	int ret = 0;

	size_t comm_id = 0;
	nccl_net_ofi_rdma_recv_comm *r_comm = NULL;
	nccl_net_ofi_rdma_ep_t *ep = NULL;
	freelist_regmr_ep_ctx_t *comm_ctx = nullptr;
	nccl_net_ofi_rdma_device_t *device = domain->rdma_domain_get_device();
	int dev_id = device->dev_id;
	int num_rails = l_comm_ep->num_rails;
	int num_control_rails = l_comm_ep->num_control_rails;

	if (num_rails < 1) {
		NCCL_OFI_WARN("Invalid number of rails. Expected at least one rail");
		goto error;
	}
	if (num_control_rails < 1) {
		NCCL_OFI_WARN("Invalid number of control rails. Expected at least one rail");
		goto error;
	}

	/* Build recv_comm */
	r_comm = new nccl_net_ofi_rdma_recv_comm();
	if (OFI_UNLIKELY(!r_comm->ctrl_mailbox)) {
		NCCL_OFI_WARN("Unable to allocate receive comm object for device %d",
			      dev_id);
		delete r_comm;
		r_comm = NULL;
		goto error;
	}

	r_comm->type = NCCL_NET_OFI_RECV_COMM;
	r_comm->dev_id = dev_id;
	r_comm->comm_active = true;

	/* Allocate recv communicator ID */
	comm_id = device->comm_idpool.allocate_id();
	if (OFI_UNLIKELY(comm_id == FI_KEY_NOTAVAIL)) {
		r_comm->local_comm_id = COMM_ID_INVALID;
		ret = -ENOMEM;
		goto error;
	}
	r_comm->local_comm_id = (uint32_t)comm_id;

	/* Validate received comm ID */
	if (OFI_UNLIKELY(conn_msg->comm_id >= device->num_comm_ids)) {
		NCCL_OFI_WARN("Received an invalid communicator ID %" PRIu32 " for device %d",
			      conn_msg->comm_id, dev_id);
		goto error;
	}

	r_comm->remote_comm_id = conn_msg->comm_id;
	r_comm->remote_mailbox_addr = conn_msg->ctrl_addr;

	for (uint16_t rail_id = 0; rail_id < num_rails; rail_id++) {
		r_comm->remote_mr_key[rail_id] = conn_msg->ctrl_mr_key[rail_id];
	}

	nccl_net_ofi_rdma_mr_handle_t *mr_handle;

	ret = domain->reg_internal_mr(r_comm->ctrl_mailbox,
		NCCL_OFI_ROUND_UP(sizeof(nccl_net_ofi_ctrl_msg_t) * NCCL_OFI_CTRL_MAILBOX_SIZE, system_page_size),
		NCCL_PTR_HOST, endpoint_mr ? l_comm_ep : nullptr, &mr_handle);
	if (ret != 0) {
		NCCL_OFI_WARN("Failed to register memory for the control mailbox: %d", ret);
		goto error;
	}

	r_comm->ctrl_mr_handle = mr_handle;
	/* Initialize next_msg_seq_num to NCCL_OFI_RDMA_MSG_SEQ_NUM_START */
	r_comm->next_msg_seq_num = NCCL_OFI_RDMA_MSG_SEQ_NUM_START;

	r_comm->ep = l_comm_ep->shared_from_this();

	ep = (nccl_net_ofi_rdma_ep_t *)r_comm->ep.get();

	/* Allocate array of control communicator rails */
	r_comm->num_control_rails = num_control_rails;

	/* Initialize local and remote endpoint resources for each control rail */
	for (uint16_t rail_id = 0; rail_id != num_control_rails; ++rail_id) {
		nccl_net_ofi_rdma_recv_comm_rail_t *comm_rail = r_comm->get_control_rail(rail_id);
		nccl_net_ofi_rdma_ep_rail_t *rail = ep->rdma_endpoint_get_control_rail(rail_id);
		const nccl_ofi_rdma_ep_name_t *remote_ep_name = &conn_msg->control_ep_names[rail_id];

		comm_rail->local_ep = rail->ofi_ep.get();

		/* Insert remote EP address to AV. Validate the wire length and
		 * reuse the canonical mapping for this rail. */
		ret = rail->av_insert(remote_ep_name->ep_name,
				      remote_ep_name->ep_name_len,
				      &comm_rail->remote_addr);
		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("Unable to insert remote address into address vector "
				      "for device %d. RC: %s",
				      dev_id, fi_strerror(-ret));
			goto error;
		}

		ret = rail->av_insert(rail->local_ep_name, rail->local_ep_name_len,
				      &comm_rail->local_addr);
		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("Unable to insert local address into address vector "
				      "for device %d. RC: %s",
				      dev_id, fi_strerror(-ret));
			goto error;
		}
	}

	/* Allocate array of communicator rails */
	r_comm->num_rails = num_rails;

	/* Initialize local and remote endpoint resources for each rail */
	for (uint16_t rail_id = 0; rail_id != num_rails; ++rail_id) {
		nccl_net_ofi_rdma_recv_comm_rail_t *comm_rail = r_comm->get_data_rail(rail_id);
		nccl_net_ofi_rdma_ep_rail_t *rail = ep->rdma_endpoint_get_rail(rail_id);
		const nccl_ofi_rdma_ep_name_t *remote_ep_name = &conn_msg->ep_names[rail_id];

		comm_rail->local_ep = rail->ofi_ep.get();

		/* Insert remote EP address to AV. Validate the wire length and
		 * reuse the canonical mapping for this rail. */
		ret = rail->av_insert(remote_ep_name->ep_name,
				      remote_ep_name->ep_name_len,
				      &comm_rail->remote_addr);
		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("Unable to insert remote address into address vector "
				      "for device %d. RC: %s",
				      dev_id, fi_strerror(-ret));
			goto error;
		}

		ret = rail->av_insert(rail->local_ep_name, rail->local_ep_name_len,
				      &comm_rail->local_addr);
		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("Unable to insert local address into address vector "
				      "for device %d. RC: %s",
				      dev_id, fi_strerror(-ret));
			goto error;
		}
	}

	/* Allocate request freelist */
	/* Maximum freelist entries is 11*NCCL_OFI_MAX_REQUESTS because each receive request
	   can have associated reqs for send_ctrl, recv_segms, and 8 eager_copy */
	r_comm->nccl_ofi_reqs_fl = new nccl_ofi_freelist(sizeof(nccl_net_ofi_rdma_req), 16, 16,
							 11 * NCCL_OFI_MAX_REQUESTS,
							 rdma_fl_req_entry_init, rdma_fl_req_entry_fini,
							 "Recv Communicator Requests",
							 true);

	/* Allocate message buffer with initial sequence number NCCL_OFI_RDMA_MSG_SEQ_NUM_START */
	try {
		r_comm->msgbuff = new nccl_ofi_msgbuff(NCCL_OFI_RDMA_MSGBUFF_SIZE, NCCL_OFI_RDMA_SEQ_BITS,
						       NCCL_OFI_RDMA_MSG_SEQ_NUM_START);
	} catch (const std::exception &e) {
		NCCL_OFI_WARN("Failed to allocate and initialize message buffer: %s", e.what());
		goto error;
	}

	/* Allocate a freelist registration context for ctrl_buff_fl and flush_buff_fl.
	 * In FI_MR_ENDPOINT mode the ep pointer is set so that each registered MR is
	 * bound and enabled against this endpoint.  In non-endpoint-MR mode ep is nullptr
	 * so the bind/enable step is skipped.
	 * Must outlive both freelists; freed in recv_comm_destroy(). */
	comm_ctx = new freelist_regmr_ep_ctx_t{domain, endpoint_mr ? ep : nullptr};
	r_comm->comm_buff_regmr_ctx = comm_ctx;

	r_comm->ctrl_buff_fl = new nccl_ofi_freelist(sizeof(nccl_net_ofi_rdma_close_msg_t),
						     8, 8, NCCL_OFI_MAX_REQUESTS, NULL, NULL,
						     freelist_regmr_ep_ctx_t::regmr_fn,
						     freelist_regmr_ep_ctx_t::deregmr_fn, comm_ctx, 1,
						     "Ctrl Buffer",
						     true);

	/* Allocate flush buffer freelist */
	r_comm->flush_buff_fl = new nccl_ofi_freelist(NCCL_OFI_DEFAULT_CPU_CACHE_LINE_SIZE * MAX_NUM_RAILS,
						      8, 8, NCCL_OFI_MAX_REQUESTS, NULL, NULL,
						      freelist_regmr_ep_ctx_t::regmr_fn,
						      freelist_regmr_ep_ctx_t::deregmr_fn, comm_ctx,
						      NCCL_OFI_DEFAULT_CPU_CACHE_LINE_SIZE,
						      "Flush Buffer", true);

#if HAVE_NVTX_TRACING
	if (ofi_nccl_nvtx_trace_dimension() == NVTX_TRACE_DIMENSION::PER_COMM) {
		for (int i = 0; i < NCCL_OFI_N_NVTX_DOMAIN_PER_COMM; ++i)
		{
			/* Create nvtx domain */
			char name[64];
			snprintf(name, 64, "aws-ofi-nccl r_comm %p_%d", r_comm, i);
			r_comm->nvtx_domain[i] = nvtxDomainCreateA(name);
		}
	}
#endif

	/* Publish the communicator only after all failure-prone setup is complete,
	 * so an error cannot leave a dangling device-table entry. */
	device->rdma_device_set_comm(r_comm->local_comm_id, r_comm);
	return r_comm;

 error:

	if (r_comm) {
		/* Clear any published device-table entry before freeing the
		 * communicator so a later ID-targeted packet cannot resolve it. */
		if (COMM_ID_INVALID != r_comm->local_comm_id &&
		    device->rdma_device_get_comm(r_comm->local_comm_id) == r_comm) {
			device->rdma_device_set_comm(r_comm->local_comm_id, NULL);
		}
		/* Release resources that may have been acquired before the failure,
		 * including the control-mailbox MR registered above. */
		if (r_comm->ctrl_mr_handle) {
			domain->dereg_mr(r_comm->ctrl_mr_handle);
			r_comm->ctrl_mr_handle = nullptr;
		}
		delete r_comm->ctrl_buff_fl;
		delete r_comm->flush_buff_fl;
		delete r_comm->comm_buff_regmr_ctx;
		if (r_comm->nccl_ofi_reqs_fl)
			delete r_comm->nccl_ofi_reqs_fl;
		if (r_comm->msgbuff)
			delete r_comm->msgbuff;
		if (COMM_ID_INVALID != r_comm->local_comm_id) {
			device->comm_idpool.free_id(r_comm->local_comm_id);
		}
		delete r_comm;
	}

	return NULL;
}


void nccl_net_ofi_rdma_ep_t::prepare_conn_resp(nccl_net_ofi_rdma_recv_comm *r_comm,
					       int dev_id,
					       nccl_ofi_rdma_connection_info_t *conn_resp)
{
	nccl_ofi_rdma_ep_name_t *rdma_ep_name;
	nccl_net_ofi_rdma_ep_rail_t *ep_rail;

	assert(num_rails <= MAX_NUM_RAILS);
	assert(num_control_rails <= MAX_NUM_RAILS);

	/* Set r_comm's (local) comm ID to be sent back to remote */
	conn_resp->comm_id = r_comm->local_comm_id;

	/* Set number of rails to be sent back to remote for verification */
	conn_resp->num_rails = this->num_rails;
	conn_resp->num_control_rails = this->num_control_rails;

	/* Set libfabric endpoint names for each rail */
	for (uint16_t rail_id = 0; rail_id != this->num_rails; ++rail_id) {
		rdma_ep_name = &conn_resp->ep_names[rail_id];
		ep_rail = this->rdma_endpoint_get_rail(rail_id);

		assert(sizeof(rdma_ep_name->ep_name) == sizeof(ep_rail->local_ep_name));
		memcpy(rdma_ep_name->ep_name, ep_rail->local_ep_name,
		       ep_rail->local_ep_name_len);
		rdma_ep_name->ep_name_len = ep_rail->local_ep_name_len;
	}

	/* Set libfabric endpoint names for each control rail */
	for (uint16_t rail_id = 0; rail_id != this->num_control_rails; ++rail_id) {
		rdma_ep_name = &conn_resp->control_ep_names[rail_id];
		ep_rail = this->rdma_endpoint_get_control_rail(rail_id);

		assert(sizeof(rdma_ep_name->ep_name) == sizeof(ep_rail->local_ep_name));
		memcpy(rdma_ep_name->ep_name, ep_rail->local_ep_name,
		       ep_rail->local_ep_name_len);
		rdma_ep_name->ep_name_len = ep_rail->local_ep_name_len;
	}
}


/*
 * @brief	Close receive communicator if listen request is not pending
 *		Assumed to hold domain lock
 */
static int close_listen_recv_comm(nccl_net_ofi_rdma_listen_comm *l_comm)
{
	if (!l_comm) {
		return 0;
	}

	if (l_comm->r_comm && recv_comm_destroy(l_comm->r_comm)) {
		return -EINVAL;
	}
	l_comm->r_comm = NULL;

	return 0;
}


static int accept_wait_for_connection(nccl_net_ofi_rdma_domain_t *domain,
				      nccl_net_ofi_rdma_listen_comm *l_comm,
				      nccl_net_ofi_rdma_recv_comm **r_comm_ptr)
{
	int dev_id = l_comm->dev_id;

	/* Retrieve and validate endpoint */
	nccl_net_ofi_rdma_ep_t *l_comm_ep = (nccl_net_ofi_rdma_ep_t *)l_comm->ep.get();
	assert(l_comm_ep != NULL);
	nccl_net_ofi_rdma_ep_t *ep = NULL;

	nccl_net_ofi_rdma_recv_comm *r_comm = nullptr;

	/* Progress NCCL OFI engine so that connection is accepted */
	int ret = l_comm_ep->ofi_process_cq();
	if (OFI_UNLIKELY(ret < 0)) {
		return ret;
	}
	ret = 0;

	/* Check if a connect message is received */
	nccl_ofi_cm_receiver *receiver = l_comm->listener->accept();

	/* Wait until connect message is received */
	if (receiver == nullptr) {
		return 0;
	}

	auto data_pair = receiver->get_conn_msg_data();
	assert(data_pair.second == sizeof(nccl_ofi_rdma_connection_info_t));
	auto *conn_msg = static_cast<const nccl_ofi_rdma_connection_info_t *>
			 (data_pair.first);

	/* Number of remote rails and number of local rails match */
	if (conn_msg->num_rails != l_comm_ep->num_rails) {
		NCCL_OFI_WARN("Unexpected number of remote rails for dev %d. Expected %i but got %i",
				dev_id, l_comm_ep->num_rails,
				conn_msg->num_rails);
		ret = -EINVAL;
		goto exit;
	}

	/* Number of remote control rails and number of local control rails match */
	if (conn_msg->num_control_rails != l_comm_ep->num_control_rails) {
		NCCL_OFI_WARN("Unexpected number of remote control rails for dev %d. Expected %i but got %i",
				dev_id, l_comm_ep->num_control_rails,
				conn_msg->num_control_rails);
		ret = -EINVAL;
		goto exit;
	}

	/* Prepare receive communicator object for the received peer connection */
	r_comm = prepare_recv_comm(domain, l_comm_ep, conn_msg);
	if (OFI_UNLIKELY(r_comm == NULL)) {
		ret = -EINVAL;
		goto exit;
	}

	r_comm->receiver = receiver;
	receiver = nullptr;
	l_comm->r_comm = r_comm;

	ep = reinterpret_cast<nccl_net_ofi_rdma_ep_t *>(r_comm->ep.get());
	assert(ep != NULL);

	/*
	 * The libfabric resources maintained by the endpoint
	 * structure is passed from l_comm to r_comm so they can
	 * then be used by nccl_net_ofi_irecv. We want to make
	 * sure those resources are not freed up when we call
	 * nccl_net_ofi_closeListen so we maintain an additional
	 * refcnt and free it up when nccl_net_ofi_closeRecv is
	 * called.
	 */

	r_comm->ep = l_comm->ep;

	/* Initialize connect response message */
	nccl_ofi_rdma_connection_info_t conn_resp_msg;
	ep->prepare_conn_resp(r_comm, dev_id, &conn_resp_msg);

	r_comm->receiver->set_conn_resp_msg_data(&conn_resp_msg, sizeof(conn_resp_msg));

	*r_comm_ptr = r_comm;
	return ret;

exit:
	if (receiver) {
		delete receiver;
	}
	*r_comm_ptr = nullptr;
	return ret;
}


int nccl_net_ofi_rdma_listen_comm::accept(nccl_net_ofi_recv_comm **recv_comm)
{
	int ret = 0;

	/* Retrieve and validate endpoint */
	nccl_net_ofi_rdma_ep_t *l_comm_ep = (nccl_net_ofi_rdma_ep_t *)this->ep.get();
	assert(l_comm_ep != NULL);

	nccl_net_ofi_rdma_ep_t *endpoint = l_comm_ep;
	if (this->r_comm) {
		endpoint = (nccl_net_ofi_rdma_ep_t *)this->r_comm->ep.get();
		assert(endpoint != NULL);
	}

	/* Retrieve and validate device */
	nccl_net_ofi_rdma_domain_t *domain = l_comm_ep->rdma_endpoint_get_domain();
	assert(domain != NULL);

	std::lock_guard eplock(endpoint->ep_lock);

	CHECK_ENDPOINT_ACTIVE(endpoint, "accept");

	/* Set return receive communicator to NULL until accept finalizes */
	*recv_comm = NULL;

	/*
	 * Take appropriate actions based on connection stage of communicator.
	 *
	 * Once we have completed the actions for a particular stage, we proceed
	 * to the next one until failure. This is to ensure we make maximum
	 * progress in a single function invocation.
	 */
	switch (this->stage) {
	case COMM_CREATE_START:

		this->stage = COMM_CONN_REQ_PENDING;

		[[fallthrough]];
	case COMM_CONN_REQ_PENDING:
		/* COMM_CONN_REQ_PENDING: Wait until connect message has been
		 * received. Then, prepare for sending connect accept message,
		 * i.e., create receive communicator and reset the previously
		 * used request. */

		assert(this->r_comm == nullptr);

		ret = accept_wait_for_connection(domain, this, &this->r_comm);
		if (ret != 0) {
			goto exit;
		} else if (this->r_comm == nullptr) {
			/* Not ready yet */
			return 0;
		}

		endpoint = (nccl_net_ofi_rdma_ep_t *)this->r_comm->ep.get();
		assert(endpoint != NULL);

		this->stage = COMM_CONN_RESP_REQ_PENDING;

		[[fallthrough]];
	case COMM_CONN_RESP_REQ_PENDING:
		/* COMM_CONN_RESP_REQ_PENDING: Wait until connect
		 * response message has been delivered. Afterwards,
		 * cleanup and return receive communicator. */

		/* Progress our engine to get completions */
		ret = endpoint->ofi_process_cq();
		if (OFI_UNLIKELY(ret < 0)) {
			goto exit;
		}

		ret = this->r_comm->receiver->test_ready();
		if (ret < 0) {
			/* Error case */
			goto exit;
		}

		/* Wait until connect response message is delivered */
		if (ret == CM_CONN_INCOMPLETE) {
			return 0;
		}

		/* If we make it here, receiver is ready. */
		ret = 0;

		/* Free the receiver object */
		delete this->r_comm->receiver;
		this->r_comm->receiver = nullptr;

		*recv_comm = this->r_comm;

		/* NULL pointer to recv communicator stored in listen
		 * communicator's state to avoid that `close_listen_recv_comm'
		 * deallocates the receive communicator */
		this->r_comm = NULL;

		this->stage = COMM_CONNECTED;

		break;

	case COMM_CONNECTED:
	default:
		NCCL_OFI_WARN("Invalid state of receive communicator object: %d",
			      this->stage);
		ret = -EINVAL;
	}

	nccl_net_ofi_mutex_lock(&comm_cleanup_list_lock);
	++num_open_comms;
	nccl_net_ofi_mutex_unlock(&comm_cleanup_list_lock);

	/* Reset stage for the next accept() */
	this->stage = { };

 exit:;
	/* Close receive communicator in case listen operation failed
	 * close_listen_recv_comm will take the ep lock in case of an error,
	 * so unlock it here .
	 */
	int close_ret = close_listen_recv_comm(this);
	if (close_ret) {
		NCCL_OFI_WARN("Failed to close listen communicator");
	}
	return ret ? ret : close_ret;
}

int nccl_net_ofi_rdma_listen_comm::close()
{
	int ret = 0;

	/* Validate endpoint */
	assert(this->ep != NULL);

	if (this->r_comm) {
		ret = recv_comm_destroy(this->r_comm);
		if (ret != 0) {
			NCCL_OFI_WARN("Unable to close receive communicator stored in listen communicator. Leaking memory.");
			return ret;
		}
	}

	delete this->listener;
	this->listener = nullptr;

	delete this;

	return ret;
}


int nccl_net_ofi_rdma_ep_t::listen(nccl_net_ofi_conn_handle_t *handle,
				   nccl_net_ofi_listen_comm **listen_comm)
{
	int ret = 0;
	nccl_net_ofi_rdma_listen_comm *l_comm = nullptr;

	nccl_net_ofi_rdma_domain_t *domain_ptr = this->rdma_endpoint_get_domain();

	/* Retrieve and validate device */
	nccl_net_ofi_rdma_device_t *device = domain_ptr->rdma_domain_get_device();
	assert(device != nullptr);

	int dev_id = device->dev_id;

	std::lock_guard lock(this->ep_lock);

	CHECK_ENDPOINT_ACTIVE(this, "listen");

	ret = this->post_rx_buffs();
	if (ret != 0) {
		NCCL_OFI_WARN("Error posting rx buffers: %d", ret);
		return ret;
	}

	/* Build listen_comm */
	l_comm = new nccl_net_ofi_rdma_listen_comm();
	if (OFI_UNLIKELY(l_comm == nullptr)) {
		NCCL_OFI_WARN("Couldn't allocate listen_comm for dev %d", dev_id);
		ret = -ENOMEM;
		return ret;
	}

	/* Initialize listen communicator */
	l_comm->type = NCCL_NET_OFI_LISTEN_COMM;
	l_comm->ep = shared_from_this();
	l_comm->dev_id = dev_id;

	/* Create CM listener */
	l_comm->listener = this->cm->listen();

	*handle = l_comm->listener->get_handle();

	*listen_comm = l_comm;

	return ret;
}

int nccl_net_ofi_rdma_send_comm::deregMr(nccl_net_ofi_mr_handle_t *mhandle)
{
    /* Retrieve and validate endpoint */
    nccl_net_ofi_rdma_ep_t *endpoint = (nccl_net_ofi_rdma_ep_t *)this->ep.get();
	assert(endpoint != NULL);

	nccl_net_ofi_rdma_domain_t *domain = endpoint->rdma_endpoint_get_domain();
	assert(domain != NULL);

	nccl_net_ofi_rdma_mr_handle_t *mr_handle =
		(nccl_net_ofi_rdma_mr_handle_t *)mhandle;
	return domain->dereg_mr(mr_handle);
}

static int alloc_rdma_write_req(nccl_net_ofi_rdma_send_comm *s_comm,
				nccl_net_ofi_rdma_ep_t *ep,
				void *buff, size_t size,
				void *desc,
				uint64_t remote_buff,
				uint64_t remote_mr_key,
				uint64_t flags,
				nccl_net_ofi_rdma_req **ret_req)
{
	*ret_req = NULL;

	/* Allocate NCCL OFI request */
	nccl_net_ofi_rdma_req *req = allocate_req(s_comm->nccl_ofi_reqs_fl);
	if (OFI_UNLIKELY(req == NULL)) {
		NCCL_OFI_WARN("Unable to get NCCL OFI request for device");
		return -ENOMEM;
	}
	init_rma_op_req(req, s_comm, buff, size, desc, remote_buff,
			remote_mr_key, flags, NCCL_OFI_RDMA_WRITE);

	*ret_req = req;

	return 0;
}

static int alloc_rdma_send_req(nccl_net_ofi_rdma_send_comm *s_comm,
					uint16_t msg_seq_num,
					void *buff, size_t size,
					nccl_net_ofi_rdma_mr_handle_t *buff_mr_handle,
					bool eager, int tag,
					nccl_net_ofi_rdma_req **ret_req)
{
	nccl_net_ofi_rdma_ep_t *ep = (nccl_net_ofi_rdma_ep_t *)s_comm->ep.get();
	nccl_net_ofi_rdma_device_t *device = ep->rdma_endpoint_get_device();
	nccl_net_ofi_scheduler *scheduler = ep->scheduler;
	*ret_req = NULL;

	/* Allocate NCCL OFI request */
	nccl_net_ofi_rdma_req *req = allocate_req(s_comm->nccl_ofi_reqs_fl);
	if (OFI_UNLIKELY(req == NULL)) {
		NCCL_OFI_WARN("Unable to get NCCL OFI request for device");
		return -ENOMEM;
	}
	req->comm = s_comm;
	req->dev_id = s_comm->dev_id;
	req->type = NCCL_OFI_RDMA_SEND;
	req->msg_seq_num = msg_seq_num;
	req->size = size;

	rdma_req_send_data_t *send_data = get_send_data(req);
	send_data->xferred_rail_id = 0;
	send_data->buff = buff;
	send_data->buff_len = size;
	send_data->buff_mr_handle = buff_mr_handle;
	send_data->tag = tag;
	send_data->no_target_completion = false;

	/* If this is not an eager send, the schedule is created after knowing the
	   remote length received in the control message.
	 */
	if (eager) {
		send_data->schedule = scheduler->get_schedule(size, device->num_rails);
		if (OFI_UNLIKELY(send_data->schedule == NULL)) {
			return -EINVAL;
		}

		/* Set expected number of completions. Since this is an eager send, the ctrl msg
		   has not arrived, so we expect one extra completion for the ctrl msg recv. */
		send_data->total_num_compls = send_data->schedule->num_xfer_infos + 1;
		send_data->wdata = GET_RDMA_WRITE_IMM_DATA(s_comm->remote_comm_id, req->msg_seq_num,
								send_data->recv_idx, send_data->schedule->num_xfer_infos);
	}

	send_data->eager = eager;
	assert((!eager) || (send_data->schedule->num_xfer_infos == 1));

	*ret_req = req;

	return 0;
}

static int post_rma_write(nccl_net_ofi_rdma_req *req)
{
	nccl_net_ofi_rdma_send_comm *s_comm = (nccl_net_ofi_rdma_send_comm *)req->comm;
	uint16_t rail_id = 0;
	nccl_net_ofi_rdma_send_comm_rail_t *comm_rail = s_comm->get_data_rail(rail_id);
	rdma_req_rma_op_data_t *rma_op_data = req_get_rma_op_data(req, NCCL_OFI_RDMA_WRITE);
	ssize_t rc;

	struct iovec iov;
	struct fi_msg_rma msg;
	struct fi_rma_iov rma_iov;

	/* Set up the iovec */
	iov.iov_base = rma_op_data->buff;
	iov.iov_len = rma_op_data->buff_len;

	/* Set up the rma_iov */
	rma_iov.addr = rma_op_data->remote_buff;
	rma_iov.len = rma_op_data->buff_len;
	rma_iov.key = rma_op_data->remote_mr_key;

	/* Initialize the message */
	msg.msg_iov = &iov;
	msg.desc = &rma_op_data->desc;
	msg.iov_count = 1;
	msg.addr = comm_rail->remote_addr;
	msg.rma_iov = &rma_iov;
	msg.rma_iov_count = 1;
	msg.context = rdma_req_get_ofi_context(req, rail_id);
	msg.data = 0;

	/* Post the message using fi_writemsg with FI_INJECT */
	rc = fi_writemsg(comm_rail->local_ep, &msg, rma_op_data->flags);

	if ((rc != 0) && (rc != -FI_EAGAIN)) {
		NCCL_OFI_WARN("fi_write_inline failed; RC: %zd, Error: %s",
			      rc, fi_strerror(-rc));
	}

	return rc;
}

static int post_rdma_write(nccl_net_ofi_rdma_req *req,
			   nccl_net_ofi_rdma_send_comm_rail_t *comm_rail,
			   nccl_net_ofi_xfer_info_t *xfer_info,
			   bool no_target_completion)
{
	rdma_req_send_data_t *send_data = get_send_data(req);
	assert(xfer_info->rail_id < send_data->buff_mr_handle->num_rails);
	uint16_t rail_id = xfer_info->rail_id;
	struct fid_mr *rail_mr_handle = send_data->buff_mr_handle->mr_data[rail_id].get();
	void *desc = fi_mr_desc(rail_mr_handle);

	ssize_t rc;

	/* Post RDMA write using offset from base address */
	if (no_target_completion) {
		rc = fi_write(comm_rail->local_ep, (void*)((uintptr_t)send_data->buff + xfer_info->offset),
					xfer_info->msg_size, desc,
					comm_rail->remote_addr,
					send_data->remote_buff_offset + xfer_info->offset,
					send_data->remote_mr_key[rail_id], rdma_req_get_ofi_context(req, rail_id));
	} else {
		rc = fi_writedata(comm_rail->local_ep, (void*)((uintptr_t)send_data->buff + xfer_info->offset),
					xfer_info->msg_size, desc, send_data->wdata,
					comm_rail->remote_addr,
					send_data->remote_buff_offset + xfer_info->offset,
					send_data->remote_mr_key[rail_id], rdma_req_get_ofi_context(req, rail_id));
	}
	if ((rc != 0) && (rc != -FI_EAGAIN)) {
		NCCL_OFI_WARN("%s failed; RC: %zd, Error: %s",
			      no_target_completion ? "fi_write" : "fi_writedata",
			      rc, fi_strerror(-rc));
	} else if (rc == 0) {
		NCCL_OFI_TRACE_SEND_WRITE_SEG_START(req->dev_id, rail_id, xfer_info->msg_size, req->comm, req->msg_seq_num, req);
	}

	return rc;
}

static int post_rdma_eager_send(nccl_net_ofi_rdma_req *req,
				nccl_net_ofi_rdma_send_comm_rail_t *comm_rail,
				nccl_net_ofi_xfer_info_t *xfer_info)
{
	nccl_net_ofi_rdma_send_comm *s_comm = (nccl_net_ofi_rdma_send_comm *)req->comm;
	rdma_req_send_data_t *send_data = get_send_data(req);
	assert(xfer_info->rail_id < send_data->buff_mr_handle->num_rails);
	uint16_t rail_id = xfer_info->rail_id;
	struct fid_mr *rail_mr_handle = send_data->buff_mr_handle->mr_data[rail_id].get();

	/* Allocate eager header from freelist */
	nccl_ofi_freelist::fl_entry *hdr_fl_entry = s_comm->eager_hdr_fl->entry_alloc();
	if (OFI_UNLIKELY(!hdr_fl_entry)) {
		NCCL_OFI_WARN("No free eager header buffers");
		return -ENOMEM;
	}
	nccl_ofi_eager_msg_header_t *hdr = (nccl_ofi_eager_msg_header_t *)hdr_fl_entry->ptr;
	send_data->eager_hdr_fl_entry = hdr_fl_entry;
	hdr->eager_offset = send_data->eager_offset;
	hdr->tag = send_data->tag;
	hdr->prev_batch_count = send_data->prev_batch_count;
	hdr->eager_seq = send_data->eager_seq;

	/* Build 2-iovec message: [header][payload] */
	struct iovec iov[2];
	void *desc_arr[2];

	iov[0].iov_base = hdr;
	iov[0].iov_len = NCCL_OFI_EAGER_HEADER_SIZE;
	freelist_regmr_fn_handle_t *hdr_mr_fl = (freelist_regmr_fn_handle_t *)hdr_fl_entry->mr_handle;
	desc_arr[0] = fi_mr_desc(hdr_mr_fl->mr_handle->mr_data[rail_id].get());

	iov[1].iov_base = (void*)(((uintptr_t)send_data->buff) + xfer_info->offset);
	iov[1].iov_len = xfer_info->msg_size;
	desc_arr[1] = fi_mr_desc(rail_mr_handle);

	struct fi_msg msg = {};
	msg.msg_iov = iov;
	msg.desc = desc_arr;
	msg.iov_count = 2;
	msg.addr = comm_rail->remote_addr;
	msg.context = rdma_req_get_ofi_context(req, rail_id);
	msg.data = send_data->wdata;

	ssize_t rc = fi_sendmsg(comm_rail->local_ep, &msg, FI_REMOTE_CQ_DATA);

	if ((rc != 0) && (rc != -FI_EAGAIN)) {
		NCCL_OFI_WARN("fi_sendmsg (eager) failed; RC: %zd, Error: %s", rc, fi_strerror(-rc));
	} else if (rc == 0) {
		NCCL_OFI_TRACE_EAGER_SEND_START(req->dev_id, rail_id, xfer_info->msg_size, req->comm, req->msg_seq_num, req);
	}

	return rc;
}

static int post_rx_buffer(nccl_net_ofi_rdma_req *req,
			      nccl_net_ofi_rdma_ep_rail_t *ep_rail,
			      bool set_fi_more)
{
	rdma_req_rx_buff_data_t *rx_buff_data = get_rx_buff_data(req);
	nccl_ofi_freelist::fl_entry *rx_buff_fl_elem = rx_buff_data->rx_buff_fl_elem;
	freelist_regmr_fn_handle_t *fl_mr_handle =
		(freelist_regmr_fn_handle_t *)rx_buff_fl_elem->mr_handle;
	nccl_net_ofi_rdma_mr_handle_t *mr_h = fl_mr_handle->mr_handle;
	uint16_t rid = rx_buff_data->rail->rail_id;
	struct fid_mr *raw_mr = ep_rail->is_ctrl
		? mr_h->mr_ctrl[rid]
		: mr_h->mr_data[rid].get();
	void *desc = fi_mr_desc(raw_mr);
	struct iovec iov;
	struct fi_msg msg;
	uint64_t flags = 0;

	if (set_fi_more) {
		flags |= FI_MORE;
	}

	/* Reset memcheck guards of rx buffer freelist entry to
	 * accessible but undefined to cover cases where the buffer
	 * gets re-posted */
	nccl_net_ofi_rdma_ep_t *ep = rx_buff_data->ep;
	assert(req->type != NCCL_OFI_RDMA_EAGER_RX_BUFF || ep->eager_rx_buff_size > 0);

	nccl_ofi_freelist *fl = (req->type == NCCL_OFI_RDMA_EAGER_RX_BUFF ?
		ep->eager_rx_buff_fl : ep->ctrl_rx_buff_fl);
	fl->entry_set_undefined(rx_buff_fl_elem->ptr);

	iov.iov_base = rx_buff_fl_elem->ptr;
	iov.iov_len = rx_buff_data->buff_len;

	msg.msg_iov = &iov;
	msg.desc = &desc;
	msg.iov_count = 1;
	msg.addr = FI_ADDR_UNSPEC;
	msg.context = rdma_req_get_ofi_context(req, ep_rail->rail_id);

	req->state = NCCL_OFI_RDMA_REQ_CREATED;
	ssize_t rc = fi_recvmsg(ep_rail->ofi_ep.get(), &msg, flags);
	if ((rc != 0) && (rc != -FI_EAGAIN)) {
		NCCL_OFI_WARN("Error posting rx buffer. RC: %zd, Error: %s",
			      rc, fi_strerror(-rc));
	}

	return rc;
}

/*
 * @brief	This function helps progress the send request by submitting it
 *		to the network. This can be invoked when submitting a new request
 *		or processing pending requests list.
 *
 * @return	0, if successfully sent
 *              -EINVAL   Invalid request
 * 		-FI_EAGAIN, if need to retry the xfer
 * 		-1, error
 */
static int send_progress(nccl_net_ofi_rdma_req *req)
{
	ssize_t ret = 0;;
	nccl_net_ofi_rdma_send_comm *s_comm = (nccl_net_ofi_rdma_send_comm *)req->comm;

	assert(req != NULL);

	if (req->type == NCCL_OFI_RDMA_SEND) { // Post RDMA write
		rdma_req_send_data_t *send_data = get_send_data(req);

		// Get Schedule
		nccl_net_ofi_schedule_t *schedule = send_data->schedule;
		if (OFI_UNLIKELY(schedule == NULL)) {
			NCCL_OFI_WARN("Schedule for req %p is NULL", req);
			return -ENOTSUP;;
		}

		assert(!(send_data->eager) || schedule->num_xfer_infos == 1);

		nccl_net_ofi_xfer_info_t *xfers = schedule->rail_xfer_infos;

		if (send_data->eager) {
			/* Get xfer information from the schedule */
			nccl_net_ofi_xfer_info_t *xfer_info = &xfers[0];

			/* Get communicator rail information to xfer the req */
			nccl_net_ofi_rdma_send_comm_rail_t *comm_rail =
				s_comm->get_data_rail(xfer_info->rail_id);

			ret = post_rdma_eager_send(req, comm_rail, xfer_info);
		} else {
			for (uint16_t rail_it = send_data->xferred_rail_id; rail_it < schedule->num_xfer_infos; rail_it++) {
				/* Get xfer information from the schedule */
				nccl_net_ofi_xfer_info_t *xfer_info = &xfers[rail_it];
				/* Get communicator rail information to xfer the req */
				nccl_net_ofi_rdma_send_comm_rail_t *comm_rail =
					s_comm->get_data_rail(xfer_info->rail_id);

				ret = post_rdma_write(req, comm_rail, xfer_info, send_data->no_target_completion);

				if (ret == 0) // Successfully sent the xfer with this rail
					send_data->xferred_rail_id++;
				else
					break;
			}
		}
	} else if (req->type == NCCL_OFI_RDMA_WRITE) { // Post RMA write
		ret = post_rma_write(req);
		if (ret == 0) {
			rdma_req_rma_op_data_t *rma_op_data = req_get_rma_op_data(req, NCCL_OFI_RDMA_WRITE);
			// Successfully sent the xfer with this rail
			rma_op_data->xferred_rail_id++;
		}
	} else if (req->type == NCCL_OFI_RDMA_CTRL_RX_BUFF ||
		   req->type == NCCL_OFI_RDMA_EAGER_RX_BUFF) { // Post rx Buffer
		rdma_req_rx_buff_data_t *rx_buff_data = get_rx_buff_data(req);
		/* Get ep rail information to xfer the req */
		assert(rx_buff_data->rail != NULL);

		ret = post_rx_buffer(req, rx_buff_data->rail, false);
	} else {
		NCCL_OFI_WARN("Unexpected request type. Request type: %d", req->type);
		ret = -EINVAL;
	}

	return ret;
}

static ssize_t send_ctrl_post(nccl_net_ofi_rdma_recv_comm *r_comm,
			  nccl_ofi_freelist::fl_entry *ctrl_fl_elem,
			  uint16_t rail_id,
			  size_t size,
			  nccl_net_ofi_rdma_req *req)
{
	freelist_regmr_fn_handle_t *fl_handle =
		(freelist_regmr_fn_handle_t *)ctrl_fl_elem->mr_handle;
	nccl_net_ofi_rdma_mr_handle_t *mr_handle = fl_handle->mr_handle;

	nccl_net_ofi_rdma_recv_comm_rail_t *comm_rail = r_comm->get_control_rail(rail_id);

	assert(rail_id < mr_handle->num_ctrl_rails);
	void *desc = fi_mr_desc(mr_handle->mr_ctrl[rail_id]);

	ssize_t rc = fi_send(comm_rail->local_ep, ctrl_fl_elem->ptr,
			size,
			desc,
			     comm_rail->remote_addr, rdma_req_get_ofi_context(req, rail_id));
	if ((rc != 0) && (rc != -FI_EAGAIN)) {
		NCCL_OFI_WARN("Error posting RDMA %s request. RC: %zd, Error: %s",
			      nccl_net_ofi_req_str(req), rc, fi_strerror(-rc));
	}
	return rc;
}

static int post_rdma_ctrl(nccl_net_ofi_rdma_req *req)
{
	assert(req->type == NCCL_OFI_RDMA_RECV);
	nccl_net_ofi_rdma_recv_comm *r_comm = (nccl_net_ofi_rdma_recv_comm *)req->comm;

	nccl_net_ofi_rdma_ep_t *ep = (nccl_net_ofi_rdma_ep_t *)r_comm->ep.get();

	nccl_net_ofi_scheduler *scheduler = ep->scheduler;
	uint16_t rail_id;
	uint16_t slot = req->msg_seq_num % NCCL_OFI_CTRL_MAILBOX_SIZE;
	/* Only send the entries that are populated (64 bytes per entry) */
	size_t ctrl_msg_len = r_comm->ctrl_mailbox[slot].entries[0].num_recvs
			      * sizeof(nccl_net_ofi_ctrl_msg_entry_t);
	nccl_net_ofi_schedule_t *schedule = NULL;
	if (ep->num_control_rails > 1) {
		schedule = scheduler->get_schedule(ctrl_msg_len, ep->num_control_rails);

		if (OFI_UNLIKELY(!(schedule))) {
			return -EINVAL;
		} else if (OFI_UNLIKELY(schedule->num_xfer_infos != 1)) {
			NCCL_OFI_WARN(
				"Invalid schedule for outgoing control message. Expected one rail, but got "
				"%zu", schedule->num_xfer_infos);
			nccl_net_ofi_release_schedule(scheduler, schedule);
			return -EINVAL;
		}

		nccl_net_ofi_xfer_info_t *xfer_info = &schedule->rail_xfer_infos[0];
		rail_id = xfer_info->rail_id;
	} else {
		rail_id = 0;
	}

	void *desc = fi_mr_desc(r_comm->ctrl_mr_handle->mr_ctrl[rail_id]);
	nccl_net_ofi_rdma_recv_comm_rail_t *comm_rail = r_comm->get_control_rail(rail_id);

	ssize_t rc = fi_write(comm_rail->local_ep, &r_comm->ctrl_mailbox[slot],
			ctrl_msg_len, desc,
			comm_rail->remote_addr,
			r_comm->remote_mailbox_addr + slot * sizeof(nccl_net_ofi_ctrl_msg_t),
			r_comm->remote_mr_key[rail_id], rdma_req_get_ofi_context(req, rail_id));

	if (rc == 0) {
		NCCL_OFI_TRACE_WRITE_CTRL_START(req->dev_id,
			rail_id,
			req->comm, req, req->msg_seq_num);
	}

	if (schedule) {
		nccl_net_ofi_release_schedule(scheduler, schedule);
	}

	return rc;
}

static int post_close_msg(nccl_net_ofi_rdma_req *req)
{
	assert(req->type == NCCL_OFI_RDMA_SEND_CLOSE);
	nccl_net_ofi_rdma_recv_comm *r_comm = (nccl_net_ofi_rdma_recv_comm *)req->comm;
	rdma_req_send_close_data_t *send_close_data = req_get_send_close_data(req);

	uint16_t rail_id;

	assert(send_close_data->ctrl_schedule == NULL);
	/* Always use control rail 0 for close message */
	rail_id = 0;

	nccl_ofi_freelist::fl_entry *ctrl_fl_elem = send_close_data->ctrl_fl_elem;

	req->state = NCCL_OFI_RDMA_REQ_PENDING;

	ssize_t rc = send_ctrl_post(r_comm, ctrl_fl_elem, rail_id,
				    sizeof(nccl_net_ofi_rdma_close_msg_t), req);

	return rc;
}

static int post_eager_copy(nccl_net_ofi_rdma_req *req)
{
	nccl_net_ofi_rdma_recv_comm *r_comm = (nccl_net_ofi_rdma_recv_comm *)req->comm;
	rdma_req_eager_copy_data_t *eager_copy_data = get_eager_copy_data(req);
	rdma_req_rx_buff_data_t *rx_buff_data = get_rx_buff_data(eager_copy_data->eager_rx_buff_req);
	rdma_req_recv_data_t *recv_data = get_recv_data(eager_copy_data->recv_req);

	/* Validate size of data against target sub-recv */
	int sub_idx = eager_copy_data->sub_recv_idx;
	if (recv_data->recvs[sub_idx].dst_len < rx_buff_data->recv_len) {
		NCCL_OFI_TRACE(NCCL_NET, "Recv buffer (%zu) smaller than eager send size (%zu)",
			       recv_data->recvs[sub_idx].dst_len, rx_buff_data->recv_len);
		rx_buff_data->recv_len = recv_data->recvs[sub_idx].dst_len;
	}

	// Get communicator rail information to xfer the req
	nccl_net_ofi_rdma_recv_comm_rail_t *comm_rail;
	uint16_t rx_rail_id = rx_buff_data->rail->rail_id;
	comm_rail = r_comm->get_data_rail(rx_rail_id);

	/* Unpack mr_handle */
	freelist_regmr_fn_handle_t *fl_handle =
		(freelist_regmr_fn_handle_t *)rx_buff_data->rx_buff_fl_elem->mr_handle;
	nccl_net_ofi_rdma_mr_handle_t *rx_mr_handle = fl_handle->mr_handle;

	nccl_net_ofi_rdma_mr_handle_t *dest_mr_handle = recv_data->recvs[sub_idx].dest_mr_handle;

	assert(rx_rail_id < dest_mr_handle->num_rails);
	void *desc = fi_mr_desc(dest_mr_handle->mr_data[rx_rail_id].get());

	void *rx_buff = rx_buff_data->rx_buff_fl_elem->ptr;
	uint64_t rx_key = fi_mr_key(rx_mr_handle->mr_data[rx_rail_id].get());
	if (rx_key == FI_KEY_NOTAVAIL) {
		NCCL_OFI_WARN("Failed to get rx_key");
		return -EIO;
	}

	/* Skip the eager header in the bounce buffer */
	uintptr_t buff_offset = (uintptr_t)rx_buff - rx_mr_handle->base_addr + NCCL_OFI_EAGER_HEADER_SIZE;
	ssize_t rc = fi_read(comm_rail->local_ep, recv_data->recvs[sub_idx].dst_buff,
			     rx_buff_data->recv_len, desc, comm_rail->local_addr,
			     buff_offset,
			     rx_key, rdma_req_get_ofi_context(req, rx_rail_id));

	if ((rc != 0) && (rc != -FI_EAGAIN)) {
		NCCL_OFI_WARN("Error posting RDMA ctrl request. RC: %zd, Error: %s",
			      rc, fi_strerror(-rc));
	}

	return rc;
}

#if HAVE_NEURON
static int post_flush_req(nccl_net_ofi_rdma_req *req)
{
 	nccl_net_ofi_rdma_recv_comm *r_comm = (nccl_net_ofi_rdma_recv_comm *)req->comm;
	nccl_net_ofi_rdma_ep_t *ep = (nccl_net_ofi_rdma_ep_t *)r_comm->ep.get();
	rdma_req_flush_data_t *flush_data = get_flush_data(req);
	nccl_net_ofi_rdma_recv_comm_rail_t *comm_rail;
	ssize_t rc = 0;

	/* iterate all rails and post RDMA local read */
	for (uint16_t rail_id = 0; rail_id < ep->num_rails; rail_id++) {
		comm_rail = r_comm->get_data_rail(rail_id);
		struct fid_mr *mr_handle = NULL;

		void *desc = fi_mr_desc(ep->flush_buff_mr_handle->mr_data[rail_id].get());
		mr_handle = flush_data->mr_handle->mr_data[rail_id].get();


		uint64_t cuda_key = 0ULL;

		if (mr_handle != NULL) {
			/* Extract remote key */
			cuda_key = fi_mr_key(mr_handle);
			if (OFI_UNLIKELY(cuda_key == FI_KEY_NOTAVAIL)) {
				NCCL_OFI_WARN("Memory registration may not have completed.");
				rc = -FI_ENODATA;
				goto exit;
			}
		}

		nccl_net_ofi_rdma_flush_buffer_t *f_buff = &ep->flush_buff;
		uintptr_t host_buff_addr = (uintptr_t)f_buff->buffer + (NCCL_OFI_DEFAULT_CPU_CACHE_LINE_SIZE * rail_id);
		uintptr_t buff_offset = (uintptr_t)flush_data->data - flush_data->mr_handle->base_addr;
		rc = fi_read(comm_rail->local_ep,
			(void *)host_buff_addr,
			NCCL_OFI_DEFAULT_CPU_CACHE_LINE_SIZE, desc, comm_rail->local_addr,
			buff_offset,
			cuda_key, rdma_req_get_ofi_context(req, rail_id));

		if ((rc != 0) && (rc != -FI_EAGAIN)) {
			NCCL_OFI_WARN("Error posting flush request. RC: %zd, Error: %s",
					rc, fi_strerror(-rc));
			goto exit;
		}
	}

 exit:
	return (int)rc;
}
#elif HAVE_GPU
static int post_flush_req(nccl_net_ofi_rdma_req *req)
{
	nccl_net_ofi_rdma_recv_comm *r_comm = (nccl_net_ofi_rdma_recv_comm *)req->comm;
	nccl_net_ofi_rdma_ep_t *ep = (nccl_net_ofi_rdma_ep_t *)r_comm->ep.get();
	rdma_req_flush_data_t *flush_data = get_flush_data(req);
	nccl_net_ofi_rdma_recv_comm_rail_t *comm_rail;
	ssize_t rc = 0;

	/* iterate all rails and post RDMA local read */
	for (uint16_t rail_id = 0; rail_id < ep->num_rails; rail_id++) {
		comm_rail = r_comm->get_data_rail(rail_id);
		struct fid_mr *mr_handle = NULL;

		freelist_regmr_fn_handle_t *fl_handle =
			(freelist_regmr_fn_handle_t *)flush_data->flush_fl_elem->mr_handle;
		void *desc = fi_mr_desc(fl_handle->mr_handle->mr_data[rail_id].get());
		mr_handle = ep->flush_buff_mr_handle->mr_data[rail_id].get();
		uint64_t cuda_key = 0ULL;

		if (mr_handle != NULL) {
			/* Extract remote key */
			cuda_key = fi_mr_key(mr_handle);
			if (OFI_UNLIKELY(cuda_key == FI_KEY_NOTAVAIL)) {
				NCCL_OFI_WARN("Memory registration may not have completed.");
				rc = -FI_ENODATA;
				goto exit;
			}
		}

		uint64_t *host_buff_addr = get_flush_buffer_for_rail(flush_data->flush_fl_elem->ptr, rail_id);
		uintptr_t buff_offset = (uintptr_t)ep->flush_buff.buffer - ep->flush_buff_mr_handle->base_addr;
		rc = fi_read(comm_rail->local_ep,
			(void *)host_buff_addr,
			NCCL_OFI_DEFAULT_CPU_CACHE_LINE_SIZE, desc, comm_rail->local_addr,
			buff_offset,
			cuda_key, rdma_req_get_ofi_context(req, rail_id));
		if ((rc != 0) && (rc != -FI_EAGAIN)) {
			NCCL_OFI_WARN("Error posting flush request. RC: %zd, Error: %s",
					rc, fi_strerror(-rc));
			goto exit;
		}
	}

 exit:
	return (int)rc;
}
#endif

static inline int check_post_rx_buff_req(nccl_net_ofi_rdma_req *rx_buff_req)
{
	int ret = 0;
	rdma_req_rx_buff_data_t *rx_buff_data = get_rx_buff_data(rx_buff_req);
	nccl_net_ofi_rdma_ep_t *ep = rx_buff_data->ep;

	nccl_net_ofi_rdma_ep_rail_t *rail = rx_buff_data->rail;

	nccl_net_ofi_mutex_lock(&rail->rx_buff_mutex);

	bool need_post = false;
	if (rail->num_rx_buff_posted < rail->max_rx_buff_posted) {
		++(rail->num_rx_buff_posted);
		need_post = true;
	}

	nccl_net_ofi_mutex_unlock(&rail->rx_buff_mutex);

	if (need_post) {
		/* Attempt to re-post rx buffer */
		ret = send_progress(rx_buff_req);
		if (ret == -FI_EAGAIN) {
			/* Place in pending requests queue for next try */
			nccl_net_ofi_mutex_lock(&ep->pending_reqs_lock);
			ep->pending_reqs_queue.push_back(rx_buff_req);
			nccl_net_ofi_mutex_unlock(&ep->pending_reqs_lock);
			NCCL_OFI_TRACE_PENDING_INSERT(rx_buff_req);

			return 0;
		} else if (OFI_UNLIKELY(ret != 0)) {
			return ret;
		}

		/* Post more buffers if needed */
		ret = ep->check_post_rx_buffers_rail(rail);
	} else {
		ret = rx_buff_req->free(false);
		if (ret != 0) {
			NCCL_OFI_WARN("Failed to free rx_buff_req");
			return -EIO;
		}
	}

	return ret;
}

/**
 * @brief	Send a message. This "interface function" is called, indirectly, from
 *       	the application
 */

/*
 * @brief Drain the sender eager queue against available ctrl msgs.
 *
 * For each ctrl msg at next_msg_seq_num:
 *   - Single recv: pop front of queue (first entry satisfies it), advance seq.
 *   - Grouped recv: rotate queue once, matching tags..
 *
 * Returns whether control message was not found. This is needed so it won't
 * be checked again if we stopped draining. Otherwise there could be a race
 * where we didn't drain but we are using a new control message
 */
bool nccl_net_ofi_rdma_send_comm::drain_sender_eager_queue()
{
	while (this->eager_queue_count > 0) {
		uint16_t seq = this->next_msg_seq_num;
		if (!has_ctrl_msg(this, seq, 0, true))
			return false;

		/* Memory fence: we're about to read ctrl msg contents */
		std::atomic_thread_fence(std::memory_order_acquire);

		uint16_t slot = seq % NCCL_OFI_CTRL_MAILBOX_SIZE;
		nccl_net_ofi_ctrl_msg_t *ctrl = &this->ctrl_mailbox[slot];
		uint16_t num_recvs = ctrl->entries[0].num_recvs;
		uint8_t head = this->eager_queue_head;
		nccl_ofi_eager_queue_entry_t *entry = &this->eager_queue[head];
		rdma_req_send_data_t *send_data = get_send_data(entry->req);
		/* Consume element from head. If it won't be found, we'll push it to the end*/
		this->eager_queue_head = (head + 1) % NCCL_OFI_MAX_EAGER_PENDING;
		this->eager_queue_count--;

		if (num_recvs <= 1) {
			/* Single recv: the front entry satisfies it */
			send_data->eager_ctrl_msg_received = true;
			this->n_ctrl_received += 1;
			this->next_msg_seq_num = (seq + 1) & MSG_SEQ_NUM_MASK;
			/* Reset eager offset counter and prev parameters when advancing msg_seq_num if sent eager since last time */
			if (this->eager_offset_next > 0) {
				this->prev_eager_batch_count = this->eager_offset_next;
				this->eager_offset_next = 0;
			}
			continue;
		}

		if (this->group_sends_remaining == 0) {
			/* Start a new group */
			this->n_ctrl_received += 1;
			this->group_num_recvs = num_recvs;
			this->group_sends_remaining = num_recvs;
		}

		/* Search for matching tag in ctrl entries */
		bool found = false;
		for (uint16_t e = 0; e < num_recvs; e++) {
			if ((ctrl->entries[e].entry_used == 0) && (ctrl->entries[e].tag == entry->tag)) {
				send_data->eager_ctrl_msg_received = true;
				ctrl->entries[e].entry_used = 1;
				this->group_sends_remaining--;
				found = true;
				break;
			}
		}
		if (!found) {
			/* No match: push back */
			uint8_t tail = this->eager_queue_tail;
			this->eager_queue[tail] = *entry;
			this->eager_queue_tail = (tail + 1) % NCCL_OFI_MAX_EAGER_PENDING;
			this->eager_queue_count++;
			break;

		}

		if (this->group_sends_remaining == 0) {
			/* All sub-recvs satisfied by eager */
			this->next_msg_seq_num = (seq + 1) & MSG_SEQ_NUM_MASK;
			this->group_num_recvs = 0;
			/* Reset eager offset counter and prev parameters when advancing msg_seq_num if sent eager since last time */
			if (this->eager_offset_next > 0) {
				this->prev_eager_batch_count = this->eager_offset_next;
				this->eager_offset_next = 0;
			}
		}
	}

	return true;
}

int nccl_net_ofi_rdma_send_comm::send(void *data, size_t size, int tag,
                         			  nccl_net_ofi_mr_handle_t *mhandle, nccl_net_ofi_req **base_req)
{
    int ret = 0;
    nccl_net_ofi_rdma_send_comm *s_comm = this;
	nccl_net_ofi_rdma_mr_handle_t *mr_handle = (nccl_net_ofi_rdma_mr_handle_t *)mhandle;
	nccl_net_ofi_rdma_ep_t *endpoint = NULL;
	nccl_net_ofi_rdma_req *req = NULL;
	uint16_t msg_seq_num = s_comm->next_msg_seq_num;
	bool have_ctrl = false;
	bool eager = false;
	bool in_group = false;

	assert(s_comm != NULL);

	if (s_comm->comm_active == false) {
		NCCL_OFI_WARN("Called isend on inactive communicator");
		ret = -EINVAL;
		return ret;
	}

	/* Support only NCCL_OFI_MAX_REQUESTS inflight requests. */
	if (OFI_UNLIKELY(s_comm->num_inflight_reqs == NCCL_OFI_MAX_SEND_REQUESTS)) {
		ret = -EINVAL;
		NCCL_OFI_WARN("Can not support more than %d inflight requests",
			      NCCL_OFI_MAX_SEND_REQUESTS);
		return ret;
	}

	endpoint = (nccl_net_ofi_rdma_ep_t *)s_comm->ep.get();
	assert(endpoint != NULL);

	std::lock_guard eplock(endpoint->ep_lock);

	CHECK_ENDPOINT_ACTIVE(endpoint, "send");

	ret = endpoint->process_cq_if_pending();
	if (ret == -EAGAIN) {
		/* Network is still busy. Return NULL to NCCL. */
		*base_req = NULL;
		ret = 0;
		goto error;
	}
	if (ret != 0) {
		goto error;
	}



	/* NCCL versions prior to 2.24 require special handling for 0 byte
	 * messages when using user buffer registration.  NCCL passes the base
	 * pointer from the user buffer, but passes the registration from the
	 * channel buffer, to avoid an MR cache lookup.  This is fine with
	 * InfiniBand, where the spec says the SGE is not used for a 0 byte
	 * message, but is a problem for EFA, which validates the pointer / MR
	 * even for a 0 byte transfer.
	 *
	 * To handle this case, we use the flush buffer (note we still move 0
	 * bytes of data, we just need a valid SGE) instead of the provided base
	 * pointer and MR
	 */
	if (size == 0) {
		data = endpoint->flush_buff.buffer;
		mr_handle = endpoint->flush_buff_mr_handle;
	}

	/* Drain eager queue against any available ctrl msgs */
	if (s_comm->eager_queue_count > 0) {
		have_ctrl = this->drain_sender_eager_queue();
		if (have_ctrl) {
			/* Control message can be used - Check on specific tag*/
			have_ctrl = has_ctrl_msg(s_comm, s_comm->next_msg_seq_num, tag, false);
		}
	} else {
		have_ctrl = has_ctrl_msg(s_comm, s_comm->next_msg_seq_num, tag, false);
	}

	/* Determine state again after drain*/
	msg_seq_num = s_comm->next_msg_seq_num;
	in_group = (s_comm->group_sends_remaining > 0) ? true : false;

	/*
	 * In some transports with FI_PROGRESS_MANUAL, inbound RDMA writes
	 * (carrying control messages) may not complete until the target
	 * calls a progress function.  If the control message has not
	 * arrived yet, drive progress and re-check.
	 */
	if (OFI_UNLIKELY(!data_progress_auto && !have_ctrl)) {
		ret = endpoint->ofi_process_cq([]() -> bool { return true; });
		if (OFI_UNLIKELY(ret < 0)) {
			goto error;
		}
		have_ctrl = has_ctrl_msg(s_comm, msg_seq_num, tag, false);
	}

	/* If ctrl msg indicates a grouped recv, start tracking the group */
	if (have_ctrl && !in_group) {
		uint16_t slot = msg_seq_num % NCCL_OFI_CTRL_MAILBOX_SIZE;
		uint16_t nr = s_comm->ctrl_mailbox[slot].entries[0].num_recvs;
		if (nr > 1) {
			s_comm->group_num_recvs = nr;
			s_comm->group_sends_remaining = nr;
			in_group = true;
		}
	}

	/* Determine if this should be sent eagerly.
	 * Eager is allowed if: no ctrl msg, size + header fits, queue not full,
	 * not mid-group,
	 * no inflight writes.
	 * and not in the middle of eager sequence (to keep msg_seq_num of eager with offset=0 to be correct)
	 */
	if (!have_ctrl && !in_group &&
	    (ssize_t)(size + NCCL_OFI_EAGER_HEADER_SIZE) <= endpoint->eager_send_size &&
	    s_comm->eager_queue_count < NCCL_OFI_MAX_EAGER_PENDING &&
	    s_comm->num_inflight_writes == 0 &&
		((s_comm->eager_queue_count == 0) || (s_comm->eager_offset_next > 0))) {
		eager = true;
	}

	/* Check if the control message for the next message is present */
	if (!have_ctrl) {
		if (!eager) {
			*base_req = NULL;
			ret = 0;
			goto error;
		}
	} else if (!in_group || s_comm->group_sends_remaining == s_comm->group_num_recvs) {
		s_comm->n_ctrl_received += 1;
	}

	ret = alloc_rdma_send_req(s_comm, msg_seq_num, data,
				  size, mr_handle, eager, tag, &req);
	if (OFI_UNLIKELY(ret != 0)) {
		goto error;
	}

	if (eager) {
		/* Set eager offset and enqueue */
		rdma_req_send_data_t *eager_send_data = get_send_data(req);
		/* At a batch start, assign this batch's eager sequence number. It
		 * counts only eager batches, so it is never advanced by rendezvous
		 * traffic; with the bounded eager inflight it is wrap-safe. All entries
		 * of the batch carry the same cur_eager_seq. */
		if (s_comm->eager_offset_next == 0) {
			s_comm->cur_eager_seq = s_comm->eager_seq_next;
			s_comm->eager_seq_next++;  /* uint16 wraps naturally */
		}
		eager_send_data->eager_offset = s_comm->eager_offset_next;
		eager_send_data->eager_ctrl_msg_received = false;
		eager_send_data->prev_batch_count = s_comm->prev_eager_batch_count;
		eager_send_data->eager_seq = s_comm->cur_eager_seq;

		uint8_t idx = s_comm->eager_queue_tail;
		s_comm->eager_queue[idx].req = req;
		s_comm->eager_queue[idx].tag = tag;
		s_comm->eager_queue[idx].eager_offset = s_comm->eager_offset_next;
		s_comm->eager_queue_tail = (idx + 1) % NCCL_OFI_MAX_EAGER_PENDING;
		s_comm->eager_queue_count++;
		s_comm->eager_offset_next++;
	}

	if (have_ctrl) {
		/*
		 * For already received RDMA control message, populate
		 * the RDMA write metadata from the rx buffer
		 */
		ret = update_send_data_from_remote(s_comm, req);
		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("Failed to copy ctrl data");
			goto error;
		}

	}

	/*
	 * At this point, we've successfully inserted a new request,
	 * so update the num inflight
	 */
	(s_comm->num_inflight_reqs)++;

	if (!eager) {
		(s_comm->num_inflight_writes)++;
	}

	NCCL_OFI_TRACE_SEND(req->dev_id, size, s_comm, msg_seq_num, req, base_req, tag, get_send_data(req)->recv_idx);

	/* Try posting RDMA write for received RDMA control messages */
	if (have_ctrl || eager) {

		ret = send_progress(req);
		if (ret == -FI_EAGAIN) {
			/* Add to pending reqs queue */
			nccl_net_ofi_mutex_lock(&endpoint->pending_reqs_lock);
			endpoint->pending_reqs_queue.push_back(req);
			nccl_net_ofi_mutex_unlock(&endpoint->pending_reqs_lock);
			ret = 0;
			NCCL_OFI_TRACE_PENDING_INSERT(req);
		} else if (OFI_UNLIKELY(ret != 0)) {
			/* TODO: Remove req from message buffer */
			ret = -ENOTSUP;
			goto error;
		}
	}

	/* Return request to NCCL */
	*base_req = req;
	/* Increment next_msg_seq_num: skip for eager (resolved during drain) */
	if (!eager) {
		uint16_t orig_seq = s_comm->next_msg_seq_num;
		if (in_group) {
			s_comm->group_sends_remaining--;
			if (s_comm->group_sends_remaining == 0) {
				s_comm->group_num_recvs = 0;
				s_comm->next_msg_seq_num = (s_comm->next_msg_seq_num + 1) & MSG_SEQ_NUM_MASK;
			}
		} else {
			s_comm->next_msg_seq_num = (s_comm->next_msg_seq_num + 1) & MSG_SEQ_NUM_MASK;
		}
		/* A rendezvous send that advances the sequence closes any pending eager
		 * batch; record its size for the next batch's prev_batch_count. */
		if ((s_comm->eager_offset_next > 0) && (orig_seq != s_comm->next_msg_seq_num)) {
			s_comm->prev_eager_batch_count = s_comm->eager_offset_next;
			s_comm->eager_offset_next = 0;
		}
	}

	goto exit;

 error:
	if (req)
		req->free(false);
	*base_req = NULL;
 exit:
	return ret;
}

/**
 * Close send communicator. This function will add the given communicator
 * to the deferred close list. When pending close actions (send_close message
 * and all outstanding control messages) complete, the communicator and
 * underlying resources will be destroyed.
 *
 * This function is blocking when the last open send/recv communicator in the
 * process is closed. Otherwise, it is non-blocking.
 *
 * To directly free the communicator resources, use send_comm_destroy.
 */
int nccl_net_ofi_rdma_send_comm::close()
{
	int ret = 0;

	nccl_net_ofi_rdma_send_comm *s_comm = this;

	/* If there are still requests in-flight, we need to also close the
	 * endpoint and invalidate the domain */
	if (s_comm->num_inflight_reqs > 0) {
		NCCL_OFI_WARN("Closing send_comm %p with inflight requests. Invalidating domain",
				s_comm);

		auto *endpoint = s_comm->get_ep();
		endpoint->rdma_endpoint_abort();
	} else {
		assert (s_comm->num_inflight_writes == 0);
	}

	s_comm->comm_active = false;

	nccl_net_ofi_mutex_lock(&comm_cleanup_list_lock);

	/* Deferred cleanup */
	s_comm_cleanup_list->push_back(s_comm);

	assert(num_open_comms > 0);
	num_open_comms--;
	ret = comm_close_handler();
	nccl_net_ofi_mutex_unlock(&comm_cleanup_list_lock);

	return ret;
}

void nccl_net_ofi_rdma_ep_t::prepare_send_connect_message(uint32_t local_comm_id,
								nccl_net_ofi_ctrl_msg_t *ctrl_msg,
								nccl_net_ofi_rdma_mr_handle_t *ctrl_msg_mr_handle,
								nccl_ofi_rdma_connection_info_t *conn_msg)
{
	/* Send s_comm's local comm ID to be transferred to receiver */
	conn_msg->comm_id = local_comm_id;

	/* Send s_comm's control mailbox offset to receiver */
	conn_msg->ctrl_addr = (uintptr_t)ctrl_msg - ctrl_msg_mr_handle->base_addr;

	/* Send the MR key for each ctrl ep rail so the receiver can fi_write
	 * into our ctrl mailbox.  The receiver will issue fi_write operations
	 * through our ctrl ep rails, so in FI_MR_ENDPOINT mode the rkey must
	 * come from an fid_mr bound to a ctrl ep (mr_ctrl[]).  In
	 * non-endpoint-MR mode mr_ctrl[i] is the same object as mr_data[i]
	 * because a single domain-level MR is valid for all endpoints. */
	for (uint16_t rail_id = 0; rail_id != num_control_rails; ++rail_id) {
		conn_msg->ctrl_mr_key[rail_id] = fi_mr_key(ctrl_msg_mr_handle->mr_ctrl[rail_id]);
	}

	/* Set number of rails to be sent back to remote for verification */
	conn_msg->num_rails = this->num_rails;
	conn_msg->num_control_rails = this->num_control_rails;

	/* Set libfabric endpoint names for each control rail */
	for (uint16_t rail_id = 0; rail_id != this->num_control_rails; ++rail_id) {
		memcpy(conn_msg->control_ep_names[rail_id].ep_name,
		       this->control_rails[rail_id].local_ep_name,
		       this->control_rails[rail_id].local_ep_name_len);
		conn_msg->control_ep_names[rail_id].ep_name_len =
			this->control_rails[rail_id].local_ep_name_len;
	}

	/* Set libfabric endpoint names for each rail */
	for (uint16_t rail_id = 0; rail_id != this->num_rails; ++rail_id) {
		memcpy(conn_msg->ep_names[rail_id].ep_name,
		       this->rails[rail_id].local_ep_name,
		       this->rails[rail_id].local_ep_name_len);
		conn_msg->ep_names[rail_id].ep_name_len =
			this->rails[rail_id].local_ep_name_len;
	}
}

/*
 * @brief	Construct a RDMA send communicator
 *
 * Allocates a page-aligned control mailbox. All other members are
 * zero-initialized via default member initializers. Rails and
 * control rails are fixed-size arrays sized to MAX_NUM_RAILS.
 */
nccl_net_ofi_rdma_send_comm::nccl_net_ofi_rdma_send_comm()
{
	num_inflight_reqs = 0;
	num_inflight_writes = 0;
	nccl_ofi_reqs_fl = nullptr;
	local_comm_id = 0;
	remote_comm_id = 0;
	next_msg_seq_num = 0;
	num_rails = 0;
	num_control_rails = 0;
	received_close_message = false;
	peer_addresses_valid = false;
	n_ctrl_received = 0;
	n_ctrl_expected = 0;
	comm_active = false;
	data_rails = {};
	control_rails = {};
	connector = nullptr;
	ctrl_mailbox = nullptr;
	ctrl_mr_handle = nullptr;
	eager_hdr_fl = nullptr;

	const size_t ctrl_mailbox_raw_size = sizeof(nccl_net_ofi_ctrl_msg_t) * NCCL_OFI_CTRL_MAILBOX_SIZE;
	const size_t ctrl_mailbox_size = NCCL_OFI_ROUND_UP(ctrl_mailbox_raw_size, system_page_size);
	ctrl_mailbox = (nccl_net_ofi_ctrl_msg_t *)aligned_alloc(system_page_size, ctrl_mailbox_size);
	if (OFI_UNLIKELY(!ctrl_mailbox)) {
		NCCL_OFI_WARN("Unable to allocate send communicator control mailbox");
		throw std::runtime_error("Unable to allocate send communicator control mailbox");
	}
	memset(ctrl_mailbox, 0, ctrl_mailbox_size);
}


int nccl_net_ofi_rdma_send_comm::accept_close_message(
	const nccl_net_ofi_rdma_close_msg_t *close_msg,
	uint16_t rail_id, fi_addr_t src_addr,
	bool close_enabled, bool source_auth_active)
{
	/* Locally-disabled CLOSE is always dropped without touching state. */
	if (!close_enabled) {
		return -EACCES;
	}

	/* Never run the close protocol without source authentication. */
	if (!source_auth_active) {
		return -EOPNOTSUPP;
	}

	if (OFI_UNLIKELY(close_msg == nullptr || !peer_addresses_valid)) {
		return -EAGAIN;
	}

	/* CLOSE is sent only on control rail 0. */
	if (OFI_UNLIKELY(rail_id != 0 || num_control_rails < 1)) {
		return -EINVAL;
	}

	fi_addr_t expected_addr = control_rails[0].remote_addr;
	if (OFI_UNLIKELY(src_addr == FI_ADDR_NOTAVAIL ||
			 expected_addr == FI_ADDR_NOTAVAIL)) {
		return -EACCES;
	}

	if (OFI_UNLIKELY(src_addr != expected_addr)) {
		return -EACCES;
	}

	/* There is no CLOSE retransmission/retry protocol. */
	if (OFI_UNLIKELY(received_close_message)) {
		return -EALREADY;
	}

	/* The lower bound must precede the unsigned subtraction. */
	if (OFI_UNLIKELY(close_msg->ctrl_counter < n_ctrl_received)) {
		return -EINVAL;
	}

	/* Delivered-but-not-yet-consumed control messages are bounded by the
	 * receive flow-control window of NCCL_OFI_MAX_REQUESTS. */
	if (OFI_UNLIKELY(close_msg->ctrl_counter - n_ctrl_received >
			 NCCL_OFI_MAX_REQUESTS)) {
		return -EINVAL;
	}

	received_close_message = true;
	n_ctrl_expected = close_msg->ctrl_counter;

	return 0;
}


int nccl_net_ofi_rdma_ep_t::init_rx_buffers()
{
	int ret = 0;
	nccl_net_ofi_rdma_ep_rail_t *rail;
	nccl_net_ofi_rdma_domain_t *domain_ptr = this->rdma_endpoint_get_domain();

	/* TODO: the RX buffer code doesn't yet track and free posted RX
	   buffers/requests before finalizing the freelists. For now, disable
	   leak detection for the RX freelists. In the future, we will resolve
	   this properly by tracking and freeing posted RX buffers. */
	const bool enable_freelist_leak_detection = false;

	/* We maintain this for only connection close messages */
	this->rx_buff_reqs_fl = new nccl_ofi_freelist(sizeof(nccl_net_ofi_rdma_req),
						      ofi_nccl_rdma_min_posted_control_buffers(), 16, 0,
						      rdma_fl_req_entry_init, rdma_fl_req_entry_fini,
						      "Rx Buffer Requests",
						      enable_freelist_leak_detection);

	/* Allocate a context for freelist MR registration callbacks.
	 * In FI_MR_ENDPOINT mode ep is set so newly registered MRs are
	 * bound and enabled against this endpoint; otherwise ep is nullptr.
	 * Must outlive the freelists; freed in fini_rx_buffers(). */
	freelist_regmr_ep_ctx_t *rx_ctx = new freelist_regmr_ep_ctx_t{domain_ptr, endpoint_mr ? this : nullptr};
	this->rx_buff_regmr_ctx = rx_ctx;

	/* Ctrl rx buffers are posted via fi_recvmsg on the ctrl ep rail; the unified
	 * MR handle binds to both data and ctrl ep rails so rx_ctx works for both. */
	this->ctrl_rx_buff_fl = new nccl_ofi_freelist(this->ctrl_rx_buff_size,
						      ofi_nccl_rdma_min_posted_control_buffers(), 16, 0,
						      NULL, NULL,
						      freelist_regmr_ep_ctx_t::regmr_fn, freelist_regmr_ep_ctx_t::deregmr_fn,
						      rx_ctx, 1,
						      "Ctrl Rx Buffer",
						      enable_freelist_leak_detection);

	if (this->eager_rx_buff_size > 0) {
		/* Eager rx buffers are posted on data ep rails; use rx_ctx. */
		this->eager_rx_buff_fl = new nccl_ofi_freelist(this->eager_rx_buff_size,
							       ofi_nccl_rdma_min_posted_eager_buffers(), 16, 0,
							       NULL, NULL,
							       freelist_regmr_ep_ctx_t::regmr_fn, freelist_regmr_ep_ctx_t::deregmr_fn,
							       rx_ctx, EAGER_RX_BUFFER_ALIGNMENT,
							       "Eager Rx Buffer",
							       enable_freelist_leak_detection);
	} else {
		this->eager_rx_buff_fl = NULL;
	}

	/*
	 * The *_rx_buff_posted limits are used in the progress engine to
	 * determine if the receive queue is hydrated with sufficient buffers.
	 * The parameters account for all the rails, so scale down bounds to
	 * what a single rail would need.
	 */
	for (uint16_t rail_id = 0; rail_id < this->num_control_rails; ++rail_id) {
		rail = this->rdma_endpoint_get_control_rail(rail_id);
		rail->min_rx_buff_posted = NCCL_OFI_DIV_CEIL(
			ofi_nccl_rdma_min_posted_control_buffers(), this->num_control_rails
		);
		rail->max_rx_buff_posted = NCCL_OFI_DIV_CEIL(
			ofi_nccl_rdma_max_posted_control_buffers(), this->num_control_rails
		);
		rail->num_rx_buff_posted = 0;
		nccl_net_ofi_mutex_init(&rail->rx_buff_mutex, NULL);
		rail->rx_buff_req_alloc = ctrl_rx_buff_req_alloc;
		rail->is_ctrl = true;
	}

	for (uint16_t rail_id = 0; rail_id < this->num_rails; ++rail_id) {
		rail = this->rdma_endpoint_get_rail(rail_id);
		if (this->eager_rx_buff_size >= 0) {
			rail->min_rx_buff_posted = NCCL_OFI_DIV_CEIL(
				ofi_nccl_rdma_min_posted_eager_buffers(), this->num_rails
				);
			rail->max_rx_buff_posted = NCCL_OFI_DIV_CEIL(
				ofi_nccl_rdma_max_posted_eager_buffers(), this->num_rails
				);
		} else {
			rail->min_rx_buff_posted = 0;
			rail->max_rx_buff_posted = 0;
		}
		rail->num_rx_buff_posted = 0;
		nccl_net_ofi_mutex_init(&rail->rx_buff_mutex, NULL);
		rail->rx_buff_req_alloc = eager_rx_buff_req_alloc;
		rail->is_ctrl = false;
	}

#if HAVE_GPU || HAVE_NEURON
	{
		nccl_net_ofi_rdma_device_t *dev = domain_ptr->rdma_domain_get_device();
		ret = this->alloc_and_reg_flush_buff(dev->dev_id,
						     this->flush_buff,
						     this->flush_buff_mr_handle);
		if (OFI_UNLIKELY(ret != 0)) {
			return ret;
		}
	}
#endif /* HAVE_GPU / HAVE_NEURON */

	return ret;
}


int nccl_net_ofi_rdma_ep_t::fini_rx_buffers()
{
	int ret = 0;
	nccl_net_ofi_rdma_ep_rail_t *rail;

	delete this->ctrl_rx_buff_fl;

	if (this->eager_rx_buff_fl != NULL) {
		delete this->eager_rx_buff_fl;
	}

	delete this->rx_buff_reqs_fl;

	delete this->rx_buff_regmr_ctx;

	/* Deregister the flush buffer MR (always owned by this endpoint). */
	if (this->flush_buff_mr_handle != nullptr) {
		nccl_net_ofi_rdma_domain_t *domain_ptr = this->rdma_endpoint_get_domain();
		domain_ptr->dereg_mr(this->flush_buff_mr_handle);
		this->flush_buff_mr_handle = nullptr;
	}

#if HAVE_GPU
	/* Free the per-endpoint flush buffer GPU allocation. */
	if (this->flush_buff.buffer_base != nullptr) {
		nccl_net_ofi_gpu_mem_free(this->flush_buff.buffer_base);
		this->flush_buff.buffer_base = nullptr;
		this->flush_buff.buffer      = MAP_FAILED;
	}
#endif /* HAVE_GPU */

#if HAVE_NEURON
	/* Free the per-endpoint host flush buffer. */
	if (this->flush_buff.buffer != MAP_FAILED && this->flush_buff.buffer != nullptr) {
		nccl_net_ofi_dealloc_mr_buffer(this->flush_buff.buffer, system_page_size);
		this->flush_buff.buffer = MAP_FAILED;
	}
#endif /* HAVE_NEURON */

	for (uint16_t rail_id = 0; rail_id < this->num_rails; ++rail_id) {
		rail = this->rdma_endpoint_get_rail(rail_id);
		nccl_net_ofi_mutex_destroy(&rail->rx_buff_mutex);
	}

	for (uint16_t rail_id = 0; rail_id < this->num_control_rails; ++rail_id) {
		rail = this->rdma_endpoint_get_control_rail(rail_id);
		nccl_net_ofi_mutex_destroy(&rail->rx_buff_mutex);
	}

	return ret;
}


int nccl_net_ofi_rdma_mr_handle_t::get_mr_key(uint64_t *mr_key_ptr)
{
	int ret = 0;
	assert(num_rails > 0);
	uint64_t key = fi_mr_key(this->mr_data[0].get());
	if (OFI_UNLIKELY(key == FI_KEY_NOTAVAIL)) {
		ret = -ENOENT;
		NCCL_OFI_WARN("Error retrieving MR key, leaking key");
	} else {
		*mr_key_ptr = key;
	}

	return ret;
}

/**
 * @brief	Write using DMA writemsg
 */
static int rma_write_impl(nccl_net_ofi_send_comm *send_comm, void* src, size_t size, void* desc,
			  uint64_t dest, uint64_t mr_key, uint64_t flags, nccl_net_ofi_req ** base_req)
{
	int ret = 0;
	nccl_net_ofi_rdma_send_comm *s_comm = (nccl_net_ofi_rdma_send_comm *)send_comm;
	nccl_net_ofi_rdma_req *req = NULL;
	nccl_net_ofi_rdma_ep_t *ep = NULL;

	assert(s_comm != NULL);

	if (s_comm->comm_active == false) {
		NCCL_OFI_WARN("Called iwrite on inactive communicator");
		*base_req = NULL;
		return -EINVAL;
	}

	/* Support only NCCL_OFI_MAX_REQUESTS inflight requests. */
	if (OFI_UNLIKELY(s_comm->num_inflight_reqs == NCCL_OFI_MAX_SEND_REQUESTS)) {
		ret = -EINVAL;
		NCCL_OFI_WARN("Can not support more than %d inflight requests",
			      NCCL_OFI_MAX_SEND_REQUESTS);
		*base_req = NULL;
		return ret;
	}

	ep = (nccl_net_ofi_rdma_ep_t *)s_comm->ep.get();
	assert(ep != NULL);

	std::lock_guard eplock(ep->ep_lock);

	CHECK_ENDPOINT_ACTIVE(ep, "write");

	ret = ep->process_cq_if_pending();
	if (ret == -EAGAIN) {
		/* Network is still busy. Return NULL to NCCL. */
		*base_req = NULL;
		ret = 0;
		goto error;
	} else if (ret != 0) {
		goto error;
	}

	ret = alloc_rdma_write_req(s_comm, ep, src, size, desc, dest, mr_key, flags, &req);
	if (OFI_UNLIKELY(ret != 0)) {
		goto error;
	}

	/*
	 * At this point, we've successfully inserted a new request,
	 * so update the num inflight
	 */
	(s_comm->num_inflight_reqs)++;

	NCCL_OFI_TRACE_WRITE(req, base_req);

	/* Try posting RMA write with write_inline interface */

	ret = send_progress(req);
	if (ret == -FI_EAGAIN) {
		/* Add to pending reqs queue */
		nccl_net_ofi_mutex_lock(&ep->pending_reqs_lock);
		ep->pending_reqs_queue.push_back(req);
		nccl_net_ofi_mutex_unlock(&ep->pending_reqs_lock);
		ret = 0;
		NCCL_OFI_TRACE_PENDING_INSERT(req);
	} else if (OFI_UNLIKELY(ret != 0)) {
		ret = -ENOTSUP;
		goto error;
	}

	/* Return request to NCCL */
	*base_req = req;

	goto exit;

 error:
	if (req)
		req->free(false);
	*base_req = NULL;
 exit:
	return ret;
}

/**
 * @brief	Implementation of iwrite interface. This "interface function" is called, indirectly, from
 *       	the application
 */

int nccl_net_ofi_rdma_send_comm::write(void* src, size_t size, void* mhandle,
                     				   uint64_t dest, uint64_t mr_key, nccl_net_ofi_req ** base_req)
{
	nccl_net_ofi_rdma_mr_handle_t *mr_handle = (nccl_net_ofi_rdma_mr_handle_t *)mhandle;
	struct fid_mr *rail_mr_handle = mr_handle->mr_data[0].get();
	void *desc = fi_mr_desc(rail_mr_handle);
	uint64_t flags = 0;
	return rma_write_impl(this, src, size, desc, dest, mr_key, flags, base_req);
}

/**
 * @brief	Implementation of iwrite_inline interface. This "interface function" is called, indirectly, from
 *       	the application
 */

int nccl_net_ofi_rdma_send_comm::write_inline(void* src, size_t size,
                          					  uint64_t dest, uint64_t mr_key, 
											  nccl_net_ofi_req ** base_req)
{
    void * desc = NULL;
    uint64_t flags = FI_INJECT;
    return rma_write_impl(this, src, size, desc, dest, mr_key, flags, base_req);
}


int nccl_net_ofi_rdma_ep_t::create_send_comm(nccl_net_ofi_rdma_send_comm **s_comm)
{
	int ret = 0;
	size_t comm_id = 0;
	nccl_net_ofi_rdma_send_comm *ret_s_comm = NULL;

	*s_comm = NULL;

	/* Retrieve and validate device */
	nccl_net_ofi_rdma_device_t *device = this->rdma_endpoint_get_device();
	if (OFI_UNLIKELY(device == NULL)) {
		NCCL_OFI_WARN("Error accessing device");
		return -EINVAL;
	}
	int dev_id = device->dev_id;

	nccl_net_ofi_rdma_domain_t *domain_ptr = rdma_endpoint_get_domain();
	assert(domain_ptr != NULL);

	/* Allocate and initialize send_comm */
	ret_s_comm = new nccl_net_ofi_rdma_send_comm();
	if (OFI_UNLIKELY(!ret_s_comm->ctrl_mailbox)) {
		NCCL_OFI_WARN("Couldn't allocate send comm object for dev %d", dev_id);
		delete ret_s_comm;
		return -ENOMEM;
	}

	ret_s_comm->type = NCCL_NET_OFI_SEND_COMM;
	ret_s_comm->dev_id = dev_id;
	ret_s_comm->comm_active = true;
	ret_s_comm->next_msg_seq_num = NCCL_OFI_RDMA_MSG_SEQ_NUM_START;
	ret_s_comm->group_sends_remaining = 0;
	ret_s_comm->group_num_recvs = 0;
	ret_s_comm->group_tag_used = 0;
	ret_s_comm->eager_queue_head = 0;
	ret_s_comm->eager_queue_tail = 0;
	ret_s_comm->eager_queue_count = 0;
	ret_s_comm->eager_offset_next = 0;
	ret_s_comm->eager_seq_next = 0;
	ret_s_comm->prev_eager_batch_count = 0;

	/* The connect() API function acquired the endpoint we are using via
	   get_ep(). Store shared_ptr in the comm to keep ep alive. */
	ret_s_comm->ep = shared_from_this();

	/* Allocate send communicator ID */
	comm_id = device->comm_idpool.allocate_id();
	if (OFI_UNLIKELY(comm_id == FI_KEY_NOTAVAIL)) {
		ret_s_comm->local_comm_id = COMM_ID_INVALID;
		ret = -ENOMEM;
		goto error;
	}
	ret_s_comm->local_comm_id = (uint32_t)comm_id;

	/* Add ourselves to ep's lookup array */
	device->rdma_device_set_comm(ret_s_comm->local_comm_id, ret_s_comm);

	/* Allocate communicator rails array */
	ret_s_comm->num_rails = num_rails;
	ret_s_comm->num_control_rails = num_control_rails;

	/* Allocate request free list */
	ret_s_comm->nccl_ofi_reqs_fl = new nccl_ofi_freelist(sizeof(nccl_net_ofi_rdma_req), 16, 16,
							     NCCL_OFI_MAX_SEND_REQUESTS,
							     rdma_fl_req_entry_init, rdma_fl_req_entry_fini,
							     "Send Communicator Requests",
							     true);

	/* Allocate control mailbox */
	ret = domain_ptr->reg_internal_mr(ret_s_comm->ctrl_mailbox,
					  NCCL_OFI_ROUND_UP(sizeof(nccl_net_ofi_ctrl_msg_t) * NCCL_OFI_CTRL_MAILBOX_SIZE, system_page_size),
					  NCCL_PTR_HOST, endpoint_mr ? this : nullptr, &ret_s_comm->ctrl_mr_handle);
	if (ret != 0) {
		NCCL_OFI_WARN("Could not register memory for control mailbox for dev %d", dev_id);
		ret = -ENOMEM;
		goto error;
	}

	/* Create freelist for eager header buffers */
	ret_s_comm->eager_hdr_regmr_ctx = new freelist_regmr_ep_ctx_t{domain_ptr, endpoint_mr ? this : nullptr};
	ret_s_comm->eager_hdr_fl = new nccl_ofi_freelist(
		sizeof(nccl_ofi_eager_msg_header_t),
		NCCL_OFI_CTRL_MAILBOX_SIZE, 16, 0,
		NULL, NULL,
		freelist_regmr_ep_ctx_t::regmr_fn, freelist_regmr_ep_ctx_t::deregmr_fn,
		ret_s_comm->eager_hdr_regmr_ctx, NCCL_OFI_EAGER_HEADER_SIZE,
		"Eager Header", true);
	if (!ret_s_comm->eager_hdr_fl) {
		NCCL_OFI_WARN("Could not create eager header freelist for dev %d", dev_id);
		ret = -ENOMEM;
		goto error;
	}

#if HAVE_NVTX_TRACING
	if (ofi_nccl_nvtx_trace_dimension() == NVTX_TRACE_DIMENSION::PER_COMM) {
		for (int i = 0; i < NCCL_OFI_N_NVTX_DOMAIN_PER_COMM; ++i)
		{
			/* Create nvtx domain */
			char name[64];
			snprintf(name, 64, "aws-ofi-nccl s_comm %p_%d", ret_s_comm, i);
			ret_s_comm->nvtx_domain[i] = nvtxDomainCreateA(name);
		}
	}
#endif
	*s_comm = ret_s_comm;
	return ret;


 error:
	if (ret_s_comm) {
		if (COMM_ID_INVALID != ret_s_comm->local_comm_id) {
			device->comm_idpool.free_id(ret_s_comm->local_comm_id);
		}

		delete ret_s_comm;
	}

	return ret;
}


int nccl_net_ofi_rdma_ep_t::connect(nccl_net_ofi_conn_handle_t *handle,
				    nccl_net_ofi_send_comm **send_comm,
				    int trafficClass)
{
	int ret = 0;

	*send_comm = nullptr;

	/* Extract connection state of the communicator */
	save_comm_state_t *comm_state = &(handle->state);
	nccl_net_ofi_rdma_send_comm *s_comm =
		reinterpret_cast<nccl_net_ofi_rdma_send_comm *>(comm_state->comm);

	std::lock_guard lock(this->ep_lock);

	CHECK_ENDPOINT_ACTIVE(this, "connect");

	/* Connection establishment is not done yet */
	if (comm_state->stage == COMM_CONNECTED) {
		NCCL_OFI_WARN("Handle %p object already has an active send communicator (%p).",
			      handle, s_comm);
		return -EINVAL;
	}

	ret = this->post_rx_buffs();
	if (ret != 0) {
		NCCL_OFI_WARN("Error posting rx buffers: %d", ret);
		return ret;
	}

	/*
	 * Create the communicator if it has not yet been created.
	 */
	if (s_comm == nullptr) {
		ret = this->create_send_comm(&s_comm);
		if (OFI_UNLIKELY(ret != 0)) {
			return ret;
		}
		if (OFI_UNLIKELY(s_comm == nullptr)) {
			return -ENOMEM;
		}

		nccl_ofi_rdma_connection_info_t conn_msg;

		this->prepare_send_connect_message(s_comm->local_comm_id, s_comm->ctrl_mailbox, s_comm->ctrl_mr_handle, &conn_msg);

		/* Create connector */
		try {
			s_comm->connector = this->cm->connect(*handle, &conn_msg, sizeof(conn_msg));
		} catch (const std::exception &e) {
			NCCL_OFI_WARN("CM connect failed: %s", e.what());
			goto error;
		}
		comm_state->comm = s_comm;
	}

	/* Progress our engine to get completions */
	ret = this->ofi_process_cq();
	if (OFI_UNLIKELY(ret < 0)) {
		goto error;
	}

	/* Check if the connection is complete */
	ret = s_comm->connector->test_ready();
	if (ret < 0) {
		goto error;
	} else if (ret == CM_CONN_INCOMPLETE) {
		return 0;
	}

	/* If we make it here, connector is ready */
	ret = 0;

	ret = finish_connect(s_comm);
	if (OFI_UNLIKELY(ret != 0)) {
		goto error;
	}

	delete s_comm->connector;
	s_comm->connector = nullptr;

	nccl_net_ofi_mutex_lock(&comm_cleanup_list_lock);
	++num_open_comms;
	nccl_net_ofi_mutex_unlock(&comm_cleanup_list_lock);

	comm_state->stage = COMM_CONNECTED;

	// TODO: Integrate the trafficClass by potentially storing it in the send_comm
	// structure or a endpoint structure.
	*send_comm = s_comm;

	return ret;

error:
	if (s_comm) {
		send_comm_destroy(s_comm);
		s_comm = nullptr;
	}

	return ret;
}


void nccl_net_ofi_rdma_ep_t::release_rdma_ep_resources(int dev_id)
{
	nccl_net_ofi_rdma_ep_rail_t *rail;

	for (uint16_t rail_id = 0; rail_id != this->num_control_rails; ++rail_id) {
		rail = this->rdma_endpoint_get_control_rail(rail_id);
		nccl_ofi_ofiutils_ep_release(rail->ofi_ep, rail->av, dev_id);
		rail->av_addr_cache.clear();
	}

	for (uint16_t rail_id = 0; rail_id != this->num_rails; ++rail_id) {
		rail = this->rdma_endpoint_get_rail(rail_id);
		nccl_ofi_ofiutils_ep_release(rail->ofi_ep, rail->av, dev_id);
		rail->av_addr_cache.clear();
	}
}

/*
 * @brief	Set local address in endpoint rail queried for libfabric endpoint
 *
 * @param	ep
 *		Libfabric endpoint
 * @param	rail
 *		Rdma endpoint rail
 *
 * @return	0, on success
 * 		-EINVAL, others
 */
static inline int set_local_address(struct fid_ep *ep, nccl_net_ofi_rdma_ep_rail_t *rail)
{
	int res = 0;
	rail->local_ep_name_len = sizeof(rail->local_ep_name);

	res = fi_getname(&ep->fid,
			 (void *)rail->local_ep_name,
			 &rail->local_ep_name_len);
	if (res == -FI_ETOOSMALL) {
		NCCL_OFI_WARN("Endpoint's address length (%zu) is larger than supplied buffer length (%d)",
			      rail->local_ep_name_len, MAX_EP_ADDR);
		return -EINVAL;
	} else if (res != 0) {
		NCCL_OFI_WARN("Call to fi_getname() failed with RC: %d, ERROR: %s",
			      res, fi_strerror(-res));
		return -EINVAL;
	}

	return 0;
}


int nccl_net_ofi_rdma_ep_t::ep_rail_init(int dev_id, uint16_t rail_id,
					 nccl_net_ofi_rdma_device_rail_t *dev_rail,
					 nccl_net_ofi_rdma_domain_rail_t *domain_rail,
					 nccl_net_ofi_rdma_ep_rail_t *ep_rail,
					 nccl_net_ofi_rdma_cq_rail_t *cq_rail,
					 uint32_t tclass)
{
	int ret = 0;
	struct fi_info *rail_info = dev_rail->info;

	auto av_result = nccl_ofi_ofiutils_av_create(domain_rail->domain);
	if (OFI_UNLIKELY(av_result.is_failure())) {
		NCCL_OFI_WARN("Could not create address vector on rail %u", rail_id);
		return av_result.error_code;
	}
	ep_rail->av = std::move(av_result.resource);
	ep_rail->av_addr_cache.clear();

	if (tclass != FI_TC_UNSPEC) {
		rail_info = fi_dupinfo(rail_info);
		if (rail_info == NULL) {
			NCCL_OFI_WARN("Could not allocate new fi_info struct");
			return -ENOMEM;
		}

		rail_info->tx_attr->tclass = tclass;
	}

	auto ep_result = nccl_ofi_ofiutils_ep_create(rail_info, domain_rail->domain,
						     ep_rail->av, cq_rail->cq);
	if (tclass != FI_TC_UNSPEC) {
		fi_freeinfo(rail_info);
	}
	if (OFI_UNLIKELY(ep_result.is_failure())) {
		NCCL_OFI_WARN("Could not create Libfabric endpoint on rail %u", rail_id);
		return ep_result.error_code;
	}
	ep_rail->ofi_ep = std::move(ep_result.resource);

	ep_rail->rail_id = rail_id;

	ret = set_local_address(ep_rail->ofi_ep.get(), ep_rail);
	if (ret != 0) {
		return ret;
	}

	return 0;
}


int nccl_net_ofi_rdma_ep_t::init_rail_ofi_resources(nccl_net_ofi_rdma_device_t *device,
						    nccl_net_ofi_rdma_domain_t *domain_arg)
{
	int ret = 0;
	int dev_id = device->dev_id;
	nccl_net_ofi_rdma_device_rail_t *rail_dev;
	nccl_net_ofi_rdma_domain_rail_t *domain_rail;
	nccl_net_ofi_rdma_ep_rail_t *rail;
	nccl_net_ofi_rdma_ep_rail_t *control_rail;
	nccl_net_ofi_rdma_cq_rail_t *cq_rail;
	uint32_t tc = (ofi_nccl_use_low_lat_tc() == 0) ? FI_TC_UNSPEC : FI_TC_LOW_LATENCY;

	/* Initialize libfabic resources of cq rails */
	for (uint16_t rail_id = 0; rail_id != device->num_rails; ++rail_id) {
		domain_rail = domain_arg->rdma_domain_get_rail(rail_id);
		cq_rail = this->rdma_endpoint_get_cq_rail(rail_id);

		/* If there is no parent endpoint to reuse CQ, create a dedicated
		 * completion queue for each Libfabric endpoint rail
		 */
		struct fi_cq_attr cq_attr = {};
		cq_attr.format = FI_CQ_FORMAT_DATA;
		cq_attr.size = ofi_nccl_cq_size();
		auto cq_result = nccl_ofi_ofiutils_cq_create(domain_rail->domain, &cq_attr);
		if (OFI_UNLIKELY(cq_result.is_failure())) {
			NCCL_OFI_WARN("Couldn't open CQ. RC: %d, ERROR: %s",
				      cq_result.error_code, fi_strerror(-cq_result.error_code));
			throw std::runtime_error("RDMA endpoint rail init: ofi cq creation failed");
		}

		cq_rail->rail_id = rail_id;
		cq_rail->cq = std::move(cq_result.resource);
	}

	/* Initialize libfabric resources of endpoint rails */
	for (uint16_t rail_id = 0; rail_id != device->num_rails; ++rail_id) {
		rail_dev = device->rdma_device_get_rail(rail_id);
		domain_rail = domain_arg->rdma_domain_get_rail(rail_id);
		rail = this->rdma_endpoint_get_rail(rail_id);
		cq_rail = this->rdma_endpoint_get_cq_rail(rail_id);

		ret = nccl_net_ofi_rdma_ep_t::ep_rail_init(dev_id, rail_id, rail_dev, 
							   domain_rail, rail, cq_rail, FI_TC_UNSPEC);
		if (ret != 0) {
			NCCL_OFI_WARN("Initializing rail %d failed", rail_id);
			return ret;
		}
	}

	/* Initialize libfabric resources of endpoint control rails */
	for (uint16_t rail_id = 0; rail_id != this->num_control_rails; ++rail_id) {
		rail_dev = device->rdma_device_get_rail(rail_id);
		domain_rail = domain_arg->rdma_domain_get_rail(rail_id);
		rail = rdma_endpoint_get_rail(rail_id);
		control_rail = rdma_endpoint_get_control_rail(rail_id);
		cq_rail = this->rdma_endpoint_get_cq_rail(rail_id);

		ret = nccl_net_ofi_rdma_ep_t::ep_rail_init(dev_id, rail_id, rail_dev,
							   domain_rail, control_rail, cq_rail, tc);
		if (ret != 0) {
			NCCL_OFI_WARN("Initializing control rail %d failed", rail_id);
			return ret;
		}
	}

	return ret;
}


nccl_net_ofi_rdma_ep_t::~nccl_net_ofi_rdma_ep_t()
{
	nccl_net_ofi_rdma_device_t *device = this->rdma_endpoint_get_device();

	if (this->cm) {
		delete this->cm;
		this->cm = nullptr;
	}

	if (this->scheduler) {
		delete this->scheduler;
		this->scheduler = nullptr;
	}

	/* Ideally we would "un-post" the rx buffers, but this
	 * should be accomplished by closing the endpoint.
	 *
	 * In FI_MR_ENDPOINT mode the libfabric spec requires that MRs bound to
	 * an endpoint are closed before the endpoint itself.  fini_rx_buffers()
	 * deregisters per-endpoint MRs, so it must run before
	 * release_rdma_ep_resources() in that mode.  For non-endpoint-MR
	 * providers the original order is preserved.
	 */
	int err_code;
	if (endpoint_mr) {
		err_code = this->fini_rx_buffers();
		if (err_code != 0) {
			NCCL_OFI_WARN("rdma endpoint destructor: tearing down freelists failed, rc %d", err_code);
		}

		this->release_rdma_ep_resources(device->dev_id);
	} else {
		this->release_rdma_ep_resources(device->dev_id);

		err_code = this->fini_rx_buffers();
		if (err_code != 0) {
			NCCL_OFI_WARN("rdma endpoint destructor: tearing down freelists failed, rc %d", err_code);
		}
	}

	err_code = nccl_net_ofi_mutex_destroy(&this->pending_reqs_lock);
	if (err_code != 0) {
		NCCL_OFI_WARN("rdma endpoint destructor: destroying pending_reqs_lock mutex failed, rc %d", err_code);
	}
}

static inline int init_max_write_inline_size_if_not_initialized(nccl_net_ofi_rdma_device_t *device,
								nccl_net_ofi_rdma_ep_t *ep)
{
	int ret = 0;
	if (is_max_write_inline_size_initialized == false) {
		/* Overwrite default max_write_inline_size value if
		 * FI_OPT_INJECT_RMA_SIZE option is available */
		ret = get_inject_rma_size_opt(ep->rdma_endpoint_get_rail(0)->ofi_ep.get(),
					      &max_write_inline_size);
		if (ret == 0) {
			is_max_write_inline_size_initialized = true;
		} else if (ret == -FI_ENOPROTOOPT) {
			max_write_inline_size = device->rdma_device_get_rail(0)->info->tx_attr->inject_size;
			is_max_write_inline_size_initialized = true;
			ret = 0;
		} else {
			NCCL_OFI_WARN("Failed to retrieve maximum write inline size");
		}
	}
	return ret;
}


std::shared_ptr<nccl_net_ofi_ep_t> nccl_net_ofi_rdma_domain_t::create_endpoint()
{
	int ret = 0;
	nccl_net_ofi_rdma_device_t *device_ptr = this->rdma_domain_get_device();
	assert(device_ptr != nullptr);

	/* Allocate endpoint. Pass shared_from_this() so the ep
	 * holds a shared_ptr to this domain */
	auto ep = std::make_shared<nccl_net_ofi_rdma_ep_t>(
		std::static_pointer_cast<nccl_net_ofi_rdma_domain_t>(shared_from_this()));

	NCCL_OFI_TRACE(NCCL_NET, "RDMA endpoint %p for dev #%d is created", ep.get(), 
		       device_ptr->dev_id);

	/* During plugin initialization, this function is invoked the
	 * first time. Consequently, initialization function of
	 * maximum write inline size is executed on initialization
	 * path the first time, avoiding data race on
	 * `max_write_inline_size` when `get_properties()` function
	 * reads the maximum write inline size variable. */
	ret = init_max_write_inline_size_if_not_initialized(device_ptr, ep.get());
	if (ret != 0) {
		return nullptr;
	}

	return ep;
}


nccl_net_ofi_rdma_ep_t::nccl_net_ofi_rdma_ep_t(std::shared_ptr<nccl_net_ofi_rdma_domain_t> domain_arg)
	: nccl_net_ofi_ep_t(domain_arg)
{
	int ret = 0;
	nccl_net_ofi_rdma_device_t *device = domain_arg->rdma_domain_get_device();

	this->num_rails = domain_arg->num_rails;

	if (ofi_nccl_rdma_rr_ctrl_msg()) {
		/*
		 * Round robin the control message across all rails by using dedicated
		 * endpoints with CQs shared with the data endpoints.
		 */
		this->num_control_rails = domain_arg->num_rails;
	} else {
		/*
		 * Use a single rail for control messages, with a dedicated
		 * endpoint and a CQ shared with the data endpoint.
		 */
		this->num_control_rails = 1;
	}

	/* Zero-initialize the rails and control_rails array elements
	 * via the = {} initializers on the member declarations. */

	/* FI_SOURCE is requested and validated during plugin initialization
	 * whenever the CLOSE protocol is enabled. */
	this->source_auth_active = !ofi_nccl_disable_close_message();

	ret = nccl_net_ofi_mutex_init(&this->pending_reqs_lock, NULL);
	if (ret != 0) {
		NCCL_OFI_WARN("Mutex initialization failed: %s", strerror(ret));
		throw std::runtime_error("rdma endpoint constructor: mutex initialization failed");
	}

	this->ctrl_rx_buff_size = std::max({sizeof(nccl_ofi_rdma_connection_info_t),
				      sizeof(nccl_net_ofi_rdma_close_msg_t)});
	this->eager_send_size = device->eager_support ? ofi_nccl_eager_max_size() : 0;
	/* Work around EFA provider bug around posting 0 byte rx buffers by not
	   posting 0 byte rx buffers */
	this->eager_rx_buff_size = (this->eager_send_size <= 0) ?
		EAGER_RX_BUFFER_ALIGNMENT : this->eager_send_size + NCCL_OFI_EAGER_HEADER_SIZE;

	ret = this->init_rail_ofi_resources(device, domain_arg.get());
	if (ret != 0) {
		throw std::runtime_error("rdma endpoint constructor: initializing rails failed");
	}

	ret = this->init_rx_buffers();
	if (ret != 0) {
		NCCL_OFI_WARN("Preparation of rx buffers failed");
		throw std::runtime_error("rdma endpoint constructor: initializing rx_buffers failed");
	}

	/* Connection manager for this endpoint */
	this->cm = new nccl_ofi_connection_manager
		(*domain_arg, *this, sizeof(nccl_ofi_rdma_connection_info_t));

	/* Create scheduler */
	this->scheduler = new nccl_net_ofi_threshold_scheduler(this->num_rails);
}


nccl_net_ofi_rdma_domain_t::~nccl_net_ofi_rdma_domain_t()
{
	/* Check for leaked endpoints. With weak_ptr entries, expired
	 * entries are harmless (stale cache). But a live weak_ptr
	 * means a comm still holds a shared_ptr to an ep, which
	 * indicates a leak. */
	for (auto &entry : this->ep_table) {
		if (!entry.second.expired()) {
			NCCL_OFI_INFO(NCCL_NET,
				       "Endpoint for key %ld is still alive at RDMA domain cleanup",
				       entry.first);
		}
	}
	this->release_all_ep();
}


nccl_net_ofi_rdma_domain_t::nccl_net_ofi_rdma_domain_t(nccl_net_ofi_rdma_device_t *device_arg,
						       unsigned int domain_key_arg)
	: nccl_net_ofi_domain_t(device_arg, domain_key_arg)
{
	if (OFI_UNLIKELY(device_arg == nullptr)) {
		NCCL_OFI_WARN("Invalid device provided");
		throw std::runtime_error("RDMA domain constructor: invalid device provided");
	}

	this->num_rails = device_arg->num_rails;

	for (uint16_t i = 0; i < this->num_rails ; i++) {
		nccl_net_ofi_rdma_device_rail_t *device_rail = device_arg->rdma_device_get_rail(i);
		nccl_net_ofi_rdma_domain_rail_t *domain_rail = this->rdma_domain_get_rail(i);

		domain_rail->rail_id = i;

		auto domain_result = nccl_ofi_ofiutils_domain_create(device_rail->fabric, device_rail->info);
		if (OFI_UNLIKELY(domain_result.is_failure())) {
			NCCL_OFI_WARN("Couldn't open a fabric access domain. RC: %d, ERROR: %s",
				      domain_result.error_code, fi_strerror(-domain_result.error_code));
			throw std::runtime_error("RDMA domain constructor: ofi domain creation failed");
		}
		domain_rail->domain = std::move(domain_result.resource);
	}
}

nccl_net_ofi_domain_t *nccl_net_ofi_rdma_device_t::create_domain(unsigned int domain_key)
{

	auto *domain = new nccl_net_ofi_rdma_domain_t(this, domain_key);

	return domain;
}


int nccl_net_ofi_rdma_device_t::init_device_rail_ofi_resources(nccl_net_ofi_rdma_device_rail_t *rail_dev)
{
	/* Create fabric */
	auto fabric_result = nccl_ofi_ofiutils_fabric_create(rail_dev->info);
	if (OFI_UNLIKELY(fabric_result.is_failure())) {
		NCCL_OFI_WARN("Couldn't open a fabric provider using ofiutils helper. RC: %d, ERROR: %s",
			      fabric_result.error_code, fi_strerror(-fabric_result.error_code));
		return fabric_result.error_code;
	}
	rail_dev->fabric = std::move(fabric_result.resource);

	return 0;
}


int nccl_net_ofi_rdma_device_t::device_prepare_for_connection()
{
	int ret = 0;

	for (auto& rail : this->device_rails) {
		ret = this->init_device_rail_ofi_resources(&rail);
		if (ret != 0) {
			return ret;
		}
	}

	return ret;
}


void nccl_net_ofi_rdma_device_t::release_device_ofi_resources()
{
	for (auto& rail : this->device_rails) {
		if (rail.info) {
			fi_freeinfo(rail.info);
		}
	}
}


int nccl_net_ofi_rdma_device_t::create_device_rail_array(struct fi_info *info_list,
							 int num_infos)
{
	for (int i = 0 ; i < num_infos ; i++) {
		if (info_list == nullptr) {
			goto error;
		}

		/* Duplicate NIC info */
		this->device_rails[i].info = fi_dupinfo(info_list);
		if (this->device_rails[i].info == nullptr) {
			goto error;
		}
		/* Libfabric documnetation is not clear if next is
		 * copied or not with fi_dupinfo(), so assume the
		 * worst */
		this->device_rails[i].info->next = nullptr;

		info_list = info_list->next;
	}

	return 0;

error:
	for (int i = 0 ; i < num_infos ; i++) {
		if (device_rails[i].info != nullptr) {
			fi_freeinfo(device_rails[i].info);
		}
	}
	return -EINVAL;
}


nccl_net_ofi_rdma_device_t::~nccl_net_ofi_rdma_device_t()
{
	/* Check for leaked domains. Expired weak_ptrs are harmless
	 * stale cache entries. Live ones indicate a leak. */
	for (auto &entry : this->domain_table) {
		if (!entry.second.expired()) {
			NCCL_OFI_INFO(NCCL_NET,
				       "Domain for key %u is still alive at RDMA device cleanup",
				       entry.first);
		}
	}
	this->release_all_domain_and_ep();

#if HAVE_NVTX_TRACING
	if (ofi_nccl_nvtx_trace_dimension() == NVTX_TRACE_DIMENSION::PER_DEV) {
		for (int i = 0; i < this->num_rails; ++i) {
			nvtxDomainDestroy(this->nvtx_domain[i]);
		}
	}
#endif

	this->release_device_ofi_resources();
}


/**
 * Create an rdma device object
 */
nccl_net_ofi_rdma_device_t::nccl_net_ofi_rdma_device_t(nccl_net_ofi_plugin_t *plugin_arg,
							int device_id,
							struct fi_info *info_list,
							const nccl_ofi_topo_t *topo)
	: nccl_net_ofi_device_t(plugin_arg, device_id, info_list),
	  num_comm_ids(static_cast<uint32_t>(NCCL_OFI_RDMA_MAX_COMMS)),
	  comm_idpool(num_comm_ids),
	  comms(NCCL_OFI_RDMA_MAX_COMMS, nullptr)

{
	int ret = 0;
	size_t length = 0, target_length;

	/* at this point, we can safely call the destructor to clean
	 * up */

	/* allow the user to force the number of rails used by the
	 * device.  If the target number is smaller than the number of
	 * rails, just pick the first target_length rails.  If the
	 * target number is larger than the number of rails, require
	 * the target number to be a multiple of the actual, so that
	 * we don't have to make crazy complicated load balancing
	 * code.  We intentionally order the expanded list of infos
	 * (ie rails) to be A, B, C, A, B, C rather than A, A, B, B,
	 * C, C so that the round-robin scheduling mode alternates
	 * between NICs, rather than sending target_length/length
	 * messages on the same NIC before moving to the next NIC.
	 */
	length = ofi_info_list_length(info_list);
	target_length = ofi_nccl_force_num_rails();
	if (target_length != 0) {
		size_t original_length = length;
		if (length > target_length) {
			length = target_length;
		} else if (target_length % length != 0) {
			NCCL_OFI_WARN("Number of forced rails (%zu) not a multiple of numer of rails (%zu)",
				      target_length, length);
			throw std::runtime_error("RDMA device constructor: invalid forced rails");
		} else if (target_length > length) {
			struct fi_info *iter = info_list;
			struct fi_info *new_list = NULL;
			struct fi_info *prev = NULL;
			for (size_t i = 0 ; i < target_length ; i++) {
				struct fi_info *tmp = fi_dupinfo(iter);
				if (tmp == NULL) {
					NCCL_OFI_WARN("Error creating duplicate info");
					throw std::runtime_error("RDMA device constructor: fi_dupinfo failed");
				}

				if (new_list == NULL) {
					new_list = tmp;
				} else {
					prev->next = tmp;
				}
				prev = tmp;

                                iter = iter->next;
				if (iter == NULL) {
					iter = info_list;
				}
			}

                        length = target_length;
			info_list = new_list;
		}
		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "Created device with %zu rails (originally found %zu rails)",
			      length, original_length);
	} else {
		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "Created device with %zu rails", length);
	}

	/* Set NIC information */
	this->num_rails = length;

	this->device_rails = std::vector<nccl_net_ofi_rdma_device_rail_t>();
	this->device_rails.resize(length);

	ret = this->create_device_rail_array(info_list, length);
	if (ret != 0) {
		NCCL_OFI_WARN("Failed to create device rail array from NIC info list");
		throw std::runtime_error("RDMA device constructor: device rail array creation failed");
	}

	/* Initialize libfabric resources of rdma device */
	ret = this->device_prepare_for_connection();
	if (ret != 0) {
		NCCL_OFI_WARN("preparing for connection failed: %s",
			      strerror(-ret));
		throw std::runtime_error("RDMA device constructor: connection prep failed");
	}

	/* NVTX domain */
#if HAVE_NVTX_TRACING
	if (ofi_nccl_nvtx_trace_dimension() == NVTX_TRACE_DIMENSION::PER_DEV) {
		for (int i = 0; i < this->num_rails; ++i) {
			/* Create nvtx domain */
			char buf[64];
			snprintf(buf, 64, "aws-ofi-nccl dev %d_%d", dev_id, i);
			this->nvtx_domain[i] = nvtxDomainCreateA(buf);
		}
	}
#endif
}


static void get_hints(struct fi_info *hints)
{
	hints->caps = 0;

	/* Primary Capabilities */
	hints->caps = FI_MSG | FI_RMA | FI_HMEM;

	/* Primary Modifiers.  Explicitly do not request any primary
	 * modifiers, as we need send/recv, read, and write
	 */

	/* Secondary Capabilities.  local comm is needed both for the
	 * rx buffer cleanup and if peer to peer is disabled at
	 * the NCCL level.  */
	hints->caps |= FI_LOCAL_COMM | FI_REMOTE_COMM;

	/* CLOSE source authentication requires completion source addresses.
	 * Keep wildcard posting; FI_DIRECTED_RECV is intentionally not requested. */
	if (!ofi_nccl_disable_close_message()) {
		hints->caps |= FI_SOURCE;
	}

	hints->mode = FI_CONTEXT | FI_CONTEXT2;

	hints->ep_attr->type = FI_EP_RDM;

	hints->domain_attr->mr_mode = FI_MR_LOCAL | FI_MR_HMEM | FI_MR_VIRT_ADDR |
		FI_MR_ALLOCATED | FI_MR_PROV_KEY | FI_MR_ENDPOINT;
	hints->domain_attr->mr_key_size = (size_t) ofi_nccl_mr_key_size();
	hints->domain_attr->threading = FI_THREAD_COMPLETION;

	/* We hard poll for completion, but if a provider is faster with async
	 * progress, then we don't really care and should let it do that. At
	 * least one provider has an issue with progress manual and internal
	 * acks during shutdown, so allow users to override requested model. */
	hints->domain_attr->control_progress = nccl_ofi_translate_progress_enum(ofi_nccl_progress_model.get());
	hints->domain_attr->data_progress = nccl_ofi_translate_progress_enum(ofi_nccl_progress_model.get());

	/* The RDMA transport requires fi_writedata support with 32 bits (4
	   bytes) of immediate data */
	hints->domain_attr->cq_data_size = 4;
}


nccl_net_ofi_rdma_plugin_t::~nccl_net_ofi_rdma_plugin_t()
{
	if (r_comm_cleanup_list != nullptr) {
		delete r_comm_cleanup_list;
		r_comm_cleanup_list = nullptr;
	}

	if (s_comm_cleanup_list != nullptr) {
		delete s_comm_cleanup_list;
		s_comm_cleanup_list = nullptr;
	}

	delete[] flush_sentinel;
}


int nccl_net_ofi_rdma_plugin_t::complete_init()
{
	nccl_ofi_topo_data_iterator_t data_iter;
	int ret;

	if (this->topo->max_group_size > 1) {
		ret = write_topo_file(this->topo);
		if (ret != 0) {
			NCCL_OFI_WARN("Failed to write NCCL topology file");
			return ret;
		}
	}

	/* Initialize user data iterator */
	ret = nccl_ofi_topo_set_to_begin(this->topo, &data_iter);
	if (ret != 0) {
		NCCL_OFI_WARN("Failed to set iterator to begin of user data vector");
		return ret;
	}

	/* Allocate and initialize nccl_net devices */
	for (size_t dev_id = 0; dev_id != this->get_num_devices(); ++dev_id) {
		struct fi_info *info_list;

		/* Retrieve NIC info list from topology */
		info_list = nccl_ofi_topo_next_info_list(&data_iter);
		/* Verify NIC info list from topology */
		if (!info_list) {
			NCCL_OFI_WARN("Unable to retrieve next NIC info list from topology");
			return -EINVAL;
		}

		/* Allocate device */
		auto *device = new nccl_net_ofi_rdma_device_t(this,
							      static_cast<int>(dev_id),
							      info_list,
							      this->topo);

		ret = this->assign_device(dev_id, device);
		if (ret != 0) {
			NCCL_OFI_WARN("Assigning device %ld failed", dev_id);
			return ret;
		}
	}

	return 0;
}


nccl_net_ofi_rdma_plugin_t::nccl_net_ofi_rdma_plugin_t(struct fi_info *provider_list, nccl_ofi_topo_t *global_topo)
	: nccl_net_ofi_plugin_t(global_topo)
{
	int ret = 0;
	int num_devices = 0;

	/* Use topology parameter directly; the caller sets plugin->topo
	 * to a non-owning pointer after construction. */

	ret = nccl_ofi_topo_populate(global_topo, provider_list);
	if (ret != 0) {
		NCCL_OFI_WARN("Failed to populate topology");
		throw std::runtime_error("rdma plugin constructor: topology population failed");
	}

	ret = nccl_ofi_topo_group(global_topo);
	if (ret != 0) {
		NCCL_OFI_WARN("Failed to group NICs");
		throw std::runtime_error("rdma plugin constructor: NIC grouping failed");
	}

	if (global_topo->max_group_size < 1 || global_topo->max_group_size > MAX_NUM_RAILS) {
		NCCL_OFI_WARN("Unexpected topo group size of %d (minimum 1, maximum %d)",
			      global_topo->max_group_size, MAX_NUM_RAILS);
		throw std::runtime_error("rdma plugin constructor: invalid topo group size");
	}

	ret = nccl_ofi_topo_num_info_lists(global_topo, &num_devices);
	if (ret != 0) {
		throw std::runtime_error("rdma plugin constructor: failed to get num info lists");
	} else if (num_devices <= 0)  {
		NCCL_OFI_WARN("Topology reported unexpected number of devices. "
			      "Expected value larger than zero but got %i",
			      num_devices);
		throw std::runtime_error("rdma plugin constructor: invalid number of devices");
	}

	/* Properly resize the empty p_devs vector with the derived number of Libfabric providers */
	this->p_devs.resize(num_devices);

	/* TODO: we should probably have an rdma_plugin object and put globals
	   such as these there. */
	s_comm_cleanup_list = new std::deque<nccl_net_ofi_rdma_send_comm*>;
	r_comm_cleanup_list = new std::deque<nccl_net_ofi_rdma_recv_comm*>;
}


int nccl_net_ofi_rdma_init(const char *provider_filter,
			   nccl_net_ofi_plugin_t **plugin_p,
			   bool *found_multiple_rails,
			   nccl_ofi_topo_t *topo)
{
	int ret = 0;
	struct fi_info *provider_list = NULL;
	unsigned int num_providers;
	nccl_net_ofi_rdma_plugin_t *plugin = NULL;
	struct fi_info *hints;
	uint32_t api_version = 0;

	*found_multiple_rails = false;

	hints = fi_allocinfo();
	if (hints == NULL) {
		NCCL_OFI_WARN("Allocation of fi_info failed");
		return -FI_ENOMEM;
	}

	get_hints(hints);
	/*
	 * Select libfabric API version.
	 *   - GDAKI: hard requirements — CUDA, DMA-BUF, libfabric 2.5+.
	 *     The proxy domain opened here is reused by the GDAKI plugin,
	 *     so the domain must be created with the 2.5 ABI to expose the
	 *     EFA hardware-counter ops via fi_open_ops. Fail loudly if any
	 *     prerequisite is missing.
	 *   - Proxy: 1.20 with DMA-BUF (FI_MR_DMABUF support), 1.18 otherwise.
	 */
	if (ofi_nccl_gin_type.get() == GIN_TYPE::GDAKI) {
#if !HAVE_CUDA
		NCCL_OFI_WARN("OFI_NCCL_GIN_TYPE=GDAKI set but plugin built without CUDA");
		return -FI_EINVAL;
#endif
		if (!nccl_ofi_dmabuf_viable()) {
			NCCL_OFI_WARN("OFI_NCCL_GIN_TYPE=GDAKI set but DMA-BUF is not viable");
			return -FI_EINVAL;
		}
		api_version = FI_VERSION(2, 5);
	} else {
		api_version = nccl_ofi_dmabuf_viable() ? FI_VERSION(1, 20) : FI_VERSION(1, 18);
	}
	ret = nccl_ofi_ofiutils_get_providers(provider_filter, api_version, hints,
					      &provider_list, &num_providers);
	if (ret == 0) {
		NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET, "Using Libfabric %u.%u API, with %s support",
			       FI_MAJOR(api_version),
			       FI_MINOR(api_version),
			       FI_VERSION_GE(api_version, FI_VERSION(1, 20)) ? "DMA-BUF" : "GPUDirect RDMA");
		/* The 1.18 API allows providers to use CUDA to
		 * support HMEM pointers, so just having HMEM doesn't
		 * tell us anything about the usability of CUDA
		 * pointers with NCCL.  So leave the state unknown
		 * until we create an endpoint and try to disable
		 * CUDA
		 */
		NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET,
			       "Using Libfabric 1.18 API, with GPUDirect RDMA support");
		support_gdr = GDR_UNKNOWN;
	} else if (ret == -FI_ENODATA) {
		if (!ofi_nccl_disable_close_message()) {
			NCCL_OFI_WARN("No eligible providers support FI_SOURCE, which is "
				      "required when OFI_NCCL_DISABLE_CLOSE_MESSAGE=0");
		} else {
			NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "No eligible providers were found");
		}
		return ret;
	} else {
		NCCL_OFI_WARN("OFI fi_getinfo() call failed: %s", fi_strerror(ret));
		return ret;
	}
	fi_freeinfo(hints);

	if (!ofi_nccl_disable_close_message()) {
		for (struct fi_info *info = provider_list; info != nullptr; info = info->next) {
			if (OFI_UNLIKELY((info->caps & FI_SOURCE) == 0)) {
				NCCL_OFI_WARN("Provider %s does not support FI_SOURCE, required "
					      "when OFI_NCCL_DISABLE_CLOSE_MESSAGE=0",
					      info->fabric_attr && info->fabric_attr->name ?
					      info->fabric_attr->name : "unknown");
				return -ENOTSUP;
			}

			const char *fabric_name = info->fabric_attr ?
				info->fabric_attr->name : nullptr;
			if (fabric_name != nullptr && strcmp(fabric_name, "efa-direct") == 0) {
				NCCL_OFI_WARN("CLOSE protocol is not supported on efa-direct; "
					      "use EFA SRD or set OFI_NCCL_DISABLE_CLOSE_MESSAGE=1");
				return -ENOTSUP;
			}
		}
	}

	ret = nccl_net_ofi_query_provider_capabilities(provider_list, num_providers);
	if (ret != 0) {
		NCCL_OFI_WARN("Querying provider capabilities failed: %d", ret);
		return ret;
	}

	if ((ssize_t)ofi_nccl_eager_max_size() > (ssize_t)ofi_nccl_min_stripe_size()) {
		NCCL_OFI_WARN("Invalid value for EAGER_MAX_SIZE");
		return -ENOTSUP;
	}

	/* We requested 4 bytes for cq_data_size. getinfo should not have
	   returned a provider that doesn't meet this requirement, but double
	   check here. */
	if (provider_list->domain_attr->cq_data_size < 4) {
		NCCL_OFI_WARN("Provider does not support 4 bytes of immediate data, required for RDMA transport");
		return -ENOTSUP;
	}

	/* 
	* NCCL Net v9 API Optimization for LL/LL128 Protocols
	* 
	* Background:
	* When using LL (Low Latency) or LL128 protocols, NCCL sets the request pointer 
	* to NCCL_NET_OPTIONAL_RECV_COMPLETION in irecv() calls. This indicates that 
	* the plugin can complete a receiver request early without plugin explicitly
	* polling the CQ to validate data arrival. This is achievable because NCCL itself
	* following LL protocol semantics will validate data arrival by checking the flag bytes.
	*
	* Plugin Optimization Details:
	* 1. Receiver Side:
	*    - Marks request completion immediately after CTRL message send completion
	*    - Does not wait for RDMA write operation completion
	*
	* 2. Sender Side:
	*    - Uses fi_write instead of fi_writedata, to eliminate unnecessary CQ entries on RX side
	*
	* Requirements:
 	* - Eager msg mode is diabled: eager_max_size == -1
	* - Provider must use FI_PROGRESS_AUTO data progress model
	*/
	if (ofi_nccl_early_completion.get_source() == ParamSource::DEFAULT) {
		if (!data_progress_auto) {
			NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET,
				       "Early completion disabled due to progress model");
			ofi_nccl_early_completion.set(false);
		} else if (ofi_nccl_eager_max_size() >= 0) {
			NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET,
				       "Early completion disabled because eager is enabled");
			ofi_nccl_early_completion.set(false);
		} else {
			ofi_nccl_early_completion.set(true);
		}
	} else if (ofi_nccl_early_completion.get_source() == ParamSource::ENVIRONMENT &&
		   ofi_nccl_early_completion.get() && !data_progress_auto) {
		NCCL_OFI_WARN("Failed configuration of EARLY_COMPLETION due to provider data progress model is not FI_PROGRESS_AUTO");
		return -ENOTSUP;
	}
	early_completion = ofi_nccl_early_completion.get();

	if (early_completion && ofi_nccl_eager_max_size() != -1) {
		NCCL_OFI_WARN("Conflicted configuration of EARLY_COMPLETION and EAGER_MAX_SIZE");
		return -ENOTSUP;
	}

	plugin = new nccl_net_ofi_rdma_plugin_t(provider_list, topo);

	/**
	 * NCCL's topology detection will set NIC PCIe link speed based on the
	 * "leader" NIC for the GPU. For multi-rail platforms, we increase the
	 * link speed reported to NCCL to account for the other rails. This
	 * requires generating a topology file that will be passed to NCCL.
	 */
	if (topo->max_group_size > 1) {
		*found_multiple_rails = true;
	}

	flush_sentinel_size = NCCL_OFI_DEFAULT_CPU_CACHE_LINE_SIZE / sizeof(uint64_t);
	flush_sentinel = new uint64_t[flush_sentinel_size];
	for (ssize_t i = 0; i < flush_sentinel_size; i++) {
		flush_sentinel[i] = NCCL_OFI_RDMA_FLUSH_BUFFER_SENTINEL_VAL;
	}

	*plugin_p = plugin;

	return ret;
}
