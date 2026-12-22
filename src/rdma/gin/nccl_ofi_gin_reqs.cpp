/*
 * Copyright (c) 2026      Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include "rdma/gin/nccl_ofi_gin.h"
#include "rdma/gin/nccl_ofi_gin_reqs.h"
#include "rdma/gin/nccl_ofi_gin_resources.h"
#include "nccl_ofi_ofiutils.h"
#include "nccl_ofi_tracepoint.h"

int nccl_net_ofi_gin_op_req_t::op_req_ctx::handle_cq_entry(struct fi_cq_entry *cq_entry_base,
							   fi_addr_t src_addr, uint16_t rail_id)
{
	nccl_net_ofi_gin_op_req_t *req = cpp_container_of(this, &nccl_net_ofi_gin_op_req_t::ctx);
	return req->handle_cq_entry(cq_entry_base, src_addr, rail_id);
}

int nccl_net_ofi_gin_op_req_t::op_req_ctx::handle_error_entry(struct fid_cq *cq,
							      struct fi_cq_err_entry *err_entry,
							      uint16_t /*rail_id*/)
{
	nccl_net_ofi_gin_op_req_t *req = cpp_container_of(this, &nccl_net_ofi_gin_op_req_t::ctx);

	/* The request may release itself here; do not use req afterwards. */
	return req->handle_error_completion(cq, err_entry);
}

int nccl_net_ofi_gin_op_req_t::handle_error_completion(struct fid_cq *cq,
						       struct fi_cq_err_entry *err_entry)
{
	int ret = 0;

	if (err_entry->err == FI_ECANCELED) {
		/* Closing an EP with posted receives will (erroneously) generate
		   cancellation events for the posted receives with the EFA provider
		   in Libfabric versions prior to 1.22. These events are harmless
		   and can be ignored.

		   With Libfabric 1.22 and later, we shouldn't get these cancel
		   events at all. The plugin does not explicitly call fi_cancel. */
		return 0;
	}

	NCCL_OFI_WARN(
		"Request %p completed with error. RC: %d. Flags: %ld. Error: %d (%s). Completed length: %ld",
		this, err_entry->err, err_entry->flags, err_entry->prov_errno,
		fi_cq_strerror(cq, err_entry->prov_errno, err_entry->err_data, NULL, 0),
		(long)err_entry->len);

	/*
	 * Libfabric error codes directly map to ISO C errno values for standard
	 * error codes up to FI_ERRNO_OFFSET, and libfabric-specific error codes
	 * beyond. nccl_net_ofi_retval_translate() will figure out how to deal
	 * with these, so it is safe to pass up the err with its sign negated.
	 * However, any special-handling for prov_errno should be handled here.
	 */
	ret = -(err_entry->err);

	return ret;
}

int nccl_net_ofi_gin_op_req_t::handle_post_error(int rc, bool *released)
{
	*released = false;
	return rc;
}

int nccl_ofi_gin_retry_pending_reqs(std::deque<nccl_net_ofi_gin_op_req_t *> &pending_requests)
{
	for (auto it = pending_requests.begin(); it != pending_requests.end();) {
		auto req = *it;
		int ret = req->post();
		if (ret == 0) {
			it = pending_requests.erase(it);
		} else if (ret == -FI_EAGAIN) {
			return 0;
		} else {
			/* No completion follows a rejected post, so a request that
			   released itself leaves the queue here. */
			bool released = false;
			ret = req->handle_post_error(ret, &released);
			if (!released) {
				return ret;
			}
			it = pending_requests.erase(it);
			if (ret != 0) {
				return ret;
			}
		}
	}

	return 0;
}

/* Receive requests */
nccl_net_ofi_gin_recv_req_t::nccl_net_ofi_gin_recv_req_t(nccl_ofi_gin_resources &resources_arg,
							 nccl_ofi_gin_ep_rail_t &rail_arg)
    : nccl_net_ofi_gin_op_req_t(), resources(resources_arg), rail(rail_arg)
{
	rx_buff_elem = resources.get_rx_buff_fl()->entry_alloc();
	if (!rx_buff_elem) {
		NCCL_OFI_WARN("Failed to allocate rx buffer freelist entry");
		throw std::runtime_error("Failed to allocate rx buffer freelist entry");
	}
}

nccl_net_ofi_gin_recv_req_t::~nccl_net_ofi_gin_recv_req_t()
{
	resources.get_rx_buff_fl()->entry_free(rx_buff_elem);
}

int nccl_net_ofi_gin_recv_req_t::handle_cq_entry(struct fi_cq_entry *cq_entry_base,
						 fi_addr_t src_addr, uint16_t rail_id_arg)
	/* ep_lock is held by the process_cq() caller, but TSA cannot verify
	   this for two reasons:
	   1. Virtual dispatch: the base class handle_cq_entry() has no
	      REQUIRES annotation (would need a mutex ref in the base context).
	   2. Lock alias: this function accesses ep_lock as
	      resources.get_ep().ep_lock, while callees (e.g.
	      handle_signal_write_completion) require it as
	      gin_comm.resources.get_ep().ep_lock. These are the same mutex
	      at runtime (all comms on an endpoint share one resources object),
	      but TSA does syntactic expression matching and cannot prove the
	      alias through the dynamic get_comm() lookup. */
	NO_THREAD_SAFETY_ANALYSIS
{
	assert(this->rail.rail_id == rail_id_arg);

	auto *cq_entry = reinterpret_cast<struct fi_cq_data_entry *>(cq_entry_base);

	int ret = 0;

	if (cq_entry->flags & FI_REMOTE_WRITE) {
		/* RDMA write-immediate completion */
		uint16_t comm_id = GIN_IMM_GET_COMM_ID(cq_entry->data);
		auto *gin_comm = resources.get_comm(comm_id);
		if (OFI_UNLIKELY(gin_comm == nullptr)) {
			/* The comm is closed. Drop the message and repost the buffer. */
			NCCL_OFI_TRACE(NCCL_NET, "Dropped message for closed comm id %u", comm_id);
			return post_or_add_pending();
		}

		ret = gin_comm->handle_signal_write_completion(cq_entry, src_addr, rail_id_arg);
		if (ret != 0) {
			NCCL_OFI_WARN("gin_handle_signal_write_completion failure");
			return ret;
		}
	} else {
		/* Dispatch by msg_type — at offset 0 in both message structs. */
		auto *ack_msg = static_cast<gin_ack_msg_t *>(rx_buff_elem->ptr);
		auto msg_type = static_cast<gin_msg_type_t>(ack_msg->msg_type);
		if (msg_type == GIN_MSG_TYPE_ACK) {
			auto *gin_comm = resources.get_comm(ack_msg->ack_comm_id);
			if (OFI_UNLIKELY(gin_comm == nullptr)) {
				/* The comm is closed. Drop the message and repost the buffer. */
				NCCL_OFI_TRACE(NCCL_NET,
					       "Dropped message for closed comm id %u",
					       static_cast<unsigned int>(ack_msg->ack_comm_id));
				return post_or_add_pending();
			}

			ret = gin_comm->handle_ack_completion(ack_msg, src_addr, rail_id_arg);
			if (OFI_UNLIKELY(ret != 0)) {
				NCCL_OFI_WARN("handle_ack_completion failure");
				return ret;
			}
		} else if (msg_type == GIN_MSG_TYPE_METADATA) {
			auto *msg = static_cast<nccl_net_ofi_gin_signal_metadata_msg_t *>(
				rx_buff_elem->ptr);

			auto *gin_comm = resources.get_comm(msg->header.remote_comm_id);
			if (OFI_UNLIKELY(gin_comm == nullptr)) {
				/* The comm is closed. Drop the message and repost the buffer. */
				NCCL_OFI_TRACE(
					NCCL_NET,
					"Dropped message for closed comm id %u",
					static_cast<unsigned int>(msg->header.remote_comm_id));
				return post_or_add_pending();
			}

			ret = gin_comm->handle_signal_metadata_completion(
				msg, src_addr, rail_id_arg);
			if (ret != 0) {
				NCCL_OFI_WARN(
					"gin_handle_signal_metadata_completion failure");
				return ret;
			}
		} else {
			NCCL_OFI_WARN("Unknown GIN message type %d", msg_type);
			return -EINVAL;
		}
	}

	/* Repost this req */
	return post_or_add_pending();
}

int nccl_net_ofi_gin_recv_req_t::post()
{
	auto *mr_handle = static_cast<nccl_ofi_gin_mr_handle_t *>(rx_buff_elem->mr_handle);
	struct fid_ep *ofi_ep = rail.ofi_ep.get();
	size_t size = sizeof(nccl_net_ofi_gin_signal_metadata_msg_t);
	void *desc = fi_mr_desc(mr_handle->get_mr(rail.rail_id));

	ssize_t rc = fi_recv(ofi_ep, rx_buff_elem->ptr, size, desc, FI_ADDR_UNSPEC, &ctx.ofi_ctx);
	if (rc != 0 && rc != -FI_EAGAIN) {
		NCCL_OFI_WARN("Failed to post recv. RC: %zd", rc);
	}

	return rc;
}

int nccl_net_ofi_gin_recv_req_t::post_or_add_pending()
{
	int ret = post();
	if (ret == -FI_EAGAIN) {
		resources.add_pending_req(this);
		ret = 0;
	}

	return ret;
}

int nccl_net_ofi_gin_sendack_req_t::handle_cq_entry(struct fi_cq_entry * /*cq_entry_base*/,
						     fi_addr_t /*src_addr*/,
						     uint16_t /*rail_id_arg*/)
{
	release();

	return 0;
}

int nccl_net_ofi_gin_sendack_req_t::handle_error_completion(struct fid_cq *cq,
							    struct fi_cq_err_entry *err_entry)
{
	int ret = 0;

	/* The peer closed its endpoint. An ACK only opens the send window of
	   the peer, so there is nothing left to do for it. */
	if (err_entry->err != FI_ENOTCONN) {
		ret = nccl_net_ofi_gin_op_req_t::handle_error_completion(cq, err_entry);
	} else {
		NCCL_OFI_TRACE(
			NCCL_NET, "ACK send request %p failed, peer endpoint is closed", this);
	}

	/* A failed ACK send is as finished as a successful one. Release it
	   the same way, or closeColl would wait forever for a completion
	   that has already been consumed. */
	release();

	return ret;
}

void nccl_net_ofi_gin_sendack_req_t::release()
{
	gin_comm.get_resources().return_req_to_pool(this);
}

int nccl_net_ofi_gin_sendack_req_t::handle_post_error(int rc, bool *released)
{
	/* Same rule as for an error entry: an ACK to a closed endpoint needs
	   no other action. */
	if (rc == -FI_ENOTCONN) {
		NCCL_OFI_TRACE(
			NCCL_NET, "ACK send request %p failed, peer endpoint is closed", this);
		rc = 0;
	} else {
		NCCL_OFI_WARN("Failed to post ACK send. RC: %d", rc);
	}

	release();
	*released = true;

	return rc;
}

int nccl_net_ofi_gin_sendack_req_t::post()
{
	auto *ack_handle =
		static_cast<nccl_ofi_gin_mr_handle_t *>(ack_elem->mr_handle);

	ssize_t rc = fi_send(ep, ack_elem->ptr, sizeof(gin_ack_msg_t),
			     fi_mr_desc(ack_handle->get_mr(rail_id)), remote_addr,
			     &ctx.ofi_ctx);

	return rc;
}

nccl_net_ofi_gin_sendack_req_t::~nccl_net_ofi_gin_sendack_req_t()
{
	ack_fl->entry_free(ack_elem);
	gin_comm.decrement_outstanding_send_reqs();
}

int nccl_ofi_rdma_gin_iputsignal_req::test(int *done)
{
	/* Snapshot state for tracing before any mutation. has_write_reqs is
	   noisy info about whether any per-rail write was still in flight at
	   the time of this test() call. */
	int has_write_reqs = (any_reqs_pending != 0);
	/* Only used when tracing is enabled. */
	(void)has_write_reqs;
	(void)peer_rank;
	(void)msg_seq_num;
	NCCL_OFI_TRACE_GIN_TEST_FUNC_BEGIN(gin_comm.get_dev(), &gin_comm, peer_rank,
					   msg_seq_num, this, has_write_reqs, 0);

	if (OFI_UNLIKELY(any_reqs_pending == 0)) {
		/* All sub-requests done; mark done and release the umbrella. */
		auto &gin_ep = gin_comm.get_resources().get_ep();
		*done = 1;
		std::lock_guard scoped_ep_lock(gin_ep.ep_lock);
		NCCL_OFI_TRACE(NCCL_NET, "Completed iputSignal seq num %hu on initiator",
			       this->msg_seq_num);
		NCCL_OFI_TRACE_GIN_IPUT_SIGNAL_END(gin_comm.get_dev(), &gin_comm, peer_rank,
						   msg_seq_num, this);
		NCCL_OFI_TRACE_GIN_TEST_FUNC_END(gin_comm.get_dev(), &gin_comm,
						 peer_rank, msg_seq_num, this, 1, 1);
		gin_comm.get_resources().return_req_to_pool(this);
		return 0;
	} else {
		/* NCCL GIN Proxy only calls test() when state->done == 0,
		 * so skip the redundant store (*done = 0) for now.
		 */
	}

	NCCL_OFI_TRACE_GIN_TEST_FUNC_END(gin_comm.get_dev(), &gin_comm,
					 peer_rank, msg_seq_num, this, *done, 0);

	/* If not done, the GIN plugin will do nothing.

	   The analogous test() call in net plugin code will progress the CQ
	   here. However, for GIN, given NCCL's current usage, this isn't
	   necessary. The GIN API has a separate ginProgress call, and NCCL's
	   progress thread will continually call `ginProgress` anyway. */

	return 0;
}

int nccl_net_ofi_gin_write_req_t::post()
{
	struct iovec iov = { .iov_base = src, .iov_len = size };
	struct fi_rma_iov rma_iov = { .addr = dest, .len = size, .key = key };
	struct fi_msg_rma msg = {};
	msg.msg_iov = &iov;
	msg.desc = &desc;
	msg.iov_count = 1;
	msg.addr = remote_addr;
	msg.rma_iov = &rma_iov;
	msg.rma_iov_count = 1;
	msg.context = &ctx.ofi_ctx;
	msg.data = imm_data;

	/* op_flags do not apply to calls that take flags, so add the level here */
	ssize_t rc = fi_writemsg(ep, &msg, flags | FI_TRANSMIT_COMPLETE);

	/* Drop FI_MORE for retry — must not remain pending in the queue */
	flags &= ~FI_MORE;

	return rc;
}

int nccl_net_ofi_gin_write_req_t::handle_cq_entry(struct fi_cq_entry * /*cq_entry_base*/,
						   fi_addr_t /*src_addr*/, uint16_t rail_id)
{
	NCCL_OFI_TRACE_GIN_WRITE_END(dev, rail_id, comm, rank, msg_seq_num, this);

	if (OFI_LIKELY(pending_flag != nullptr)) {
		*pending_flag = false;
	}

	release();

	return 0;
}

int nccl_net_ofi_gin_write_req_t::handle_error_completion(struct fid_cq *cq,
							  struct fi_cq_err_entry *err_entry)
{
	int ret = 0;
	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(comm);

	/* The peer closed its endpoint and this comm closes. Nothing waits
	   for this send. */
	if (err_entry->err == FI_ENOTCONN && gin_comm->is_closing()) {
		gin_comm->log_send_to_closed_peer(this);
	} else {
		ret = nccl_net_ofi_gin_op_req_t::handle_error_completion(cq, err_entry);
	}

	/* No other completion follows an error entry. Release the request here. */
	release();

	return ret;
}

int nccl_net_ofi_gin_write_req_t::handle_post_error(int rc, bool *released)
{
	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(comm);

	/* Same rule as for an error entry. */
	if (rc == -FI_ENOTCONN && gin_comm->is_closing()) {
		gin_comm->log_send_to_closed_peer(this);
		rc = 0;
	} else {
		NCCL_OFI_WARN("Failed call to fi_writemsg; RC: %d", rc);
	}

	release();
	*released = true;

	return rc;
}

void nccl_net_ofi_gin_write_req_t::release()
{
	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(comm);
	gin_comm->get_resources().return_req_to_pool(this);
}

nccl_net_ofi_gin_write_req_t::~nccl_net_ofi_gin_write_req_t()
{
	static_cast<nccl_ofi_rdma_gin_put_comm *>(comm)->decrement_outstanding_send_reqs();
}

int nccl_net_ofi_gin_metadata_send_req_t::post()
{
	nccl_ofi_gin_mr_handle_t *metadata_handle =
		static_cast<nccl_ofi_gin_mr_handle_t *>(metadata_elem->mr_handle);

	void *desc = fi_mr_desc(metadata_handle->get_mr(rail_id));
	struct iovec iov = { .iov_base = metadata_elem->ptr,
			     .iov_len = sizeof(nccl_net_ofi_gin_signal_metadata_msg_t) };
	struct fi_msg msg = {};
	msg.msg_iov = &iov;
	msg.desc = &desc;
	msg.iov_count = 1;
	msg.addr = remote_addr;
	msg.context = &ctx.ofi_ctx;

	/* op_flags do not apply to calls that take flags, so add the level here */
	ssize_t rc = fi_sendmsg(ep, &msg, flags | FI_TRANSMIT_COMPLETE);

	/* Drop FI_MORE for retry — must not remain pending in the queue */
	flags &= ~FI_MORE;

	return rc;
}

int nccl_net_ofi_gin_metadata_send_req_t::handle_cq_entry(struct fi_cq_entry * /*cq_entry_base*/,
							   fi_addr_t /*src_addr*/,
							   uint16_t rail_id_arg)
{
	NCCL_OFI_TRACE_GIN_METADATA_SEND_END(dev, rail_id_arg, sizeof(nccl_net_ofi_gin_signal_metadata_msg_t), comm, rank, msg_seq_num, this);

	if (OFI_LIKELY(pending_flag != nullptr)) {
		*pending_flag = false;
	}

	release();

	return 0;
}

int nccl_net_ofi_gin_metadata_send_req_t::handle_error_completion(struct fid_cq *cq,
								  struct fi_cq_err_entry *err_entry)
{
	int ret = 0;
	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(comm);

	/* The peer closed its endpoint and this comm closes. Nothing waits
	   for this send. */
	if (err_entry->err == FI_ENOTCONN && gin_comm->is_closing()) {
		gin_comm->log_send_to_closed_peer(this);
	} else {
		ret = nccl_net_ofi_gin_op_req_t::handle_error_completion(cq, err_entry);
	}

	/* No other completion follows an error entry. Release the request here. */
	release();

	return ret;
}

int nccl_net_ofi_gin_metadata_send_req_t::handle_post_error(int rc, bool *released)
{
	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(comm);

	/* Same rule as for an error entry. */
	if (rc == -FI_ENOTCONN && gin_comm->is_closing()) {
		gin_comm->log_send_to_closed_peer(this);
		rc = 0;
	} else {
		NCCL_OFI_WARN("fi_sendmsg failed with RC %d", rc);
	}

	release();
	*released = true;

	return rc;
}

void nccl_net_ofi_gin_metadata_send_req_t::release()
{
	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(comm);
	gin_comm->get_resources().return_req_to_pool(this);
}

nccl_net_ofi_gin_metadata_send_req_t::~nccl_net_ofi_gin_metadata_send_req_t()
{
	metadata_fl->entry_free(metadata_elem);
	static_cast<nccl_ofi_rdma_gin_put_comm *>(comm)->decrement_outstanding_send_reqs();
}

int nccl_net_ofi_gin_read_req_t::post()
{
	ssize_t rc = fi_read(ep, local_buf, size, desc, remote_addr,
			     remote_offset, remote_key, &ctx.ofi_ctx);

	if (rc != 0 && rc != -FI_EAGAIN) {
		NCCL_OFI_WARN("Failed call to fi_read; RC: %zd", rc);
	}

	return rc;
}

int nccl_net_ofi_gin_read_req_t::handle_cq_entry(struct fi_cq_entry * /*cq_entry_base*/,
						 fi_addr_t /*src_addr*/, uint16_t /*rail_id*/)
{
	if (OFI_LIKELY(pending_flag != nullptr)) {
		*pending_flag = false;
	}

	resources.return_req_to_pool(this);

	return 0;
}

int nccl_ofi_gin_iget_req::test(int *done)
{
	*done = 0;
	if (OFI_UNLIKELY(any_reqs_pending == 0)) {
		*done = 1;
		auto &gin_ep = resources.get_ep();
		std::lock_guard scoped_ep_lock(gin_ep.ep_lock);
		resources.return_req_to_pool(this);
	}
	/* If subrequests are still pending, NCCL's progress thread continually
	   calls ginProgress, which drives CQ processing and clears pending
	   flags as completions arrive. */

	return 0;
}

int nccl_ofi_gin_iflush_req::test(int *done)
{
	*done = 0;

	/* Poll host buffer for sentinel value — avoids waiting for CQ entries.
	   The fi_read copies the sentinel from GPU into each per-rail slot;
	   once visible here, all prior operations on that rail are fenced. */
	for (uint16_t rail_id = 0; rail_id < num_rails; rail_id++) {
		auto *slot = reinterpret_cast<volatile uint64_t *>(
			static_cast<uint8_t *>(host_buff) +
			(NCCL_OFI_DEFAULT_CPU_CACHE_LINE_SIZE * rail_id));
		if (READ_ONCE(*slot) != NCCL_OFI_GIN_FLUSH_SENTINEL_VAL) {
			return 0;
		}
	}

	*done = 1;
	auto &gin_ep = resources.get_ep();
	std::lock_guard scoped_ep_lock(gin_ep.ep_lock);
	resources.return_req_to_pool(this);
	return 0;
}
