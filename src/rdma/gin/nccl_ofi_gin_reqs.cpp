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
							      uint16_t rail_id)
{
	int ret = 0;
	if (err_entry->err == FI_ECANCELED) {
		/* Closing an EP with posted receives will (erroneously) generate
		   cancellation events for the posted receives with the EFA provider
		   in Libfabric versions prior to 1.22. These events are harmless
		   and can be ignored.

		   With Libfabric 1.22 and later, EFA should not produce these
		   events. Endpoint-MR teardown cancels posted receives, and their
		   cancellation completions retire the requests. */
		if (endpoint_mr) {
			auto *req = cpp_container_of(this, &nccl_net_ofi_gin_op_req_t::ctx);
			req->handle_cancel_completion();
		}
		return 0;
	}

	nccl_net_ofi_gin_op_req_t *req = cpp_container_of(this, &nccl_net_ofi_gin_op_req_t::ctx);

	NCCL_OFI_WARN(
		"Request %p completed with error. RC: %d. Flags: %ld. Error: %d (%s). Completed length: %ld",
		req, err_entry->err, err_entry->flags, err_entry->prov_errno,
		fi_cq_strerror(cq, err_entry->prov_errno, err_entry->err_data, NULL, 0),
		(long)err_entry->len);
	ret = -(err_entry->err);
	return ret;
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
	this->posted = false;

	/* During teardown, do not process or repost this request. */
	if (OFI_UNLIKELY(this->stopping)) {
		return 0;
	}

	if (cq_entry->flags & FI_REMOTE_WRITE) {
		/* RDMA write-immediate completion. On providers that negotiate
		 * FI_RX_CQ_DATA (e.g. EFA), unsolicited writedata completions are
		 * only ever delivered against a posted fi_recv(), so this request's
		 * op_context is valid here. Providers that don't require the mode
		 * bit route writedata completions before op_context dispatch (see
		 * nccl_ofi_rdma_gin_ep_t::gin_process_completions_writedata_routed())
		 * and never reach this path. */
		uint16_t comm_id = GIN_IMM_GET_COMM_ID(cq_entry->data);
		auto *gin_comm = resources.find_comm(comm_id);
		if (OFI_UNLIKELY(gin_comm == nullptr)) {
			NCCL_OFI_WARN(
				"Dropping posted-recv GIN remote-write completion "
				"for stale comm_id %u on rail %hu",
				comm_id, rail_id_arg);
			return post_or_add_pending();
		}

		ret = gin_comm->handle_signal_write_completion(cq_entry, src_addr, rail_id_arg);
		if (ret != 0) {
			NCCL_OFI_WARN("gin_handle_signal_write_completion failure");
			return ret;
		}
	} else {
		/* Dispatch by msg_type — at offset 0 in both message structs. */
		auto *ack_msg = static_cast<gin_ack_msg *>(rx_buff_elem->ptr);
		auto msg_type = static_cast<gin_msg_type_t>(ack_msg->msg_type);
		if (msg_type == GIN_MSG_TYPE_ACK) {
			auto *gin_comm = resources.find_comm(ack_msg->ack_comm_id);
			if (OFI_UNLIKELY(gin_comm == nullptr)) {
				NCCL_OFI_WARN(
					"Dropping posted-recv GIN ACK message "
					"for stale ack_comm_id %u on rail %hu",
					ack_msg->ack_comm_id, rail_id_arg);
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

			auto *gin_comm = resources.find_comm(msg->header.remote_comm_id);
			if (OFI_UNLIKELY(gin_comm == nullptr)) {
				NCCL_OFI_WARN(
					"Dropping posted-recv GIN metadata message "
					"for stale remote_comm_id %u on rail %hu",
					msg->header.remote_comm_id, rail_id_arg);
				return post_or_add_pending();
			}

			ret = gin_comm->handle_signal_metadata_completion(msg, src_addr,
									 rail_id_arg);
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
	if (stopping) {
		posted = false;
		return 0;
	}
	auto *mr_handle = static_cast<nccl_ofi_gin_mr_handle_t *>(rx_buff_elem->mr_handle);
	struct fid_ep *ofi_ep = rail.ofi_ep.get();
	size_t size = sizeof(nccl_net_ofi_gin_signal_metadata_msg_t);
	void *desc = fi_mr_desc(mr_handle->get_mr(rail.rail_id));

	ssize_t rc = fi_recv(ofi_ep, rx_buff_elem->ptr, size, desc, FI_ADDR_UNSPEC, &ctx.ofi_ctx);
	posted = rc == 0;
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

void nccl_net_ofi_gin_recv_req_t::stop_reposting()
{
	this->stopping = true;
}

int nccl_net_ofi_gin_recv_req_t::cancel()
{
	if (!posted) {
		return 0;
	}

	ssize_t rc = fi_cancel(&rail.ofi_ep.get()->fid, &ctx.ofi_ctx);
	if (rc == -FI_ENOENT) {
		return 0;
	}
	return static_cast<int>(rc);
}

int nccl_net_ofi_gin_sendack_req_t::handle_cq_entry(struct fi_cq_entry * /*cq_entry_base*/,
						     fi_addr_t /*src_addr*/,
						     uint16_t /*rail_id_arg*/)
{
	gin_comm.decrement_outstanding_ack_counter();

	gin_comm.get_resources().return_req_to_pool(this);

	return 0;
}

int nccl_net_ofi_gin_sendack_req_t::post()
{
	auto *ack_handle =
		static_cast<nccl_ofi_gin_mr_handle_t *>(ack_elem->mr_handle);

	ssize_t rc = fi_send(ep, ack_elem->ptr, sizeof(gin_ack_msg),
			     fi_mr_desc(ack_handle->get_mr(rail_id)), remote_addr,
			     &ctx.ofi_ctx);

	if (rc != 0 && rc != -FI_EAGAIN) {
		NCCL_OFI_WARN("Failed to post ACK send. RC: %zd", rc);
	} else if (rc == 0) {
		gin_comm.increment_outstanding_ack_counter();
	}

	return rc;
}

nccl_net_ofi_gin_sendack_req_t::~nccl_net_ofi_gin_sendack_req_t()
{
	ack_fl->entry_free(ack_elem);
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

	ssize_t rc = fi_writemsg(ep, &msg, flags);

	/* Drop FI_MORE for retry — must not remain pending in the queue */
	flags &= ~FI_MORE;

	if (OFI_UNLIKELY(rc != 0 && rc != -FI_EAGAIN)) {
		NCCL_OFI_WARN("Failed call to fi_writemsg; RC: %zd", rc);
	}

	return rc;
}

int nccl_ofi_gin_writedata_req::post()
{
	/* CXI requires fi_writedata (FI_CXI_ENABLE_WRITEDATA=1), rather than
	 * FI_REMOTE_CQ_DATA in fi_writemsg flags. Leave endpoint defaults intact. */
	ssize_t rc = fi_writedata(ep, src, size, desc, imm_data, remote_addr, dest, key,
				  &ctx.ofi_ctx);

	if (OFI_UNLIKELY(rc != 0 && rc != -FI_EAGAIN)) {
		NCCL_OFI_WARN("Failed call to fi_writedata; RC: %zd", rc);
	}

	return rc;
}

int nccl_net_ofi_gin_write_req_t::handle_cq_entry(struct fi_cq_entry * /*cq_entry_base*/,
						   fi_addr_t /*src_addr*/, uint16_t rail_id)
{
	NCCL_OFI_TRACE_GIN_WRITE_END(dev, rail_id, comm, rank, msg_seq_num, this);

	if (OFI_LIKELY(pending_flag != nullptr)) {
		*pending_flag = false;
	}

	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(comm);
	gin_comm->get_resources().return_req_to_pool(this);

	return 0;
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

	ssize_t rc = fi_sendmsg(ep, &msg, flags);

	/* Drop FI_MORE for retry — must not remain pending in the queue */
	flags &= ~FI_MORE;

	if (rc != 0 && rc != -FI_EAGAIN) {
		NCCL_OFI_WARN("fi_sendmsg failed with RC %zd", rc);
	}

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

	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(comm);
	gin_comm->get_resources().return_req_to_pool(this);

	return 0;
}

nccl_net_ofi_gin_metadata_send_req_t::~nccl_net_ofi_gin_metadata_send_req_t()
{
	metadata_fl->entry_free(metadata_elem);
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
