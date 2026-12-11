/*
 * Copyright (c) 2022-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef NCCL_OFI_PROFILING_H
#define NCCL_OFI_PROFILING_H

#include <config.h>

#if HAVE_PROFILING

#include <rdma/fi_domain.h>

#include "nccl_ofi.h"
#include "tracing_impl/nccl_ofi_profiler_v1.h"

static_assert(NCCL_OFI_PROFILE_MAX_RECVS == NCCL_OFI_MAX_RECVS,
	      "Profiler interface max receives must match NCCL_OFI_MAX_RECVS");

/* Forward declarations. */
class nccl_net_ofi_send_comm;
class nccl_net_ofi_recv_comm;
class nccl_net_ofi_rdma_send_comm;
class nccl_net_ofi_rdma_recv_comm;
class nccl_net_ofi_rdma_req;
class rdma_send_req;
class rdma_recv_req;
class rdma_eager_copy_req;
struct nccl_ofi_recv_eager_entry;

/* Global profiling events mask. */
extern uint64_t nccl_ofi_prof_events;

static inline bool nccl_ofi_prof_likely_on(uint64_t category)
{
	return OFI_LIKELY((nccl_ofi_prof_events & category) != 0);
}

static inline bool nccl_ofi_prof_unlikely_on(uint64_t category)
{
	return OFI_UNLIKELY((nccl_ofi_prof_events & category) != 0);
}

/* Map the libfabric HMEM interface used to register a buffer to the profiler memory type. */
static inline nccl_ofi_profile_mem_type_t
nccl_ofi_prof_mem_type_from_iface(enum fi_hmem_iface iface)
{
	switch (iface) {
	case FI_HMEM_SYSTEM:
		return NCCL_OFI_PROFILE_MEM_TYPE_SYSTEM;
#if HAVE_CUDA
	case FI_HMEM_CUDA:
		return NCCL_OFI_PROFILE_MEM_TYPE_CUDA;
#endif
#if HAVE_ROCM
	case FI_HMEM_ROCR:
		return NCCL_OFI_PROFILE_MEM_TYPE_ROCM;
#endif
#if HAVE_NEURON
	case FI_HMEM_NEURON:
		return NCCL_OFI_PROFILE_MEM_TYPE_NEURON;
#endif
	default:
		return NCCL_OFI_PROFILE_MEM_TYPE_UNKNOWN;
	}
}

/* Active NCCL communicator on a thread. comm_id == UINT64_MAX means none; dev_id is then -1. */
struct nccl_ofi_prof_active_comm_t {
	uint64_t comm_id;
	int dev_id;
};

static inline bool nccl_ofi_prof_same_active_comm(const nccl_ofi_prof_active_comm_t &a,
						  const nccl_ofi_prof_active_comm_t &b)
{
	return a.comm_id == b.comm_id && a.dev_id == b.dev_id;
}

/* Active NCCL communicator last reported to the profiler on this thread.
 * __thread rather than thread_local: no dynamic-init wrapper on each access. No initial-exec
 * TLS model: the plugin is dlopen()ed and static TLS space may be exhausted. */
extern __thread nccl_ofi_prof_active_comm_t nccl_ofi_prof_active_comm;

/* Out of line: makes `to` the active pair in the TLS and tells the profiler: SET with to's
 * comm_id/dev_id, or, when `to` is none, CLEAR with the comm_id/dev_id being left (`from`). */
extern void nccl_ofi_prof_switch_comm_id(const nccl_ofi_prof_active_comm_t &to,
					 const nccl_ofi_prof_active_comm_t &from);

/*
 * Makes (comm_id, dev_id) the active NCCL communicator for the rest of the scope, then restores
 * the previous pair. Scopes can nest. Calls the profiler only when the pair really changes.
 */
struct nccl_ofi_prof_active_comm_scope_t {
	nccl_ofi_prof_active_comm_scope_t(uint64_t comm_id_arg, int dev_id_arg)
	    : prev { UINT64_MAX, -1 },
	      cur { comm_id_arg, (comm_id_arg == UINT64_MAX) ? -1 : dev_id_arg }, switched(false)
	{
		/* Read the TLS only when profiling is active. */
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE)) {
			prev = nccl_ofi_prof_active_comm;
			switched = !nccl_ofi_prof_same_active_comm(cur, prev);
			if (OFI_UNLIKELY(switched)) {
				nccl_ofi_prof_switch_comm_id(cur, prev);
			}
		}
	}
	~nccl_ofi_prof_active_comm_scope_t()
	{
		if (OFI_UNLIKELY(switched)) {
			/* An inner scope must have restored our pair. */
			assert(nccl_ofi_prof_same_active_comm(nccl_ofi_prof_active_comm, cur));
			nccl_ofi_prof_switch_comm_id(prev, cur);
		}
	}
	nccl_ofi_prof_active_comm_scope_t(const nccl_ofi_prof_active_comm_scope_t &) = delete;
	nccl_ofi_prof_active_comm_scope_t &
	operator=(const nccl_ofi_prof_active_comm_scope_t &) = delete;

private:
	nccl_ofi_prof_active_comm_t prev;
	nccl_ofi_prof_active_comm_t cur;
	bool switched;
};

#define NCCL_OFI_PROF_CONCAT_(a, b) a##b
#define NCCL_OFI_PROF_CONCAT(a, b) NCCL_OFI_PROF_CONCAT_(a, b)

/* Active NCCL communicator ID = the given ID, for the rest of the scope. */
#define NCCL_OFI_PROF_ACTIVE_COMM(comm_id, dev_id)                                                 \
	nccl_ofi_prof_active_comm_scope_t NCCL_OFI_PROF_CONCAT(_nccl_ofi_prof_active_,             \
							       __LINE__)(comm_id, dev_id)

/* Active NCCL communicator = the request's communicator; unchanged if the request has none
 * (e.g. rx buffer requests, which belong to the endpoint). */
#define NCCL_OFI_PROF_ACTIVE_REQ(req)                                                              \
	NCCL_OFI_PROF_ACTIVE_COMM(((req)->comm != nullptr) ? (req)->comm->nccl_comm_id             \
							   : nccl_ofi_prof_active_comm.comm_id,    \
				  ((req)->comm != nullptr) ? (req)->dev_id                         \
							   : nccl_ofi_prof_active_comm.dev_id)

/*
 * profiling instrumentation naming convention (with some exceptions to comply with existing names):
 * nccl_ofi_prof_record_*** - record an event
 * nccl_ofi_prof_record_***_start - record synchronous event start (eager is exception)
 * nccl_ofi_prof_record_***_end - record synchronous event end (and start of async event)
 * nccl_ofi_prof_record_***_complete - record completion of asynchronous event
 */
extern void nccl_ofi_prof_initialize();
extern void nccl_ofi_prof_terminate();
extern uint32_t nccl_ofi_prof_get_local_rank();

/*
 * Synchronous events (CORE category).
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE
 */
extern void nccl_ofi_prof_record_isend_start(uint64_t comm_id, int dev_id);
extern void nccl_ofi_prof_record_isend_end(uint64_t comm_id, int dev_id);

extern void nccl_ofi_prof_record_irecv_start(uint64_t comm_id, int dev_id);
extern void nccl_ofi_prof_record_irecv_end(uint64_t comm_id, int dev_id);

extern void nccl_ofi_prof_record_test_start(uint64_t comm_id, int dev_id);
extern void nccl_ofi_prof_record_test_end(uint64_t comm_id, int dev_id);

extern void nccl_ofi_prof_record_no_send_buf(nccl_net_ofi_rdma_send_comm *comm,
					     uint16_t msg_seq_num,
					     size_t size,
					     int tag);

/*
 * Send path instrumentation.
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE
 */
extern void nccl_ofi_prof_record_send(size_t size,
				      nccl_net_ofi_rdma_send_comm *comm,
				      uint16_t msg_seq_num,
				      rdma_send_req *request,
				      nccl_net_ofi_req **nccl_req,
				      int tag,
				      uint8_t recv_idx);
extern void nccl_ofi_prof_record_send_end(rdma_send_req *request);

/*
 * Control path instrumentation.
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_CTRL
 */
extern void nccl_ofi_prof_record_control_request_start(rdma_recv_req *request, uint16_t rail_id);
extern void nccl_ofi_prof_record_control_request_complete(rdma_recv_req *request, uint16_t rail_id);

/*
 * Segment send instrumentation.
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_SEGMENT
 */
extern void nccl_ofi_prof_record_send_write_segment_start(rdma_send_req *request,
							  uint16_t rail_id,
							  size_t msg_size);
extern void nccl_ofi_prof_record_send_write_segment_complete(rdma_send_req *request,
							     uint16_t rail_id);

/*
 * Segment recv instrumentation.
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_RECV
 */
extern void nccl_ofi_prof_record_recv_segment_complete(nccl_net_ofi_rdma_req *req,
						       uint16_t rail_id,
						       size_t msg_size,
						       uint8_t recv_idx);

/* Libfabric calls instrumentation. */

/*
 * fi_write instrumentation.
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE
 */
extern void nccl_ofi_prof_record_fi_write_start(nccl_net_ofi_rdma_send_comm *comm,
						uint16_t rail_id,
						size_t msg_size);
extern void nccl_ofi_prof_record_fi_write_end(nccl_net_ofi_rdma_send_comm *comm,
					      uint16_t rail_id,
					      size_t msg_size,
					      int res,
					      rdma_send_req *request);

/*
 * fi_writedata instrumentation.
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE
 */
extern void nccl_ofi_prof_record_fi_writedata_start(nccl_net_ofi_rdma_send_comm *comm,
						    uint16_t rail_id,
						    size_t msg_size);
extern void nccl_ofi_prof_record_fi_writedata_end(nccl_net_ofi_rdma_send_comm *comm,
						  uint16_t rail_id,
						  size_t msg_size,
						  int res,
						  rdma_send_req *request);

/*
 * fi_sendmsg instrumentation.
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER
 */
extern void nccl_ofi_prof_record_fi_sendmsg_start(nccl_net_ofi_rdma_send_comm *comm,
						  uint16_t rail_id,
						  size_t msg_size);
extern void nccl_ofi_prof_record_fi_sendmsg_end(nccl_net_ofi_rdma_send_comm *comm,
						uint16_t rail_id,
						size_t msg_size,
						int res,
						rdma_send_req *request);

/*
 * fi_sendmsg instrumentation (ctrl path).
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_CTRL
 */
extern void
nccl_ofi_prof_record_fi_writemsg_start(rdma_recv_req *request, uint16_t rail_id, size_t msg_size);
extern void nccl_ofi_prof_record_fi_writemsg_end(rdma_recv_req *request, uint16_t rail_id, int res);

/*
 * Eager send path instrumentation.
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER
 */
extern void nccl_ofi_prof_record_eager_send_start(int dev_id,
						  uint16_t rail_id,
						  size_t size,
						  nccl_net_ofi_comm *comm,
						  uint16_t msg_seq_num,
						  rdma_send_req *request);
extern void nccl_ofi_prof_record_eager_send_complete(int dev_id,
						     uint16_t rail_id,
						     nccl_net_ofi_comm *comm,
						     uint16_t msg_seq_num,
						     rdma_send_req *request);

/*
 * Eager receive path instrumentation.
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER
 */
extern void nccl_ofi_prof_record_eager_recv(nccl_ofi_recv_eager_entry *eager_entry,
					    int dev_id,
					    uint16_t rail_id,
					    nccl_net_ofi_rdma_recv_comm *comm,
					    uint16_t msg_seq_num,
					    int32_t tag);
extern void nccl_ofi_prof_record_eager_recv_match(nccl_ofi_recv_eager_entry *eager_entry,
						  rdma_recv_req *recv_req);
extern void nccl_ofi_prof_record_eager_copy_start(rdma_eager_copy_req *request,
						  uint16_t rail_id,
						  size_t size,
						  int sub_idx);
extern void
nccl_ofi_prof_record_eager_copy_end(rdma_eager_copy_req *request, uint16_t rail_id, size_t size);

/*
 * Receive path instrumentation.
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_RECV
 */
extern void nccl_ofi_prof_record_recv(nccl_net_ofi_rdma_recv_comm *comm,
				      size_t size,
				      rdma_recv_req *request,
				      nccl_net_ofi_req **base_req,
				      int num_recvs);
extern void nccl_ofi_prof_record_recv_end(rdma_recv_req *request);

/*
 * Misc events.
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC
 */
extern void nccl_ofi_prof_record_completions(int dev_id,
					     int req_type,
					     nccl_net_ofi_rdma_req *request,
					     void *ctx);
extern void nccl_ofi_prof_record_flush(nccl_net_ofi_rdma_req *request, nccl_net_ofi_req **base_req);
extern void nccl_ofi_prof_record_read(nccl_net_ofi_rdma_req *request, nccl_net_ofi_req **base_req);
extern void nccl_ofi_prof_record_write(nccl_net_ofi_rdma_req *request, nccl_net_ofi_req **base_req);
extern void nccl_ofi_prof_record_pending_insert(nccl_net_ofi_rdma_req *request);
extern void nccl_ofi_prof_record_pending_remove(nccl_net_ofi_rdma_req *request);

/*
 * Report current NCCL communicator ID.
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE
 */
extern void nccl_ofi_prof_set_comm_id(uint64_t comm_id, int dev_id);
extern void nccl_ofi_prof_clear_comm_id(uint64_t comm_id, int dev_id);

/*
 * Communicator lifecycle.
 * Category: NCCL_OFI_PROFILE_EVENT_CATEGORY_COMM
 */
extern void nccl_ofi_prof_record_comm_open(nccl_net_ofi_send_comm *comm);
extern void nccl_ofi_prof_record_comm_open(nccl_net_ofi_recv_comm *comm);
extern void nccl_ofi_prof_record_comm_close(nccl_net_ofi_rdma_send_comm *comm);
extern void nccl_ofi_prof_record_comm_close(nccl_net_ofi_rdma_recv_comm *comm);

/*
 * RAII guard for isend/irecv/test: makes the NCCL communicator's ID active (restoring the previous
 * one on exit) and records the begin/end events.
 */
template <void (*begin_func_t)(uint64_t, int), void (*end_func_t)(uint64_t, int)>
struct nccl_ofi_prof_api_guard_t {
	nccl_ofi_prof_api_guard_t(uint64_t comm_id_arg, int dev_id_arg)
	    : scope(comm_id_arg, dev_id_arg), comm_id(comm_id_arg), dev_id(dev_id_arg),
	      active(nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE))
	{
		if (OFI_LIKELY(active)) {
			begin_func_t(comm_id, dev_id);
		}
	}
	~nccl_ofi_prof_api_guard_t()
	{
		if (OFI_LIKELY(active)) {
			end_func_t(comm_id, dev_id);
		}
	}

private:
	/* First member: constructed first (switch ID, then begin event) and destroyed last
	 * (end event, then restore ID). */
	nccl_ofi_prof_active_comm_scope_t scope;
	uint64_t comm_id;
	int dev_id;
	bool active;
};

/* Measure isend callback execution time. */
#define NCCL_OFI_PROF_RECORD_ISEND(comm)                                                           \
	nccl_ofi_prof_api_guard_t<nccl_ofi_prof_record_isend_start,                                \
				  nccl_ofi_prof_record_isend_end>                                  \
	_nccl_ofi_prof_api_guard(comm->nccl_comm_id, comm->dev_id)

/* Measure irecv callback execution time. */
#define NCCL_OFI_PROF_RECORD_IRECV(comm)                                                           \
	nccl_ofi_prof_api_guard_t<nccl_ofi_prof_record_irecv_start,                                \
				  nccl_ofi_prof_record_irecv_end>                                  \
	_nccl_ofi_prof_api_guard(comm->nccl_comm_id, comm->dev_id)

/* Measure test callback execution time. */
#define NCCL_OFI_PROF_RECORD_TEST(comm)                                                            \
	nccl_ofi_prof_api_guard_t<nccl_ofi_prof_record_test_start, nccl_ofi_prof_record_test_end>  \
	_nccl_ofi_prof_api_guard(comm->nccl_comm_id, comm->dev_id)

/* Count the number of times control message has not
 * arrived yet and eager cannot be used. */
#define NCCL_OFI_PROF_RECORD_NO_SEND_BUF(comm, msg_seq_num, size, tag)                             \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE)) {               \
			nccl_ofi_prof_record_no_send_buf(comm, msg_seq_num, size, tag);            \
		}                                                                                  \
	} while (0)

/* Handle start of send. */
#define NCCL_OFI_PROF_RECORD_SEND(size, comm, msg_seq_num, request, nccl_req, tag, recv_idx)       \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE)) {               \
			nccl_ofi_prof_record_send(                                                 \
				size, comm, msg_seq_num, request, nccl_req, tag, recv_idx);        \
		}                                                                                  \
	} while (0)

/* Handle end of send. */
#define NCCL_OFI_PROF_RECORD_SEND_END(request)                                                     \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE)) {               \
			nccl_ofi_prof_record_send_end(request);                                    \
		}                                                                                  \
	} while (0)

/* Handle control request start. */
#define NCCL_OFI_PROF_RECORD_WRITE_CTRL_START(request, rail_id)                                    \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_CTRL)) {               \
			nccl_ofi_prof_record_control_request_start(request, rail_id);              \
		}                                                                                  \
	} while (0)

/* Handle control request completion. */
#define NCCL_OFI_PROF_RECORD_WRITE_CTRL_COMPLETE(request, rail_id)                                 \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_CTRL)) {               \
			nccl_ofi_prof_record_control_request_complete(request, rail_id);           \
		}                                                                                  \
	} while (0)

/* Handle start of segment send. */
#define NCCL_OFI_PROF_RECORD_SEND_WRITE_SEG_START(request, rail_id, size)                          \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_SEGMENT)) {            \
			nccl_ofi_prof_record_send_write_segment_start(request, rail_id, size);     \
		}                                                                                  \
	} while (0)

/* Handle start of segment send. */
#define NCCL_OFI_PROF_RECORD_SEND_WRITE_SEG_COMPLETE(request, rail_id)                             \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_SEGMENT) ||            \
		    nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE)) {               \
			nccl_ofi_prof_record_send_write_segment_complete(request, rail_id);        \
		}                                                                                  \
	} while (0)

/* Handle segment received. */
#define NCCL_OFI_PROF_RECORD_RECV_SEGMENT_COMPLETE(request, rail_id, size, recv_idx)               \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_RECV)) {               \
			nccl_ofi_prof_record_recv_segment_complete(                                \
				request, rail_id, size, recv_idx);                                 \
		}                                                                                  \
	} while (0)

/* fi_write call start. */
#define NCCL_OFI_PROF_RECORD_FI_WRITE_START(comm, rail_id, msg_size)                               \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE)) {               \
			nccl_ofi_prof_record_fi_write_start(comm, rail_id, msg_size);              \
		}                                                                                  \
	} while (0)

/* fi_write call end. */
#define NCCL_OFI_PROF_RECORD_FI_WRITE_END(comm, rail_id, msg_size, res, request)                   \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE)) {               \
			nccl_ofi_prof_record_fi_write_end(comm, rail_id, msg_size, res, request);  \
		}                                                                                  \
	} while (0)

/* fi_writedata call start. */
#define NCCL_OFI_PROF_RECORD_FI_WRITE_DATA_START(comm, rail_id, msg_size)                          \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE)) {               \
			nccl_ofi_prof_record_fi_writedata_start(comm, rail_id, msg_size);          \
		}                                                                                  \
	} while (0)

/* fi_writedata call end. */
#define NCCL_OFI_PROF_RECORD_FI_WRITE_DATA_END(comm, rail_id, msg_size, res, request)              \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE)) {               \
			nccl_ofi_prof_record_fi_writedata_end(                                     \
				comm, rail_id, msg_size, res, request);                            \
		}                                                                                  \
	} while (0)

/* fi_sendmsg call start. */
#define NCCL_OFI_PROF_RECORD_FI_SENDMSG_START(comm, rail_id, msg_size)                             \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {            \
			nccl_ofi_prof_record_fi_sendmsg_start(comm, rail_id, msg_size);            \
		}                                                                                  \
	} while (0)

/* fi_sendmsg call end. */
#define NCCL_OFI_PROF_RECORD_FI_SENDMSG_END(comm, rail_id, msg_size, res, request)                 \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {            \
			nccl_ofi_prof_record_fi_sendmsg_end(                                       \
				comm, rail_id, msg_size, res, request);                            \
		}                                                                                  \
	} while (0)


/* NOTE: fi_sendmsg complete event handled inside eager
 * send complete. */

/* Control message posting */
#define NCCL_OFI_PROF_RECORD_FI_WRITEMSG_START(request, rail_id, msg_size)                         \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_CTRL)) {               \
			nccl_ofi_prof_record_fi_writemsg_start(request, rail_id, msg_size);        \
		}                                                                                  \
	} while (0)

/* Control message posting ended. */
#define NCCL_OFI_PROF_RECORD_FI_WRITEMSG_END(request, rail_id, res)                                \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_CTRL)) {               \
			nccl_ofi_prof_record_fi_writemsg_end(request, rail_id, res);               \
		}                                                                                  \
	} while (0)

/* Record eager start of async latency. */
#define NCCL_OFI_PROF_RECORD_EAGER_SEND_START(dev, rail_id, size, comm, msg_seq_num, request)      \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {            \
			nccl_ofi_prof_record_eager_send_start(                                     \
				dev, rail_id, size, comm, msg_seq_num, request);                   \
		}                                                                                  \
	} while (0)

/* Record eager send complete (start is captured in
 * fi_sendmsg() end). */
#define NCCL_OFI_PROF_RECORD_EAGER_SEND_COMPLETE(dev, rail_id, comm, msg_seq_num, request)         \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {            \
			nccl_ofi_prof_record_eager_send_complete(                                  \
				dev, rail_id, comm, msg_seq_num, request);                         \
		}                                                                                  \
	} while (0)

#define NCCL_OFI_PROF_RECORD_EAGER_RECV(eager_entry, dev, rail_id, comm, msg_seq_num, tag)         \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {            \
			nccl_ofi_prof_record_eager_recv(                                           \
				eager_entry, dev, rail_id, comm, msg_seq_num, tag);                \
		}                                                                                  \
	} while (0)

#define NCCL_OFI_PROF_RECORD_EAGER_RECV_MATCH(eager_entry, recv_req)                               \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {            \
			nccl_ofi_prof_record_eager_recv_match(eager_entry, recv_req);              \
		}                                                                                  \
	} while (0)

/* Eager copy start (from receiver side) */
#define NCCL_OFI_PROF_RECORD_EAGER_COPY_START(request, rail_id, size, sub_idx, res)                \
	do {                                                                                       \
		if (res == 0 &&                                                                    \
		    nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {            \
			nccl_ofi_prof_record_eager_copy_start(request, rail_id, size, sub_idx);    \
		}                                                                                  \
	} while (0)

/* Eager copy completion (from receiver side) */
#define NCCL_OFI_PROF_RECORD_EAGER_COPY_END(request, rail_id, size)                                \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {            \
			nccl_ofi_prof_record_eager_copy_end(request, rail_id, size);               \
		}                                                                                  \
	} while (0)

/* Recv callback called. */
#define NCCL_OFI_PROF_RECORD_RECV(comm, size, request, nccl_req, num_recvs)                        \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_RECV)) {               \
			nccl_ofi_prof_record_recv(comm, size, request, nccl_req, num_recvs);       \
		}                                                                                  \
	} while (0)

/* Recv end callback called. */
#define NCCL_OFI_PROF_RECORD_RECV_END(request)                                                     \
	do {                                                                                       \
		if (nccl_ofi_prof_likely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_RECV)) {               \
			nccl_ofi_prof_record_recv_end(request);                                    \
		}                                                                                  \
	} while (0)

/* Completion */
#define NCCL_OFI_PROF_RECORD_COMPLETIONS(dev, req_type, request, ctx)                              \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC)) {             \
			nccl_ofi_prof_record_completions(dev, req_type, request, ctx);             \
		}                                                                                  \
	} while (0)

/* Flush event. */
#define NCCL_OFI_PROF_RECORD_FLUSH(request, nccl_req)                                              \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC)) {             \
			nccl_ofi_prof_record_flush(request, nccl_req);                             \
		}                                                                                  \
	} while (0)

/* Read event. */
#define NCCL_OFI_PROF_RECORD_READ(request, nccl_req)                                               \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC)) {             \
			nccl_ofi_prof_record_read(request, nccl_req);                              \
		}                                                                                  \
	} while (0)

/* Write event. */
#define NCCL_OFI_PROF_RECORD_WRITE(request, nccl_req)                                              \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC)) {             \
			nccl_ofi_prof_record_write(request, nccl_req);                             \
		}                                                                                  \
	} while (0)

/* Pending insert event. */
#define NCCL_OFI_PROF_RECORD_PENDING_INSERT(request)                                               \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC)) {             \
			nccl_ofi_prof_record_pending_insert(request);                              \
		}                                                                                  \
	} while (0)

/* Pending remove event. */
#define NCCL_OFI_PROF_RECORD_PENDING_REMOVE(request)                                               \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC)) {             \
			nccl_ofi_prof_record_pending_remove(request);                              \
		}                                                                                  \
	} while (0)

/* Communicator connected (send) or accepted (recv), after its NCCL comm id is set. */
#define NCCL_OFI_PROF_RECORD_COMM_OPEN(comm)                                                       \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_COMM)) {             \
			nccl_ofi_prof_record_comm_open(comm);                                      \
		}                                                                                  \
	} while (0)

/* Communicator about to be closed (send or recv). */
#define NCCL_OFI_PROF_RECORD_COMM_CLOSE(comm)                                                      \
	do {                                                                                       \
		if (nccl_ofi_prof_unlikely_on(NCCL_OFI_PROFILE_EVENT_CATEGORY_COMM)) {             \
			nccl_ofi_prof_record_comm_close(comm);                                     \
		}                                                                                  \
	} while (0)

#else

#define NCCL_OFI_PROF_ACTIVE_COMM(comm_id, dev_id)
#define NCCL_OFI_PROF_ACTIVE_REQ(req)
#define NCCL_OFI_PROF_RECORD_ISEND(comm)
#define NCCL_OFI_PROF_RECORD_IRECV(comm)
#define NCCL_OFI_PROF_RECORD_TEST(comm)
#define NCCL_OFI_PROF_RECORD_NO_SEND_BUF(comm, msg_seq_num, size, tag)
#define NCCL_OFI_PROF_RECORD_SEND(size, comm, msg_seq_num, request, nccl_req, tag, recv_idx)
#define NCCL_OFI_PROF_RECORD_SEND_END(request)
#define NCCL_OFI_PROF_RECORD_WRITE_CTRL_START(request, rail_id)
#define NCCL_OFI_PROF_RECORD_WRITE_CTRL_COMPLETE(request, rail_id)
#define NCCL_OFI_PROF_RECORD_SEND_WRITE_SEG_START(request, rail_id, size)
#define NCCL_OFI_PROF_RECORD_SEND_WRITE_SEG_COMPLETE(request, rail_id)
#define NCCL_OFI_PROF_RECORD_RECV_SEGMENT_COMPLETE(request, rail_id, size, recv_idx)
#define NCCL_OFI_PROF_RECORD_FI_WRITE_START(comm, rail_id, msg_size)
#define NCCL_OFI_PROF_RECORD_FI_WRITE_END(comm, rail_id, msg_size, res, request)
#define NCCL_OFI_PROF_RECORD_FI_WRITE_DATA_START(comm, rail_id, msg_size)
#define NCCL_OFI_PROF_RECORD_FI_WRITE_DATA_END(comm, rail_id, msg_size, res, request)
#define NCCL_OFI_PROF_RECORD_FI_SENDMSG_START(comm, rail_id, msg_size)
#define NCCL_OFI_PROF_RECORD_FI_SENDMSG_END(comm, rail_id, msg_size, res, request)
#define NCCL_OFI_PROF_RECORD_FI_WRITEMSG_START(request, rail_id, msg_size)
#define NCCL_OFI_PROF_RECORD_FI_WRITEMSG_END(request, rail_id, res)
#define NCCL_OFI_PROF_RECORD_EAGER_SEND_START(dev, rail_id, size, comm, msg_seq_num, request)
#define NCCL_OFI_PROF_RECORD_EAGER_SEND_COMPLETE(dev, rail_id, comm, msg_seq_num, request)
#define NCCL_OFI_PROF_RECORD_EAGER_RECV(eager_entry, dev, rail_id, comm, msg_seq_num, tag)
#define NCCL_OFI_PROF_RECORD_EAGER_RECV_MATCH(eager_entry, recv_req)
#define NCCL_OFI_PROF_RECORD_EAGER_COPY_START(request, rail_id, size, sub_idx, res)
#define NCCL_OFI_PROF_RECORD_EAGER_COPY_END(request, rail_id, size)
#define NCCL_OFI_PROF_RECORD_RECV(comm, size, request, nccl_req, num_recvs)
#define NCCL_OFI_PROF_RECORD_RECV_END(request)
#define NCCL_OFI_PROF_RECORD_COMPLETIONS(dev, req_type, request, ctx)
#define NCCL_OFI_PROF_RECORD_FLUSH(request, nccl_req)
#define NCCL_OFI_PROF_RECORD_READ(request, nccl_req)
#define NCCL_OFI_PROF_RECORD_WRITE(request, nccl_req)
#define NCCL_OFI_PROF_RECORD_PENDING_INSERT(request)
#define NCCL_OFI_PROF_RECORD_PENDING_REMOVE(request)
#define NCCL_OFI_PROF_RECORD_COMM_OPEN(comm)
#define NCCL_OFI_PROF_RECORD_COMM_CLOSE(comm)

#endif /* HAVE_PROFILING */

#endif /* NCCL_OFI_PROFILING_H */