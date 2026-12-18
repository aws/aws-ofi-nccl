/*
 * Copyright (c) 2022-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef NCCL_OFI_PROFILING_H
#define NCCL_OFI_PROFILING_H

#include <config.h>

#include "nccl_ofi.h"

/* Forward declarations. */
class nccl_net_ofi_rdma_send_comm;
class nccl_net_ofi_rdma_recv_comm;
class nccl_net_ofi_rdma_req;
class rdma_send_req;
class rdma_recv_req;
class rdma_eager_copy_req;
struct nccl_ofi_recv_eager_entry;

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

extern void nccl_ofi_prof_record_isend_start(uint64_t comm_id, uint64_t dev_id);
extern void nccl_ofi_prof_record_isend_end(uint64_t comm_id, uint64_t dev_id);

extern void nccl_ofi_prof_record_irecv_start(uint64_t comm_id, uint64_t dev_id);
extern void nccl_ofi_prof_record_irecv_end(uint64_t comm_id, uint64_t dev_id);

extern void nccl_ofi_prof_record_test_start(uint64_t comm_id, uint64_t dev_id);
extern void nccl_ofi_prof_record_test_end(uint64_t comm_id, uint64_t dev_id);

extern void nccl_ofi_prof_record_no_send_buf(nccl_net_ofi_rdma_send_comm *comm);

/* Send path instrumentation. */
extern void nccl_ofi_prof_record_send(size_t size,
				      nccl_net_ofi_rdma_send_comm *comm,
				      uint16_t msg_seq_num,
				      rdma_send_req *request,
				      nccl_net_ofi_req **nccl_req,
				      int tag,
				      uint8_t recv_idx);
extern void nccl_ofi_prof_record_send_end(rdma_send_req *request);

extern void nccl_ofi_prof_record_control_request_start(rdma_recv_req *request, uint16_t rail_id);
extern void nccl_ofi_prof_record_control_request_complete(rdma_recv_req *request, uint16_t rail_id);

extern void nccl_ofi_prof_record_send_write_segment_start(rdma_send_req *request,
							  uint16_t rail_id,
							  size_t msg_size);
extern void nccl_ofi_prof_record_send_write_segment_complete(rdma_send_req *request,
							     uint16_t rail_id);

/*
 * Request segments instrumentation.
 * Controlled by OFI_NCCL_OFI_PROF_ENABLE_SEGMENT_DATA=TRUE.
 */
extern void nccl_ofi_prof_record_recv_segment_complete(nccl_net_ofi_rdma_req *req,
						       uint16_t rail_id,
						       size_t msg_size,
						       uint8_t recv_idx);

/* Libfabric calls instrumentation. */

/* fi_write instrumentation. */
extern void nccl_ofi_prof_record_fi_write_start(nccl_net_ofi_rdma_send_comm *comm,
						uint16_t rail_id,
						size_t msg_size);
extern void nccl_ofi_prof_record_fi_write_end(nccl_net_ofi_rdma_send_comm *comm,
					      uint16_t rail_id,
					      size_t msg_size,
					      int res,
					      rdma_send_req *request);
extern void nccl_ofi_prof_record_fi_write_complete(uint16_t rail_id, rdma_send_req *request);

/* fi_writedata instrumentation. */
extern void nccl_ofi_prof_record_fi_writedata_start(nccl_net_ofi_rdma_send_comm *comm,
						    uint16_t rail_id,
						    size_t msg_size);
extern void nccl_ofi_prof_record_fi_writedata_end(nccl_net_ofi_rdma_send_comm *comm,
						  uint16_t rail_id,
						  size_t msg_size,
						  int res,
						  rdma_send_req *request);
extern void nccl_ofi_prof_record_fi_writedata_complete(uint16_t rail_id, rdma_send_req *request);

/*
 * fi_sendmsg instrumentation.
 * Collected only when OFI_NCCL_OFI_PROF_ENABLE_EAGER_DATA=TRUE is set.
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
 * Control message instrumentation.
 * Enabled by OFI_NCCL_OFI_PROF_ENABLE_CTRL_DATA=TRUE.
 */
extern void
nccl_ofi_prof_record_fi_writemsg_start(rdma_recv_req *request, uint16_t rail_id, size_t msg_size);
extern void nccl_ofi_prof_record_fi_writemsg_end(rdma_recv_req *comm, uint16_t rail_id, int res);

/*
 * Eager instrumentation.
 * Enabled by OFI_NCCL_OFI_PROF_ENABLE_EAGER_DATA=TRUE.
 */

/* Eager send path instrumentation. */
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

/* Eager receive path instrumentation. */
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

extern void nccl_ofi_prof_record_completions(int dev_id,
					     int req_type,
					     nccl_net_ofi_rdma_req *request,
					     void *ctx);

/* Receive path instrumentation. */
extern void nccl_ofi_prof_record_recv(nccl_net_ofi_rdma_recv_comm *comm,
				      size_t size,
				      rdma_recv_req *request,
				      nccl_net_ofi_req **base_req,
				      int num_recvs);
extern void nccl_ofi_prof_record_recv_end(rdma_recv_req *request);

/* Misc events */
extern void nccl_ofi_prof_record_flush(nccl_net_ofi_rdma_req *request, nccl_net_ofi_req **base_req);
extern void nccl_ofi_prof_record_read(nccl_net_ofi_rdma_req *request, nccl_net_ofi_req **base_req);
extern void nccl_ofi_prof_record_write(nccl_net_ofi_rdma_req *request, nccl_net_ofi_req **base_req);
extern void nccl_ofi_prof_record_pending_insert(nccl_net_ofi_rdma_req *request);
extern void nccl_ofi_prof_record_pending_remove(nccl_net_ofi_rdma_req *request);

/* Set current NCCL communicator ID (support libfabric profiling). */
extern void nccl_ofi_prof_set_comm_id(uint64_t comm_id, int dev_id);
extern void nccl_ofi_prof_clear_comm_id(uint64_t comm_id, int dev_id);

/*
 * Query API: query current number of inflights bytes/requests by device/rail id
 */
extern bool nccl_ofi_prof_query_inflights(int dev_id,
					  uint16_t rail_id,
					  uint64_t *inflight_bytes,
					  uint64_t *inflight_count);

/* Helper RAII class for auto-setting/clearing current NCCL communicator ID. */
struct ProfCommIdGuard {
	ProfCommIdGuard(uint64_t comm_id_arg, int dev_id_arg)
	    : comm_id(comm_id_arg), dev_id(dev_id_arg)
	{
		nccl_ofi_prof_set_comm_id(comm_id, dev_id);
	}
	~ProfCommIdGuard()
	{
		nccl_ofi_prof_clear_comm_id(comm_id, dev_id);
	}

private:
	uint64_t comm_id;
	int dev_id;
};

struct ProfScopedGuard {
	ProfScopedGuard(uint64_t comm_id_arg,
			uint64_t dev_id_arg,
			void (*end_func_arg)(uint64_t, uint64_t))
	    : comm_id(comm_id_arg), dev_id(dev_id_arg), end_func(end_func_arg)
	{
	}
	~ProfScopedGuard()
	{
		end_func(comm_id, dev_id);
	}

private:
	uint64_t comm_id;
	uint64_t dev_id;
	void (*end_func)(uint64_t, uint64_t);
};

/* Measure isend callback execution time. */
#define NCCL_OFI_PROF_RECORD_ISEND(comm)                                                           \
	ProfCommIdGuard _nccl_ofi_prof_comm_id_guard(comm->nccl_comm_id, comm->dev_id);            \
	nccl_ofi_prof_record_isend_start(comm->nccl_comm_id, comm->dev_id);                        \
	ProfScopedGuard _nccl_ofi_prof_isend_guard(                                                \
		comm->nccl_comm_id, comm->dev_id, nccl_ofi_prof_record_isend_end);

/* Measure irecv callback execution time. */
#define NCCL_OFI_PROF_RECORD_IRECV(comm)                                                           \
	ProfCommIdGuard _nccl_ofi_prof_comm_id_guard(comm->nccl_comm_id, comm->dev_id);            \
	nccl_ofi_prof_record_irecv_start(comm->nccl_comm_id, comm->dev_id);                        \
	ProfScopedGuard _nccl_ofi_prof_irecv_guard(                                                \
		comm->nccl_comm_id, comm->dev_id, nccl_ofi_prof_record_irecv_end);

/* Measure test callback execution time. */
#define NCCL_OFI_PROF_RECORD_TEST(comm)                                                            \
	ProfCommIdGuard _nccl_ofi_prof_comm_id_guard(comm->nccl_comm_id, comm->dev_id);            \
	nccl_ofi_prof_record_test_start(comm->nccl_comm_id, comm->dev_id);                         \
	ProfScopedGuard _nccl_ofi_prof_test_guard(                                                 \
		comm->nccl_comm_id, comm->dev_id, nccl_ofi_prof_record_test_end);

/* Count the number of times control message has not
 * arrived yet and eager cannot be used. */
#define NCCL_OFI_PROF_RECORD_NO_SEND_BUF(comm) nccl_ofi_prof_record_no_send_buf(comm)

/* Handle start of send. */
#define NCCL_OFI_PROF_RECORD_SEND(size, comm, msg_seq_num, request, nccl_req, tag, recv_idx)       \
	do {                                                                                       \
		nccl_ofi_prof_record_send(                                                         \
			size, comm, msg_seq_num, request, nccl_req, tag, recv_idx);                \
	} while (0)

/* Handle end of send. */
#define NCCL_OFI_PROF_RECORD_SEND_END(request)                                                     \
	do {                                                                                       \
		nccl_ofi_prof_record_send_end(request);                                            \
	} while (0)

/* Handle control request start. */
#define NCCL_OFI_PROF_RECORD_WRITE_CTRL_START(request, rail_id)                                    \
	do {                                                                                       \
		nccl_ofi_prof_record_control_request_start(request, rail_id);                      \
	} while (0)

/* Handle control request completion. */
#define NCCL_OFI_PROF_RECORD_WRITE_CTRL_COMPLETE(request, rail_id)                                 \
	do {                                                                                       \
		nccl_ofi_prof_record_control_request_complete(request, rail_id);                   \
	} while (0)

/* Handle start of segment send. */
#define NCCL_OFI_PROF_RECORD_SEND_WRITE_SEG_START(request, rail_id, size)                          \
	do {                                                                                       \
		nccl_ofi_prof_record_send_write_segment_start(request, rail_id, size);             \
	} while (0)

/* Handle start of segment send. */
#define NCCL_OFI_PROF_RECORD_SEND_WRITE_SEG_COMPLETE(request, rail_id)                             \
	do {                                                                                       \
		nccl_ofi_prof_record_send_write_segment_complete(request, rail_id);                \
	} while (0)

/* Handle segment received. */
#define NCCL_OFI_PROF_RECORD_RECV_SEGMENT_COMPLETE(request, rail_id, size, recv_idx)               \
	do {                                                                                       \
		nccl_ofi_prof_record_recv_segment_complete(request, rail_id, size, recv_idx);      \
	} while (0)

/* fi_write call start. */
#define NCCL_OFI_PROF_RECORD_FI_WRITE_START(comm, rail_id, msg_size)                               \
	do {                                                                                       \
		nccl_ofi_prof_record_fi_write_start(comm, rail_id, msg_size);                      \
	} while (0)

/* fi_write call end. */
#define NCCL_OFI_PROF_RECORD_FI_WRITE_END(comm, rail_id, msg_size, res, request)                   \
	do {                                                                                       \
		nccl_ofi_prof_record_fi_write_end(comm, rail_id, msg_size, res, request);          \
	} while (0)

/* fi_writedata call start. */
#define NCCL_OFI_PROF_RECORD_FI_WRITE_DATA_START(comm, rail_id, msg_size)                          \
	do {                                                                                       \
		nccl_ofi_prof_record_fi_writedata_start(comm, rail_id, msg_size);                  \
	} while (0)

/* fi_writedata call end. */
#define NCCL_OFI_PROF_RECORD_FI_WRITE_DATA_END(comm, rail_id, msg_size, res, request)              \
	do {                                                                                       \
		nccl_ofi_prof_record_fi_writedata_end(comm, rail_id, msg_size, res, request);      \
	} while (0)

/* fi_sendmsg call start. */
#define NCCL_OFI_PROF_RECORD_FI_SENDMSG_START(comm, rail_id, msg_size)                             \
	do {                                                                                       \
		nccl_ofi_prof_record_fi_sendmsg_start(comm, rail_id, msg_size);                    \
	} while (0)

/* fi_sendmsg call end. */
#define NCCL_OFI_PROF_RECORD_FI_SENDMSG_END(comm, rail_id, msg_size, res, request)                 \
	do {                                                                                       \
		nccl_ofi_prof_record_fi_sendmsg_end(comm, rail_id, msg_size, res, request);        \
	} while (0)


/* NOTE: fi_sendmsg complete event handled inside eager
 * send complete. */

/* Control message posting */
#define NCCL_OFI_PROF_RECORD_FI_WRITEMSG_START(request, rail_id, msg_size)                         \
	do {                                                                                       \
		nccl_ofi_prof_record_fi_writemsg_start(request, rail_id, msg_size);                \
	} while (0)

/* Control message posting ended. */
#define NCCL_OFI_PROF_RECORD_FI_WRITEMSG_END(request, rail_id, res)                                \
	do {                                                                                       \
		nccl_ofi_prof_record_fi_writemsg_end(request, rail_id, res);                       \
	} while (0)

/* Record eager start of async latency. */
#define NCCL_OFI_PROF_RECORD_EAGER_SEND_START(dev, rail_id, size, comm, msg_seq_num, request)      \
	do {                                                                                       \
		nccl_ofi_prof_record_eager_send_start(                                             \
			dev, rail_id, size, comm, msg_seq_num, request);                           \
	} while (0)

/* Record eager send complete (start is captured in
 * fi_sendmsg() end). */
#define NCCL_OFI_PROF_RECORD_EAGER_SEND_COMPLETE(dev, rail_id, comm, msg_seq_num, request)         \
	do {                                                                                       \
		nccl_ofi_prof_record_eager_send_complete(                                          \
			dev, rail_id, comm, msg_seq_num, request);                                 \
	} while (0)

#define NCCL_OFI_PROF_RECORD_EAGER_RECV(eager_entry, dev, rail_id, comm, msg_seq_num, tag)         \
	do {                                                                                       \
		nccl_ofi_prof_record_eager_recv(                                                   \
			eager_entry, dev, rail_id, comm, msg_seq_num, tag);                        \
	} while (0)

#define NCCL_OFI_PROF_RECORD_EAGER_RECV_MATCH(eager_entry, recv_req)                               \
	do {                                                                                       \
		nccl_ofi_prof_record_eager_recv_match(eager_entry, recv_req);                      \
	} while (0)

/* Eager copy start (from receiver side) */
#define NCCL_OFI_PROF_RECORD_EAGER_COPY_START(request, rail_id, size, sub_idx)                     \
	do {                                                                                       \
		nccl_ofi_prof_record_eager_copy_start(request, rail_id, size, sub_idx);            \
	} while (0)

/* Eager copy completion (from receiver side) */
#define NCCL_OFI_PROF_RECORD_EAGER_COPY_END(request, rail_id, size)                                \
	do {                                                                                       \
		nccl_ofi_prof_record_eager_copy_end(request, rail_id, size);                       \
	} while (0)

/* Completion */
#define NCCL_OFI_PROF_RECORD_COMPLETIONS(dev, req_type, request, ctx)                              \
	do {                                                                                       \
		nccl_ofi_prof_record_completions(dev, req_type, request, ctx);                     \
	} while (0)

/* Recv callback called. */
#define NCCL_OFI_PROF_RECORD_RECV(comm, size, request, nccl_req, num_recvs)                        \
	do {                                                                                       \
		nccl_ofi_prof_record_recv(comm, size, request, nccl_req, num_recvs);               \
	} while (0)

/* Recv end callback called. */
#define NCCL_OFI_PROF_RECORD_RECV_END(request)                                                     \
	do {                                                                                       \
		nccl_ofi_prof_record_recv_end(request);                                            \
	} while (0)

/* Flush event. */
#define NCCL_OFI_PROF_RECORD_FLUSH(request, nccl_req)                                              \
	do {                                                                                       \
		nccl_ofi_prof_record_flush(request, nccl_req);                                     \
	} while (0)

/* Read event. */
#define NCCL_OFI_PROF_RECORD_READ(request, nccl_req)                                               \
	do {                                                                                       \
		nccl_ofi_prof_record_read(request, nccl_req);                                      \
	} while (0)

/* Write event. */
#define NCCL_OFI_PROF_RECORD_WRITE(request, nccl_req)                                              \
	do {                                                                                       \
		nccl_ofi_prof_record_write(request, nccl_req);                                     \
	} while (0)

/* Pending insert event. */
#define NCCL_OFI_PROF_RECORD_PENDING_INSERT(request)                                               \
	do {                                                                                       \
		nccl_ofi_prof_record_pending_insert(request);                                      \
	} while (0)

/* Pending remove event. */
#define NCCL_OFI_PROF_RECORD_PENDING_REMOVE(request)                                               \
	do {                                                                                       \
		nccl_ofi_prof_record_pending_remove(request);                                      \
	} while (0)

#endif /* NCCL_OFI_PROFILING_H */