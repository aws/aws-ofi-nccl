/*
 * Copyright (c) 2024 Amazon.com, Inc. or its affiliates. All rights reserved.
 */


#ifndef NCCL_OFI_TRACEPOINT_H_
#define NCCL_OFI_TRACEPOINT_H_

#include "config.h"
#include "tracing_impl/nvtx.h"
#include "tracing_impl/lttng.h"
#include "tracing_impl/nccl_ofi_profiling.h"

/***** SENDRECV PROTOCOL *****/
#define NCCL_OFI_TRACE_SEND_SENDRECV(dev, size, comm, msg_seq_num, request, nccl_req) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Send, dev, size, comm, 0, msg_seq_num, request, nccl_req, 0, 0); \
} while (0)

#define NCCL_OFI_TRACE_RECV_SENDRECV(dev, comm, size, request, nccl_req) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Recv, dev, comm, 0, size, request, nccl_req, 0); \
} while(0)

#define NCCL_OFI_TRACE_FLUSH_SENDRECV(request, nccl_req) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Flush, request, nccl_req); \
} while(0)

#define NCCL_OFI_TRACE_COMPLETIONS_SENDRECV(dev,req_direction,request,ctx) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, ProcessCompletionsSendRecv, dev,req_direction,request,ctx); \
} while(0)

/***** RDMA PROTOCL *****/

#define NCCL_OFI_TRACE_SEND(dev, size, comm, msg_seq_num, request, nccl_req, tag, recv_idx) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Send, dev, size, comm,\
			     comm->get_data_rail(0)->remote_addr, \
			     msg_seq_num, request, nccl_req, tag, recv_idx); \
	NCCL_OFI_TRACE_SEND_NVTX(dev, size, comm, msg_seq_num, request, nccl_req); \
	NCCL_OFI_PROF_RECORD_SEND(size, comm, msg_seq_num, request, nccl_req, tag, recv_idx); \
} while(0)

#define NCCL_OFI_TRACE_SEND_END(dev, comm, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, SendEnd, dev, comm, request); \
	NCCL_OFI_TRACE_SEND_END_NVTX(request); \
	NCCL_OFI_PROF_RECORD_SEND_END(request); \
} while(0)

#define NCCL_OFI_TRACE_EAGER_SEND_START(dev, rail_id, size, comm, msg_seq_num, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Send_eager_start, dev, rail_id, size, comm, msg_seq_num, request); \
	NCCL_OFI_TRACE_EAGER_SEND_START_NVTX(dev, rail_id, size, comm, msg_seq_num, request); \
	NCCL_OFI_PROF_RECORD_EAGER_SEND_START(dev, rail_id, size, comm, msg_seq_num, request); \
} while(0)

#define NCCL_OFI_TRACE_EAGER_SEND_COMPLETE(dev, rail_id, comm, msg_seq_num, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Send_eager_complete, dev, rail_id, comm, msg_seq_num, request); \
	NCCL_OFI_TRACE_EAGER_SEND_COMPLETE_NVTX(dev, rail_id, comm, msg_seq_num, request); \
	NCCL_OFI_PROF_RECORD_EAGER_SEND_COMPLETE(dev, rail_id, comm, msg_seq_num, request); \
} while (0)

#define NCCL_OFI_TRACE_WRITE_CTRL_START(dev, rail_id, comm, req, msg_seq_num) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Write_ctrl_start, dev, rail_id, comm, req, msg_seq_num); \
	NCCL_OFI_TRACE_WRITE_CTRL_START_NVTX(dev, rail_id, comm, req, msg_seq_num); \
	NCCL_OFI_PROF_RECORD_WRITE_CTRL_START(req, rail_id); \
} while (0);

#define NCCL_OFI_TRACE_WRITE_CTRL_END(dev, rail_id, comm, req, msg_seq_num) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Write_ctrl_end, dev, rail_id, comm, req, msg_seq_num); \
	NCCL_OFI_TRACE_WRITE_CTRL_END_NVTX(dev, rail_id, comm, req, msg_seq_num); \
	NCCL_OFI_PROF_RECORD_WRITE_CTRL_COMPLETE(req, rail_id); \
} while (0);

#define NCCL_OFI_TRACE_SEND_WRITE_SEG_START(dev, rail_id, size, comm, msg_seq_num, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Send_write_segment_start, dev, rail_id, size, comm, msg_seq_num, request); \
	NCCL_OFI_TRACE_SEND_WRITE_SEG_START_NVTX(dev, rail_id, size, comm, msg_seq_num, request); \
	NCCL_OFI_PROF_RECORD_SEND_WRITE_SEG_START(request, rail_id, size); \
} while(0)

#define NCCL_OFI_TRACE_SEND_WRITE_SEG_COMPLETE(dev, rail_id, comm, msg_seq_num, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Send_write_segment_complete, dev, rail_id, comm, msg_seq_num, request); \
	NCCL_OFI_TRACE_SEND_WRITE_SEG_COMPLETE_NVTX(dev, rail_id, comm, msg_seq_num, request); \
	NCCL_OFI_PROF_RECORD_SEND_WRITE_SEG_COMPLETE(request, rail_id); \
} while(0)

#define NCCL_OFI_TRACE_RECV(dev, comm, size, request, nccl_req, num_recvs) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Recv, dev, comm, \
			     comm->get_data_rail(0)->remote_addr, size, request, nccl_req, num_recvs); \
	NCCL_OFI_TRACE_RECV_NVTX(dev, comm, size, request, nccl_req); \
	NCCL_OFI_PROF_RECORD_RECV(comm, size, request, nccl_req, num_recvs); \
} while(0)

#define NCCL_OFI_TRACE_RECV_END(dev, comm, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, RecvEnd, dev, comm, request); \
	NCCL_OFI_TRACE_RECV_END_NVTX(request); \
	NCCL_OFI_PROF_RECORD_RECV_END(request); \
} while(0)

#define NCCL_OFI_TRACE_RECV_SEGMENT_COMPLETE(dev, rail_id, comm, size, request, msg_seq_num, recv_idx) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Recv_segment_complete, dev, rail_id, comm, size, request, msg_seq_num, recv_idx); \
	NCCL_OFI_TRACE_RECV_SEGMENT_COMPLETE_NVTX(dev, rail_id, size, request, msg_seq_num); \
	NCCL_OFI_PROF_RECORD_RECV_SEGMENT_COMPLETE(request, rail_id, size, recv_idx); \
} while(0)

#define NCCL_OFI_TRACE_EAGER_RECV(dev, rail_id, comm, msg_seq_num, tag, new_entry) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Eager_recv, dev, rail_id, comm, msg_seq_num, tag); \
	NCCL_OFI_TRACE_EAGER_RECV_NVTX(dev, rail_id, comm, msg_seq_num); \
	NCCL_OFI_PROF_RECORD_EAGER_RECV(new_entry, dev, rail_id, comm, msg_seq_num, tag); \
} while(0)

#define NCCL_OFI_TRACE_COMPLETIONS(dev,req_type,request,ctx) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, ProcessCompletionsRdma, dev,req_type,request,ctx); \
	NCCL_OFI_PROF_RECORD_COMPLETIONS(dev,req_type,request,ctx); \
} while(0)

#define NCCL_OFI_TRACE_FLUSH(request, nccl_req) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Flush, request, nccl_req); \
	NCCL_OFI_TRACE_FLUSH_NVTX(request, nccl_req); \
	NCCL_OFI_PROF_RECORD_FLUSH(request, nccl_req); \
} while(0)

#define NCCL_OFI_TRACE_READ(request, nccl_req) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Read, request, nccl_req); \
	NCCL_OFI_TRACE_READ_NVTX(request, nccl_req); \
	NCCL_OFI_PROF_RECORD_READ(request, nccl_req); \
} while(0)

#define NCCL_OFI_TRACE_WRITE(request, nccl_req) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Write, request, nccl_req); \
	NCCL_OFI_TRACE_WRITE_NVTX(request, nccl_req); \
	NCCL_OFI_PROF_RECORD_WRITE(request, nccl_req); \
} while(0)

#define NCCL_OFI_TRACE_PENDING_INSERT(request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Pending_queue_insert, request); \
	NCCL_OFI_TRACE_PENDING_INSERT_NVTX(request); \
	NCCL_OFI_PROF_RECORD_PENDING_INSERT(request); \
} while(0)

#define NCCL_OFI_TRACE_PENDING_REMOVE(request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, Pending_queue_remove, request); \
	NCCL_OFI_TRACE_PENDING_REMOVE_NVTX(request); \
	NCCL_OFI_PROF_RECORD_PENDING_REMOVE(request); \
} while(0)

/***** GIN PROTOCOL *****/

#define NCCL_OFI_TRACE_GIN_IPUT_SIGNAL_BEGIN(dev, size, comm, rank, msg_seq_num, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_iput_signal_begin, dev, size, comm, rank, msg_seq_num, request); \
	NCCL_OFI_TRACE_GIN_IPUT_SIGNAL_BEGIN_NVTX(comm, rank, msg_seq_num, size, request); \
} while(0)

#define NCCL_OFI_TRACE_GIN_IPUT_SIGNAL_END(dev, comm, rank, msg_seq_num, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_iput_signal_end, dev, comm, rank, msg_seq_num, request); \
	NCCL_OFI_TRACE_GIN_IPUT_SIGNAL_END_NVTX(request); \
} while(0)

#define NCCL_OFI_TRACE_GIN_WRITE_BEGIN(dev, rail_id, size, comm, rank, msg_seq_num, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_write_begin, dev, rail_id, size, comm, rank, msg_seq_num, request); \
	NCCL_OFI_TRACE_GIN_WRITE_BEGIN_NVTX(comm, rail_id, rank, msg_seq_num, size, request); \
} while(0)

#define NCCL_OFI_TRACE_GIN_WRITE_END(dev, rail_id, comm, rank, msg_seq_num, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_write_end, dev, rail_id, comm, rank, msg_seq_num, request); \
	NCCL_OFI_TRACE_GIN_WRITE_END_NVTX(comm, msg_seq_num, request); \
} while(0)

#define NCCL_OFI_TRACE_GIN_METADATA_SEND_BEGIN(dev, rail_id, size, comm, rank, msg_seq_num, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_metadata_send_begin, dev, rail_id, size, comm, rank, msg_seq_num, request); \
	NCCL_OFI_TRACE_GIN_METADATA_SEND_BEGIN_NVTX(comm, rail_id, rank, msg_seq_num, size, request); \
} while(0)

#define NCCL_OFI_TRACE_GIN_METADATA_SEND_END(dev, rail_id, size, comm, rank, msg_seq_num, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_metadata_send_end, dev, rail_id, size, comm, rank, msg_seq_num, request); \
	NCCL_OFI_TRACE_GIN_METADATA_SEND_END_NVTX(comm, msg_seq_num, request); \
} while(0)

#define NCCL_OFI_TRACE_GIN_RECV_WRITE(dev, rail_id, size, comm, rank, msg_seq_num, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_recv_write, dev, rail_id, size, comm, rank, msg_seq_num, request); \
	NCCL_OFI_TRACE_GIN_RECV_WRITE_NVTX(comm, rail_id, rank, msg_seq_num, size, request); \
} while(0)


#define NCCL_OFI_TRACE_GIN_SIGNAL_DELIVERY_BEGIN(dev, comm, rank, msg_seq_num, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_signal_delivery_begin, dev, comm, rank, msg_seq_num, request); \
	NCCL_OFI_TRACE_GIN_SIGNAL_DELIVERY_BEGIN_NVTX(comm, rank, msg_seq_num, request); \
} while(0)

#define NCCL_OFI_TRACE_GIN_SIGNAL_DELIVERY_END(dev, comm, rank, msg_seq_num, request) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_signal_delivery_end, dev, comm, rank, msg_seq_num, request); \
	NCCL_OFI_TRACE_GIN_SIGNAL_DELIVERY_END_NVTX(comm, msg_seq_num, request); \
} while(0)

#define NCCL_OFI_TRACE_GIN_ACK_RECV(dev, rail_id, comm, rank, msg_seq_num) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_ack_recv, dev, rail_id, comm, rank, msg_seq_num); \
	NCCL_OFI_TRACE_GIN_ACK_RECV_NVTX(comm, rail_id, rank, msg_seq_num); \
} while(0)

#define NCCL_OFI_TRACE_GIN_ACK_SEND(dev, rail_id, comm, rank, msg_seq_num) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_ack_send, dev, rail_id, comm, rank, msg_seq_num); \
	NCCL_OFI_TRACE_GIN_ACK_SEND_NVTX(comm, rail_id, rank, msg_seq_num); \
} while(0)

#define NCCL_OFI_TRACE_GIN_TEST_FUNC_BEGIN(dev, comm, peer_rank, msg_seq_num, request, has_write_reqs, has_send_req) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_test_func_begin, dev, comm, peer_rank, msg_seq_num, request, has_write_reqs, has_send_req); \
} while(0)

#define NCCL_OFI_TRACE_GIN_TEST_FUNC_END(dev, comm, peer_rank, msg_seq_num, request, done, freed) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_test_func_end, dev, comm, peer_rank, msg_seq_num, request, done, freed); \
} while(0)

#define NCCL_OFI_TRACE_GIN_HANDLE_SIGNAL_WRITE_COMPLETION_FUNC_START(dev, comm, rail_id, peer_rank, msg_seq_num, total_segms, len, is_ack_requested) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_handle_signal_write_completion_func_start, dev, comm, rail_id, peer_rank, msg_seq_num, total_segms, len, is_ack_requested); \
} while(0)

#define NCCL_OFI_TRACE_GIN_HANDLE_SIGNAL_WRITE_COMPLETION_FUNC_END(dev, comm, rail_id, peer_rank, msg_seq_num, ret) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_handle_signal_write_completion_func_end, dev, comm, rail_id, peer_rank, msg_seq_num, ret); \
} while(0)

#define NCCL_OFI_TRACE_GIN_HANDLE_SIGNAL_METADATA_COMPLETION_FUNC_START(dev, comm, rail_id, peer_rank, msg_seq_num, num_segments) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_handle_signal_metadata_completion_func_start, dev, comm, rail_id, peer_rank, msg_seq_num, num_segments); \
} while(0)

#define NCCL_OFI_TRACE_GIN_HANDLE_SIGNAL_METADATA_COMPLETION_FUNC_END(dev, comm, rail_id, peer_rank, msg_seq_num, ret) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_handle_signal_metadata_completion_func_end, dev, comm, rail_id, peer_rank, msg_seq_num, ret); \
} while(0)

#define NCCL_OFI_TRACE_GIN_HANDLE_ACK_COMPLETION_FUNC_START(dev, comm, rail_id, peer_rank, consumed) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_handle_ack_completion_func_start, dev, comm, rail_id, peer_rank, consumed); \
} while(0)

#define NCCL_OFI_TRACE_GIN_HANDLE_ACK_COMPLETION_FUNC_END(dev, comm, rail_id, peer_rank, consumed, ret) do { \
	lttng_ust_tracepoint(nccl_ofi_plugin, gin_handle_ack_completion_func_end, dev, comm, rail_id, peer_rank, consumed, ret); \
} while(0)

#endif /* NCCL_OFI_TRACEPOINT_H_ */
