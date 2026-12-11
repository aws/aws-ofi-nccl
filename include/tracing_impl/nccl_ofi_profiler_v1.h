/*
 * Copyright (c) 2022-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef NCCL_OFI_PROFILER_V1_H
#define NCCL_OFI_PROFILER_V1_H

#include <cstdint>
#include <cstddef>

/*
 * Callback function for traversing device rails. Called for each rail with its device name and
 * the name of the libfabric provider used by the rail (fi_info->fabric_attr->prov_name).
 */
typedef void (*on_device_rail_func_t)(int rail_id, const char *device_name, const char *prov_name);

/* Service function for profiler plugin: allow traverse device rails. */
typedef void (*for_each_device_rail_func_t)(int dev_id, on_device_rail_func_t);

/* Maximum number of sub-receives in a grouped receive. */
#define NCCL_OFI_PROFILE_MAX_RECVS 8

/*
 * Memory type of a buffer, taken from the interface it was registered with (fi_mr_attr.iface).
 * This tells what kind of memory the buffer is. It does not by itself tell whether the provider
 * accessed the memory directly (e.g. GPUDirect RDMA).
 */
enum nccl_ofi_profile_mem_type_t : uint8_t {
	/* Zero-length buffer, no payload. */
	NCCL_OFI_PROFILE_MEM_TYPE_NONE = 0,
	/* Unknown memory type, or buffer has no registration. */
	NCCL_OFI_PROFILE_MEM_TYPE_UNKNOWN = 1,
	/* Host memory (FI_HMEM_SYSTEM). */
	NCCL_OFI_PROFILE_MEM_TYPE_SYSTEM = 2,
	/* CUDA device memory (FI_HMEM_CUDA). */
	NCCL_OFI_PROFILE_MEM_TYPE_CUDA = 3,
	/* ROCm device memory (FI_HMEM_ROCR). */
	NCCL_OFI_PROFILE_MEM_TYPE_ROCM = 4,
	/* Neuron device memory (FI_HMEM_NEURON). */
	NCCL_OFI_PROFILE_MEM_TYPE_NEURON = 5
};

/* Profiling event categories. Serves as a mask. */
enum nccl_ofi_profile_event_category_t : uint64_t {
	/* Core event category: isend, irecv, test, no-send-buf, send,fi-write/data, set/clear NCCL
	 * comm-id. */
	NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE = 1ULL << 0,

	/* Segment events: send segment. */
	NCCL_OFI_PROFILE_EVENT_CATEGORY_SEGMENT = 1ULL << 1,

	/* Control message events: control message send, fi_writemsg. */
	NCCL_OFI_PROFILE_EVENT_CATEGORY_CTRL = 1ULL << 2,

	/* Eager events: eager send, receive, receive match, eager copy, fi_sendmsg. */
	NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER = 1ULL << 3,

	/* Receive events: receive, receive segment. */
	NCCL_OFI_PROFILE_EVENT_CATEGORY_RECV = 1ULL << 4,

	/* Misc events: completions, flush, read, write, pending insert/remove */
	NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC = 1ULL << 5,

	/* Plugin communicator lifecycle events: comm open, comm close. Not on the data path. */
	NCCL_OFI_PROFILE_EVENT_CATEGORY_COMM = 1ULL << 6
};

/* Profile events. */
enum nccl_ofi_profile_event_t : uint64_t {
	/*
	 * Events required to return a timestamp:
	 * 		send/async-start
	 * 		control/async-start
	 * 		send-write-segment/async-start
	 * 		send-write-segment/async-complete
	 * 		fi_write/end (equivalent to async-start)
	 * 		fi_writedata/end (equivalent to async-start)
	 * 		fi_sendmsg/end (equivalent to async-start)
	 * 		eager-send/async-start
	 * 		eager-recv/async-start
	 * 		eager-copy/async-start
	 * 		recv/async-start
	 */
	NCCL_OFI_PROFILE_EVENT_ISEND = 1ULL << 0,
	NCCL_OFI_PROFILE_EVENT_IRECV = 1ULL << 1,
	NCCL_OFI_PROFILE_EVENT_TEST = 1ULL << 2,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_NO_SEND_BUF = 1ULL << 3,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_SEND = 1ULL << 4,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_CTRL_SEND = 1ULL << 5,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_SEGMENT_SEND = 1ULL << 6,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_SEGMENT_RECV = 1ULL << 7,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITE = 1ULL << 8,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITEDATA = 1ULL << 9,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_SENDMSG = 1ULL << 10,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITEMSG = 1ULL << 11,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_SEND = 1ULL << 12,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_RECV = 1ULL << 13,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_COPY = 1ULL << 14,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_COMPLETION = 1ULL << 15,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_RECV = 1ULL << 16,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_FLUSH = 1ULL << 17,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_READ = 1ULL << 18,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_WRITE = 1ULL << 19,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_PENDING_INSERT = 1ULL << 20,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_PENDING_REMOVE = 1ULL << 21,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_SET_NCCL_COMM_ID = 1ULL << 22,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_CLEAR_NCCL_COMM_ID = 1ULL << 23,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_COMM_OPEN = 1ULL << 24,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_COMM_CLOSE = 1ULL << 25
};

/* Callback event phase constants. */
typedef uint16_t nccl_ofi_profile_event_phase_t;

/* Synchronous event started. */
#define NCCL_OFI_PROFILE_EVENT_START ((nccl_ofi_profile_event_phase_t)0x1)

/* Synchronous event ended. This may also be the start of an asynchronous event (and so in
 * this case the report would be OR-ed with NCCL_OFI_PROFILE_EVENT_ASYNC_START). */
#define NCCL_OFI_PROFILE_EVENT_END ((nccl_ofi_profile_event_phase_t)0x2)

/* Instant event. */
#define NCCL_OFI_PROFILE_EVENT_INSTANT                                                             \
	((nccl_ofi_profile_event_phase_t)NCCL_OFI_PROFILE_EVENT_START | NCCL_OFI_PROFILE_EVENT_END)

/* Asynchronous event started. */
#define NCCL_OFI_PROFILE_EVENT_ASYNC_START 0x4

/* Asynchronous event completed. */
#define NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE 0x8

/* OFI profiler plugin parameters (v1). */
struct nccl_ofi_profile_params_v1_t {
	/* NOTE: all structs below are mostly well aligned to avoid performance degradation, and fit
	 * into one cache line (except for send-end). */

	/* Common message-event parameters.
	 * NOTE: Invalid pointer members are set to NULL and integer members are set to -1 (unsigned
	 * integers as well). */
	struct message_params_t {
		/* The plugin communicator reference. */
		void *comm;
		/* The request reference. */
		void *request;
		/* The remote destination address of the message. */
		uint64_t remote_addr;
		size_t msg_size;
		uint16_t msg_seq_num;
		/* Zero-based (local) rail id of the device. */
		uint16_t rail_id;
		/* The zero-based global (unique in reporting node) rail id. Coupled with local rank
		 * uniquely identifies any rail in the cluster. */
		uint32_t global_rail_id;
		/* The peer rank (either destination for sending notification, or sender's rank for
		 * receive notification). */
		uint32_t remote_rank;
		/*
		 * Connection identifier, exchanged between the two ends at connect time. The local
		 * comm id on one rank equals the remote comm id on the peer rank, so the tuple
		 * (local rank, local_comm_id, remote_rank, remote_comm_id) matches the two ends of
		 * a connection across ranks. Comm ids are unique per device and are reused after
		 * close; the COMM_OPEN/COMM_CLOSE events give the peer device id and the connection
		 * lifetime.
		 * NOTE: this is not to be confused with NCCL comm id passed as first parameter in
		 * record_event callback.
		 */
		uint16_t local_comm_id;
		uint16_t remote_comm_id;
	};

	/*
	 * No-send-buffer event parameters: the sender cannot post the send of msg_seq_num, because
	 * the receiver control message has not arrived yet and eager cannot be used. request is
	 * null, rail_id and global_rail_id are invalid (-1).
	 */
	struct no_send_buf_params_t : public message_params_t {
		int tag;
	};

	/* Send event parameters. */
	struct send_params_t : public message_params_t {
		void **nccl_req;
		int tag;
		uint8_t recv_idx;
		uint8_t eager;
		/* Memory type of the local send buffer (nccl_ofi_profile_mem_type_t). */
		uint8_t mem_type;
	};

	/* Send-end event parameters. */
	struct send_end_params_t : public send_params_t {
		uint64_t request_start_time;
		/* NOTE: These two are valid only if NCCL_OFI_PROFILE_EVENT_CATEGORY_SEGMENT is
		 * enabled. */
		uint64_t first_segment_complete_time;
		uint64_t last_segment_complete_time;
	};

	/* Control message event parameters. */
	struct control_params_t : public message_params_t {
		/* Following is valid only during event complete phase. */
		uint64_t request_start_time;
	};

	/* Write segment event parameters. */
	struct write_segment_params_t : public message_params_t {
		/* Following is valid only during event complete phase. */
		uint64_t request_start_time;
	};

	/* Receive segment event parameters. */
	struct recv_segment_params_t : public message_params_t {
		uint8_t recv_idx;
	};

	/* fi_write, fi_writedata, fi_sendmsg, fi_writemsg start event parameters. */
	struct fi_start_params_t {
		size_t msg_size;
		uint32_t global_rail_id;
	};

	/* fi_write, fi_writedata end event parameters. */
	struct fi_end_params_t : public message_params_t {
		/* fi_write/fi_writedata result.
		 * NOTE: This could be -FI_EAGAIN (equivalent to -EAGAIN). */
		int res;
	};

	/* fi_write, fi_writedata complete event parameters. */
	struct fi_complete_params_t : public message_params_t {
		uint64_t request_start_time;
	};

	/* fi_sendmsg, fi_writemsg end event parameters. */
	struct fi_msg_end_params_t {
		size_t msg_size;
		uint32_t remote_rank;
		uint32_t global_rail_id;
		/* fi_sendmsg, fi_writemsg result. */
		int res;
	};

	/* Eager (send/recv start) event parameters. */
	struct eager_params_t : public message_params_t {
		int tag;
		uint16_t eager_seq;
		/*
		 * Memory type (nccl_ofi_profile_mem_type_t) of the local buffer: the send buffer
		 * for eager send events, the host bounce buffer holding the eager data for eager
		 * receive events.
		 */
		uint8_t mem_type;
	};

	/* Eager (send/recv-match) event complete parameters. */
	struct eager_complete_params_t : public eager_params_t {
		uint64_t request_start_time;
		/* Following is valid only for eager send complete event. */
		uint64_t fi_sendmsg_start_time;
	};

	/* Eager copy start event parameters. */
	struct eager_copy_start_params_t : public message_params_t {
		int sub_recv_idx;
		/* Memory type of the bounce buffer (copy source). */
		uint8_t src_mem_type;
		/* Memory type of the sub-receive destination buffer (copy destination). */
		uint8_t dst_mem_type;
	};

	/* Eager copy end event parameters. */
	struct eager_copy_end_params_t : public message_params_t {
		uint64_t request_start_time;
		int sub_recv_idx;
		/* Memory type of the bounce buffer (copy source). */
		uint8_t src_mem_type;
		/* Memory type of the sub-receive destination buffer (copy destination). */
		uint8_t dst_mem_type;
	};

	/* Recv event parameters. */
	struct recv_params_t : public message_params_t {
		void **nccl_req;
		int num_recvs;
		/*
		 * Memory type (nccl_ofi_profile_mem_type_t) of each sub-receive destination buffer.
		 * Only the first num_recvs entries are valid.
		 */
		uint8_t mem_types[NCCL_OFI_PROFILE_MAX_RECVS];
	};

	/* Recv end (async complete) event parameters. */
	struct recv_end_params_t : public message_params_t {
		uint64_t request_start_time;
	};

	/* Completions event parameters. */
	struct completions_params_t {
		void *request;
		void *ctx;
		int req_type;
	};

	/* Misc (flush, read, write) event parameters. */
	struct misc_op_params_t {
		void *request;
		void **base_req;
	};

	/* Pending requests insert/remove event parameters. */
	struct pending_op_params_t {
		void *request;
	};

	/* OFI plugin Communicator open/close event parameters. */
	struct comm_params_t {
		/* Plugin communicator reference. */
		void *comm;
		uint32_t remote_rank;
		/* NOTE: these are OFI plugin comm ids and not NCCL comm ids. */
		uint16_t local_comm_id;
		uint16_t remote_comm_id;
		/* Device id of the peer (the local device id is the dev_id argument of
		 * record_event). Together with the ranks and comm ids this identifies the
		 * connection uniquely. */
		uint32_t remote_dev_id;
		/* Number of requests still in flight (valid only for close events). */
		uint32_t num_inflight_reqs;
		/* Non-zero for a send communicator, zero for a receive communicator. */
		uint8_t is_send;
	};

	union {
		/* Core, control, segment */
		no_send_buf_params_t no_send_buf_params;
		send_params_t send_params;
		send_end_params_t send_end_params;
		control_params_t control_params;
		write_segment_params_t write_segment_params;
		recv_segment_params_t recv_segment_params;

		/* fi_XXX */
		fi_start_params_t fi_write_start_params;
		fi_start_params_t fi_writedata_start_params;
		fi_start_params_t fi_sendmsg_start_params;
		fi_start_params_t fi_writemsg_start_params;

		fi_end_params_t fi_write_end_params;
		fi_end_params_t fi_writedata_end_params;
		fi_msg_end_params_t fi_sendmsg_end_params;
		fi_msg_end_params_t fi_writemsg_end_params;

		fi_complete_params_t fi_write_complete_params;
		fi_complete_params_t fi_writedata_complete_params;

		/* Eager */
		eager_params_t eager_send_start_params;
		eager_complete_params_t eager_send_complete_params;
		eager_params_t eager_recv_params;
		eager_complete_params_t eager_recv_match_params;
		eager_copy_start_params_t eager_copy_start_params;
		eager_copy_end_params_t eager_copy_end_params;

		/* Recv */
		recv_params_t recv_params;
		recv_end_params_t recv_end_params;

		/* Misc */
		completions_params_t completions_params;
		misc_op_params_t flush_params;
		misc_op_params_t read_params;
		misc_op_params_t write_params;
		pending_op_params_t pending_op_params;

		/* Comm */
		comm_params_t comm_open_params;
		comm_params_t comm_close_params;

		/* Set/clear comm-id event has no parameters. */
	};
};

/* Profiler plugin initialization callback special return codes. */

/* Denotes OFI profiler plugin failed to initialize. */
#define NCCL_OFI_PROFILER_ERR_INIT_FAILED 1

/*
 * Denotes OFI profiler plugin initialized successfully, but disabling current rank for profiling.
 */
#define NCCL_OFI_PROFILER_ERR_RANK_DISABLED 2

/* OFI plugin profiler. */
struct nccl_ofi_profiler_v1_t {
	/* The profiler plugin name. */
	const char *name;

	/*
	 * Initialize the profiler plugin.
	 *
	 * Parameters:
	 *
	 * device_count:              Total number of devices found in the system.
	 * rail_per_device:           Number of rails per device in the system.
	 * for_each_device_rail_func: Helper function, to assist to profiler plugin traverse device
	 *                            rails, getting each id, device name and provider name.
	 * events:                    Output parameter. The profiler plugin should set this as a
	 *                            bitwise-OR mask of the desired event categories.
	 *
	 * Return: Zero on success, otherwise non-zero. Make sure to use the predefined error code:
	 * - NCCL_OFI_PROFILER_ERR_INIT_FAILED
	 * - NCCL_OFI_PROFILER_ERR_RANK_DISABLED
	 *
	 * Note that when returning NCCL_OFI_PROFILER_ERR_RANK_DISABLED, the profiler plugin is
	 * still obliged to answer correctly to get_local_rank() callback, even if rank is disabled
	 * for profiling.
	 */
	int (*init)(uint32_t device_count,
		    uint32_t rails_per_device,
		    for_each_device_rail_func_t for_each_device_rail_func,
		    uint64_t *events);

	/* Terminate profiler plugin. */
	void (*term)();

	/*
	 * Query profiler plugin for local rank id.
	 * Note that even if the profiler plugin returned NCCL_OFI_PROFILER_ERR_RANK_DISABLED from
	 * init() callback, it must still report correctly its current rank.
	 */
	uint32_t (*get_local_rank)();

	/*
	 * Notify profiler plugin of event.
	 *
	 * Parameters:
	 *
	 * nccl_comm_id: NCCL communicator id (hash value).
	 * dev_id:       Source device id (zero-based).
	 * event:   	 The event id.
	 * phase:   	 The event phase.
	 * params:  	 Event parameters. The relevant union member will be filled with input
	 *          	 parameters.
	 *
	 * Return:
	 * Current time stamp, when required by the event (see event documentation above). This
	 * timestamp will be given back to the profiler plugin in a subsequent callback (when the
	 * asynchronous operation completes), so the profiler plugin can compute latency.
	 *
	 * Thread-safety:
	 * Data-path notifications (all events except COMM_OPEN and COMM_CLOSE) for one plugin
	 * communicator (params->...comm / local_comm_id) are emitted by a single thread: the NCCL
	 * proxy progress thread that drives that communicator through isend/irecv/test/iflush. With
	 * NCCL net API v11/v12 this also holds per nccl_comm_id; with older API versions
	 * nccl_comm_id is UINT64_MAX for all communicators and must not be used to tell them apart.
	 * One thread may serve several communicators (e.g. NCCL communicators split with shared
	 * resources), so their notifications are interleaved on that thread; SET_NCCL_COMM_ID /
	 * CLEAR_NCCL_COMM_ID mark the switches.
	 * COMM_OPEN and COMM_CLOSE notifications may come from any thread (e.g. the NCCL proxy
	 * service thread), concurrently with data-path notifications of other communicators. This
	 * reflects NCCL's current proxy threading model; it is not enforced by aws-ofi-nccl.
	 */
	uint64_t (*record_event)(uint64_t nccl_comm_id,
				 int dev_id,
				 nccl_ofi_profile_event_t event,
				 nccl_ofi_profile_event_phase_t phase,
				 nccl_ofi_profile_params_v1_t *params);
};

#endif // NCCL_OFI_PROFILER_V1_H