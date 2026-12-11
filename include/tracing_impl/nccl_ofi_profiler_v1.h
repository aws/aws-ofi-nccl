#ifndef NCCL_OFI_PROFILER_V1_H
#define NCCL_OFI_PROFILER_V1_H

#include <cstdint>
#include <cstddef>

/* Callback function for traversing device rails. Called for each rail with its device name. */
typedef void (*on_device_rail_func_t)(int rail_id, const char *device_name);

/* Service function for profiler plugin: allow traverse device rails. */
typedef void (*for_each_device_rail_func_t)(int dev_id, on_device_rail_func_t);

/* Plugin event categories. Serves as a mask. */
enum nccl_ofi_plugin_event_category_t : uint64_t {
	/* Segment events: send, receive. */
	NCCL_OFI_PROFILE_EVENT_CATEGORY_SEGMENT = 1ULL << 0,

	/* Control message events: control message, fi_writemsg. */
	NCCL_OFI_PROFILE_EVENT_CATEGORY_CTRL = 1ULL << 1,

	/* Eager events: eager send, receive, receive match, eager copy, fi_sendmsg. */
	NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER = 1ULL << 2,

	/* Receive events: receive, receive segment. */
	NCCL_OFI_PROFILE_EVENT_CATEGORY_RECV = 1ULL << 3,

	/* Misc events: completions, flush, read, write, pending inser/remove */
	NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC = 1ULL << 4
};

/* Plugin events. */
enum nccl_ofi_plugin_event_t : uint64_t {
	/*
	 * Unconditional events:
	 * 		isend
	 * 		irecv
	 * 		test
	 * 		no-send-buf
	 * 		send
	 * 		fi-write/data
	 * 		set/clear comm-id.
	 *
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
	NCCL_OFI_PROFILE_EVENT_PLUGIN_SET_COMM_ID = 1ULL << 22,
	NCCL_OFI_PROFILE_EVENT_PLUGIN_CLEAR_COMM_ID = 1ULL << 23
};

/* Callback event phase constants. */
enum nccl_ofi_profile_event_phase_t : uint16_t {
	/* Synchronous event started. */
	NCCL_OFI_PROFILE_EVENT_START = 1,

	/* Synchronous event ended. This may also be the start of an asynchronous event. */
	NCCL_OFI_PROFILE_EVENT_END = 2,

	/* Instant event. */
	NCCL_OFI_PROFILE_EVENT_INSTANT = NCCL_OFI_PROFILE_EVENT_START | NCCL_OFI_PROFILE_EVENT_END,

	/* Asynchronous event started. */
	NCCL_OFI_PROFILE_EVENT_ASYNC_START = NCCL_OFI_PROFILE_EVENT_END,

	/* Asynchronous event completed. */
	NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE = 4,
};

/* OFI profiler plugin parameters (v1). */
struct nccl_ofi_profiler_params_v1_t {
	/* NOTE: all structs below are mostly well aligned to avoid performance degradation, and fit
	 * into one cache line (except for send-end). */

	/* Common message-event parameters. */
	struct message_params_t {
		void *comm;
		void *request;
		uint64_t remote_addr;
		size_t msg_size;
		uint16_t msg_seq_num;
		uint16_t rail_id;
		uint32_t global_rail_id;
		uint32_t remote_rank;
	};

	/* Send event parameters. */
	struct send_params_t : public message_params_t {
		void **nccl_req;
		int tag;
		uint8_t recv_idx;
		uint8_t eager;
	};

	/* Send-end event parameters. */
	struct send_end_params_t : public send_params_t {
		uint64_t request_start_time;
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
		/* fi_write/fi_writedata result. */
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
	};

	/* Eager copy end event parameters. */
	struct eager_copy_end_params_t : public message_params_t {
		uint64_t request_start_time;
		int sub_recv_idx;
	};

	/* Recv event parameters. */
	struct recv_params_t : public message_params_t {
		void **nccl_req;
		int num_recvs;
	};

	/* Recv end (asyn ccomplete) event parameters. */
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

	union {
		send_params_t send_params;
		send_end_params_t send_end_params;
		control_params_t control_params;
		write_segment_params_t write_segment_params;
		recv_segment_params_t recv_segment_params;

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

		eager_params_t eager_send_start_params;
		eager_complete_params_t eager_send_complete_params;
		eager_params_t eager_recv_params;
		eager_complete_params_t eager_recv_match_params;
		eager_copy_start_params_t eager_copy_start_params;
		eager_copy_end_params_t eager_copy_end_params;

		recv_params_t recv_params;
		recv_end_params_t recv_end_params;

		completions_params_t completions_params;
		misc_op_params_t flush_params;
		misc_op_params_t read_params;
		misc_op_params_t write_params;
		pending_op_params_t pending_op_params;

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
	 *                            rails, getting each id and name.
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
	 * comm_id: NCCL communicator id (hash value).
	 * dev_id:  Source device id (zero-based).
	 * event:   The event id.
	 * phase:   The event phase.
	 * params:  Event parameters. The relevant union member will be filled with input
	 *          parameters.
	 *
	 * Return:
	 * Current time stamp, when required by the event (see event documentation above). This
	 * timestamp will be given back to the profiler plugin in a subsequent callback (when the
	 * asynchronous operation completes), so the profiler plugin can compute latency.
	 */
	uint64_t (*record_event)(uint64_t comm_id,
				 int dev_id,
				 nccl_ofi_plugin_event_t event,
				 nccl_ofi_profile_event_phase_t phase,
				 nccl_ofi_profiler_params_v1_t *params);
};

#endif // NCCL_OFI_PROFILER_V1_H