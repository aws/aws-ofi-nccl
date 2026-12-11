/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include <config.h>

#include <dlfcn.h>

#include <atomic>
#include <cinttypes>

#include "nccl_ofi_tracepoint.h"
#include "nccl_ofi_rdma.h"
#include "nccl_ofi_api.h"
#include "tracing_impl/nccl_ofi_profiler_v1.h"
#include "tracing_impl/nccl_ofi_profiling.h"

static void *profiler_lib = nullptr;
static nccl_ofi_profiler_v1_t *nccl_ofi_profiler_v1 = nullptr;
static uint64_t profiler_events = 0;
static uint32_t device_count = 0;
static uint32_t rails_per_device = 0;
static uint32_t local_rank = UINT32_MAX;

static std::atomic<uint64_t> *inflight_bytes_array = nullptr;
static std::atomic<uint64_t> *inflight_request_array = nullptr;

static uint32_t get_device_count()
{
	nccl_net_ofi_plugin_t *plugin = nccl_net_ofi_get_plugin();
	if (plugin == nullptr) {
		NCCL_OFI_WARN("Cannot get device count for profiling, plugin is null");
		return 0;
	}

	uint32_t count = plugin->get_num_devices();
	if (count == 0) {
		NCCL_OFI_WARN("Cannot get device count for profiling, plugin reports zero "
			      "devices");
	}
	return count;
}

static uint16_t get_rails_per_device()
{
	nccl_net_ofi_plugin_t *plugin = nccl_net_ofi_get_plugin();
	if (plugin == nullptr) {
		NCCL_OFI_WARN("Cannot get rail count for profiling, plugin is null");
		return 0;
	}

	nccl_net_ofi_rdma_device_t *device = (nccl_net_ofi_rdma_device_t *)plugin->get_device(0);
	if (device == nullptr) {
		NCCL_OFI_WARN("Cannot get rail count for profiling, device zero is null");
		return 0;
	}

	uint32_t count = device->num_rails;
	if (count == 0) {
		NCCL_OFI_WARN("Cannot get rail count for profiling, device zero "
			      "reported zero rails");
	}
	return count;
}

static void for_each_device_rail(int dev_id, on_device_rail_func_t on_device_rail_func)
{
	nccl_net_ofi_device_t *device = nccl_net_ofi_get_plugin()->get_device(dev_id);
	if (device == nullptr) {
		NCCL_OFI_WARN("Cannot traverse device %d rails for profiler, device is null",
			      dev_id);
		return;
	}

	nccl_net_ofi_rdma_device_t *rdma_dev = static_cast<nccl_net_ofi_rdma_device_t *>(device);
	for (int i = 0; i < rdma_dev->num_rails; i++) {
		struct fi_info *info = rdma_dev->rdma_device_get_rail(i)->info;
		std::string device_name = info->domain_attr->name;
		device_name = device_name.substr(0, device_name.find('-'));
		on_device_rail_func(i, device_name.c_str());
	}
}

void nccl_ofi_prof_initialize()
{
	/* Check if env var OFI_PROFILER_PLUGIN is defined */
	bool has_env = false;
	const char *ofi_profiler_plugin_str = getenv("OFI_PROFILER_PLUGIN");
	if (ofi_profiler_plugin_str == nullptr) {
		/* Default to libaws-ofi-nccl-profiler.so */
		ofi_profiler_plugin_str = "libaws-ofi-nccl-profiler.so";
		NCCL_OFI_INFO(NCCL_INIT,
			      "OFI_PROFILER_PLUGIN not defined, attempting to load aws-ofi-nccl "
			      "profiler plugin by library %s",
			      ofi_profiler_plugin_str);
	} else {
		has_env = true;
		NCCL_OFI_INFO(NCCL_INIT,
			      "Attempting to load aws-ofi-nccl profiler plugin by library name %s "
			      "from env var OFI_PROFILER_PLUGIN",
			      ofi_profiler_plugin_str);
	}

	/* Try to load library */
	profiler_lib = dlopen(ofi_profiler_plugin_str, RTLD_LOCAL | RTLD_NOW);
	if (profiler_lib == nullptr) {
		if (has_env) {
			NCCL_OFI_WARN("Failed to load profiler plugin from %s: %s",
				      ofi_profiler_plugin_str,
				      dlerror());
		}
		return;
	}

	/* Currently supporting only RDMA protocol profiling. */
	if (ofi_nccl_protocol.get() != PROTOCOL::RDMA) {
		NCCL_OFI_INFO(NCCL_INIT, "Profiler supports only the RDMA protocol, disabled");
		dlclose(profiler_lib);
		profiler_lib = nullptr;
		return;
	}

	/* Get device/rail count */
	device_count = get_device_count();
	rails_per_device = get_rails_per_device();
	if (device_count == 0 || rails_per_device == 0) {
		NCCL_OFI_WARN("Could not retrieve device count or rail count, profiling will be "
			      "disabled");
		dlclose(profiler_lib);
		profiler_lib = nullptr;
		return;
	}

	/* Get profiler struct from loaded profiler plugin library. */
	nccl_ofi_profiler_v1_t *profiler =
		(nccl_ofi_profiler_v1_t *)dlsym(profiler_lib, "nccl_ofi_profiler_v1");
	if (profiler == nullptr) {
		/* Print warning only if user configured a profiler library. */
		if (has_env) {
			NCCL_OFI_WARN("nccl_ofi_profiler_v1 not found in %s, profiling "
				      "will be disabled",
				      ofi_profiler_plugin_str);
		}
		dlclose(profiler_lib);
		profiler_lib = nullptr;
		return;
	}

	NCCL_OFI_INFO(NCCL_INIT,
		      "Starting aws-ofi-nccl profiler plugin %s from library: %s",
		      profiler->name,
		      ofi_profiler_plugin_str);

	int res = profiler->init(
		device_count, rails_per_device, for_each_device_rail, &profiler_events);
	if (res != 0) {
		if (res == NCCL_OFI_PROFILER_ERR_RANK_DISABLED) {
			/* Note: save disbaled rank id before closing profiler plugin library. */
			local_rank = profiler->get_local_rank();
			NCCL_OFI_INFO(NCCL_INIT,
				      "Current rank %d is disabled for profiling: %s",
				      local_rank,
				      profiler->name);
		} else {
			NCCL_OFI_WARN("aws-ofi-nccl profiler plugin %s failed to "
				      "initialize (error "
				      "code: %d)",
				      profiler->name,
				      res);
		}
		profiler = nullptr;
		dlclose(profiler_lib);
		profiler_lib = nullptr;
		return;
	}

	/* Get local rank once now and save profiler pointer */
	local_rank = profiler->get_local_rank();
	nccl_ofi_profiler_v1 = profiler;

	/*
	 * Allocate raw inflight data array.
	 */
	inflight_bytes_array =
		new (std::nothrow) std::atomic<uint64_t>[device_count * rails_per_device] { 0 };
	inflight_request_array =
		new (std::nothrow) std::atomic<uint64_t>[device_count * rails_per_device] { 0 };
	if (inflight_bytes_array == nullptr || inflight_request_array == nullptr) {
		NCCL_OFI_WARN("Failed to allocate inflight data arrays for %u devices X %u rails, "
			      "inflight data will not be available",
			      device_count,
			      rails_per_device);
		if (inflight_bytes_array != nullptr) {
			delete[] inflight_bytes_array;
			inflight_bytes_array = nullptr;
		}
		if (inflight_request_array != nullptr) {
			delete[] inflight_request_array;
			inflight_request_array = nullptr;
		}
	}
}

void nccl_ofi_prof_terminate()
{
	if (nccl_ofi_profiler_v1 != nullptr) {
		nccl_ofi_profiler_v1->term();
		nccl_ofi_profiler_v1 = nullptr;
	}
	if (profiler_lib != nullptr) {
		dlclose(profiler_lib);
		profiler_lib = nullptr;
	}

	if (inflight_bytes_array != nullptr) {
		delete[] inflight_bytes_array;
		inflight_bytes_array = nullptr;
	}
	if (inflight_request_array != nullptr) {
		delete[] inflight_request_array;
		inflight_request_array = nullptr;
	}
}

uint32_t nccl_ofi_prof_get_local_rank()
{
	return local_rank;
}

void nccl_ofi_prof_record_isend_start(uint64_t comm_id, uint64_t dev_id)
{
	if (nccl_ofi_profiler_v1 != nullptr) {
		nccl_ofi_profiler_v1->record_event(comm_id,
						   dev_id,
						   NCCL_OFI_PROFILE_EVENT_ISEND,
						   NCCL_OFI_PROFILE_EVENT_START,
						   nullptr);
	}
}

void nccl_ofi_prof_record_isend_end(uint64_t comm_id, uint64_t dev_id)
{
	if (nccl_ofi_profiler_v1 != nullptr) {
		nccl_ofi_profiler_v1->record_event(comm_id,
						   dev_id,
						   NCCL_OFI_PROFILE_EVENT_ISEND,
						   NCCL_OFI_PROFILE_EVENT_END,
						   nullptr);
	}
}

void nccl_ofi_prof_record_irecv_start(uint64_t comm_id, uint64_t dev_id)
{
	if (nccl_ofi_profiler_v1 != nullptr) {
		nccl_ofi_profiler_v1->record_event(comm_id,
						   dev_id,
						   NCCL_OFI_PROFILE_EVENT_IRECV,
						   NCCL_OFI_PROFILE_EVENT_START,
						   nullptr);
	}
}

void nccl_ofi_prof_record_irecv_end(uint64_t comm_id, uint64_t dev_id)
{
	if (nccl_ofi_profiler_v1 != nullptr) {
		nccl_ofi_profiler_v1->record_event(comm_id,
						   dev_id,
						   NCCL_OFI_PROFILE_EVENT_IRECV,
						   NCCL_OFI_PROFILE_EVENT_END,
						   nullptr);
	}
}

void nccl_ofi_prof_record_test_start(uint64_t comm_id, uint64_t dev_id)
{
	if (nccl_ofi_profiler_v1 != nullptr) {
		nccl_ofi_profiler_v1->record_event(comm_id,
						   dev_id,
						   NCCL_OFI_PROFILE_EVENT_TEST,
						   NCCL_OFI_PROFILE_EVENT_START,
						   nullptr);
	}
}

void nccl_ofi_prof_record_test_end(uint64_t comm_id, uint64_t dev_id)
{
	if (nccl_ofi_profiler_v1 != nullptr) {
		nccl_ofi_profiler_v1->record_event(comm_id,
						   dev_id,
						   NCCL_OFI_PROFILE_EVENT_TEST,
						   NCCL_OFI_PROFILE_EVENT_END,
						   nullptr);
	}
}

void nccl_ofi_prof_record_no_send_buf(nccl_net_ofi_rdma_send_comm *comm)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr)) {
		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_NO_SEND_BUF,
						   NCCL_OFI_PROFILE_EVENT_INSTANT,
						   nullptr);
	}
}

static inline void
set_message_params(nccl_ofi_profiler_params_v1_t *params,
		   nccl_ofi_profiler_params_v1_t::message_params_t *message_params,
		   nccl_net_ofi_rdma_send_comm *comm,
		   nccl_net_ofi_rdma_req *request)
{
	message_params->comm = comm;
	message_params->request = request;
	message_params->remote_rank = comm->remote_rank;
	message_params->remote_addr = comm->data_rails[0].remote_addr;
	message_params->msg_seq_num = request->msg_seq_num;
}

static inline void
set_message_params(nccl_ofi_profiler_params_v1_t *params,
		   nccl_ofi_profiler_params_v1_t::message_params_t *message_params,
		   nccl_net_ofi_rdma_recv_comm *comm,
		   nccl_net_ofi_rdma_req *request)
{
	message_params->comm = comm;
	message_params->request = request;
	message_params->remote_rank = comm->remote_rank;
	message_params->remote_addr = comm->data_rails[0].remote_addr;
	message_params->msg_seq_num = request->msg_seq_num;
}

void nccl_ofi_prof_record_send(size_t msg_size,
			       nccl_net_ofi_rdma_send_comm *comm,
			       uint16_t msg_seq_num,
			       rdma_send_req *request,
			       nccl_net_ofi_req **nccl_req,
			       int tag,
			       uint8_t recv_idx)
{
	/* NOTE: Here and onward, we favor runtime configuration that has no profiler plugin, so
	 * profiler plugin pointer check is marked as unlikely (i.e. in the cold-path), but once we
	 * are in the hot-path is marked accordingly. */
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr)) {
		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.send_params, comm, request);

		params.send_params.msg_size = msg_size;
		params.send_params.rail_id = -1;
		params.send_params.global_rail_id = -1;
		params.send_params.nccl_req = (void **)nccl_req;
		params.send_params.tag = tag;
		params.send_params.recv_idx = recv_idx;
		params.send_params.eager = request->eager;
		request->req_start_time =
			nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
							   comm->dev_id,
							   NCCL_OFI_PROFILE_EVENT_PLUGIN_SEND,
							   NCCL_OFI_PROFILE_EVENT_ASYNC_START,
							   &params);
		request->send_size = msg_size;
	}
}

void nccl_ofi_prof_record_send_end(rdma_send_req *request)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr)) {
		nccl_net_ofi_rdma_send_comm *send_comm = request->get_send_comm();

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.send_end_params, send_comm, request);

		params.send_end_params.msg_size = request->send_size;
		params.send_end_params.rail_id = -1;
		params.send_end_params.global_rail_id = -1;
		params.send_end_params.nccl_req = nullptr;
		params.send_end_params.tag = -1;
		params.send_end_params.recv_idx = request->recv_idx;
		params.send_end_params.eager = request->eager;
		params.send_end_params.request_start_time = request->req_start_time;
		if (OFI_LIKELY(profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_SEGMENT)) {
			params.send_end_params.first_segment_complete_time =
				request->first_seg_complete_time;
			params.send_end_params.last_segment_complete_time =
				request->last_seg_complete_time;
		}

		nccl_ofi_profiler_v1->record_event(send_comm->nccl_comm_id,
						   send_comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_SEND,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
						   &params);

		request->first_seg_complete_time = 0;
		request->last_seg_complete_time = 0;
	}
}

void nccl_ofi_prof_record_control_request_start(rdma_recv_req *request, uint16_t rail_id)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_CTRL)) {
		nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();
		uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.control_params, comm, request);
		params.control_params.msg_size = request->size;
		params.control_params.rail_id = rail_id;
		params.control_params.global_rail_id = global_rail_id;

		request->ctrl_req_start_time =
			nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
							   comm->dev_id,
							   NCCL_OFI_PROFILE_EVENT_PLUGIN_CTRL_SEND,
							   NCCL_OFI_PROFILE_EVENT_ASYNC_START,
							   &params);
	}
}

void nccl_ofi_prof_record_control_request_complete(rdma_recv_req *request, uint16_t rail_id)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_CTRL)) {
		nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();
		uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.control_params, comm, request);
		params.control_params.msg_size = request->size;
		params.control_params.rail_id = rail_id;
		params.control_params.global_rail_id = global_rail_id;
		params.control_params.request_start_time = request->ctrl_req_start_time;

		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_CTRL_SEND,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
						   &params);

		request->ctrl_req_start_time = 0;
	}
}

void nccl_ofi_prof_record_send_write_segment_start(rdma_send_req *request,
						   uint16_t rail_id,
						   size_t msg_size)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_SEGMENT)) {
		nccl_net_ofi_rdma_send_comm *comm = request->get_send_comm();
		uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.write_segment_params, comm, request);
		params.write_segment_params.msg_size = msg_size;
		params.write_segment_params.rail_id = rail_id;
		params.write_segment_params.global_rail_id = global_rail_id;

		request->seg_start_time[rail_id] = nccl_ofi_profiler_v1->record_event(
			comm->nccl_comm_id,
			comm->dev_id,
			NCCL_OFI_PROFILE_EVENT_PLUGIN_SEGMENT_SEND,
			NCCL_OFI_PROFILE_EVENT_ASYNC_START,
			&params);
	}
}

void nccl_ofi_prof_record_send_write_segment_complete(rdma_send_req *request, uint16_t rail_id)
{
	/* First record completion of fi_writeXXX lower-level calls (unconditional). */
	if (request->no_target_completion) {
		nccl_ofi_prof_record_fi_write_complete(rail_id, request);
	} else {
		nccl_ofi_prof_record_fi_writedata_complete(rail_id, request);
	}

	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_SEGMENT)) {
		nccl_net_ofi_rdma_send_comm *comm = request->get_send_comm();
		uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.write_segment_params, comm, request);
		params.write_segment_params.msg_size = 0;
		params.write_segment_params.rail_id = rail_id;
		params.write_segment_params.global_rail_id = global_rail_id;
		params.write_segment_params.request_start_time = request->seg_start_time[rail_id];

		uint64_t curr_time = nccl_ofi_profiler_v1->record_event(
			comm->nccl_comm_id,
			comm->dev_id,
			NCCL_OFI_PROFILE_EVENT_PLUGIN_SEGMENT_SEND,
			NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
			&params);

		if (request->first_seg_complete_time == 0) {
			request->first_seg_complete_time = curr_time;
		}
		request->last_seg_complete_time = curr_time;

		request->seg_start_time[rail_id] = 0;
	}
}

void nccl_ofi_prof_record_recv_segment_complete(nccl_net_ofi_rdma_req *req,
						uint16_t rail_id,
						size_t msg_size,
						uint8_t recv_idx)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_RECV)) {
		rdma_recv_req *request = static_cast<rdma_recv_req *>(req);
		nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();
		uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.recv_segment_params, comm, request);
		params.recv_segment_params.msg_size = msg_size;
		params.recv_segment_params.rail_id = rail_id;
		params.recv_segment_params.global_rail_id = global_rail_id;
		params.recv_segment_params.recv_idx = recv_idx;

		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_SEGMENT_RECV,
						   NCCL_OFI_PROFILE_EVENT_INSTANT,
						   &params);
	}
}

void nccl_ofi_prof_record_fi_write_start(nccl_net_ofi_rdma_send_comm *comm,
					 uint16_t rail_id,
					 size_t msg_size)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr)) {
		uint32_t global_rail_id = comm->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		params.fi_write_start_params.global_rail_id = global_rail_id;
		params.fi_write_start_params.msg_size = msg_size;

		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITE,
						   NCCL_OFI_PROFILE_EVENT_START,
						   &params);
	}
}

void nccl_ofi_prof_record_fi_write_end(nccl_net_ofi_rdma_send_comm *comm,
				       uint16_t rail_id,
				       size_t msg_size,
				       int res,
				       rdma_send_req *request)
{
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr)) {
		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.fi_write_end_params, comm, request);
		params.fi_write_end_params.msg_size = msg_size;
		params.fi_write_end_params.rail_id = rail_id;
		params.fi_write_end_params.global_rail_id = global_rail_id;
		params.fi_write_end_params.res = res;

		request->fi_write_start_time[rail_id] =
			nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
							   comm->dev_id,
							   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITE,
							   NCCL_OFI_PROFILE_EVENT_END,
							   &params);
	}

	/* Raw inflight counters. */
	if (OFI_LIKELY(res == 0)) {
		if (OFI_LIKELY(inflight_bytes_array != nullptr)) {
			inflight_bytes_array[global_rail_id].fetch_add(msg_size,
								       std::memory_order_relaxed);
		}
		if (OFI_LIKELY(inflight_request_array != nullptr)) {
			inflight_request_array[global_rail_id].fetch_add(1,
									 std::memory_order_relaxed);
		}
	}
}

static inline size_t get_segment_msg_size(rdma_send_req *request, uint16_t rail_id)
{
	/* Get the segment size from scheduler by rail id. */
	size_t msg_size = 0;
	for (size_t i = 0; i < request->schedule->num_xfer_infos; i++) {
		if (request->schedule->rail_xfer_infos[i].rail_id == rail_id) {
			msg_size = request->schedule->rail_xfer_infos[i].msg_size;
			break;
		}
	}
	return msg_size;
}

void nccl_ofi_prof_record_fi_write_complete(uint16_t rail_id, rdma_send_req *request)
{
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;
	size_t msg_size = get_segment_msg_size(request, rail_id);
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr)) {
		nccl_net_ofi_rdma_send_comm *comm = request->get_send_comm();

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.fi_write_complete_params, comm, request);
		params.fi_write_complete_params.msg_size = msg_size;
		params.fi_write_complete_params.rail_id = rail_id;
		params.fi_write_complete_params.global_rail_id = global_rail_id;
		params.fi_write_complete_params.request_start_time =
			request->fi_write_start_time[rail_id];

		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITE,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
						   &params);

		request->fi_write_start_time[rail_id] = 0;
	}

	/* Raw inflight counters. */
	if (OFI_LIKELY(inflight_bytes_array != nullptr)) {
		inflight_bytes_array[global_rail_id].fetch_sub(msg_size, std::memory_order_relaxed);
	}
	if (OFI_LIKELY(inflight_request_array != nullptr)) {
		inflight_request_array[global_rail_id].fetch_sub(1, std::memory_order_relaxed);
	}
}

void nccl_ofi_prof_record_fi_writedata_start(nccl_net_ofi_rdma_send_comm *comm,
					     uint16_t rail_id,
					     size_t msg_size)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr)) {
		uint32_t global_rail_id = comm->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		params.fi_writedata_start_params.global_rail_id = global_rail_id;
		params.fi_writedata_start_params.msg_size = msg_size;

		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITEDATA,
						   NCCL_OFI_PROFILE_EVENT_START,
						   &params);
	}
}

void nccl_ofi_prof_record_fi_writedata_end(nccl_net_ofi_rdma_send_comm *comm,
					   uint16_t rail_id,
					   size_t msg_size,
					   int res,
					   rdma_send_req *request)
{
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr)) {
		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.fi_writedata_end_params, comm, request);
		params.fi_writedata_end_params.msg_size = msg_size;
		params.fi_writedata_end_params.rail_id = rail_id;
		params.fi_writedata_end_params.global_rail_id = global_rail_id;
		params.fi_writedata_end_params.res = res;

		request->fi_write_start_time[rail_id] = nccl_ofi_profiler_v1->record_event(
			comm->nccl_comm_id,
			comm->dev_id,
			NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITEDATA,
			NCCL_OFI_PROFILE_EVENT_END,
			&params);
	}

	/* Raw inflight counters. */
	if (OFI_LIKELY(res == 0)) {
		if (OFI_LIKELY(inflight_bytes_array != nullptr)) {
			inflight_bytes_array[global_rail_id].fetch_add(msg_size,
								       std::memory_order_relaxed);
		}
		if (OFI_LIKELY(inflight_request_array != nullptr)) {
			inflight_request_array[global_rail_id].fetch_add(1,
									 std::memory_order_relaxed);
		}
	}
}

void nccl_ofi_prof_record_fi_writedata_complete(uint16_t rail_id, rdma_send_req *request)
{
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;
	size_t msg_size = get_segment_msg_size(request, rail_id);
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr)) {
		nccl_net_ofi_rdma_send_comm *comm = request->get_send_comm();

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.fi_writedata_complete_params, comm, request);
		params.fi_writedata_complete_params.msg_size = msg_size;
		params.fi_writedata_complete_params.rail_id = rail_id;
		params.fi_writedata_complete_params.global_rail_id = global_rail_id;
		params.fi_writedata_complete_params.request_start_time =
			request->fi_write_start_time[rail_id];

		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITEDATA,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
						   &params);

		request->fi_write_start_time[rail_id] = 0;
	}

	/* Raw inflight counters. */
	if (OFI_LIKELY(inflight_bytes_array != nullptr)) {
		inflight_bytes_array[global_rail_id].fetch_sub(msg_size, std::memory_order_relaxed);
	}
	if (OFI_LIKELY(inflight_request_array != nullptr)) {
		inflight_request_array[global_rail_id].fetch_sub(1, std::memory_order_relaxed);
	}
}

void nccl_ofi_prof_record_fi_sendmsg_start(nccl_net_ofi_rdma_send_comm *comm,
					   uint16_t rail_id,
					   size_t msg_size)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {
		uint32_t global_rail_id = comm->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		params.fi_sendmsg_start_params.global_rail_id = global_rail_id;
		params.fi_sendmsg_start_params.msg_size = msg_size;

		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_SENDMSG,
						   NCCL_OFI_PROFILE_EVENT_START,
						   &params);
	}
}

void nccl_ofi_prof_record_fi_sendmsg_end(nccl_net_ofi_rdma_send_comm *comm,
					 uint16_t rail_id,
					 size_t msg_size,
					 int res,
					 rdma_send_req *request)
{
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {
		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		params.fi_sendmsg_end_params.msg_size = msg_size;
		params.fi_sendmsg_end_params.remote_rank = comm->remote_rank;
		params.fi_sendmsg_end_params.global_rail_id = global_rail_id;
		params.fi_sendmsg_end_params.res = res;

		request->fi_write_start_time[rail_id] =
			nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
							   comm->dev_id,
							   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_SENDMSG,
							   NCCL_OFI_PROFILE_EVENT_END,
							   &params);
	}

	/* Raw inflight counters. */
	if (OFI_LIKELY(res == 0)) {
		if (OFI_LIKELY(inflight_bytes_array != nullptr)) {
			inflight_bytes_array[global_rail_id].fetch_add(msg_size,
								       std::memory_order_relaxed);
		}
		if (OFI_LIKELY(inflight_request_array != nullptr)) {
			inflight_request_array[global_rail_id].fetch_add(1,
									 std::memory_order_relaxed);
		}
	}
}

void nccl_ofi_prof_record_fi_writemsg_start(rdma_recv_req *request,
					    uint16_t rail_id,
					    size_t msg_size)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_CTRL)) {
		nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();
		uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		params.fi_writemsg_start_params.global_rail_id = global_rail_id;
		params.fi_writemsg_start_params.msg_size = msg_size;

		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITEMSG,
						   NCCL_OFI_PROFILE_EVENT_START,
						   &params);
	}
}

void nccl_ofi_prof_record_fi_writemsg_end(rdma_recv_req *request, uint16_t rail_id, int res)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_CTRL)) {
		nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();
		uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		params.fi_writemsg_end_params.remote_rank = comm->remote_rank;
		params.fi_writemsg_end_params.global_rail_id = global_rail_id;
		params.fi_writemsg_end_params.res = res;

		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITEMSG,
						   NCCL_OFI_PROFILE_EVENT_END,
						   &params);
	}
}

void nccl_ofi_prof_record_eager_send_start(int dev_id,
					   uint16_t rail_id,
					   size_t msg_size,
					   nccl_net_ofi_comm *comm,
					   uint16_t msg_seq_num,
					   rdma_send_req *request)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {
		nccl_net_ofi_rdma_send_comm *s_comm = (nccl_net_ofi_rdma_send_comm *)comm;
		uint32_t global_rail_id = s_comm->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.eager_send_start_params, s_comm, request);
		params.eager_send_start_params.msg_size = msg_size;
		params.eager_send_start_params.rail_id = rail_id;
		params.eager_send_start_params.global_rail_id = global_rail_id;
		params.eager_send_start_params.eager_seq = request->eager_seq;
		params.eager_send_start_params.tag = request->tag;

		request->eager_start_time =
			nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
							   comm->dev_id,
							   NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_SEND,
							   NCCL_OFI_PROFILE_EVENT_ASYNC_START,
							   &params);
	}
}

void nccl_ofi_prof_record_eager_send_complete(int dev_id,
					      uint16_t rail_id,
					      nccl_net_ofi_comm *comm,
					      uint16_t msg_seq_num,
					      rdma_send_req *request)
{
	assert(request->eager);
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;
	size_t msg_size = get_segment_msg_size(request, rail_id);
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {
		nccl_net_ofi_rdma_send_comm *s_comm = (nccl_net_ofi_rdma_send_comm *)comm;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.eager_send_complete_params, s_comm, request);
		params.eager_send_complete_params.msg_size = msg_size;
		params.eager_send_complete_params.rail_id = rail_id;
		params.eager_send_complete_params.global_rail_id = global_rail_id;
		params.eager_send_complete_params.eager_seq = request->eager_seq;
		params.eager_send_complete_params.tag = request->tag;
		params.eager_send_complete_params.request_start_time = request->eager_start_time;
		params.eager_send_complete_params.fi_sendmsg_start_time =
			request->fi_write_start_time[rail_id];

		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_SEND,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
						   &params);

		request->eager_start_time = 0;
		request->fi_write_start_time[rail_id] = 0;
	}

	/* Raw inflight counters. */
	if (OFI_LIKELY(inflight_bytes_array != nullptr)) {
		inflight_bytes_array[global_rail_id].fetch_sub(msg_size, std::memory_order_relaxed);
	}
	if (OFI_LIKELY(inflight_request_array != nullptr)) {
		inflight_request_array[global_rail_id].fetch_sub(1, std::memory_order_relaxed);
	}
}

void nccl_ofi_prof_record_eager_recv(nccl_ofi_recv_eager_entry *eager_entry,
				     int dev_id,
				     uint16_t rail_id,
				     nccl_net_ofi_rdma_recv_comm *comm,
				     uint16_t msg_seq_num,
				     int32_t tag)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {
		uint32_t global_rail_id = comm->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(
			&params, &params.eager_recv_params, comm, eager_entry->rx_buff_req);
		params.eager_recv_params.msg_seq_num = msg_seq_num;
		params.eager_recv_params.msg_size = 0;
		params.eager_recv_params.rail_id = rail_id;
		params.eager_recv_params.global_rail_id = global_rail_id;
		params.eager_recv_params.eager_seq = eager_entry->eager_seq;
		params.eager_recv_params.tag = tag;

		eager_entry->eager_recv_time =
			nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
							   comm->dev_id,
							   NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_RECV,
							   NCCL_OFI_PROFILE_EVENT_ASYNC_START,
							   &params);
	}
}

void nccl_ofi_prof_record_eager_recv_match(nccl_ofi_recv_eager_entry *eager_entry,
					   rdma_recv_req *recv_req)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {
		nccl_net_ofi_rdma_recv_comm *comm = recv_req->get_recv_comm();

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.eager_recv_match_params, comm, recv_req);
		params.eager_recv_match_params.msg_seq_num = eager_entry->msg_seq_num;
		params.eager_recv_match_params.msg_size = 0;
		params.eager_recv_match_params.rail_id = 0;
		params.eager_recv_match_params.global_rail_id = 0;
		params.eager_recv_match_params.eager_seq = eager_entry->eager_seq;
		params.eager_recv_match_params.tag = eager_entry->tag;
		params.eager_recv_match_params.request_start_time = eager_entry->eager_recv_time;

		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_RECV,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
						   &params);
	}
}

void nccl_ofi_prof_record_eager_copy_start(rdma_eager_copy_req *request,
					   uint16_t rail_id,
					   size_t msg_size,
					   int sub_recv_idx)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {
		nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();
		uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.eager_copy_start_params, comm, request);
		params.eager_copy_start_params.msg_seq_num =
			request->eager_rx_buff_req->msg_seq_num;
		params.eager_copy_start_params.msg_size = msg_size;
		params.eager_copy_start_params.rail_id = rail_id;
		params.eager_copy_start_params.global_rail_id = global_rail_id;
		params.eager_copy_start_params.sub_recv_idx = sub_recv_idx;

		request->req_start_time =
			nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
							   comm->dev_id,
							   NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_COPY,
							   NCCL_OFI_PROFILE_EVENT_ASYNC_START,
							   &params);
	}
}

void nccl_ofi_prof_record_eager_copy_end(rdma_eager_copy_req *request,
					 uint16_t rail_id,
					 size_t msg_size)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_EAGER)) {
		nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();
		uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.eager_copy_end_params, comm, request);
		params.eager_copy_end_params.msg_seq_num = request->eager_rx_buff_req->msg_seq_num;
		params.eager_copy_end_params.msg_size = msg_size;
		params.eager_copy_end_params.rail_id = rail_id;
		params.eager_copy_end_params.global_rail_id = global_rail_id;
		params.eager_copy_end_params.sub_recv_idx = request->sub_recv_idx;
		params.eager_copy_end_params.request_start_time = request->req_start_time;

		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_COPY,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
						   &params);

		request->req_start_time = 0;
	}
}

void nccl_ofi_prof_record_recv(nccl_net_ofi_rdma_recv_comm *comm,
			       size_t msg_size,
			       rdma_recv_req *request,
			       nccl_net_ofi_req **base_req,
			       int num_recvs)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_RECV)) {
		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.recv_params, comm, request);
		params.recv_params.nccl_req = (void **)base_req;
		params.recv_params.num_recvs = num_recvs;
		params.recv_params.msg_size = msg_size;

		request->req_start_time =
			nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
							   comm->dev_id,
							   NCCL_OFI_PROFILE_EVENT_PLUGIN_RECV,
							   NCCL_OFI_PROFILE_EVENT_ASYNC_START,
							   &params);
	}
}

void nccl_ofi_prof_record_recv_end(rdma_recv_req *request)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_RECV)) {
		nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		set_message_params(&params, &params.recv_end_params, comm, request);
		params.recv_end_params.msg_size = 0;
		params.recv_end_params.rail_id = 0;
		params.recv_end_params.global_rail_id = 0;
		params.recv_end_params.request_start_time = request->req_start_time;

		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_RECV,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
						   &params);

		request->req_start_time = 0;
	}
}

void nccl_ofi_prof_record_completions(int dev_id,
				      int req_type,
				      nccl_net_ofi_rdma_req *request,
				      void *ctx)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC)) {
		nccl_net_ofi_comm *comm = request->comm;
		uint64_t comm_id = (comm != nullptr) ? comm->nccl_comm_id : UINT64_MAX;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		params.completions_params.request = request;
		params.completions_params.ctx = ctx;
		params.completions_params.req_type = req_type;

		nccl_ofi_profiler_v1->record_event(comm_id,
						   request->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_COMPLETION,
						   NCCL_OFI_PROFILE_EVENT_INSTANT,
						   &params);
	}
}

void nccl_ofi_prof_record_flush(nccl_net_ofi_rdma_req *request, nccl_net_ofi_req **base_req)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC)) {
		nccl_net_ofi_comm *comm = request->comm;
		uint64_t comm_id = (comm != nullptr) ? comm->nccl_comm_id : UINT64_MAX;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		params.flush_params.request = request;
		params.flush_params.base_req = (void **)base_req;

		nccl_ofi_profiler_v1->record_event(comm_id,
						   request->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_FLUSH,
						   NCCL_OFI_PROFILE_EVENT_INSTANT,
						   &params);
	}
}

void nccl_ofi_prof_record_read(nccl_net_ofi_rdma_req *request, nccl_net_ofi_req **base_req)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC)) {
		nccl_net_ofi_comm *comm = request->comm;
		uint64_t comm_id = (comm != nullptr) ? comm->nccl_comm_id : UINT64_MAX;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		params.read_params.request = request;
		params.read_params.base_req = (void **)base_req;

		nccl_ofi_profiler_v1->record_event(comm_id,
						   request->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_READ,
						   NCCL_OFI_PROFILE_EVENT_INSTANT,
						   &params);
	}
}

void nccl_ofi_prof_record_write(nccl_net_ofi_rdma_req *request, nccl_net_ofi_req **base_req)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC)) {
		nccl_net_ofi_comm *comm = request->comm;
		uint64_t comm_id = (comm != nullptr) ? comm->nccl_comm_id : UINT64_MAX;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		params.write_params.request = request;
		params.write_params.base_req = (void **)base_req;

		nccl_ofi_profiler_v1->record_event(comm_id,
						   request->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_WRITE,
						   NCCL_OFI_PROFILE_EVENT_INSTANT,
						   &params);
	}
}

void nccl_ofi_prof_record_pending_insert(nccl_net_ofi_rdma_req *request)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC)) {
		nccl_net_ofi_comm *comm = request->comm;
		uint64_t comm_id = (comm != nullptr) ? comm->nccl_comm_id : UINT64_MAX;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		params.pending_op_params.request = request;

		nccl_ofi_profiler_v1->record_event(comm_id,
						   request->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_PENDING_INSERT,
						   NCCL_OFI_PROFILE_EVENT_INSTANT,
						   &params);
	}
}

void nccl_ofi_prof_record_pending_remove(nccl_net_ofi_rdma_req *request)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr &&
			 profiler_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_MISC)) {
		nccl_net_ofi_comm *comm = request->comm;
		uint64_t comm_id = (comm != nullptr) ? comm->nccl_comm_id : UINT64_MAX;

		alignas(64) struct nccl_ofi_profiler_params_v1_t params;
		params.pending_op_params.request = request;

		nccl_ofi_profiler_v1->record_event(comm_id,
						   request->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_PENDING_REMOVE,
						   NCCL_OFI_PROFILE_EVENT_INSTANT,
						   &params);
	}
}

void nccl_ofi_prof_set_comm_id(uint64_t comm_id, int dev_id)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr)) {
		nccl_ofi_profiler_v1->record_event(comm_id,
						   dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_SET_COMM_ID,
						   NCCL_OFI_PROFILE_EVENT_INSTANT,
						   nullptr);
	}
}

void nccl_ofi_prof_clear_comm_id(uint64_t comm_id, int dev_id)
{
	if (OFI_UNLIKELY(nccl_ofi_profiler_v1 != nullptr)) {
		nccl_ofi_profiler_v1->record_event(comm_id,
						   dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_CLEAR_COMM_ID,
						   NCCL_OFI_PROFILE_EVENT_INSTANT,
						   nullptr);
	}
}

bool nccl_ofi_prof_query_inflights(int dev_id,
				   uint16_t rail_id,
				   uint64_t *inflight_bytes,
				   uint64_t *inflight_count)
{
	if (OFI_UNLIKELY(inflight_bytes_array == nullptr || inflight_request_array == nullptr)) {
		/* data not available. */
		return false;
	}

	uint32_t global_rail_id = dev_id * rails_per_device + rail_id;
	*inflight_bytes = inflight_bytes_array[global_rail_id].load(std::memory_order_relaxed);
	*inflight_count = inflight_request_array[global_rail_id].load(std::memory_order_relaxed);
	return true;
}