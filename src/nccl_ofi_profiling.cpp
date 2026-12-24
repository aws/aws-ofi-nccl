/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include <config.h>

#if HAVE_PROFILING

#include <dlfcn.h>

#include <atomic>
#include <cinttypes>

#include "nccl_ofi_tracepoint.h"
#include "nccl_ofi_rdma.h"
#include "nccl_ofi_api.h"
#include "nccl_ofi_param.h"
#include "tracing_impl/nccl_ofi_profiling.h"

static void *profiler_lib = nullptr;
nccl_ofi_profiler_v1_t *nccl_ofi_profiler_v1 = nullptr;

/* Non-zero only while nccl_ofi_profiler_v1 is valid. Read by the inline gate. */
uint64_t nccl_ofi_prof_events = 0;

static uint32_t device_count = 0;
static uint32_t rails_per_device = 0;
static uint32_t local_rank = UINT32_MAX;

__thread nccl_ofi_prof_active_comm_t nccl_ofi_prof_active_comm = { UINT64_MAX, -1 };

static void nccl_ofi_prof_record_fi_write_complete(uint16_t rail_id, rdma_send_req *request);
static void nccl_ofi_prof_record_fi_writedata_complete(uint16_t rail_id, rdma_send_req *request);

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

	uint16_t count = device->num_rails;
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
		const char *prov_name = (info->fabric_attr && info->fabric_attr->prov_name)
						? info->fabric_attr->prov_name
						: "";
		on_device_rail_func(i, device_name.c_str(), prov_name);
	}
}

void nccl_ofi_prof_initialize()
{
	/* Currently supporting only RDMA protocol profiling. */
	if (ofi_nccl_protocol.get() != PROTOCOL::RDMA) {
		NCCL_OFI_INFO(NCCL_INIT, "Profiler supports only the RDMA protocol, disabled");
		return;
	}

	/* Check if env var OFI_NCCL_PROFILER_PLUGIN is defined */
	bool has_env = false;
	std::string ofi_profiler_plugin_str = ofi_nccl_profiler_plugin();
	if (ofi_profiler_plugin_str.empty()) {
		/* Default to libaws-ofi-nccl-profiler.so */
		ofi_profiler_plugin_str = "libaws-ofi-nccl-profiler.so";
		NCCL_OFI_INFO(
			NCCL_INIT,
			"OFI_NCCL_PROFILER_PLUGIN not defined, attempting to load aws-ofi-nccl "
			"profiler plugin by library %s",
			ofi_profiler_plugin_str.c_str());
	} else {
		has_env = true;
		NCCL_OFI_INFO(NCCL_INIT,
			      "Attempting to load aws-ofi-nccl profiler plugin by library name %s "
			      "from env var OFI_NCCL_PROFILER_PLUGIN",
			      ofi_profiler_plugin_str.c_str());
	}

	/* Try to load library */
	profiler_lib = dlopen(ofi_profiler_plugin_str.c_str(), RTLD_LOCAL | RTLD_NOW);
	if (profiler_lib == nullptr) {
		if (has_env) {
			NCCL_OFI_WARN("Failed to load profiler plugin from %s: %s",
				      ofi_profiler_plugin_str.c_str(),
				      dlerror());
		} else {
			NCCL_OFI_INFO(NCCL_INIT,
				      "Failed to load profiler plugin from %s: %s",
				      ofi_profiler_plugin_str.c_str(),
				      dlerror());
		}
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
			NCCL_OFI_WARN(
				"nccl_ofi_profiler_v1 not found in %s, profiling will be disabled",
				ofi_profiler_plugin_str.c_str());
		}
		dlclose(profiler_lib);
		profiler_lib = nullptr;
		return;
	}

	NCCL_OFI_INFO(NCCL_INIT,
		      "Starting aws-ofi-nccl profiler plugin %s from library: %s",
		      profiler->name,
		      ofi_profiler_plugin_str.c_str());

	uint64_t events = 0;
	int res = profiler->init(device_count, rails_per_device, for_each_device_rail, &events);
	if (res != 0) {
		if (res == NCCL_OFI_PROFILER_ERR_RANK_DISABLED) {
			/* Note: save disabled rank id before closing profiler plugin library. */
			local_rank = profiler->get_local_rank();
			NCCL_OFI_INFO(NCCL_INIT,
				      "Current rank %d is disabled for profiling: %s",
				      local_rank,
				      profiler->name);
		} else {
			NCCL_OFI_WARN("aws-ofi-nccl profiler plugin %s failed to initialize (error "
				      "code: %d), profiling will be disabled",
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
	nccl_ofi_prof_events = events;
}

void nccl_ofi_prof_terminate()
{
	nccl_ofi_prof_events = 0;
	if (nccl_ofi_profiler_v1 != nullptr) {
		nccl_ofi_profiler_v1->term();
		nccl_ofi_profiler_v1 = nullptr;
	}
	if (profiler_lib != nullptr) {
		dlclose(profiler_lib);
		profiler_lib = nullptr;
	}
}

uint32_t nccl_ofi_prof_get_local_rank()
{
	return local_rank;
}

void nccl_ofi_prof_record_isend_start(uint64_t comm_id, int dev_id)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_ofi_profiler_v1->record_event(comm_id,
					   dev_id,
					   NCCL_OFI_PROFILE_EVENT_ISEND,
					   NCCL_OFI_PROFILE_EVENT_START,
					   nullptr);
}

void nccl_ofi_prof_record_isend_end(uint64_t comm_id, int dev_id)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_ofi_profiler_v1->record_event(
		comm_id, dev_id, NCCL_OFI_PROFILE_EVENT_ISEND, NCCL_OFI_PROFILE_EVENT_END, nullptr);
}

void nccl_ofi_prof_record_irecv_start(uint64_t comm_id, int dev_id)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_ofi_profiler_v1->record_event(comm_id,
					   dev_id,
					   NCCL_OFI_PROFILE_EVENT_IRECV,
					   NCCL_OFI_PROFILE_EVENT_START,
					   nullptr);
}

void nccl_ofi_prof_record_irecv_end(uint64_t comm_id, int dev_id)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_ofi_profiler_v1->record_event(
		comm_id, dev_id, NCCL_OFI_PROFILE_EVENT_IRECV, NCCL_OFI_PROFILE_EVENT_END, nullptr);
}

void nccl_ofi_prof_record_test_start(uint64_t comm_id, int dev_id)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_ofi_profiler_v1->record_event(comm_id,
					   dev_id,
					   NCCL_OFI_PROFILE_EVENT_TEST,
					   NCCL_OFI_PROFILE_EVENT_START,
					   nullptr);
}

void nccl_ofi_prof_record_test_end(uint64_t comm_id, int dev_id)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_ofi_profiler_v1->record_event(
		comm_id, dev_id, NCCL_OFI_PROFILE_EVENT_TEST, NCCL_OFI_PROFILE_EVENT_END, nullptr);
}

void nccl_ofi_prof_record_no_send_buf(nccl_net_ofi_rdma_send_comm *comm,
				      uint16_t msg_seq_num,
				      size_t size,
				      int tag)
{
	assert(nccl_ofi_profiler_v1 != nullptr);

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::no_send_buf_params_t &nsb = params.no_send_buf_params;
	nsb.comm = comm;
	nsb.request = nullptr;
	nsb.remote_addr = comm->data_rails[0].remote_addr;
	nsb.msg_size = size;
	nsb.msg_seq_num = msg_seq_num;
	nsb.rail_id = -1;
	nsb.global_rail_id = -1;
	nsb.remote_rank = comm->remote_rank;
	nsb.local_comm_id = static_cast<uint16_t>(comm->local_comm_id);
	nsb.remote_comm_id = static_cast<uint16_t>(comm->remote_comm_id);
	nsb.tag = tag;
	nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
					   comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_NO_SEND_BUF,
					   NCCL_OFI_PROFILE_EVENT_INSTANT,
					   &params);
}

static inline void
set_message_params(nccl_ofi_profile_params_v1_t::message_params_t *message_params,
		   nccl_net_ofi_rdma_send_comm *comm,
		   nccl_net_ofi_rdma_req *request)
{
	message_params->comm = comm;
	message_params->request = request;
	message_params->remote_rank = comm->remote_rank;
	message_params->remote_addr = comm->data_rails[0].remote_addr;
	message_params->msg_seq_num = request->msg_seq_num;
	message_params->local_comm_id = static_cast<uint16_t>(comm->local_comm_id);
	message_params->remote_comm_id = static_cast<uint16_t>(comm->remote_comm_id);
}

static inline void
set_message_params(nccl_ofi_profile_params_v1_t::message_params_t *message_params,
		   nccl_net_ofi_rdma_recv_comm *comm,
		   nccl_net_ofi_rdma_req *request)
{
	message_params->comm = comm;
	message_params->request = request;
	message_params->remote_rank = comm->remote_rank;
	message_params->remote_addr = comm->data_rails[0].remote_addr;
	message_params->msg_seq_num = request->msg_seq_num;
	message_params->local_comm_id = static_cast<uint16_t>(comm->local_comm_id);
	message_params->remote_comm_id = static_cast<uint16_t>(comm->remote_comm_id);
}

/* Memory type of a registered buffer, NONE for zero-length buffers. */
static inline uint8_t get_mem_type(const nccl_net_ofi_rdma_mr_handle_t *mr_handle, size_t len)
{
	if (len == 0) {
		return NCCL_OFI_PROFILE_MEM_TYPE_NONE;
	}
	if (mr_handle == nullptr) {
		return NCCL_OFI_PROFILE_MEM_TYPE_UNKNOWN;
	}
	return mr_handle->prof_mem_type;
}

/* Memory type of the (eager) rx bounce buffer holding len bytes of payload. */
static inline uint8_t get_rx_buff_mem_type(nccl_net_ofi_rdma_req *rx_buff_req, size_t len)
{
	if (len == 0) {
		return NCCL_OFI_PROFILE_MEM_TYPE_NONE;
	}
	return get_mem_type(nccl_ofi_prof_get_rx_buff_mr_handle(rx_buff_req), len);
}

void nccl_ofi_prof_record_send(size_t msg_size,
			       nccl_net_ofi_rdma_send_comm *comm,
			       uint16_t msg_seq_num,
			       rdma_send_req *request,
			       nccl_net_ofi_req **nccl_req,
			       int tag,
			       uint8_t recv_idx)
{
	assert(nccl_ofi_profiler_v1 != nullptr);

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::send_params_t &send_params = params.send_params;
	set_message_params(&send_params, comm, request);

	send_params.msg_size = msg_size;
	send_params.rail_id = -1;
	send_params.global_rail_id = -1;
	send_params.nccl_req = (void **)nccl_req;
	send_params.tag = tag;
	send_params.recv_idx = request->eager ? 0 : recv_idx;
	send_params.eager = request->eager;
	send_params.mem_type = get_mem_type(request->buff_mr_handle, msg_size);
	request->req_start_time =
		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_SEND,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_START,
						   &params);
	request->send_size = msg_size;
}

void nccl_ofi_prof_record_send_end(rdma_send_req *request)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_rdma_send_comm *send_comm = request->get_send_comm();

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::send_end_params_t &send_end_params = params.send_end_params;
	set_message_params(&send_end_params, send_comm, request);

	send_end_params.msg_size = request->send_size;
	send_end_params.rail_id = -1;
	send_end_params.global_rail_id = -1;
	send_end_params.nccl_req = nullptr;
	send_end_params.tag = -1;
	send_end_params.recv_idx = request->eager ? 0 : request->recv_idx;
	send_end_params.eager = request->eager;
	send_end_params.mem_type = get_mem_type(request->buff_mr_handle, request->send_size);
	send_end_params.request_start_time = request->req_start_time;

	bool has_segment_data = true;
	if (OFI_LIKELY(nccl_ofi_prof_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_SEGMENT)) {
		send_end_params.first_segment_complete_time = request->first_seg_complete_time;
		send_end_params.last_segment_complete_time = request->last_seg_complete_time;
	} else {
		send_end_params.first_segment_complete_time = 0;
		send_end_params.last_segment_complete_time = 0;
		has_segment_data = false;
	}

	nccl_ofi_profiler_v1->record_event(send_comm->nccl_comm_id,
					   send_comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_SEND,
					   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
					   &params);

	if (OFI_LIKELY(has_segment_data)) {
		request->first_seg_complete_time = 0;
		request->last_seg_complete_time = 0;
	}
}

void nccl_ofi_prof_record_control_request_start(rdma_recv_req *request, uint16_t rail_id)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::control_params_t &control_params = params.control_params;
	set_message_params(&control_params, comm, request);
	control_params.msg_size = request->size;
	control_params.rail_id = rail_id;
	control_params.global_rail_id = global_rail_id;

	request->ctrl_req_start_time =
		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_CTRL_SEND,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_START,
						   &params);
}

void nccl_ofi_prof_record_control_request_complete(rdma_recv_req *request, uint16_t rail_id)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::control_params_t &control_params = params.control_params;
	set_message_params(&control_params, comm, request);
	control_params.msg_size = request->size;
	control_params.rail_id = rail_id;
	control_params.global_rail_id = global_rail_id;
	control_params.request_start_time = request->ctrl_req_start_time;

	nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
					   comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_CTRL_SEND,
					   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
					   &params);

	request->ctrl_req_start_time = 0;
}

void nccl_ofi_prof_record_send_write_segment_start(rdma_send_req *request,
						   uint16_t rail_id,
						   size_t msg_size)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_rdma_send_comm *comm = request->get_send_comm();
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::write_segment_params_t &write_segment_params =
		params.write_segment_params;
	set_message_params(&write_segment_params, comm, request);
	write_segment_params.msg_size = msg_size;
	write_segment_params.rail_id = rail_id;
	write_segment_params.global_rail_id = global_rail_id;

	request->seg_start_time[rail_id] =
		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_SEGMENT_SEND,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_START,
						   &params);
}

void nccl_ofi_prof_record_send_write_segment_complete(rdma_send_req *request, uint16_t rail_id)
{
	/* First record completion of fi_writeXXX lower-level calls (unconditional). */
	assert(nccl_ofi_profiler_v1 != nullptr);
	if (OFI_LIKELY(nccl_ofi_prof_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_CORE)) {
		if (request->no_target_completion) {
			nccl_ofi_prof_record_fi_write_complete(rail_id, request);
		} else {
			nccl_ofi_prof_record_fi_writedata_complete(rail_id, request);
		}
	}

	if (OFI_UNLIKELY(nccl_ofi_prof_events & NCCL_OFI_PROFILE_EVENT_CATEGORY_SEGMENT)) {
		nccl_net_ofi_rdma_send_comm *comm = request->get_send_comm();
		uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

		alignas(64) struct nccl_ofi_profile_params_v1_t params;
		nccl_ofi_profile_params_v1_t::write_segment_params_t &write_segment_params =
			params.write_segment_params;
		set_message_params(&write_segment_params, comm, request);
		write_segment_params.msg_size = 0;
		write_segment_params.rail_id = rail_id;
		write_segment_params.global_rail_id = global_rail_id;
		write_segment_params.request_start_time = request->seg_start_time[rail_id];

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
	assert(nccl_ofi_profiler_v1 != nullptr);
	rdma_recv_req *request = static_cast<rdma_recv_req *>(req);
	nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::recv_segment_params_t &recv_segment_params =
		params.recv_segment_params;
	set_message_params(&recv_segment_params, comm, request);
	recv_segment_params.msg_size = msg_size;
	recv_segment_params.rail_id = rail_id;
	recv_segment_params.global_rail_id = global_rail_id;
	recv_segment_params.recv_idx = recv_idx;

	nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
					   comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_SEGMENT_RECV,
					   NCCL_OFI_PROFILE_EVENT_INSTANT,
					   &params);
}

void nccl_ofi_prof_record_fi_write_start(nccl_net_ofi_rdma_send_comm *comm,
					 uint16_t rail_id,
					 size_t msg_size)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	uint32_t global_rail_id = comm->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	params.fi_write_start_params.global_rail_id = global_rail_id;
	params.fi_write_start_params.msg_size = msg_size;

	nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
					   comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITE,
					   NCCL_OFI_PROFILE_EVENT_START,
					   &params);
}

void nccl_ofi_prof_record_fi_write_end(nccl_net_ofi_rdma_send_comm *comm,
				       uint16_t rail_id,
				       size_t msg_size,
				       int res,
				       rdma_send_req *request)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::fi_end_params_t &fi_write_end_params =
		params.fi_write_end_params;
	set_message_params(&fi_write_end_params, comm, request);
	fi_write_end_params.msg_size = msg_size;
	fi_write_end_params.rail_id = rail_id;
	fi_write_end_params.global_rail_id = global_rail_id;
	fi_write_end_params.res = res;

	request->fi_write_start_time[rail_id] = nccl_ofi_profiler_v1->record_event(
		comm->nccl_comm_id,
		comm->dev_id,
		NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITE,
		NCCL_OFI_PROFILE_EVENT_END | NCCL_OFI_PROFILE_EVENT_ASYNC_START,
		&params);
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
	assert(nccl_ofi_profiler_v1 != nullptr);
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;
	size_t msg_size = get_segment_msg_size(request, rail_id);
	nccl_net_ofi_rdma_send_comm *comm = request->get_send_comm();

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::fi_complete_params_t &fi_write_complete_params =
		params.fi_write_complete_params;
	set_message_params(&fi_write_complete_params, comm, request);
	fi_write_complete_params.msg_size = msg_size;
	fi_write_complete_params.rail_id = rail_id;
	fi_write_complete_params.global_rail_id = global_rail_id;
	fi_write_complete_params.request_start_time = request->fi_write_start_time[rail_id];

	nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
					   comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITE,
					   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
					   &params);

	request->fi_write_start_time[rail_id] = 0;
}

void nccl_ofi_prof_record_fi_writedata_start(nccl_net_ofi_rdma_send_comm *comm,
					     uint16_t rail_id,
					     size_t msg_size)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	uint32_t global_rail_id = comm->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	params.fi_writedata_start_params.global_rail_id = global_rail_id;
	params.fi_writedata_start_params.msg_size = msg_size;

	nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
					   comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITEDATA,
					   NCCL_OFI_PROFILE_EVENT_START,
					   &params);
}

void nccl_ofi_prof_record_fi_writedata_end(nccl_net_ofi_rdma_send_comm *comm,
					   uint16_t rail_id,
					   size_t msg_size,
					   int res,
					   rdma_send_req *request)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::fi_end_params_t &fi_writedata_end_params =
		params.fi_writedata_end_params;
	set_message_params(&fi_writedata_end_params, comm, request);
	fi_writedata_end_params.msg_size = msg_size;
	fi_writedata_end_params.rail_id = rail_id;
	fi_writedata_end_params.global_rail_id = global_rail_id;
	fi_writedata_end_params.res = res;

	request->fi_write_start_time[rail_id] = nccl_ofi_profiler_v1->record_event(
		comm->nccl_comm_id,
		comm->dev_id,
		NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITEDATA,
		NCCL_OFI_PROFILE_EVENT_END | NCCL_OFI_PROFILE_EVENT_ASYNC_START,
		&params);
}

void nccl_ofi_prof_record_fi_writedata_complete(uint16_t rail_id, rdma_send_req *request)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;
	size_t msg_size = get_segment_msg_size(request, rail_id);
	nccl_net_ofi_rdma_send_comm *comm = request->get_send_comm();

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::fi_complete_params_t &fi_writedata_complete_params =
		params.fi_writedata_complete_params;
	set_message_params(&fi_writedata_complete_params, comm, request);
	fi_writedata_complete_params.msg_size = msg_size;
	fi_writedata_complete_params.rail_id = rail_id;
	fi_writedata_complete_params.global_rail_id = global_rail_id;
	fi_writedata_complete_params.request_start_time = request->fi_write_start_time[rail_id];

	nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
					   comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITEDATA,
					   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
					   &params);

	request->fi_write_start_time[rail_id] = 0;
}

void nccl_ofi_prof_record_fi_sendmsg_start(nccl_net_ofi_rdma_send_comm *comm,
					   uint16_t rail_id,
					   size_t msg_size)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	uint32_t global_rail_id = comm->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	params.fi_sendmsg_start_params.global_rail_id = global_rail_id;
	params.fi_sendmsg_start_params.msg_size = msg_size;

	nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
					   comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_SENDMSG,
					   NCCL_OFI_PROFILE_EVENT_START,
					   &params);
}

void nccl_ofi_prof_record_fi_sendmsg_end(nccl_net_ofi_rdma_send_comm *comm,
					 uint16_t rail_id,
					 size_t msg_size,
					 int res,
					 rdma_send_req *request)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	params.fi_sendmsg_end_params.msg_size = msg_size;
	params.fi_sendmsg_end_params.remote_rank = comm->remote_rank;
	params.fi_sendmsg_end_params.global_rail_id = global_rail_id;
	params.fi_sendmsg_end_params.res = res;

	request->fi_write_start_time[rail_id] = nccl_ofi_profiler_v1->record_event(
		comm->nccl_comm_id,
		comm->dev_id,
		NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_SENDMSG,
		/* NOTE: no complete event/phase for fi_sendmsg */
		NCCL_OFI_PROFILE_EVENT_END,
		&params);
}

void nccl_ofi_prof_record_fi_writemsg_start(rdma_recv_req *request,
					    uint16_t rail_id,
					    size_t msg_size)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	params.fi_writemsg_start_params.global_rail_id = global_rail_id;
	params.fi_writemsg_start_params.msg_size = msg_size;

	nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
					   comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITEMSG,
					   NCCL_OFI_PROFILE_EVENT_START,
					   &params);
}

void nccl_ofi_prof_record_fi_writemsg_end(rdma_recv_req *request, uint16_t rail_id, int res)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	params.fi_writemsg_end_params.remote_rank = comm->remote_rank;
	params.fi_writemsg_end_params.global_rail_id = global_rail_id;
	params.fi_writemsg_end_params.res = res;

	nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
					   comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_FI_WRITEMSG,
					   NCCL_OFI_PROFILE_EVENT_END,
					   &params);
}

void nccl_ofi_prof_record_eager_send_start(int dev_id,
					   uint16_t rail_id,
					   size_t msg_size,
					   nccl_net_ofi_comm *comm,
					   uint16_t msg_seq_num,
					   rdma_send_req *request)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_rdma_send_comm *s_comm = (nccl_net_ofi_rdma_send_comm *)comm;
	uint32_t global_rail_id = s_comm->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::eager_params_t &eager_send_start_params =
		params.eager_send_start_params;
	set_message_params(&eager_send_start_params, s_comm, request);
	eager_send_start_params.msg_size = msg_size;
	eager_send_start_params.rail_id = rail_id;
	eager_send_start_params.global_rail_id = global_rail_id;
	eager_send_start_params.eager_seq = request->eager_seq;
	eager_send_start_params.tag = request->tag;
	eager_send_start_params.mem_type = get_mem_type(request->buff_mr_handle, msg_size);

	request->eager_start_time =
		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_SEND,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_START,
						   &params);
}

void nccl_ofi_prof_record_eager_send_complete(int dev_id,
					      uint16_t rail_id,
					      nccl_net_ofi_comm *comm,
					      uint16_t msg_seq_num,
					      rdma_send_req *request)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	assert(request->eager);

	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;
	size_t msg_size = get_segment_msg_size(request, rail_id);
	nccl_net_ofi_rdma_send_comm *s_comm = (nccl_net_ofi_rdma_send_comm *)comm;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::eager_complete_params_t &eager_send_complete_params =
		params.eager_send_complete_params;
	set_message_params(&eager_send_complete_params, s_comm, request);
	eager_send_complete_params.msg_size = msg_size;
	eager_send_complete_params.rail_id = rail_id;
	eager_send_complete_params.global_rail_id = global_rail_id;
	eager_send_complete_params.eager_seq = request->eager_seq;
	eager_send_complete_params.tag = request->tag;
	eager_send_complete_params.mem_type = get_mem_type(request->buff_mr_handle, msg_size);
	eager_send_complete_params.request_start_time = request->eager_start_time;
	eager_send_complete_params.fi_sendmsg_start_time = request->fi_write_start_time[rail_id];

	nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
					   comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_SEND,
					   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
					   &params);

	request->eager_start_time = 0;
	request->fi_write_start_time[rail_id] = 0;
}

void nccl_ofi_prof_record_eager_recv(nccl_ofi_recv_eager_entry *eager_entry,
				     int dev_id,
				     uint16_t rail_id,
				     nccl_net_ofi_rdma_recv_comm *comm,
				     uint16_t msg_seq_num,
				     int32_t tag)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	uint32_t global_rail_id = comm->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::eager_params_t &eager_recv_params = params.eager_recv_params;
	set_message_params(&eager_recv_params, comm, eager_entry->rx_buff_req);
	eager_recv_params.msg_seq_num = msg_seq_num;
	eager_recv_params.msg_size = 0;
	eager_recv_params.rail_id = rail_id;
	eager_recv_params.global_rail_id = global_rail_id;
	eager_recv_params.eager_seq = eager_entry->eager_seq;
	eager_recv_params.tag = tag;
	eager_recv_params.mem_type =
		get_rx_buff_mem_type(eager_entry->rx_buff_req, eager_entry->recv_len);

	eager_entry->eager_recv_time =
		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_RECV,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_START,
						   &params);
}

void nccl_ofi_prof_record_eager_recv_match(nccl_ofi_recv_eager_entry *eager_entry,
					   rdma_recv_req *recv_req)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_rdma_recv_comm *comm = recv_req->get_recv_comm();

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::eager_complete_params_t &eager_recv_match_params =
		params.eager_recv_match_params;
	set_message_params(&eager_recv_match_params, comm, recv_req);
	eager_recv_match_params.msg_seq_num = eager_entry->msg_seq_num;
	eager_recv_match_params.msg_size = 0;
	eager_recv_match_params.rail_id = -1;
	eager_recv_match_params.global_rail_id = -1;
	eager_recv_match_params.eager_seq = eager_entry->eager_seq;
	eager_recv_match_params.tag = eager_entry->tag;
	eager_recv_match_params.mem_type =
		get_rx_buff_mem_type(eager_entry->rx_buff_req, eager_entry->recv_len);
	eager_recv_match_params.request_start_time = eager_entry->eager_recv_time;

	nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
					   comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_RECV,
					   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
					   &params);
}

/* Memory types of the eager copy source (bounce buffer) and destination (sub-receive buffer). */
static inline void set_eager_copy_mem_types(rdma_eager_copy_req *request,
					    size_t msg_size,
					    uint8_t *src_mem_type,
					    uint8_t *dst_mem_type)
{
	*src_mem_type = get_rx_buff_mem_type(request->eager_rx_buff_req, msg_size);

	auto *recv_req = static_cast<rdma_recv_req *>(request->recv_req);
	if (recv_req == nullptr) {
		*dst_mem_type = (msg_size == 0) ? NCCL_OFI_PROFILE_MEM_TYPE_NONE
						: NCCL_OFI_PROFILE_MEM_TYPE_UNKNOWN;
		return;
	}
	const rdma_req_recv_sub_t &sub = recv_req->recvs[request->sub_recv_idx];
	*dst_mem_type = get_mem_type(sub.dest_mr_handle, sub.dst_len);
}

void nccl_ofi_prof_record_eager_copy_start(rdma_eager_copy_req *request,
					   uint16_t rail_id,
					   size_t msg_size,
					   int sub_recv_idx)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::eager_copy_start_params_t &eager_copy_start_params =
		params.eager_copy_start_params;
	set_message_params(&eager_copy_start_params, comm, request);
	eager_copy_start_params.msg_seq_num = request->eager_rx_buff_req->msg_seq_num;
	eager_copy_start_params.msg_size = msg_size;
	eager_copy_start_params.rail_id = rail_id;
	eager_copy_start_params.global_rail_id = global_rail_id;
	eager_copy_start_params.sub_recv_idx = sub_recv_idx;
	set_eager_copy_mem_types(request,
				 msg_size,
				 &eager_copy_start_params.src_mem_type,
				 &eager_copy_start_params.dst_mem_type);

	request->req_start_time =
		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_COPY,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_START,
						   &params);
}

void nccl_ofi_prof_record_eager_copy_end(rdma_eager_copy_req *request,
					 uint16_t rail_id,
					 size_t msg_size)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();
	uint32_t global_rail_id = request->dev_id * rails_per_device + rail_id;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::eager_copy_end_params_t &eager_copy_end_params =
		params.eager_copy_end_params;
	set_message_params(&eager_copy_end_params, comm, request);
	eager_copy_end_params.msg_seq_num = request->eager_rx_buff_req->msg_seq_num;
	eager_copy_end_params.msg_size = msg_size;
	eager_copy_end_params.rail_id = rail_id;
	eager_copy_end_params.global_rail_id = global_rail_id;
	eager_copy_end_params.sub_recv_idx = request->sub_recv_idx;
	set_eager_copy_mem_types(request,
				 msg_size,
				 &eager_copy_end_params.src_mem_type,
				 &eager_copy_end_params.dst_mem_type);
	eager_copy_end_params.request_start_time = request->req_start_time;

	nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
					   comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_EAGER_COPY,
					   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
					   &params);

	request->req_start_time = 0;
}

void nccl_ofi_prof_record_recv(nccl_net_ofi_rdma_recv_comm *comm,
			       size_t msg_size,
			       rdma_recv_req *request,
			       nccl_net_ofi_req **base_req,
			       int num_recvs)
{
	assert(nccl_ofi_profiler_v1 != nullptr);

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::recv_params_t &recv_params = params.recv_params;
	set_message_params(&recv_params, comm, request);
	recv_params.nccl_req = (void **)base_req;
	recv_params.num_recvs = num_recvs;
	recv_params.msg_size = msg_size;
	recv_params.rail_id = -1;
	recv_params.global_rail_id = -1;
	for (int i = 0; i < num_recvs && i < NCCL_OFI_PROFILE_MAX_RECVS; i++) {
		recv_params.mem_types[i] =
			get_mem_type(request->recvs[i].dest_mr_handle, request->recvs[i].dst_len);
	}

	request->req_start_time =
		nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
						   comm->dev_id,
						   NCCL_OFI_PROFILE_EVENT_PLUGIN_RECV,
						   NCCL_OFI_PROFILE_EVENT_ASYNC_START,
						   &params);
}

void nccl_ofi_prof_record_recv_end(rdma_recv_req *request)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_rdma_recv_comm *comm = request->get_recv_comm();

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	nccl_ofi_profile_params_v1_t::recv_end_params_t &recv_end_params = params.recv_end_params;
	set_message_params(&recv_end_params, comm, request);
	recv_end_params.msg_size = 0;
	recv_end_params.rail_id = -1;
	recv_end_params.global_rail_id = -1;
	recv_end_params.request_start_time = request->req_start_time;

	nccl_ofi_profiler_v1->record_event(comm->nccl_comm_id,
					   comm->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_RECV,
					   NCCL_OFI_PROFILE_EVENT_ASYNC_COMPLETE,
					   &params);

	request->req_start_time = 0;
}

void nccl_ofi_prof_record_completions(int dev_id,
				      int req_type,
				      nccl_net_ofi_rdma_req *request,
				      void *ctx)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_comm *comm = request->comm;
	uint64_t comm_id = (comm != nullptr) ? comm->nccl_comm_id : UINT64_MAX;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	params.completions_params.request = request;
	params.completions_params.ctx = ctx;
	params.completions_params.req_type = req_type;

	nccl_ofi_profiler_v1->record_event(comm_id,
					   request->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_COMPLETION,
					   NCCL_OFI_PROFILE_EVENT_INSTANT,
					   &params);
}

void nccl_ofi_prof_record_flush(nccl_net_ofi_rdma_req *request, nccl_net_ofi_req **base_req)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_comm *comm = request->comm;
	uint64_t comm_id = (comm != nullptr) ? comm->nccl_comm_id : UINT64_MAX;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	params.flush_params.request = request;
	params.flush_params.base_req = (void **)base_req;

	nccl_ofi_profiler_v1->record_event(comm_id,
					   request->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_FLUSH,
					   NCCL_OFI_PROFILE_EVENT_INSTANT,
					   &params);
}

void nccl_ofi_prof_record_read(nccl_net_ofi_rdma_req *request, nccl_net_ofi_req **base_req)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_comm *comm = request->comm;
	uint64_t comm_id = (comm != nullptr) ? comm->nccl_comm_id : UINT64_MAX;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	params.read_params.request = request;
	params.read_params.base_req = (void **)base_req;

	nccl_ofi_profiler_v1->record_event(comm_id,
					   request->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_READ,
					   NCCL_OFI_PROFILE_EVENT_INSTANT,
					   &params);
}

void nccl_ofi_prof_record_write(nccl_net_ofi_rdma_req *request, nccl_net_ofi_req **base_req)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_comm *comm = request->comm;
	uint64_t comm_id = (comm != nullptr) ? comm->nccl_comm_id : UINT64_MAX;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	params.write_params.request = request;
	params.write_params.base_req = (void **)base_req;

	nccl_ofi_profiler_v1->record_event(comm_id,
					   request->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_WRITE,
					   NCCL_OFI_PROFILE_EVENT_INSTANT,
					   &params);
}

void nccl_ofi_prof_record_pending_insert(nccl_net_ofi_rdma_req *request)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_comm *comm = request->comm;
	uint64_t comm_id = (comm != nullptr) ? comm->nccl_comm_id : UINT64_MAX;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	params.pending_op_params.request = request;

	nccl_ofi_profiler_v1->record_event(comm_id,
					   request->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_PENDING_INSERT,
					   NCCL_OFI_PROFILE_EVENT_INSTANT,
					   &params);
}

void nccl_ofi_prof_record_pending_remove(nccl_net_ofi_rdma_req *request)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_net_ofi_comm *comm = request->comm;
	uint64_t comm_id = (comm != nullptr) ? comm->nccl_comm_id : UINT64_MAX;

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	params.pending_op_params.request = request;

	nccl_ofi_profiler_v1->record_event(comm_id,
					   request->dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_PENDING_REMOVE,
					   NCCL_OFI_PROFILE_EVENT_INSTANT,
					   &params);
}

void nccl_ofi_prof_set_comm_id(uint64_t comm_id, int dev_id)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_ofi_profiler_v1->record_event(comm_id,
					   dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_SET_NCCL_COMM_ID,
					   NCCL_OFI_PROFILE_EVENT_INSTANT,
					   nullptr);
}

void nccl_ofi_prof_clear_comm_id(uint64_t comm_id, int dev_id)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	nccl_ofi_profiler_v1->record_event(comm_id,
					   dev_id,
					   NCCL_OFI_PROFILE_EVENT_PLUGIN_CLEAR_NCCL_COMM_ID,
					   NCCL_OFI_PROFILE_EVENT_INSTANT,
					   nullptr);
}

void nccl_ofi_prof_switch_comm_id(const nccl_ofi_prof_active_comm_t &to,
				  const nccl_ofi_prof_active_comm_t &from)
{
	nccl_ofi_prof_active_comm = to;
	if (to.comm_id == UINT64_MAX) {
		nccl_ofi_prof_clear_comm_id(from.comm_id, from.dev_id);
	} else {
		nccl_ofi_prof_set_comm_id(to.comm_id, to.dev_id);
	}
}

template <typename comm_t>
static void record_comm_event(comm_t *comm,
			      uint8_t is_send,
			      nccl_ofi_profile_event_t event,
			      nccl_ofi_profile_params_v1_t::comm_params_t &comm_params,
			      nccl_ofi_profile_params_v1_t &params)
{
	comm_params.comm = comm;
	comm_params.remote_rank = comm->remote_rank;
	comm_params.local_comm_id = static_cast<uint16_t>(comm->local_comm_id);
	comm_params.remote_comm_id = static_cast<uint16_t>(comm->remote_comm_id);
	comm_params.remote_dev_id = comm->remote_dev_id;
	comm_params.num_inflight_reqs = static_cast<uint32_t>(comm->num_inflight_reqs);
	comm_params.is_send = is_send;
	nccl_ofi_profiler_v1->record_event(
		comm->nccl_comm_id, comm->dev_id, event, NCCL_OFI_PROFILE_EVENT_INSTANT, &params);
}

void nccl_ofi_prof_record_comm_open(nccl_net_ofi_send_comm *comm)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	if (comm == nullptr) {
		return;
	}

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	/* NOTE: this cast is safe, profiling is enabled only for the RDMA protocol (see
	 * nccl_ofi_prof_initialize()). */
	record_comm_event(static_cast<nccl_net_ofi_rdma_send_comm *>(comm),
			  1,
			  NCCL_OFI_PROFILE_EVENT_PLUGIN_COMM_OPEN,
			  params.comm_open_params,
			  params);
}

void nccl_ofi_prof_record_comm_open(nccl_net_ofi_recv_comm *comm)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	if (comm == nullptr) {
		return;
	}

	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	/* NOTE: this cast is safe, profiling is enabled only for the RDMA protocol (see
	 * nccl_ofi_prof_initialize()). */
	record_comm_event(static_cast<nccl_net_ofi_rdma_recv_comm *>(comm),
			  0,
			  NCCL_OFI_PROFILE_EVENT_PLUGIN_COMM_OPEN,
			  params.comm_open_params,
			  params);
}

void nccl_ofi_prof_record_comm_close(nccl_net_ofi_rdma_send_comm *comm)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	record_comm_event(comm,
			  true,
			  NCCL_OFI_PROFILE_EVENT_PLUGIN_COMM_CLOSE,
			  params.comm_close_params,
			  params);
}

void nccl_ofi_prof_record_comm_close(nccl_net_ofi_rdma_recv_comm *comm)
{
	assert(nccl_ofi_profiler_v1 != nullptr);
	alignas(64) struct nccl_ofi_profile_params_v1_t params;
	record_comm_event(comm,
			  false,
			  NCCL_OFI_PROFILE_EVENT_PLUGIN_COMM_CLOSE,
			  params.comm_close_params,
			  params);
}

#endif /* HAVE_PROFILING */