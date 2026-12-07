/*
 * Copyright (c) 2023-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

#include <assert.h>
#include <inttypes.h>
#include <limits.h>
#include <mutex>
#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>

#include <nccl/net.h>
#include <rdma/fabric.h>

#include "nccl_ofi.h"
#include "nccl_ofi_api.h"
#if HAVE_CUDA
#include "nccl_ofi_cuda.h"
#elif HAVE_ROCM
#include "nccl_ofi_rocm.h"
#endif
#include "nccl_ofi_param.h"
#include "nccl_ofi_sendrecv.h"
#include "nccl_ofi_environ.h"
#include "nccl_ofi_freelist.h"
#include "nccl_ofi_ofiutils.h"
#include "nccl_ofi_platform.h"
#include "nccl_ofi_tracepoint.h"
#include "nccl_ofi_math.h"
#include "nccl_ofi_pthread.h"
#include "nccl_ofi_dmabuf.h"
#include "nccl_ofi_mr.h"


/**
 * Check if endpoint is active
 *
 * Caller is assumed to hold the ep lock
 */
#define CHECK_ENDPOINT_ACTIVE(endpoint, fn_name) \
	if (OFI_UNLIKELY(!endpoint->ep_active)) { \
		NCCL_OFI_WARN("Called " fn_name " on request with inactive endpoint"); \
		return -EINVAL; \
	} \

/* Indicates if provider supports FI_RMA */
bool support_fi_rma = false;

static_assert(sizeof(sendrecv_conn_msg) != sizeof(nccl_ofi_connection_info_t),
	      "Message formats are told apart by size");
static_assert(sizeof(sendrecv_conn_msg) <= UINT16_MAX);


/*
 * Connection messages
 */

void sendrecv_conn_msg_init(sendrecv_conn_msg *msg, sendrecv_mode mode, uint16_t num_rails,
			    uint32_t comm_id, uint64_t min_stripe_size)
{
	memset(msg, 0, sizeof(*msg));
	msg->magic = SENDRECV_CONN_MSG_MAGIC;
	msg->version = SENDRECV_CONN_MSG_VERSION;
	msg->length = static_cast<uint16_t>(sizeof(*msg));
	msg->mode = static_cast<uint16_t>(mode);
	msg->num_rails = num_rails;
	msg->comm_id = comm_id;
	msg->min_stripe_size = min_stripe_size;
}


int sendrecv_conn_msg_decode(const void *data, size_t size, bool is_response,
			     uint64_t local_min_stripe_size, sendrecv_conn_info *info)
{
	const char *kind = is_response ? "connect response" : "connect message";
	*info = sendrecv_conn_info();

	/* A legacy message begins with a raw endpoint address, so test the size first */
	if (size == sizeof(nccl_ofi_connection_info_t)) {
		nccl_ofi_connection_info_t legacy;
		memcpy(&legacy, data, sizeof(legacy));
		info->legacy = true;
		info->mode = sendrecv_mode::SINGLE_RAIL;
		info->num_rails = 1;
		info->comm_id = legacy.tag;
		memcpy(info->ep_names[0].addr, legacy.ep_name, MAX_EP_ADDR);
		info->ep_names[0].addr_len = std::min<uint64_t>(legacy.ep_namelen, MAX_EP_ADDR);
		return 0;
	}

	if (size < offsetof(sendrecv_conn_msg, mode)) {
		NCCL_OFI_WARN("Rejecting SENDRECV %s of %zu bytes: too short", kind, size);
		return -EPROTO;
	}

	sendrecv_conn_msg msg;
	memset(&msg, 0, sizeof(msg));
	memcpy(&msg, data, std::min(size, sizeof(msg)));

	if (msg.magic != SENDRECV_CONN_MSG_MAGIC) {
		NCCL_OFI_WARN("Rejecting SENDRECV %s: bad magic 0x%" PRIx32, kind, msg.magic);
		return -EPROTO;
	}
	if (msg.version != SENDRECV_CONN_MSG_VERSION) {
		NCCL_OFI_WARN("Rejecting SENDRECV %s: peer uses version %u, this plugin version %u",
			      kind, msg.version, SENDRECV_CONN_MSG_VERSION);
		return -EPROTO;
	}
	if (msg.length != size || size != sizeof(msg)) {
		NCCL_OFI_WARN("Rejecting SENDRECV %s: length field %u, received %zu, expected %zu",
			      kind, msg.length, size, sizeof(msg));
		return -EPROTO;
	}

	sendrecv_mode mode = static_cast<sendrecv_mode>(msg.mode);
	switch (mode) {
	case sendrecv_mode::SINGLE_RAIL:
	case sendrecv_mode::STRIPE:
		break;
	case sendrecv_mode::REJECT:
		if (is_response) {
			info->mode = mode;
			return 0;
		}
		[[fallthrough]];
	default:
		NCCL_OFI_WARN("Rejecting SENDRECV %s: unknown mode %u", kind, msg.mode);
		return -EPROTO;
	}

	if (msg.num_rails < 1 || msg.num_rails > SENDRECV_MAX_NUM_RAILS ||
	    (mode == sendrecv_mode::SINGLE_RAIL && msg.num_rails != 1)) {
		NCCL_OFI_WARN("Rejecting SENDRECV %s: %u rails in mode %u", kind, msg.num_rails,
			      msg.mode);
		return -EPROTO;
	}

	for (uint16_t rail = 0; rail < msg.num_rails; rail++) {
		if (msg.ep_names[rail].ep_name_len > MAX_EP_ADDR) {
			NCCL_OFI_WARN("Rejecting SENDRECV %s: endpoint name of %" PRIu64
				      " bytes on rail %u exceeds %d",
				      kind, msg.ep_names[rail].ep_name_len, rail, MAX_EP_ADDR);
			return -EPROTO;
		}
	}

	if (mode == sendrecv_mode::STRIPE && msg.min_stripe_size != local_min_stripe_size) {
		NCCL_OFI_WARN("Rejecting SENDRECV %s: peer minimum stripe size %" PRIu64
			      ", local %" PRIu64,
			      kind, msg.min_stripe_size, local_min_stripe_size);
		return -EPROTO;
	}

	info->mode = mode;
	info->num_rails = msg.num_rails;
	info->comm_id = msg.comm_id;
	info->min_stripe_size = msg.min_stripe_size;
	for (uint16_t rail = 0; rail < msg.num_rails; rail++) {
		memcpy(info->ep_names[rail].addr, msg.ep_names[rail].ep_name, MAX_EP_ADDR);
		info->ep_names[rail].addr_len = msg.ep_names[rail].ep_name_len;
	}
	return 0;
}


sendrecv_negotiated sendrecv_conn_negotiate(uint16_t local_num_rails,
					    const sendrecv_conn_info &request)
{
	if (request.legacy || request.mode != sendrecv_mode::STRIPE) {
		return {sendrecv_mode::SINGLE_RAIL, 1};
	}

	uint16_t num_rails = std::min(local_num_rails, request.num_rails);
	if (num_rails < 2) {
		return {sendrecv_mode::SINGLE_RAIL, 1};
	}
	return {sendrecv_mode::STRIPE, num_rails};
}


int sendrecv_conn_resp_check(bool legacy_request, uint16_t local_num_rails,
			     const sendrecv_conn_info &response)
{
	if (response.legacy != legacy_request) {
		NCCL_OFI_WARN("SENDRECV connect response format does not match the request");
		return -EPROTO;
	}
	if (response.mode == sendrecv_mode::REJECT) {
		NCCL_OFI_WARN("SENDRECV listener rejected the connection");
		return -ECONNREFUSED;
	}
	if (response.mode == sendrecv_mode::STRIPE &&
	    (response.num_rails < 2 || response.num_rails > local_num_rails)) {
		NCCL_OFI_WARN("SENDRECV connect response selects %u rails, local endpoint has %u",
			      response.num_rails, local_num_rails);
		return -EPROTO;
	}
	return 0;
}


std::vector<std::vector<int>> sendrecv_fusion_split_groups(
	const std::vector<std::vector<int>> &groups)
{
	std::vector<std::vector<int>> chunks;

	for (const auto &group : groups) {
		const size_t size = group.size();
		if (size < 2) {
			continue;
		}

		const size_t num_chunks = (size + SENDRECV_MAX_NUM_RAILS - 1) / SENDRECV_MAX_NUM_RAILS;
		size_t begin = 0;
		for (size_t i = 0; i < num_chunks; i++) {
			/* The first chunks take the remainder */
			size_t length = size / num_chunks + (i < size % num_chunks ? 1 : 0);
			if (length >= 2) {
				chunks.emplace_back(group.begin() + begin,
						    group.begin() + begin + length);
			}
			begin += length;
		}
	}

	return chunks;
}


std::string sendrecv_fusion_force_merge_value(const std::vector<std::vector<std::string>> &groups)
{
	std::string value;

	for (const auto &group : groups) {
		if (!value.empty()) {
			value += ';';
		}
		for (size_t i = 0; i < group.size(); i++) {
			if (i != 0) {
				value += ',';
			}
			value += group[i];
		}
	}

	return value;
}


bool sendrecv_vdevice_rail_supported(const struct fi_info *info, const char **reason)
{
	const uint64_t tag_format = info->ep_attr->mem_tag_format;
	const unsigned usable_bits =
		tag_format == 0 ? 0 : 64 - static_cast<unsigned>(__builtin_clzll(tag_format));

	if (usable_bits < SENDRECV_TAG_WIDTH) {
		*reason = "fewer tag bits than the STRIPE tag layout needs";
		return false;
	}
	if (info->domain_attr->cq_data_size < sizeof(uint64_t)) {
		*reason = "CQ data is smaller than 8 bytes";
		return false;
	}
	if ((info->tx_attr->msg_order & FI_ORDER_SAS) == 0 ||
	    (info->rx_attr->msg_order & FI_ORDER_SAS) == 0) {
		*reason = "no FI_ORDER_SAS ordering";
		return false;
	}
	return true;
}


int nccl_net_ofi_sendrecv_mr_handle_t::get_mr_key(uint64_t *mr_key_ptr)
{
	int ret = 0;

	uint64_t key = fi_mr_key(this->mr[0].get());
	if (OFI_UNLIKELY(key == FI_KEY_NOTAVAIL)) {
		ret = -ENOENT;
		NCCL_OFI_WARN("Error retrieving MR key, leaking key");
	} else {
		*mr_key_ptr = key;
	}

	return ret;
}


static void sendrecv_comm_mr_base_dereg(nccl_net_ofi_sendrecv_mr_handle_t *mr_handle,
				       nccl_ofi_idpool_t *key_pool,
				       nccl_net_ofi_domain_t *domain);


int nccl_net_ofi_sendrecv_device_t::get_properties(nccl_ofi_properties_t *props) const
{
	assert(this->plugin != nullptr);

	if (this->is_virtual()) {
		return this->get_virtual_properties(props);
	}

	size_t num_devices = this->plugin->get_num_physical_devices();
	int ret;
	const nccl_net_ofi_sendrecv_plugin_t *plugin_ptr = this->sendrecv_device_get_plugin();

	/* Validate libfabric NIC info */
	if (OFI_UNLIKELY(this->info == nullptr)) {
		NCCL_OFI_WARN("Error accessing libfabric NIC info. "
			      "info has not been set.");
		return -EINVAL;
	}

	ret = plugin_ptr->nccl_net_ofi_info_properties(this->info, this->dev_id, num_devices, props);
	if (ret == 0) {
		/* make sure max_communicators can safely be copied
		into an int */
		props->max_communicators = std::min(this->max_tag, static_cast<uint64_t>(INT_MAX));
	}

	/* Override max_group_receives in sendrecv to 1 */
	props->max_group_receives = 1;
	props->rma_supported = 0;
	props->max_write_inline_size = info->tx_attr->inject_size;

	/**
	 * TODO:
	 * The SENDRECV protocol currently does not correctly handle the truncated
	 * send case (send size > recv size) which NCCL may use when regIsGlobal=1.
	 * Remove this line once that is fixed.
	 */
	props->regIsGlobal = 0;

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


/* Combines the backing devices' properties; NCCL expects the vNIC to inherit the first NIC's identity */
int nccl_net_ofi_sendrecv_device_t::get_virtual_properties(nccl_ofi_properties_t *props) const
{
	std::string joined_name;

	memset(props, 0, sizeof(*props));

	for (uint16_t rail = 0; rail < num_rails; rail++) {
		nccl_ofi_properties_t member;
		nccl_net_ofi_device_t *device = plugin->get_device(backing_devs[rail]);
		if (OFI_UNLIKELY(device == nullptr)) {
			free(props->pci_path);
			props->pci_path = nullptr;
			return -EINVAL;
		}
		int ret = device->get_properties(&member);
		if (ret != 0) {
			free(props->pci_path);
			props->pci_path = nullptr;
			return ret;
		}

		if (rail != 0) {
			joined_name += '+';
		}
		joined_name += member.name != nullptr ? member.name : "";
		free(member.name);

		if (rail == 0) {
			*props = member;
			props->name = nullptr;
			continue;
		}

		free(member.pci_path);
		props->hmem_support = props->hmem_support && member.hmem_support;
		props->dmabuf_support = props->dmabuf_support && member.dmabuf_support;
		props->port_speed += member.port_speed;
		props->latency = std::max(props->latency, member.latency);
		props->max_communicators = std::min(props->max_communicators,
						    member.max_communicators);
		props->max_write_inline_size = std::min(props->max_write_inline_size,
							member.max_write_inline_size);
		props->max_mr_key_size = std::min(props->max_mr_key_size, member.max_mr_key_size);
		props->max_p2p_bytes = std::min(props->max_p2p_bytes, member.max_p2p_bytes);
		props->max_coll_bytes = std::min(props->max_coll_bytes, member.max_coll_bytes);
	}

	props->name = strdup(joined_name.c_str());
	if (props->name == nullptr) {
		free(props->pci_path);
		props->pci_path = nullptr;
		return -ENOMEM;
	}
	props->max_communicators = std::min<uint64_t>(props->max_communicators,
						      std::min<uint64_t>(max_tag, INT_MAX));
	props->vdev_ndevs = num_rails;
	for (uint16_t rail = 0; rail < num_rails; rail++) {
		props->vdev_devs[rail] = backing_devs[rail];
	}
	return 0;
}


static const char *sendrecv_req_state_get_string(nccl_net_ofi_sendrecv_req_state_t state)
{
	switch(state) {
	case NCCL_OFI_SENDRECV_REQ_CREATED:
		return "CREATED";
	case NCCL_OFI_SENDRECV_REQ_PENDING:
		return "PENDING";
	case NCCL_OFI_SENDRECV_REQ_COMPLETED:
		return "COMPLETED";
	case NCCL_OFI_SENDRECV_REQ_ERROR:
		return "ERROR";
	default:
		return "unknown";
	}
}

static const char *sendrecv_req_direction_get_string(nccl_net_ofi_sendrecv_req_direction_t direction)
{
	switch(direction) {
	case NCCL_OFI_SENDRECV_SEND:
		return "SEND";
	case NCCL_OFI_SENDRECV_RECV:
		return "RECV";
	case NCCL_OFI_SENDRECV_INVALID_DIRECTION:
		return "invalid";
	default:
		return "unknown";
	}
}

/*
 * @brief	Print NCCL OFI request information
 */
static const char *nccl_net_ofi_req_str(nccl_net_ofi_sendrecv_req *req)
{
	static char buf[256];
	snprintf(buf, sizeof(buf), "{ dev: %d, size: %zu, state: %s, direction: %s }",
		 req->dev_id,
		 req->size,
		 sendrecv_req_state_get_string(req->state),
		 sendrecv_req_direction_get_string(req->direction)
		);
	return buf;
}

static inline void *sendrecv_req_get_ofi_context(nccl_net_ofi_sendrecv_req *req)
{
	return static_cast<void *>(&req->ctx[0].ofi_ctx);
}

/* A SINGLE_RAIL request has one operation, posted on rail 0 */
static inline void sendrecv_req_post_single(nccl_net_ofi_sendrecv_req *req)
{
	req->num_ops = 1;
	req->posting_complete = true;
	req->state = NCCL_OFI_SENDRECV_REQ_PENDING;
	req->ctx[0].posted = true;
}


int nccl_net_ofi_sendrecv_context::handle_cq_entry(struct fi_cq_entry *cq_entry_base,
						   uint16_t rail_id)
{
	auto cq_entry = reinterpret_cast<struct fi_cq_tagged_entry *>(cq_entry_base);

	NCCL_OFI_TRACE_COMPLETIONS_SENDRECV(req->dev_id, req->direction, req, &this->ofi_ctx);

	if (cq_entry->flags & FI_RECV) {
		req->size += cq_entry->len;
	}
	req->owner->op_done(this, false);

	return 0;
}


int nccl_net_ofi_sendrecv_context::handle_error_entry(struct fid_cq *cq,
						      struct fi_cq_err_entry *err_entry,
						      uint16_t rail_id)
{
	sendrecv_comm_state *state = req->owner;

	/* A cancelled receive is the expected end of a STRIPE close or failure */
	if (err_entry->err != FI_ECANCELED || !(state->closing || state->fatal)) {
		PlatformManager::get_global().get_platform().log_cq_error(req, cq, err_entry,
									  nccl_net_ofi_req_str(req));
	}

	state->op_done(this, true);

	return 0;
}


/*
 * @brief	Process completion entries for the given completion queue.
 *		This also updates several request fileds like size, status, etc
 *
 * @return	0, on success
 *		error, on others
 */
static int sendrecv_cq_process(struct fid_cq *cq, uint16_t rail_id)
{
	ssize_t rc = 0;
	struct fi_cq_tagged_entry cqe_tagged_buffers[cq_read_count];

	while (true) {
		/* Receive completions for the given endpoint */
		rc = fi_cq_read(cq, cqe_tagged_buffers, cq_read_count);
		if (rc > 0) {
			for (ssize_t comp_idx = 0; comp_idx < rc; comp_idx++) {
				struct fi_context2 *op_ctx = static_cast<struct fi_context2 *>(
					cqe_tagged_buffers[comp_idx].op_context);
				if (OFI_UNLIKELY(op_ctx == NULL)) {
					NCCL_OFI_WARN("Invalid request context provided");
					return -EINVAL;
				}

				nccl_net_ofi_context *ctx =
					cpp_container_of(op_ctx, &nccl_net_ofi_context::ofi_ctx);
				int ret = ctx->handle_cq_entry(reinterpret_cast<struct fi_cq_entry *>(
							       &cqe_tagged_buffers[comp_idx]),
							       rail_id);
				if (ret != 0) {
					NCCL_OFI_WARN("Context progress failed: %d", ret);
					return ret;
				}
			}
		} else if (OFI_UNLIKELY(rc == -FI_EAVAIL)) {
			/*
			 * On call to fi_cq_readerr, Libfabric requires some members of
			 * err_entry to be zero-initialized or point to valid data.  For
			 * simplicity, just zero out the whole struct.
			 */
			struct fi_cq_err_entry err_buffer = {};
			rc = fi_cq_readerr(cq, &err_buffer, 0);

			if (OFI_UNLIKELY(rc == -FI_EAGAIN)) {
				/*
				 * Error not available yet.
				 * fi_cq_read will keep returning -FI_EAVAIL so just bail out and try again later.
				 */
				return 0;
			} else if (OFI_UNLIKELY(rc < 0)) {
				NCCL_OFI_WARN("Unable to read from fi_cq_readerr. RC: %zd. Error: %s",
					      rc,
					      fi_strerror(-rc));
				return static_cast<int>(rc);
			}

			if (err_buffer.op_context == NULL) {
				NCCL_OFI_WARN("Received error entry without a context.");
				return -EINVAL;
			}

			struct fi_context2 *op_ctx =
					static_cast<struct fi_context2 *>(err_buffer.op_context);
			nccl_net_ofi_context *ctx = cpp_container_of(op_ctx,
								     &nccl_net_ofi_context::ofi_ctx);
			int ret = ctx->handle_error_entry(cq, &err_buffer, rail_id);
			if (ret != 0) {
				return ret;
			}
		} else if (rc == -FI_EAGAIN) {
			/* No completions to process */
			return 0;
		} else {
			NCCL_OFI_WARN("Unable to retrieve completion queue entries. RC: %zd, ERROR: %s",
				      rc, fi_strerror(-rc));
			return static_cast<int>(rc);
		}
	}
}


int nccl_net_ofi_sendrecv_ep_t::process_cq()
{
	for (uint16_t rail_id = 0; rail_id < this->num_rails; rail_id++) {
		int ret = sendrecv_cq_process(this->rails[rail_id].cq.get(), rail_id);
		if (OFI_UNLIKELY(ret != 0)) {
			return ret;
		}
	}
	return 0;
}


/*
 * Communicator state: request management and the STRIPE posting, retry,
 * failure and teardown machinery
 */

sendrecv_comm_state::~sendrecv_comm_state()
{
	delete nccl_ofi_reqs_fl;
}


nccl_net_ofi_sendrecv_req *sendrecv_comm_state::alloc_req(
	nccl_net_ofi_comm *comm, nccl_net_ofi_sendrecv_req_direction_t direction)
{
	if (OFI_UNLIKELY(nccl_ofi_reqs_fl == nullptr)) {
		NCCL_OFI_WARN("Freelist not allocated");
		return nullptr;
	}

	nccl_ofi_freelist::fl_entry *elem = nccl_ofi_reqs_fl->entry_alloc();
	if (OFI_UNLIKELY(elem == nullptr)) {
		NCCL_OFI_WARN("No freelist items available");
		return nullptr;
	}

	auto *req = static_cast<nccl_net_ofi_sendrecv_req *>(elem->ptr);
	assert(req);
	*req = nccl_net_ofi_sendrecv_req();
	req->elem = elem;
	req->comm = comm;
	req->owner = this;
	req->dev_id = comm->dev_id;
	req->direction = direction;
	for (auto &context : req->ctx) {
		context.req = req;
	}
	return req;
}


nccl_net_ofi_sendrecv_req *sendrecv_comm_state::start_req(
	nccl_net_ofi_comm *comm, nccl_net_ofi_sendrecv_req_direction_t direction, bool windowed)
{
	nccl_net_ofi_sendrecv_req *req = alloc_req(comm, direction);
	if (OFI_UNLIKELY(req == nullptr)) {
		return nullptr;
	}

	req->state = NCCL_OFI_SENDRECV_REQ_PENDING;
	req->windowed = windowed;
	if (windowed) {
		req->msg_idx = window.take();
	}
	active_reqs.push_back(req);
	num_inflight_reqs++;
	return req;
}


void sendrecv_comm_state::free_req(nccl_net_ofi_sendrecv_req *req, bool dec_inflight_reqs)
{
	if (striped()) {
		auto it = std::find(active_reqs.begin(), active_reqs.end(), req);
		if (it != active_reqs.end()) {
			*it = active_reqs.back();
			active_reqs.pop_back();
		}
	}

	nccl_ofi_reqs_fl->entry_free(req->elem);
	if (OFI_LIKELY(dec_inflight_reqs)) {
		num_inflight_reqs--;
	}
}


static ssize_t sendrecv_ep_post(nccl_net_ofi_sendrecv_ep_t *ep, const sendrecv_post_op &op)
{
	struct fid_ep *ofi_ep = ep->rails[op.rail].ofi_ep.get();

	switch (op.kind) {
	case sendrecv_post_op::SEND:
		return fi_tsend(ofi_ep, op.buffer, op.length, op.desc, op.addr, op.tag,
				op.context);
	case sendrecv_post_op::SEND_HEAD: {
		struct fi_msg_tagged msg = {};
		msg.addr = op.addr;
		msg.tag = op.tag;
		msg.context = op.context;
		msg.data = op.cq_data;
		return fi_tsendmsg(ofi_ep, &msg, FI_REMOTE_CQ_DATA | FI_COMPLETION);
	}
	case sendrecv_post_op::RECV:
		return fi_trecv(ofi_ep, op.buffer, op.length, op.desc, FI_ADDR_UNSPEC, op.tag, 0,
				op.context);
	case sendrecv_post_op::READ:
		return fi_read(ofi_ep, op.buffer, op.length, op.desc, op.addr, op.remote_addr,
			       op.remote_key, op.context);
	}
	return -FI_EINVAL;
}


void sendrecv_comm_state::post_result(const sendrecv_post_op &op, ssize_t rc)
{
	if (rc == 0) {
		NCCL_OFI_TRACE(NCCL_NET, "Posted op kind %d on rail %u: tag 0x%" PRIx64 ", length %zu",
			       static_cast<int>(op.kind), op.rail, op.tag, op.length);
		if (op.posted_flag != nullptr) {
			*op.posted_flag = true;
		}
		if (op.releases_stripes) {
			release_stripes(op.req_ctx->req);
		}
		return;
	}

	NCCL_OFI_WARN("Failed to post operation on rail %u. RC: %zd, ERROR: %s", op.rail, rc,
		      fi_strerror(static_cast<int>(-rc)));
	if (op.req_ctx != nullptr) {
		op_done(op.req_ctx, true);
	} else {
		fail();
	}
}


void sendrecv_comm_state::submit(const sendrecv_post_op &op)
{
	if (fatal || closing) {
		if (op.req_ctx != nullptr) {
			op_done(op.req_ctx, true);
		}
		return;
	}

	std::deque<sendrecv_post_op> &queue = retry[op.rail];
	if (!queue.empty()) {
		queue.push_back(op);
		return;
	}

	ssize_t rc = sendrecv_ep_post(endpoint, op);
	if (rc == -FI_EAGAIN) {
		queue.push_back(op);
		return;
	}
	post_result(op, rc);
}


void sendrecv_comm_state::drain_retry()
{
	for (auto &queue : retry) {
		while (!queue.empty() && !fatal && !closing) {
			sendrecv_post_op op = queue.front();
			ssize_t rc = sendrecv_ep_post(endpoint, op);
			if (rc == -FI_EAGAIN) {
				break;
			}
			queue.pop_front();
			post_result(op, rc);
		}
	}
}


void sendrecv_comm_state::op_done(nccl_net_ofi_sendrecv_context *ctx, bool failed)
{
	nccl_net_ofi_sendrecv_req *req = ctx->req;

	ctx->posted = false;
	if (failed) {
		req->state = NCCL_OFI_SENDRECV_REQ_ERROR;
	}
	req->completed_ops++;

	/* Stripes follow their head, so a head that failed unposted leaves none to wait for */
	if (failed && is_send && striped() && !req->stripes_released && ctx == &req->ctx[0]) {
		req->num_ops = 1;
	}

	if (failed && striped() && !closing) {
		fail();
	}

	if (req->all_ops_done() && req->state != NCCL_OFI_SENDRECV_REQ_ERROR) {
		req->state = NCCL_OFI_SENDRECV_REQ_COMPLETED;
	}
}


void sendrecv_comm_state::cancel(uint16_t rail, struct fi_context2 *ofi_ctx, bool *cancelled)
{
	if (*cancelled) {
		return;
	}
	*cancelled = true;

	ssize_t rc = fi_cancel(&endpoint->rails[rail].ofi_ep->fid, ofi_ctx);
	if (rc != 0) {
		NCCL_OFI_WARN("fi_cancel failed on rail %u for context %p. RC: %zd, ERROR: %s",
			      rail, ofi_ctx, rc, fi_strerror(static_cast<int>(-rc)));
	}
}


void sendrecv_comm_state::abandon()
{
	for (auto &queue : retry) {
		while (!queue.empty()) {
			sendrecv_post_op op = queue.front();
			queue.pop_front();
			if (op.req_ctx != nullptr) {
				op_done(op.req_ctx, true);
			}
		}
	}

	abandon_heads();

	if (!endpoint->ep_active) {
		return;
	}

	for (nccl_net_ofi_sendrecv_req *req : active_reqs) {
		for (auto &context : req->ctx) {
			if (context.posted && context.recv_op) {
				cancel(context.rail, &context.ofi_ctx, &context.cancelled);
			}
		}
	}
}


void sendrecv_comm_state::fail()
{
	if (fatal) {
		return;
	}
	fatal = true;
	NCCL_OFI_WARN("SENDRECV %s communicator %p failed; failing outstanding requests",
		      is_send ? "send" : "recv", this);
	abandon();
}


size_t sendrecv_comm_state::outstanding() const
{
	size_t count = outstanding_heads();
	for (const nccl_net_ofi_sendrecv_req *req : active_reqs) {
		if (req->num_ops > req->completed_ops) {
			count += req->num_ops - req->completed_ops;
		}
	}
	return count;
}


namespace {

/* Gives up on a drain that makes no progress for too long or takes too long overall */
class sendrecv_drain_watch {
public:
	bool expired(size_t outstanding)
	{
		const auto now = std::chrono::steady_clock::now();

		if (outstanding != last_outstanding_) {
			last_outstanding_ = outstanding;
			last_progress_ = now;
		}
		return exceeded(now - last_progress_, ofi_nccl_sendrecv_drain_stall_ms()) ||
		       exceeded(now - start_, ofi_nccl_sendrecv_drain_timeout_ms());
	}

private:
	static bool exceeded(std::chrono::steady_clock::duration elapsed, size_t limit_ms)
	{
		return limit_ms != 0 && elapsed > std::chrono::milliseconds(limit_ms);
	}

	std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
	std::chrono::steady_clock::time_point last_progress_ = start_;
	size_t last_outstanding_ = SIZE_MAX;
};

}


bool sendrecv_comm_state::quiesce()
{
	sendrecv_drain_watch watch;

	for (;;) {
		size_t count;
		{
			std::lock_guard eplock(endpoint->ep_lock);

			if (!endpoint->ep_active) {
				return true;
			}
			closing = true;
			abandon();
			if (endpoint->process_cq() != 0) {
				return false;
			}
			count = outstanding();
		}

		if (count == 0) {
			return true;
		}
		if (watch.expired(count)) {
			NCCL_OFI_WARN("%s communicator %p still has %zu outstanding operations; giving up",
				      is_send ? "Send" : "Receive", this, count);
			return false;
		}
		usleep(1000);
	}
}


bool sendrecv_comm_state::mr_quiesce(const nccl_net_ofi_sendrecv_mr_handle_t *mr)
{
	sendrecv_drain_watch watch;

	for (;;) {
		size_t count = 0;
		{
			std::lock_guard eplock(endpoint->ep_lock);

			if (!endpoint->ep_active) {
				return true;
			}

			for (nccl_net_ofi_sendrecv_req *req : active_reqs) {
				if (req->mr != mr || req->all_ops_done()) {
					continue;
				}
				count += std::max<size_t>(1, req->num_ops - req->completed_ops);
				/* A receive without its head leaves the message stream unusable */
				if (!req->posting_complete) {
					fail();
					break;
				}
				for (auto &context : req->ctx) {
					if (context.posted && context.recv_op) {
						cancel(context.rail, &context.ofi_ctx,
						       &context.cancelled);
					}
				}
			}
			if (count == 0) {
				return true;
			}

			drain_retry();
			if (endpoint->process_cq() != 0) {
				return false;
			}
		}

		if (watch.expired(count)) {
			NCCL_OFI_WARN("Memory registration of communicator %p still has %zu outstanding operations; giving up",
				      this, count);
			return false;
		}
		usleep(1000);
	}
}


int nccl_net_ofi_sendrecv_req::test(int *done, int *size_p)
{
	int ret = 0;
	sendrecv_comm_state *comm_state = this->owner;

	/* Retrieve and validate comm */
	nccl_net_ofi_comm *base_comm = this->comm;
	if (OFI_UNLIKELY(base_comm == NULL)) {
		NCCL_OFI_WARN("Invalid comm object provided");
		return -EINVAL;
	}

	/* Retrieve and validate endpoint */
	auto *ep = static_cast<nccl_net_ofi_sendrecv_ep_t *>(base_comm->ep.get());
	if (OFI_UNLIKELY(ep == NULL)) {
		NCCL_OFI_WARN("Invalid endpoint provided");
		return -EINVAL;
	}

	std::lock_guard eplock(ep->ep_lock);

	CHECK_ENDPOINT_ACTIVE(ep, "sendrecv_req_test");

	/* Process more completions unless the current request is completed */
	if (!this->finished()) {
		if (comm_state->striped()) {
			comm_state->drain_retry();
		}
		ret = ep->process_cq();
		if (OFI_UNLIKELY(ret != 0)) {
			return ret;
		}
		if (comm_state->striped()) {
			comm_state->drain_retry();
		}
	}

	/* Determine whether the request has finished and free if done */
	if (OFI_LIKELY(this->finished())) {
		if (size_p) {
			*size_p = this->size;
		}
		/* Mark as done */
		*done = 1;

		if (OFI_UNLIKELY(this->state == NCCL_OFI_SENDRECV_REQ_ERROR))
			ret = -ENOTSUP;

		if (this->windowed) {
			comm_state->window.complete(this->msg_idx);
		}
		comm_state->free_req(this, true);
	}
	else {
		*done = 0;
	}

	return ret;
}


/*
 * Memory registration
 */

/*
 * @brief	Registers memory region (both HOST and CUDA) on every rail of the
 *		endpoint, sharing one key
 *
 * @return	OFI memory handle for data transfer operations
 * @return	0 on success
 *		non-zero on error
 */
static int sendrecv_mr_buffers_register(nccl_net_ofi_sendrecv_domain_t *domain,
					nccl_net_ofi_sendrecv_ep_t *ep,
					nccl_ofi_idpool_t *key_pool,
					int dev_id,
					nccl_ofi_mr_ckey_ref ckey,
					int type,
					nccl_net_ofi_sendrecv_mr_handle_t **mr_handle,
					uint64_t opt_mr_flags)
{
	int ret = 0;
	struct fi_mr_attr mr_attr = {};
	uint64_t regattr_flags = 0;
	auto *ret_handle = new nccl_net_ofi_sendrecv_mr_handle_t(MR_KEY_INIT_VALUE);

	mr_attr.access = FI_SEND | FI_RECV;
	nccl_ofi_mr_ckey_fill_mr_attrs(ckey, &mr_attr, &regattr_flags);
	switch (type) {
	case NCCL_PTR_HOST:
		if (support_fi_rma) {
			mr_attr.access |= FI_READ;
		}
		mr_attr.iface = FI_HMEM_SYSTEM;
		break;
#if HAVE_GPU
	case NCCL_PTR_CUDA:
		if (support_fi_rma) {
			mr_attr.access |= FI_REMOTE_READ;
		}
		#if HAVE_CUDA
			mr_attr.iface = FI_HMEM_CUDA;
		#elif HAVE_ROCM
			mr_attr.iface = FI_HMEM_ROCR;
		#else
			NCCL_OFI_WARN("Invalid Device Interface");
			goto exit;
		#endif

		/* Get GPU device ID */
		ret = nccl_net_ofi_get_gpu_device_for_addr((void *)nccl_ofi_mr_ckey_baseaddr(ckey),
		                                            &mr_attr.device.cuda);
		if (OFI_UNLIKELY(ret != 0)) {
			goto exit;
		}
		break;
#endif
#if HAVE_NEURON
	case NCCL_PTR_NEURON:
		mr_attr.access |= FI_REMOTE_READ;
		mr_attr.iface = FI_HMEM_NEURON;
		/*
		 * Store a sentinel; libfabric requires this to be initialized Libfabric
		 * requires the device.neuron field to be set for Neuron HMEM, but the EFA
		 * provider does not use the value.  Store an invalid device id sentinel to
		 * both follow the Libfabric spec and cause an error if a provider uses the
		 * value in the future.
		 */
		mr_attr.device.neuron = -1;
		break;
#endif
	default:
		ret = -EINVAL;
		goto exit;
	}

	if (key_pool->get_size() != 0) {
		size_t key = key_pool->allocate_id();
		if (OFI_UNLIKELY(key == FI_KEY_NOTAVAIL)) {
			NCCL_OFI_WARN("MR key allocation failed");
			ret = -ENOMEM;
			goto exit;
		}
		ret_handle->mr_key = static_cast<uint64_t>(key);
		mr_attr.requested_key = ret_handle->mr_key;
	}

	/* Add the optional libfabric flags (e.g. PCIe relaxed ordering) supported by this domain.
	 * This must stay after nccl_ofi_mr_ckey_fill_mr_attrs(), which resets regattr_flags.
	 */
	regattr_flags |= domain->filter_mr_flags(opt_mr_flags);

	ret_handle->num_rails = ep->num_rails;
	for (uint16_t rail = 0; rail < ep->num_rails; rail++) {
		ofi_mr_result mr_result = domain->mr_regattr(domain->domain_rails[rail],
							     &mr_attr,
							     regattr_flags,
							     nccl_ofi_mr_reg_log_level::WARN);
		if (OFI_UNLIKELY(mr_result.is_failure())) {
			ret = mr_result.error_code;
			goto exit;
		}
		ret_handle->mr[rail] = std::move(mr_result.resource);

		if (endpoint_mr) {
			ret = fi_mr_bind(ret_handle->mr[rail].get(), &ep->rails[rail].ofi_ep->fid, 0);
			if (OFI_UNLIKELY(ret != 0)) {
				NCCL_OFI_WARN("Unable to bind MR to EP (type = %d) for device %d rail %u. RC: %d, Error: %s",
					      type, dev_id, rail, ret, fi_strerror(-ret));
				goto exit;
			}

			ret = fi_mr_enable(ret_handle->mr[rail].get());
			if (OFI_UNLIKELY(ret != 0)) {
				NCCL_OFI_WARN("Unable to enable MR (type = %d) for device %d rail %u. RC: %d, Error: %s",
					      type, dev_id, rail, ret, fi_strerror(-ret));
				goto exit;
			}
		}
	}

	*mr_handle = ret_handle;
	return 0;
exit:
	if (ret_handle != nullptr) {
		sendrecv_comm_mr_base_dereg(ret_handle, key_pool, nullptr);
		ret_handle = nullptr;
	}

	*mr_handle = nullptr;
	return ret;
}
/*
 * @brief	Registers memory region (both HOST and CUDA)
 *
 * When a process executes the fork() syscall, all process memory pages
 * are marked as CoW (copy-on-write) such that the virtual pages are
 * read-only on both parent and child processes and when one of them
 * writes to a page, a page-fault is triggered which cause OS to copy the
 * page to a new physical page and change virtual page to be mapped to
 * the new physical page with writable access.
 *
 * In order for MRs to properly be used as device DMA source/target,
 * their physical pages must be pinned. In order to avoid changing MRs
 * physical pages after a fork(), rdma-core historically
 * madvice(MADV_DONTFORK) their buffers. fork() handles memory pages
 * marked with MADV_DONTFORK by keeping them writable on parent and
 * providing new zeroed physical pages on child.
 *
 * This assumes that the content of a page marked with MADV_DONTFORK is
 * not used by the child. However, this assumption is wrong when a MR do
 * not cover the entire page, because the remainder of the page may
 * contain content that the child intends to use. Which may lead to
 * various hard to debug issues in the child process (e.g. memory
 * corruption on CRT heap).
 *
 * To address this issue, kernel 5.15 introduced copy-on-fork support to
 * not require userspace to mark any memory page MADV_DONTFORK but
 * instead kernel copy the content of pinned memory pages from parent to
 * child immediately when fork() is executed.
 *
 * In attempt to avoid this issue in old kernels without copy-on-fork,
 * we enlarge our MRs to cover full memory pages and assert that this
 * is the case to avoid introducing such hard to debug issues in the
 * future. Note that we can only do this though on internal MRs and
 * NCCL is still allowed to register MRs which do not cover full
 * memory pages.
 *
 * It's worth emphasizing that registering a MR which does not cover a
 * full memory page on a kernel without copy-on-fork won't necessarily
 * result in an issue. Because fork() may never be executed, or an
 * execve() may immediately be executed after fork() such that the above
 * mentioned issue is not encountered.
 *
 * @param	data
 *		Pointer to MR. MR must be aligned to system memory page size.
 * @param	size
 *		Size of MR. Size must be a multiple of system memory page size.
 * @param	opt_mr_flags
 *		Optional libfabric MR flags for this registration, applied only
 *		where the domain allows them (filter_mr_flags()). 0 means no optional
 *		flags (strong ordering). Currently the only such flag is
 *		OFI_NCCL_EFA_MR_RELAXED_ORDERING (PCIe relaxed ordering); new
 *		flags are enabled via nccl_ofi_ofiutils_mr_flag_mask().
 *
 * @return	OFI memory handle for data transfer operations
 * @return	0 on success
 *		non-zero on error
 */
static int sendrecv_mr_buffers_internal_register(nccl_net_ofi_sendrecv_domain_t *domain,
						 nccl_net_ofi_sendrecv_ep_t *ep,
						 nccl_ofi_idpool_t *key_pool, int dev_id,
						 void *data, size_t size, int type,
						 nccl_net_ofi_sendrecv_mr_handle_t **mr_handle,
						 uint64_t opt_mr_flags)
{
	assert(system_page_size > 0);
	assert(NCCL_OFI_IS_PTR_ALIGNED(data, system_page_size));
	assert(NCCL_OFI_IS_ALIGNED(size, system_page_size));

	nccl_ofi_mr_ckey_t cache_key = nccl_ofi_mr_ckey_mk_vec(data, size, ep);
	return sendrecv_mr_buffers_register(domain, ep, key_pool, dev_id, &cache_key,
					    type, mr_handle, opt_mr_flags);
}


static int sendrecv_mr_base_register(nccl_net_ofi_sendrecv_domain_t *domain,
				     nccl_net_ofi_sendrecv_ep_t *ep,
				     nccl_ofi_idpool_t *key_pool, int dev_id,
				     nccl_ofi_mr_ckey_ref ckey, int type,
				     nccl_net_ofi_sendrecv_mr_handle_t **mhandle,
				     uint64_t opt_mr_flags)
{
	/* Validate type of buffer */
	bool valid_buffer_type = false;
	if (type == NCCL_PTR_HOST) valid_buffer_type = true;
#if HAVE_GPU
	if (type == NCCL_PTR_CUDA) valid_buffer_type = true;
#endif
#if HAVE_NEURON
	if (type == NCCL_PTR_NEURON) valid_buffer_type = true;
#endif

	if(!valid_buffer_type) {
		NCCL_OFI_WARN("Invalid buffer type provided: %d", type);
		return -EINVAL;
	}

	return sendrecv_mr_buffers_register(domain, ep, key_pool, dev_id, ckey, type, mhandle,
					    opt_mr_flags);
}


static void sendrecv_comm_mr_base_dereg(nccl_net_ofi_sendrecv_mr_handle_t *mr_handle,
				       nccl_ofi_idpool_t *key_pool,
				       nccl_net_ofi_domain_t *domain)
{
	int ret = 0;

	if (OFI_LIKELY(mr_handle == NULL)) {
		NCCL_OFI_TRACE(NCCL_NET, "Null MR handle provided. Skipping deregisteration.");
		return;
	}

	if (domain && domain->mr_cache_enabled) {
		/*
		 * Depending on the number of references on this handle and the
		 * cache itself, this call would either just decrement the
		 * refcnt, or delete the entry for this handle.
		 */
		{
			std::lock_guard guard(domain->mr_cache_lock);
			ret = domain->mr_cache.del_entry((void *)mr_handle);
		}
		if (OFI_UNLIKELY(ret < 0)) {
			NCCL_OFI_WARN("Failed to delete MR cache entry");
		} else if (ret == 0) {
			/* Entry must not be deregistered */
			return;
		}
	}

	if (key_pool->get_size() != 0 && OFI_LIKELY(mr_handle->mr_key != MR_KEY_INIT_VALUE)) {
		key_pool->free_id(mr_handle->mr_key);
	}

	delete mr_handle;
}


static int sendrecv_comm_mr_base_reg(nccl_net_ofi_comm *base_comm,
				     nccl_ofi_mr_ckey_ref ckey,
				     int type,
				     nccl_net_ofi_sendrecv_mr_handle_t **mr_handle,
				     uint64_t opt_mr_flags)
{
	/* Retrieve and validate endpoint */
	nccl_net_ofi_sendrecv_ep_t *ep =
		(nccl_net_ofi_sendrecv_ep_t *)base_comm->ep.get();
	nccl_ofi_idpool_t *key_pool = NULL;
	if (OFI_UNLIKELY(ep == NULL)) {
		NCCL_OFI_WARN("Invalid endpoint provided");
		return -EINVAL;
	}

	/* Retrieve and validate device */
	nccl_net_ofi_sendrecv_device_t *device =
	ep->sendrecv_endpoint_get_device();
	if (OFI_UNLIKELY(device == NULL)) {
		NCCL_OFI_WARN("Invalid device provided");
		return -EINVAL;
	}

	nccl_net_ofi_sendrecv_domain_t *domain = ep->sendrecv_endpoint_get_domain();
	assert(domain != NULL);

	std::lock_guard domain_lock(domain->domain_lock);

	int dev_id = device->dev_id;

	int ret = 0;
	nccl_net_ofi_sendrecv_mr_handle_t *ret_handle = nullptr;
	bool has_cache = domain->mr_cache_enabled;

	if (has_cache) {
		/*
		 * MR cache is locked between lookup and insert, to be sure we
		 * insert a missing entry.
		 */
		std::lock_guard cache_guard(domain->mr_cache_lock);

		ret_handle = static_cast<nccl_net_ofi_sendrecv_mr_handle_t *>(
			domain->mr_cache.lookup_entry(ckey, endpoint_mr));

		if (ret_handle) {
			/* Cache hit */
			*mr_handle = ret_handle;
			return ret;
		}
		/* Cache miss */

		key_pool = domain->mr_rkey_pool;
		ret = sendrecv_mr_base_register(domain, ep, key_pool,
						dev_id, ckey, type, &ret_handle,
						opt_mr_flags);
		if (OFI_UNLIKELY(ret_handle == NULL || ret != 0)) {
			*mr_handle = nullptr;
			return ret;
		}

		ret = domain->mr_cache.insert_entry(ckey, endpoint_mr, ret_handle);
		if (OFI_UNLIKELY(ret != 0)) {
			/* MR cache insert failed. Deregister memory region without
			 * trying to delete MR cache entry.
			 */
			sendrecv_comm_mr_base_dereg(ret_handle, key_pool, nullptr);
			*mr_handle = nullptr;
			return ret;
		}
	} else {
		key_pool = domain->mr_rkey_pool;
		ret = sendrecv_mr_base_register(domain, ep, key_pool,
						dev_id, ckey, type, &ret_handle,
						opt_mr_flags);
		if (OFI_UNLIKELY(ret_handle == NULL || ret != 0)) {
			*mr_handle = nullptr;
			return ret;
		}
	}

	*mr_handle = ret_handle;
	return ret;
}

int nccl_net_ofi_sendrecv_send_comm::regMr(nccl_ofi_mr_ckey_ref ckey, int type_param, void **mhandle)
{
	/* User send buffer: source of fi_send, never a flush read origin -> relaxed ordering safe. */
	return sendrecv_comm_mr_base_reg(this, ckey, type_param,
					 reinterpret_cast<nccl_net_ofi_sendrecv_mr_handle_t **>(mhandle),
					 OFI_NCCL_EFA_MR_RELAXED_ORDERING);
}

int nccl_net_ofi_sendrecv_recv_comm::regMr(nccl_ofi_mr_ckey_ref ckey, int type_param, void **mhandle)
{
	/* User recv buffer: the inbound-write target where the RO gain is. Relaxed ordering is
	 * safe for every memory type, including the flush origin: the flush is a read, EFA read
	 * requests are always ordered behind earlier writes, and only the read response is
	 * affected by the RO bit. */
	return sendrecv_comm_mr_base_reg(this, ckey, type_param,
					 reinterpret_cast<nccl_net_ofi_sendrecv_mr_handle_t **>(mhandle),
					 OFI_NCCL_EFA_MR_RELAXED_ORDERING);
}


/* STRIPE communicators wait for operations that use the MR before releasing it */
static int sendrecv_comm_dereg_mr(sendrecv_comm_state *state, nccl_net_ofi_mr_handle_t *mhandle)
{
	nccl_net_ofi_sendrecv_ep_t *endpoint = state->endpoint;
	nccl_net_ofi_sendrecv_domain_t *domain = endpoint->sendrecv_endpoint_get_domain();
	auto *mr_handle = static_cast<nccl_net_ofi_sendrecv_mr_handle_t *>(mhandle);

	if (state->striped() && !state->mr_quiesce(mr_handle)) {
		NCCL_OFI_WARN("Deregistering memory with operations that did not drain. Invalidating ep for comm %p",
			      state);
		endpoint->sendrecv_endpoint_abort();
	}
	sendrecv_comm_mr_base_dereg(mr_handle, domain->mr_rkey_pool, domain);
	return 0;
}

int nccl_net_ofi_sendrecv_recv_comm::deregMr(nccl_net_ofi_mr_handle_t *mhandle)
{
	return sendrecv_comm_dereg_mr(this, mhandle);
}

int nccl_net_ofi_sendrecv_send_comm::deregMr(nccl_net_ofi_mr_handle_t *mhandle)
{
	return sendrecv_comm_dereg_mr(this, mhandle);
}


/*
 * Receive communicator
 */

int nccl_net_ofi_sendrecv_recv_comm::recv(int n, void **buffers,
					  size_t *sizes, int *tags,
					  nccl_net_ofi_mr_handle_t **mhandles,
					  nccl_net_ofi_req **base_req)
{
	auto **mr_handles = reinterpret_cast<nccl_net_ofi_sendrecv_mr_handle_t **>(mhandles);

	if (OFI_UNLIKELY(mr_handles == NULL)) {
		NCCL_OFI_WARN("Memory handles array is NULL");
		return -EINVAL;
	}

	/* Currently, sendrecv plugin doesn't support grouped receives */
	assert(n == 1);

	if (this->striped()) {
		return this->recv_stripe(buffers[0], sizes[0], mr_handles[0], base_req);
	}
	return this->recv_single_rail(buffers[0], sizes[0], mr_handles[0], base_req);
}


int nccl_net_ofi_sendrecv_recv_comm::recv_single_rail(void *buffer, size_t size,
						      nccl_net_ofi_sendrecv_mr_handle_t *mr_handle,
						      nccl_net_ofi_req **base_req)
{
	int ret = 0;
	ssize_t rc = 0;
	nccl_net_ofi_sendrecv_req *req = NULL;
	void *desc = NULL;

	std::lock_guard eplock(endpoint->ep_lock);

	CHECK_ENDPOINT_ACTIVE(endpoint, "recv");

	/* Support only NCCL_OFI_MAX_REQUESTS inflight reqs. */
	if (OFI_UNLIKELY(this->num_inflight_reqs == NCCL_OFI_MAX_REQUESTS)) {
		ret = -EINVAL;
		NCCL_OFI_WARN("Can not support more than %d inflight requests",
			      NCCL_OFI_MAX_REQUESTS);
		goto error;
	}

	/* Allocate NCCL OFI request */
	req = this->alloc_req(this, NCCL_OFI_SENDRECV_RECV);
	if (OFI_UNLIKELY(req == NULL)) {
		ret = -EINVAL;
		NCCL_OFI_WARN("Unable to get NCCL OFI request for device %d",
			      this->dev_id);
		goto error;
	}

	/* Progress NCCL OFI */
	ret = endpoint->process_cq();
	if (OFI_UNLIKELY(ret != 0))
		goto error;

	req->num_recvs = 1;

	if (mr_handle != nullptr) {
		desc = mr_handle->desc(0);
	}

	NCCL_OFI_TRACE_RECV_SENDRECV(this->dev_id, this, size, req, base_req);

	/*
	 * TODO: Use NCCL provided tags when plugin supports grouped
	 * receives aka props->maxRecvs > 1.
	 */

	/* Try posting buffer to local EP */
	rc = fi_trecv(endpoint->rails[0].ofi_ep.get(), buffer, size,
		      desc, FI_ADDR_UNSPEC, this->tag, 0, sendrecv_req_get_ofi_context(req));
	if (rc == -FI_EAGAIN) {
		/* Return NULL request */
		*base_req = NULL;
		goto error;
	}
	else if (rc != 0) {
		NCCL_OFI_WARN("Unable to post receive buffer for dev %d. RC: %zd, ERROR: %s",
			      this->dev_id, rc, fi_strerror(-rc));
		ret = rc;
		goto error;
	}

	sendrecv_req_post_single(req);
	(this->num_inflight_reqs)++;

	/* Return request to NCCL */
	*base_req = (nccl_net_ofi_req *)req;

	goto exit;

 error:
	if (req)
		this->free_req(req, false);
 exit:
	return ret;
}


int nccl_net_ofi_sendrecv_recv_comm::recv_stripe(void *buffer, size_t size,
						 nccl_net_ofi_sendrecv_mr_handle_t *mr_handle,
						 nccl_net_ofi_req **base_req)
{
	*base_req = nullptr;
	if (OFI_UNLIKELY(size != 0 && (buffer == nullptr || mr_handle == nullptr))) {
		NCCL_OFI_WARN("Invalid receive buffer or memory handle");
		return -EINVAL;
	}

	std::lock_guard eplock(endpoint->ep_lock);
	CHECK_ENDPOINT_ACTIVE(endpoint, "recv");

	drain_retry();
	if (OFI_UNLIKELY(fatal || closing)) {
		return -ECONNABORTED;
	}
	/* A null request tells NCCL to retry once earlier messages are reclaimed */
	if (!window.admit()) {
		return 0;
	}

	nccl_net_ofi_sendrecv_req *req = start_req(this, NCCL_OFI_SENDRECV_RECV, true);
	if (OFI_UNLIKELY(req == nullptr)) {
		return -ENOMEM;
	}
	req->mr = mr_handle;
	*base_req = req;

	/* The message length and layout arrive with its head */
	sendrecv_pending_recv &pending = pending_recvs[req->msg_idx % SENDRECV_SEQ_SPACE];
	pending.req = req;
	pending.buffer = buffer;
	pending.size = size;
	pending.mr = mr_handle;
	dispatch_heads();
	return 0;
}


void nccl_net_ofi_sendrecv_recv_comm::post_head_recv(uint16_t seq)
{
	sendrecv_head_ctx &context = head_recvs[seq];
	context.cancelled = false;

	sendrecv_post_op op;
	op.kind = sendrecv_post_op::RECV;
	op.rail = sendrecv_primary_rail(seq, num_rails);
	op.tag = sendrecv_make_tag(true, false, seq, 0, 0, static_cast<uint32_t>(tag));
	op.context = &context.ofi_ctx;
	op.posted_flag = &context.posted;
	submit(op);
}


void nccl_net_ofi_sendrecv_recv_comm::dispatch_heads()
{
	while (!fatal && next_dispatch < window.next_index()) {
		const uint64_t index = next_dispatch;
		const uint16_t seq = static_cast<uint16_t>(index % SENDRECV_SEQ_SPACE);
		sendrecv_head_slot &slot = head_slots[seq];
		sendrecv_pending_recv &pending = pending_recvs[seq];

		if (!slot.valid) {
			break;
		}

		nccl_net_ofi_sendrecv_req *req = pending.req;
		assert(req != nullptr);
		if (slot.length > pending.size) {
			NCCL_OFI_WARN("Message of %" PRIu64 " bytes exceeds the posted receive of %zu bytes",
				      slot.length, pending.size);
			fail();
			return;
		}

		const size_t total = slot.length;
		const sendrecv_stripe_schedule schedule =
			sendrecv_make_stripe_schedule(total, num_rails, min_stripe_size);
		const uint16_t primary = sendrecv_primary_rail(seq, num_rails);
		char *buffer = static_cast<char *>(pending.buffer);
		nccl_net_ofi_sendrecv_mr_handle_t *mr = pending.mr;

		NCCL_OFI_TRACE(NCCL_NET, "Dispatching message %" PRIu64 ": length %zu, %u stripes, primary rail %u",
			       index, total, schedule.count, primary);

		req->num_ops = schedule.count;
		req->posting_complete = true;

		slot = sendrecv_head_slot();
		pending = sendrecv_pending_recv();
		next_dispatch++;

		/* The slot is free, so the next message with this SEQ may now deliver its head */
		post_head_recv(seq);

		for (uint16_t i = 0; i < schedule.count; i++) {
			const uint16_t rail = (primary + i) % num_rails;
			nccl_net_ofi_sendrecv_context &context = req->ctx[i];

			context.rail = rail;
			context.recv_op = true;
			sendrecv_post_op op;
			op.kind = sendrecv_post_op::RECV;
			op.rail = rail;
			op.buffer = buffer + sendrecv_stripe_offset(schedule, i);
			op.length = sendrecv_stripe_length(schedule, total, i);
			op.desc = mr != nullptr ? mr->desc(rail) : nullptr;
			op.tag = sendrecv_make_tag(false, true, seq, i, schedule.count - 1,
						   static_cast<uint32_t>(tag));
			op.context = &context.ofi_ctx;
			op.req_ctx = &context;
			op.posted_flag = &context.posted;
			submit(op);
		}
	}
}


void nccl_net_ofi_sendrecv_recv_comm::abandon_heads()
{
	for (auto &pending : pending_recvs) {
		if (pending.req == nullptr) {
			continue;
		}
		pending.req->state = NCCL_OFI_SENDRECV_REQ_ERROR;
		pending.req->posting_complete = true;
		pending = sendrecv_pending_recv();
	}
	for (auto &slot : head_slots) {
		slot = sendrecv_head_slot();
	}

	if (!endpoint->ep_active) {
		return;
	}
	for (auto &context : head_recvs) {
		if (context.posted) {
			cancel(sendrecv_primary_rail(context.seq, num_rails), &context.ofi_ctx,
			       &context.cancelled);
		}
	}
}


size_t nccl_net_ofi_sendrecv_recv_comm::outstanding_heads() const
{
	size_t count = 0;
	for (const auto &context : head_recvs) {
		if (context.posted) {
			count++;
		}
	}
	return count;
}


int sendrecv_head_ctx::handle_cq_entry(struct fi_cq_entry *cq_entry_base, uint16_t rail_id)
{
	auto cq_entry = reinterpret_cast<struct fi_cq_tagged_entry *>(cq_entry_base);

	posted = false;
	if (comm->closing || comm->fatal) {
		return 0;
	}

	sendrecv_head_slot &slot = comm->head_slots[seq];
	if (!(cq_entry->flags & FI_REMOTE_CQ_DATA) || sendrecv_tag_seq(cq_entry->tag) != seq ||
	    slot.valid) {
		NCCL_OFI_WARN("Invalid STRIPE head on rail %u for SEQ %u", rail_id, seq);
		comm->fail();
		return 0;
	}

	slot.valid = true;
	slot.length = cq_entry->data;
	NCCL_OFI_TRACE(NCCL_NET, "STRIPE head arrived on rail %u: SEQ %u, length %" PRIu64,
		       rail_id, seq, slot.length);

	comm->dispatch_heads();
	return 0;
}


int sendrecv_head_ctx::handle_error_entry(struct fid_cq *cq, struct fi_cq_err_entry *err_entry,
					  uint16_t rail_id)
{
	posted = false;
	if (err_entry->err == FI_ECANCELED && (comm->closing || comm->fatal)) {
		return 0;
	}

	NCCL_OFI_WARN("STRIPE head receive failed on rail %u. Error: %s (%d), provider error: %s (%d)",
		      rail_id, fi_strerror(err_entry->err), err_entry->err,
		      fi_cq_strerror(cq, err_entry->prov_errno, err_entry->err_data, nullptr, 0),
		      err_entry->prov_errno);
	comm->fail();
	return 0;
}


void nccl_net_ofi_sendrecv_ep_t::sendrecv_endpoint_abort()
{
	std::lock_guard lock(this->ep_lock);

	int device_id = this->domain->get_device()->dev_id;

	for (uint16_t rail_id = 0; rail_id < this->num_rails; rail_id++) {
		nccl_ofi_ofiutils_ep_release(this->rails[rail_id].ofi_ep, this->rails[rail_id].av,
					     device_id);
	}

	this->invalidate();
}


/* STRIPE communicators wait for outstanding operations; SINGLE_RAIL aborts the endpoint */
static void sendrecv_comm_drain_for_close(sendrecv_comm_state *state, const char *kind)
{
	if (state->striped()) {
		if (!state->quiesce()) {
			NCCL_OFI_WARN("Closing %s %p with operations that did not drain. Invalidating ep for %s",
				      kind, state, kind);
			state->endpoint->sendrecv_endpoint_abort();
		}
	} else if (state->num_inflight_reqs > 0) {
		NCCL_OFI_WARN("Closing %s %p with inflight requests. Invalidating ep for %s",
			      kind, state, kind);
		state->endpoint->sendrecv_endpoint_abort();
	}
}


int nccl_net_ofi_sendrecv_recv_comm::close()
{
	/* Retrieve and validate endpoint */
	if (OFI_UNLIKELY(endpoint == NULL)) {
		NCCL_OFI_WARN("Invalid endpoint provided");
		return -EINVAL;
	}

	sendrecv_comm_drain_for_close(this, "recv_comm");

	delete this;
	return 0;
}


nccl_net_ofi_sendrecv_recv_comm::~nccl_net_ofi_sendrecv_recv_comm()
{
	delete this->receiver;

	if (this->flush_buff.mr_handle != nullptr) {
		NCCL_OFI_TRACE(NCCL_NET, "De-registering buffer for flush operations");
		sendrecv_comm_mr_base_dereg(this->flush_buff.mr_handle,
					    endpoint->sendrecv_endpoint_get_domain()->mr_rkey_pool,
					    nullptr);
		this->flush_buff.mr_handle = nullptr;
	}
	if (this->flush_buff.host_buffer != nullptr && this->flush_buff.host_buffer != MAP_FAILED) {
		int ret = nccl_net_ofi_dealloc_mr_buffer(this->flush_buff.host_buffer,
							 this->flush_buff.allocation_size);
		if (ret != 0) {
			NCCL_OFI_WARN("Unable to deallocate flush buffer (%d)", ret);
		}
		this->flush_buff.host_buffer = MAP_FAILED;
	}
}


int nccl_net_ofi_sendrecv_recv_comm::flush(int n, void **buffers,
					   int *sizes, nccl_net_ofi_mr_handle_t **mhandles,
					   nccl_net_ofi_req **base_req)
{
	int flush_n = -1;
	auto **mr_handles = reinterpret_cast<nccl_net_ofi_sendrecv_mr_handle_t **>(mhandles);

	*base_req = NULL;

	std::lock_guard eplock(endpoint->ep_lock);

	CHECK_ENDPOINT_ACTIVE(endpoint, "flush");

	if (ofi_nccl_gdr_flush_disable() || support_gdr == GDR_UNSUPPORTED)
		return 0;

#if HAVE_CUDA
	if (nccl_ofi_use_cuda_flush) {
                int ret = 0;
		ret = nccl_net_ofi_gpu_flush_gpudirect_rdma_writes();
		if (ret != 0) {
			NCCL_OFI_WARN("Error performing GPU GDR flush");
		}
		return ret;
	}
#endif

	/* Sendrecv plugin only supports one receive per request */
	assert(n == 1);

	/*
	 * Find the non-zero request for which we will issue flush.
	 * A single operation can flush all request at once.
	 */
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
		return 0;
	}

	nccl_net_ofi_sendrecv_mr_handle_t *mr_handle =
		(mr_handles != nullptr) ? mr_handles[flush_n] : nullptr;
	if (OFI_UNLIKELY(mr_handle == nullptr)) {
		NCCL_OFI_WARN("Invalid memory handle for flush");
		return -EINVAL;
	}

	if (this->striped()) {
		return this->flush_stripe(buffers[flush_n], sizes[flush_n], mr_handle, base_req);
	}
	return this->flush_single_rail(buffers[flush_n], mr_handle, base_req);
}


/* Caller holds ep_lock */
int nccl_net_ofi_sendrecv_recv_comm::flush_single_rail(void *data,
						       nccl_net_ofi_sendrecv_mr_handle_t *mr_handle,
						       nccl_net_ofi_req **base_req)
{
	int ret = 0;
	nccl_net_ofi_sendrecv_req *req = NULL;
	ssize_t rc = 0;
	uint64_t cuda_key = 0ULL;
	void *flush_mr_desc = NULL;

	/* Support only max_requests inflight requests. */
	if (OFI_UNLIKELY(this->num_inflight_reqs == NCCL_OFI_MAX_REQUESTS)) {
		ret = -ENOSPC;
		NCCL_OFI_WARN("Can not support more than %d inflight requests",
			      NCCL_OFI_MAX_REQUESTS);
		goto exit;
	}

	/* Allocate NCCL OFI request */
	req = this->alloc_req(this, NCCL_OFI_SENDRECV_RECV);
	if (OFI_UNLIKELY(req == NULL)) {
		ret = -ENOTSUP;
		NCCL_OFI_WARN("Unable to get NCCL OFI request for device %d",
			      this->dev_id);
		goto exit;
	}

	if (this->flush_buff.mr_handle != NULL) {
		/* Not checking for NULL flush_mr_desc as fi_mr_desc()
		 * returns valid descriptors by valid handles */
		flush_mr_desc = this->flush_buff.mr_handle->desc(0);
	}

	if (mr_handle->mr[0]) {
		/* Extract remote key */
		cuda_key = fi_mr_key(mr_handle->mr[0].get());
		if (OFI_UNLIKELY(cuda_key == FI_KEY_NOTAVAIL)) {
			ret = -ENOTSUP;
			NCCL_OFI_WARN("Memory registration may not have completed.");
			goto error;
		}
	}

	NCCL_OFI_TRACE_FLUSH_SENDRECV(req, base_req);

	/* Issue RDMA read */
	do {
		rc = fi_read(endpoint->rails[0].ofi_ep.get(), this->flush_buff.host_buffer,
			     this->flush_buff.size,
			     flush_mr_desc,
			     endpoint->rails[0].self_addr,
			     (uint64_t)(virt_addr_mr ? data : 0),
			     cuda_key, sendrecv_req_get_ofi_context(req));
		if (rc == 0) {
			break;
		} else if (rc == -FI_EAGAIN) {
			/*
			 * Process completions so that you have enough
			 * resources for issuing fi_read
			 */
			ret = endpoint->process_cq();
			if (OFI_UNLIKELY(ret != 0))
				goto error;
		} else {
			NCCL_OFI_WARN("Unable to issue read operation for dev %d. RC: %zd, ERROR: %s",
				      this->dev_id, rc, fi_strerror(-rc));
			ret = -ENOTSUP;
			goto error;
		}
	} while (true);

	sendrecv_req_post_single(req);
	(this->num_inflight_reqs)++;

	/* Set request size */
	req->size = this->flush_buff.size;

	*base_req = req;

	return ret;

 error:
	if (req)
		this->free_req(req, false);
 exit:
	*base_req = NULL;
	return ret;
}


/* Caller holds ep_lock.  A striped message may have landed on any rail, so read through each. */
int nccl_net_ofi_sendrecv_recv_comm::flush_stripe(void *data, int size,
						  nccl_net_ofi_sendrecv_mr_handle_t *mr_handle,
						  nccl_net_ofi_req **base_req)
{
	nccl_net_ofi_sendrecv_mr_handle_t *flush_mr = flush_buff.mr_handle;
	if (OFI_UNLIKELY(flush_mr == nullptr)) {
		return -EINVAL;
	}

	drain_retry();
	if (OFI_UNLIKELY(fatal || closing)) {
		return -ECONNABORTED;
	}

	std::array<uint64_t, SENDRECV_MAX_NUM_RAILS> remote_keys = {};
	for (uint16_t rail = 0; rail < num_rails; rail++) {
		if (!mr_handle->mr[rail]) {
			return -ENOTSUP;
		}
		remote_keys[rail] = fi_mr_key(mr_handle->mr[rail].get());
		if (remote_keys[rail] == FI_KEY_NOTAVAIL) {
			NCCL_OFI_WARN("Memory registration may not have completed.");
			return -ENOTSUP;
		}
	}
	if (OFI_UNLIKELY(num_inflight_reqs >= NCCL_OFI_MAX_REQUESTS)) {
		NCCL_OFI_WARN("Can not support more than %d inflight requests",
			      NCCL_OFI_MAX_REQUESTS);
		return -ENOSPC;
	}

	nccl_net_ofi_sendrecv_req *req = start_req(this, NCCL_OFI_SENDRECV_RECV, false);
	if (OFI_UNLIKELY(req == nullptr)) {
		return -ENOMEM;
	}
	req->size = flush_buff.size;
	req->mr = mr_handle;
	req->num_ops = num_rails;
	req->posting_complete = true;
	*base_req = req;

	const size_t read_length = std::min<size_t>(flush_buff.size, static_cast<size_t>(size));
	for (uint16_t rail = 0; rail < num_rails; rail++) {
		nccl_net_ofi_sendrecv_context &context = req->ctx[rail];

		context.rail = rail;
		sendrecv_post_op op;
		op.kind = sendrecv_post_op::READ;
		op.rail = rail;
		op.buffer = static_cast<char *>(flush_buff.host_buffer) + rail * system_page_size;
		op.length = read_length;
		op.desc = flush_mr->desc(rail);
		op.addr = endpoint->rails[rail].self_addr;
		op.remote_addr = virt_addr_mr ? reinterpret_cast<uint64_t>(data) : 0;
		op.remote_key = remote_keys[rail];
		op.context = &context.ofi_ctx;
		op.req_ctx = &context;
		op.posted_flag = &context.posted;
		submit(op);
	}
	return 0;
}


/*
 * @brief	Allocate and register buffer to flush RDMA operations, one page
 * 		per endpoint rail. On success, receive communicator holds
 * 		reference to flush buffer and associated memory handle.
 *
 * @return	0, on success
 * 		error, on others
 */
int nccl_net_ofi_sendrecv_recv_comm::alloc_and_reg_flush_buff()
{
	int ret = 0;
	nccl_net_ofi_sendrecv_domain_t *domain = endpoint->sendrecv_endpoint_get_domain();
	nccl_net_ofi_sendrecv_mr_handle_t *mr_handle = nullptr;

	this->flush_buff.size = NCCL_OFI_FLUSH_SIZE;

	/* Verify that flush won't read more than the flush buffer size */
	assert(this->flush_buff.size <= system_page_size);

	NCCL_OFI_TRACE(NCCL_NET, "Registering buffer for flush operations");

	this->flush_buff.allocation_size = system_page_size * endpoint->num_rails;
	ret = nccl_net_ofi_alloc_mr_buffer(this->flush_buff.allocation_size,
					   &(this->flush_buff.host_buffer));
	if (OFI_UNLIKELY(ret != 0)) {
		NCCL_OFI_WARN("Unable to allocate flush buffer (%d)", ret);
		return ret;
	}

	/* Register flush dummy buffer for provider access */
	ret = sendrecv_mr_buffers_internal_register(domain, endpoint, domain->mr_rkey_pool,
						    this->dev_id,
						    this->flush_buff.host_buffer,
						    this->flush_buff.allocation_size,
						    NCCL_PTR_HOST, &mr_handle,
						    OFI_NCCL_EFA_MR_RELAXED_ORDERING);
	if (OFI_UNLIKELY(ret != 0)) {
		NCCL_OFI_WARN("Could not register dummy buffer for flush, dev: %d",
			      this->dev_id);
		int dealloc_ret = nccl_net_ofi_dealloc_mr_buffer(this->flush_buff.host_buffer,
								 this->flush_buff.allocation_size);
		if (dealloc_ret != 0) {
			NCCL_OFI_WARN("Unable to deallocate flush buffer (%d)",
				      dealloc_ret);
		}
		this->flush_buff.host_buffer = MAP_FAILED;
	}

	this->flush_buff.mr_handle = mr_handle;

	return ret;
}

// TODO: Templatize freelist and eliminate this wrapper function.
static int sendrecv_fl_req_entry_init(void *entry)
{
	// Use placement new to call constructor and initialize vtable
	new (entry) nccl_net_ofi_sendrecv_req();
	return 0;
}


nccl_net_ofi_sendrecv_recv_comm::nccl_net_ofi_sendrecv_recv_comm()
	: sendrecv_comm_state(false)
{
	type = NCCL_NET_OFI_RECV_COMM;
}

/*
 * @brief	Factory method to allocate and setup receive communicator object
 * 		for a peer. This prepares plugin to receive messages from the
 * 		given peer.
 *
 * @return	Receive communicator object, on success
 * 		NULL, on error
 */
nccl_net_ofi_sendrecv_recv_comm *nccl_net_ofi_sendrecv_recv_comm::create(
	nccl_net_ofi_sendrecv_ep_t *ep_arg, const sendrecv_conn_info &request, int *error)
{
	nccl_net_ofi_sendrecv_device_t *device = ep_arg->sendrecv_endpoint_get_device();
	const int dev_id = device->dev_id;
	const sendrecv_negotiated negotiated = ep_arg->is_virtual() ?
		sendrecv_conn_negotiate(ep_arg->num_rails, request) :
		sendrecv_negotiated{sendrecv_mode::SINGLE_RAIL, 1};

	/* Increase tag ID */
	if (ep_arg->tag + 1 >= device->max_tag) {
		NCCL_OFI_WARN("Cannot open more connection for device ID %d."
			      " Maximum is %" PRIu64, dev_id, device->max_tag);
		*error = -EMFILE;
		return nullptr;
	}

	auto r_comm = std::make_unique<nccl_net_ofi_sendrecv_recv_comm>();
	r_comm->ep = ep_arg->shared_from_this();
	r_comm->dev_id = dev_id;
	r_comm->endpoint = ep_arg;
	r_comm->mode = negotiated.mode;
	r_comm->num_rails = negotiated.num_rails;
	r_comm->tag = ++ep_arg->tag;
	r_comm->min_stripe_size = ofi_nccl_min_stripe_size();

	/* Insert remote EP addresses into the AV of each negotiated rail */
	for (uint16_t rail = 0; rail < r_comm->num_rails; rail++) {
		int ret = fi_av_insert(ep_arg->rails[rail].av.get(), request.ep_names[rail].addr, 1,
				       &r_comm->remote_addrs[rail], 0, NULL);
		if (OFI_UNLIKELY(ret != 1)) {
			NCCL_OFI_WARN("Unable to insert remote address into address vector for device %d rail %u. RC: %s",
				      dev_id, rail, fi_strerror(-ret));
			*error = -EINVAL;
			return nullptr;
		}
	}

	/* Pre-allocated buffers for data path */
	r_comm->nccl_ofi_reqs_fl = new nccl_ofi_freelist(sizeof(nccl_net_ofi_sendrecv_req), 16, 16,
							 NCCL_OFI_MAX_REQUESTS,
							 sendrecv_fl_req_entry_init, NULL,
							 "Sendrecv Recv Communicator Requests",
							 true);

	/*
	 * Setup flush resources if using GPUDirect RDMA unless user disables
	 * flush operations
	 */
	if (!ofi_nccl_gdr_flush_disable() && support_gdr == GDR_SUPPORTED && !nccl_ofi_use_cuda_flush) {
		int ret = r_comm->alloc_and_reg_flush_buff();
		if (OFI_UNLIKELY(ret != 0)) {
			*error = ret;
			return nullptr;
		}
	}

	/* Heads may arrive before the matching irecv, so one receive is posted per SEQ */
	if (r_comm->striped()) {
		for (uint16_t seq = 0; seq < SENDRECV_SEQ_SPACE; seq++) {
			r_comm->head_recvs[seq].comm = r_comm.get();
			r_comm->head_recvs[seq].seq = seq;
			r_comm->post_head_recv(seq);
		}
	}

	if (ep_arg->is_virtual()) {
		NCCL_OFI_INFO(NCCL_NET, "Virtual device %d recv comm %" PRIu64 " accepted: %s on %u rails",
			      dev_id, r_comm->tag, r_comm->striped() ? "STRIPE" : "SINGLE_RAIL",
			      r_comm->num_rails);
	}
	*error = 0;
	return r_comm.release();
}


/*
 * Listen communicator
 */

nccl_net_ofi_sendrecv_listen_comm::~nccl_net_ofi_sendrecv_listen_comm()
{
	delete this->reject_receiver;
	delete this->listener;
}


int nccl_net_ofi_sendrecv_listen_comm::close()
{
	delete this;
	return 0;
}


int nccl_net_ofi_sendrecv_listen_comm::finish_reject()
{
	int ret = this->reject_receiver->test_ready();
	if (ret == CM_CONN_INCOMPLETE) {
		return 0;
	}

	delete this->reject_receiver;
	this->reject_receiver = nullptr;
	this->state = {};
	return ret < 0 ? ret : -EPROTO;
}


int nccl_net_ofi_sendrecv_listen_comm::accept(nccl_net_ofi_recv_comm **recv_comm)
{
	int ret = 0;

	*recv_comm = NULL;

	/* Extract communicator state from listen communicator object */
	save_comm_state_t *comm_state = &this->state;
	auto *r_comm = static_cast<nccl_net_ofi_sendrecv_recv_comm *>(
		static_cast<nccl_net_ofi_recv_comm *>(comm_state->comm));

	/* Retrieve and validate endpoint */
	auto *endpoint = static_cast<nccl_net_ofi_sendrecv_ep_t *>(this->ep.get());
	if (OFI_UNLIKELY(endpoint == NULL)) {
		NCCL_OFI_WARN("Invalid endpoint provided");
		return -EINVAL;
	}

	std::lock_guard eplock(endpoint->ep_lock);

	CHECK_ENDPOINT_ACTIVE(endpoint, "accept");

	/*
	 * Take appropriate actions based on connection stage of communicator.
	 *
	 * Once we have completed the actions for a particular stage, we proceed
	 * to the next one until failure. This is to ensure we make maximum
	 * progress in a single function invocation.
	 */
	nccl_ofi_comm_stage_t stage = comm_state->stage;
	switch (stage) {
	case COMM_CREATE_START:

		comm_state->stage = COMM_CONN_REQ_PENDING;
		[[fallthrough]];

	case COMM_CONN_REQ_PENDING: {

		/* Progress NCCL OFI engine so that connection is accepted */
		ret = endpoint->process_cq();
		if (OFI_UNLIKELY(ret != 0)) {
			return ret;
		}

		if (this->reject_receiver != nullptr) {
			return this->finish_reject();
		}

		/* Check for pending receivers */
		nccl_ofi_cm_receiver *receiver = this->listener->accept();

		if (receiver == nullptr) {
			/* No pending connections */
			return 0;
		}

		/* Validate before any resource is allocated or address inserted */
		sendrecv_conn_info request;
		auto data_pair = receiver->get_conn_msg_data();
		ret = sendrecv_conn_msg_decode(data_pair.first, data_pair.second, false,
					       ofi_nccl_min_stripe_size(), &request);
		if (ret != 0) {
			if (!endpoint->is_virtual()) {
				delete receiver;
				return ret;
			}
			sendrecv_conn_msg reject;
			sendrecv_conn_msg_init(&reject, sendrecv_mode::REJECT, 0, 0, 0);
			receiver->set_conn_resp_msg_data(&reject, sizeof(reject));
			this->reject_receiver = receiver;
			return this->finish_reject();
		}

		/* Prepare receive communicator object for the received peer connection */
		r_comm = nccl_net_ofi_sendrecv_recv_comm::create(endpoint, request, &ret);
		if (OFI_UNLIKELY(r_comm == NULL)) {
			delete receiver;
			return ret;
		}

		comm_state->comm = r_comm;

		r_comm->receiver = receiver;

		/* Prepare connect response message, in the format of the request */
		if (request.legacy) {
			nccl_ofi_connection_info_t conn_resp_msg = { };
			memcpy(conn_resp_msg.ep_name, endpoint->rails[0].local_name.addr,
			       sizeof(conn_resp_msg.ep_name));
			conn_resp_msg.ep_namelen = MAX_EP_ADDR;
			conn_resp_msg.tag = r_comm->tag;
			receiver->set_conn_resp_msg_data(&conn_resp_msg, sizeof(conn_resp_msg));
		} else {
			sendrecv_conn_msg conn_resp_msg;
			sendrecv_conn_msg_init(&conn_resp_msg, r_comm->mode, r_comm->num_rails,
					       static_cast<uint32_t>(r_comm->tag),
					       r_comm->striped() ? r_comm->min_stripe_size : 0);
			for (uint16_t rail = 0; rail < r_comm->num_rails; rail++) {
				const nccl_ofi_addr &name = endpoint->rails[rail].local_name;
				memcpy(conn_resp_msg.ep_names[rail].ep_name, name.addr, MAX_EP_ADDR);
				conn_resp_msg.ep_names[rail].ep_name_len = name.addr_len;
			}
			receiver->set_conn_resp_msg_data(&conn_resp_msg, sizeof(conn_resp_msg));
		}

		comm_state->stage = COMM_CONN_RESP_REQ_PENDING;
	}
		[[fallthrough]];
	case COMM_CONN_RESP_REQ_PENDING:
		/* COMM_CONN_RESP_REQ_PENDING: Wait until connect
		 * response message has been delivered. Afterwards,
		 * cleanup and return receive communicator. */

		/* Progress our engine to get completions */
		ret = endpoint->process_cq();
		if (OFI_UNLIKELY(ret != 0)) {
			return ret;
		}

		ret = r_comm->receiver->test_ready();
		if (ret < 0) {
			/* Error case */
			return ret;
		} else if (ret == CM_CONN_INCOMPLETE) {
			return 0;
		}

		/* If we make it here, receiver is ready. */
		ret = 0;

		/* Free the receiver object */
		delete r_comm->receiver;
		r_comm->receiver = nullptr;

		comm_state->stage = COMM_CONNECTED;
		break;

	case COMM_CONNECTED:
	default:
		NCCL_OFI_WARN("Invalid state of receive communicator object: %d",
			      stage);
		return -EINVAL;
	}

	/* Reset comm state for next accept() call */
	(*comm_state) = { };

	*recv_comm = r_comm;

	return ret;
}


int nccl_net_ofi_sendrecv_ep_t::listen(nccl_net_ofi_conn_handle_t *handle,
				       nccl_net_ofi_listen_comm **listen_comm)
{
	nccl_net_ofi_sendrecv_listen_comm *l_comm = nullptr;

	std::lock_guard eplock(this->ep_lock);

	CHECK_ENDPOINT_ACTIVE(this, "listen");

	/* Retrieve and validate device */
	nccl_net_ofi_sendrecv_device_t *device = this->sendrecv_endpoint_get_device();
	if (OFI_UNLIKELY(device == nullptr)) {
		NCCL_OFI_WARN("Invalid device provided");
		return -EINVAL;
	}

	/* Build listen_comm */
	l_comm = new nccl_net_ofi_sendrecv_listen_comm();

	/* Initialize listen communicator */
	l_comm->type = NCCL_NET_OFI_LISTEN_COMM;
	l_comm->ep = shared_from_this();
	l_comm->dev_id = device->dev_id;

	/* Only a virtual listener accepts the extended connect message */
	l_comm->listener = this->cm->listen(this->is_virtual() ? NCCL_OFI_CM_HANDLE_FORMAT_FLAG : 0);

	/* Build handle */
	*handle = l_comm->listener->get_handle();

	*listen_comm = l_comm;
	return 0;
}


/*
 * Send communicator
 */

int nccl_net_ofi_sendrecv_send_comm::send(void *data, size_t size, int tag_param,
					  nccl_net_ofi_mr_handle_t *mhandle,
					  nccl_net_ofi_req **base_req)
{
	auto *mr_handle = reinterpret_cast<nccl_net_ofi_sendrecv_mr_handle_t *>(mhandle);

	if (this->striped()) {
		return this->send_stripe(data, size, mr_handle, base_req);
	}
	return this->send_single_rail(data, size, mr_handle, base_req);
}


int nccl_net_ofi_sendrecv_send_comm::send_single_rail(void *data, size_t size,
						      nccl_net_ofi_sendrecv_mr_handle_t *mr_handle,
						      nccl_net_ofi_req **base_req)
{
	int ret = 0;
	ssize_t rc = 0;
	nccl_net_ofi_sendrecv_req *req = NULL;
	void *desc = NULL;

	std::lock_guard eplock(endpoint->ep_lock);

	CHECK_ENDPOINT_ACTIVE(endpoint, "send");

	/* Support only NCCL_OFI_MAX_REQUESTS inflight requests. */
	if (OFI_UNLIKELY(this->num_inflight_reqs == NCCL_OFI_MAX_SEND_REQUESTS)) {
		ret = -EINVAL;
		NCCL_OFI_WARN("Can not support more than %d inflight requests",
			      NCCL_OFI_MAX_SEND_REQUESTS);
		goto error;
	}

	/*
	 * TODO: Use NCCL provided tags when using grouped receives aka
	 * props->maxRecvs > 1.
	 */

	/* Allocate NCCL OFI request */
	req = this->alloc_req(this, NCCL_OFI_SENDRECV_SEND);
	if (OFI_UNLIKELY(req == NULL)) {
		ret = -ENOMEM;
		NCCL_OFI_WARN("Unable to get NCCL OFI request for device %d",
			      this->dev_id);
		goto error;
	}

	if (mr_handle != nullptr)
		desc = mr_handle->desc(0);

	NCCL_OFI_TRACE_SEND_SENDRECV(req->dev_id, size, this, 0, req, base_req);

	/*
	 * Try sending data to remote EP; Return NULL request
	 * if not able to send.
	 */
	rc = fi_tsend(endpoint->rails[0].ofi_ep.get(), data, size, desc,
		      this->remote_addrs[0], this->tag, sendrecv_req_get_ofi_context(req));
	if (OFI_UNLIKELY(rc == -FI_EAGAIN)) {
		/* Make progress for next try */
		ret = endpoint->process_cq();
		/* Return NULL request */
		*base_req = NULL;
		goto error;
	}
	else if (OFI_UNLIKELY(rc != 0)) {
		NCCL_OFI_WARN("Could not send request for device %d. RC: %zd",
			      this->dev_id, rc);
		ret = rc;
		goto error;
	}

	sendrecv_req_post_single(req);
	(this->num_inflight_reqs)++;

	/* Set request size */
	req->size = size;

	/* Return request to NCCL */
	*base_req = req;

	goto exit;

 error:
	if (req)
		this->free_req(req, false);
 exit:
	return ret;
}


int nccl_net_ofi_sendrecv_send_comm::send_stripe(void *data, size_t size,
						 nccl_net_ofi_sendrecv_mr_handle_t *mr_handle,
						 nccl_net_ofi_req **base_req)
{
	*base_req = nullptr;
	if (OFI_UNLIKELY(size != 0 && (data == nullptr || mr_handle == nullptr))) {
		NCCL_OFI_WARN("Invalid send buffer or memory handle");
		return -EINVAL;
	}

	std::lock_guard eplock(endpoint->ep_lock);
	CHECK_ENDPOINT_ACTIVE(endpoint, "send");

	drain_retry();
	if (OFI_UNLIKELY(fatal || closing)) {
		return -ECONNABORTED;
	}
	/* A null request tells NCCL to retry once earlier messages are reclaimed */
	if (!window.admit()) {
		return 0;
	}

	nccl_net_ofi_sendrecv_req *req = start_req(this, NCCL_OFI_SENDRECV_SEND, true);
	if (OFI_UNLIKELY(req == nullptr)) {
		return -ENOMEM;
	}

	const uint64_t seq = req->msg_idx % SENDRECV_SEQ_SPACE;
	nccl_net_ofi_sendrecv_context &head = req->ctx[0];

	req->size = size;
	req->mr = mr_handle;
	req->data = data;
	req->length = size;
	req->primary_rail = sendrecv_primary_rail(seq, num_rails);
	req->schedule = sendrecv_make_stripe_schedule(size, num_rails, min_stripe_size);
	req->num_ops = 1 + req->schedule.count;
	req->posting_complete = true;
	head.rail = req->primary_rail;

	sendrecv_post_op op;
	op.kind = sendrecv_post_op::SEND_HEAD;
	op.rail = req->primary_rail;
	op.addr = remote_addrs[req->primary_rail];
	op.tag = sendrecv_make_tag(true, false, seq, 0, 0, static_cast<uint32_t>(tag));
	op.cq_data = size;
	op.context = &head.ofi_ctx;
	op.req_ctx = &head;
	op.posted_flag = &head.posted;
	op.releases_stripes = true;
	submit(op);

	*base_req = req;
	return 0;
}


void nccl_net_ofi_sendrecv_send_comm::release_stripes(nccl_net_ofi_sendrecv_req *req)
{
	const uint64_t seq = req->msg_idx % SENDRECV_SEQ_SPACE;

	req->stripes_released = true;
	for (uint16_t i = 0; i < req->schedule.count; i++) {
		const uint16_t rail = (req->primary_rail + i) % num_rails;
		nccl_net_ofi_sendrecv_context &context = req->ctx[1 + i];

		context.rail = rail;
		sendrecv_post_op op;
		op.kind = sendrecv_post_op::SEND;
		op.rail = rail;
		op.buffer = static_cast<char *>(req->data) +
			    sendrecv_stripe_offset(req->schedule, i);
		op.length = sendrecv_stripe_length(req->schedule, req->length, i);
		op.desc = req->mr != nullptr ? req->mr->desc(rail) : nullptr;
		op.addr = remote_addrs[rail];
		op.tag = sendrecv_make_tag(false, true, seq, i, req->schedule.count - 1,
					   static_cast<uint32_t>(tag));
		op.context = &context.ofi_ctx;
		op.req_ctx = &context;
		op.posted_flag = &context.posted;
		submit(op);
	}
}


int nccl_net_ofi_sendrecv_send_comm::close()
{
	/* Retrieve and validate endpoint */
	if (OFI_UNLIKELY(endpoint == NULL)) {
		NCCL_OFI_WARN("Invalid endpoint provided");
		return -EINVAL;
	}

	sendrecv_comm_drain_for_close(this, "send_comm");

	delete this;

	return 0;
}

nccl_net_ofi_sendrecv_send_comm::~nccl_net_ofi_sendrecv_send_comm()
{
	delete this->connector;
}

nccl_net_ofi_sendrecv_send_comm::nccl_net_ofi_sendrecv_send_comm()
	: sendrecv_comm_state(true)
{
	type = NCCL_NET_OFI_SEND_COMM;
}


/**
 * Update send comm information from the conn response message received from
 * accept(): adopt the receiver's mode, rail count and COMM_ID, and insert
 * the peer address of each rail.
 */
int nccl_net_ofi_sendrecv_send_comm::process_conn_resp(const void *data, size_t size)
{
	sendrecv_conn_info response;
	int ret = sendrecv_conn_msg_decode(data, size, true, ofi_nccl_min_stripe_size(),
					   &response);
	if (ret != 0) {
		return ret;
	}
	ret = sendrecv_conn_resp_check(this->legacy_request, endpoint->num_rails, response);
	if (ret != 0) {
		return ret;
	}

	this->mode = response.mode;
	this->num_rails = response.num_rails;
	this->tag = response.comm_id;
	this->min_stripe_size = response.min_stripe_size;

	/* Insert remote address into AV */
	for (uint16_t rail = 0; rail < this->num_rails; rail++) {
		ret = fi_av_insert(endpoint->rails[rail].av.get(), response.ep_names[rail].addr, 1,
				   &this->remote_addrs[rail], 0, NULL);
		if (OFI_UNLIKELY(ret != 1)) {
			NCCL_OFI_WARN("Unable to insert remote address into address vector for device %d rail %u. RC: %d",
				      this->dev_id, rail, ret);
			return -EINVAL;
		}
	}

	if (endpoint->is_virtual()) {
		NCCL_OFI_INFO(NCCL_NET, "Virtual device %d send comm connected: %s on %u rails",
			      this->dev_id, this->striped() ? "STRIPE" : "SINGLE_RAIL",
			      this->num_rails);
	}
	return 0;
}


int nccl_net_ofi_sendrecv_ep_t::connect(nccl_net_ofi_conn_handle_t *handle,
					nccl_net_ofi_send_comm **send_comm,
					int trafficClass)
{
	int ret = 0;
	*send_comm = nullptr;

	std::lock_guard eplock(this->ep_lock);

	CHECK_ENDPOINT_ACTIVE(this, "connect");

	/* Retrieve and validate devices */
	nccl_net_ofi_sendrecv_device_t *device = this->sendrecv_endpoint_get_device();
	if (OFI_UNLIKELY(device == nullptr)) {
		NCCL_OFI_WARN("Error accessing devices array. Devices array has not been initialized.");
		return -EINVAL;
	}

	/* Extract connection state of the communicator */
	save_comm_state_t *comm_state = &(handle->state);
	auto *s_comm = static_cast<nccl_net_ofi_sendrecv_send_comm *>(
		static_cast<nccl_net_ofi_send_comm *>(comm_state->comm));

	/* Connection establishment is not done yet */
	if (comm_state->stage == COMM_CONNECTED) {
		NCCL_OFI_WARN("Handle %p object already has an active send communicator (%p).",
			      handle, s_comm);
		return -EINVAL;
	}

	if (s_comm == nullptr) {
		/* Build send_comm */
		auto new_comm = std::make_unique<nccl_net_ofi_sendrecv_send_comm>();
		new_comm->ep = shared_from_this();
		new_comm->dev_id = device->dev_id;
		new_comm->endpoint = this;

		/* Pre-allocated buffers for data path */
		new_comm->nccl_ofi_reqs_fl = new nccl_ofi_freelist(sizeof(nccl_net_ofi_sendrecv_req),
								   16, 16, NCCL_OFI_MAX_SEND_REQUESTS,
								   sendrecv_fl_req_entry_init, NULL,
								   "Sendrecv Send Communicator Requests",
								   true);

		/* Only a listener that advertises the extended format may receive it */
		new_comm->legacy_request = !this->is_virtual() ||
			(handle->comm_id & NCCL_OFI_CM_HANDLE_FORMAT_FLAG) == 0;
		if (new_comm->legacy_request) {
			nccl_ofi_connection_info_t conn_info = { };
			memcpy(conn_info.ep_name, this->rails[0].local_name.addr, MAX_EP_ADDR);
			conn_info.ep_namelen = this->rails[0].local_name.addr_len;
			new_comm->connector = this->cm->connect(*handle, &conn_info, sizeof(conn_info));
		} else {
			sendrecv_conn_msg conn_info;
			sendrecv_conn_msg_init(&conn_info, sendrecv_mode::STRIPE, this->num_rails, 0,
					       ofi_nccl_min_stripe_size());
			for (uint16_t rail = 0; rail < this->num_rails; rail++) {
				memcpy(conn_info.ep_names[rail].ep_name, this->rails[rail].local_name.addr,
				       MAX_EP_ADDR);
				conn_info.ep_names[rail].ep_name_len = this->rails[rail].local_name.addr_len;
			}
			new_comm->connector = this->cm->connect(*handle, &conn_info, sizeof(conn_info));
		}
		s_comm = new_comm.release();
		comm_state->comm = s_comm;
		comm_state->stage = COMM_CONN_REQ_PENDING;
	}

	/* Progress our engine to get completions */
	ret = this->process_cq();
	if (ret == 0) {
		/* Test for completed connection */
		ret = s_comm->connector->test_ready();
	}
	if (ret == CM_CONN_INCOMPLETE) {
		/* Not done yet. Connection state is saved in the handle */
		return 0;
	}

	if (ret == CM_CONN_COMPLETE) {
		/* Populate info from connect response message */
		auto data_pair = s_comm->connector->get_conn_resp_msg_data();
		ret = s_comm->process_conn_resp(data_pair.first, data_pair.second);
	}
	if (ret != 0) {
		(*comm_state) = { };
		delete s_comm;
		return ret;
	}

	delete s_comm->connector;
	s_comm->connector = nullptr;
	comm_state->stage = COMM_CONNECTED;

	// TODO: Integrate the trafficClass by potentially storing it in the send_comm
	// structure or a endpoint structure.
	*send_comm = s_comm;

	return 0;
}


/*
 * Endpoint, domain and device
 */

bool nccl_net_ofi_sendrecv_ep_t::is_virtual() const
{
	return this->sendrecv_endpoint_get_device()->is_virtual();
}


nccl_net_ofi_sendrecv_ep_t::~nccl_net_ofi_sendrecv_ep_t()
{
	if (this->cm) {
		delete this->cm;
		this->cm = nullptr;
	}

	int dev_id = this->domain->get_device()->dev_id;
	for (uint16_t rail_id = 0; rail_id < this->num_rails; rail_id++) {
		nccl_ofi_ofiutils_ep_release(this->rails[rail_id].ofi_ep, this->rails[rail_id].av,
					     dev_id);
	}
}


std::shared_ptr<nccl_net_ofi_ep_t> nccl_net_ofi_sendrecv_domain_t::create_endpoint()
{
	/* Allocate endpoint. Pass shared_from_this() so the ep
	 * holds a shared_ptr to this domain */
	return std::make_shared<nccl_net_ofi_sendrecv_ep_t>(
		std::static_pointer_cast<nccl_net_ofi_sendrecv_domain_t>(shared_from_this()));
}


nccl_net_ofi_sendrecv_ep_t::nccl_net_ofi_sendrecv_ep_t(
	std::shared_ptr<nccl_net_ofi_sendrecv_domain_t> domain_arg)
	: nccl_net_ofi_ep_t(domain_arg),
	  num_rails(domain_arg->num_rails)
{
	nccl_net_ofi_sendrecv_device_t *device = nullptr;

	device = domain_arg->sendrecv_domain_get_device();
	assert(device != nullptr);

	/* Initialize endpoint tag */
	this->tag = 0;
	this->max_tag = device->max_tag;

	for (uint16_t rail_id = 0; rail_id < this->num_rails; rail_id++) {
		nccl_net_ofi_sendrecv_ep_rail &rail = this->rails[rail_id];
		ofi_domain_ptr &ofi_domain = domain_arg->domain_rails[rail_id];

		/* Create the completion queue */
		struct fi_cq_attr cq_attr = {};
		cq_attr.format = FI_CQ_FORMAT_TAGGED;
		cq_attr.size = ofi_nccl_cq_size();
		auto cq_result = nccl_ofi_ofiutils_cq_create(ofi_domain, &cq_attr);
		if (OFI_UNLIKELY(cq_result.is_failure())) {
			NCCL_OFI_WARN("Couldn't open CQ on rail %u. RC: %d, ERROR: %s", rail_id,
				      cq_result.error_code, fi_strerror(-cq_result.error_code));
			throw std::runtime_error("SEND RECV endpoint constructor: ofi cq creation failed");
		}
		rail.cq = std::move(cq_result.resource);

		auto av_result = nccl_ofi_ofiutils_av_create(ofi_domain);
		if (OFI_UNLIKELY(av_result.is_failure())) {
			throw std::runtime_error("sendrecv endpoint constructor: failed to init av");
		}
		rail.av = std::move(av_result.resource);

		auto ep_result = nccl_ofi_ofiutils_ep_create(device->device_rails[rail_id].info,
							     ofi_domain, rail.av, rail.cq);
		if (OFI_UNLIKELY(ep_result.is_failure())) {
			throw std::runtime_error("sendrecv endpoint constructor: failed to init endpoint");
		}
		rail.ofi_ep = std::move(ep_result.resource);

		rail.local_name.addr_len = MAX_EP_ADDR;
		int ret = fi_getname(&rail.ofi_ep->fid, rail.local_name.addr,
				     &rail.local_name.addr_len);
		if (ret == -FI_ETOOSMALL) {
			NCCL_OFI_WARN("Endpoint's address length (%zu) is larger than supplied buffer length (%d)",
				      rail.local_name.addr_len, MAX_EP_ADDR);
			throw std::runtime_error("sendrecv endpoint constructor: fi_getname failed");
		} else if (ret != 0) {
			NCCL_OFI_WARN("Call to fi_getname() failed with RC: %d, ERROR: %s",
				      ret, fi_strerror(-ret));
			throw std::runtime_error("sendrecv endpoint constructor: fi_getname failed");
		}

		/* Insert local EP address to AV. This will be used to issue local read operations */
		ret = fi_av_insert(rail.av.get(), rail.local_name.addr, 1, &rail.self_addr, 0, NULL);
		if (OFI_UNLIKELY(ret != 1)) {
			NCCL_OFI_WARN("Unable to insert local address into address vector for device %d rail %u.",
				      device->dev_id, rail_id);
			throw std::runtime_error("sendrecv endpoint constructor: failed to insert local address");
		}
	}

	/* Physical endpoints keep master's connect-message buffers */
	size_t conn_msg_size = this->is_virtual() ? sizeof(sendrecv_conn_msg) :
		sizeof(nccl_ofi_connection_info_t);
	this->cm = new nccl_ofi_connection_manager(*domain_arg, *this, conn_msg_size);
}


nccl_net_ofi_sendrecv_domain_t::~nccl_net_ofi_sendrecv_domain_t()
{
	/* Check for leaked endpoints. With weak_ptr entries, expired
	 * entries are harmless (stale cache). But a live weak_ptr
	 * means a comm still holds a shared_ptr to an ep, which
	 * indicates a leak. */
	for (auto &entry : this->ep_table) {
		if (!entry.second.expired()) {
			NCCL_OFI_INFO(NCCL_NET,
				       "Endpoint for key %ld is still alive at SENDRECV domain cleanup",
				       entry.first);
		}
	}
	this->release_all_ep();
}


nccl_net_ofi_sendrecv_domain_t::nccl_net_ofi_sendrecv_domain_t(nccl_net_ofi_sendrecv_device_t *device_arg,
							       unsigned int domain_key_arg)
	: nccl_net_ofi_domain_t(device_arg, domain_key_arg),
	  num_rails(device_arg->num_rails)
{
	for (uint16_t rail = 0; rail < this->num_rails; rail++) {
		auto domain_result = nccl_ofi_ofiutils_domain_create(
			device_arg->device_rails[rail].fabric, device_arg->device_rails[rail].info);
		if (OFI_UNLIKELY(domain_result.is_failure())) {
			NCCL_OFI_WARN("Couldn't open a fabric access domain on rail %u. RC: %d, ERROR: %s",
				      rail, domain_result.error_code,
				      fi_strerror(-domain_result.error_code));
			throw std::runtime_error("SENDRECV domain constructor: domain creation failed");
		}
		this->domain_rails[rail] = std::move(domain_result.resource);
	}
}


nccl_net_ofi_domain_t *nccl_net_ofi_sendrecv_device_t::create_domain(unsigned int domain_key)
{
	auto *domain = new nccl_net_ofi_sendrecv_domain_t(this, domain_key);

	return domain;
}


int nccl_net_ofi_sendrecv_device_t::sendrecv_device_prepare_for_connection()
{
	int ret = 0;
	int ofi_tag_leading_zeroes = 0, ofi_tag_bits_for_ring_id = 64;

	/* Determine if any tag bits are used by provider */
	while (!((this->info->ep_attr->mem_tag_format << ofi_tag_leading_zeroes++) &
		 static_cast<uint64_t>(OFI_HIGHEST_TAG_BIT)) &&
	       (ofi_tag_bits_for_ring_id >= MIN_TAG_BITS_FOR_RING_ID)) {
		ofi_tag_bits_for_ring_id--;
	}

	if (OFI_UNLIKELY(ofi_tag_bits_for_ring_id < MIN_TAG_BITS_FOR_RING_ID)) {
		NCCL_OFI_WARN("Provider %s does not provide enough tag bits %d for ring ID. Minimum required is %d",
			      this->info->fabric_attr->prov_name,
			      ofi_tag_bits_for_ring_id,
			      MIN_TAG_BITS_FOR_RING_ID);
		return -EINVAL;
	}

	/* Set maximum tag information; Reserving 1 bit for control information.
	 * Clamped so that a COMM_ID always fits the 32-bit field of the extended
	 * connect message, and the 31-bit STRIPE tag field on a virtual device. */
	this->max_tag = std::min<uint64_t>((1ULL << (ofi_tag_bits_for_ring_id - 1)) - 1,
					   this->is_virtual() ? SENDRECV_TAG_COMM_ID_MASK :
					   UINT32_MAX);

	return ret;
}


nccl_net_ofi_sendrecv_device_t::~nccl_net_ofi_sendrecv_device_t()
{
	/* Check for leaked domains. Expired weak_ptrs are harmless
	 * stale cache entries. Live ones indicate a leak. */
	for (auto &entry : this->domain_table) {
		if (!entry.second.expired()) {
			NCCL_OFI_INFO(NCCL_NET,
				       "Domain for key %u is still alive at SENDRECV device cleanup",
				       entry.first);
		}
	}
	this->release_all_domain_and_ep();

	for (auto &rail : this->device_rails) {
		if (rail.info != nullptr) {
			fi_freeinfo(rail.info);
			rail.info = nullptr;
		}
	}
}


void nccl_net_ofi_sendrecv_device_t::init_rails(const std::vector<struct fi_info *> &infos)
{
	for (uint16_t rail = 0; rail < this->num_rails; rail++) {
		/* Set device provider */
		this->device_rails[rail].info = fi_dupinfo(infos[rail]);
		if (!this->device_rails[rail].info) {
			NCCL_OFI_WARN("Failed to duplicate NIC info struct");
			throw std::runtime_error("SENDRECV device constructor: fi_dupinfo failed");
		}
		/* Keep each rail's info standalone */
		this->device_rails[rail].info->next = nullptr;

		/* Create fabric */
		auto fabric_result = nccl_ofi_ofiutils_fabric_create(this->device_rails[rail].info);
		if (OFI_UNLIKELY(fabric_result.is_failure())) {
			NCCL_OFI_WARN("Couldn't open a fabric provider using ofiutils helper. RC: %d, ERROR: %s",
				      fabric_result.error_code, fi_strerror(-fabric_result.error_code));
			throw std::runtime_error("SENDRECV device constructor: fabric creation failed");
		}
		this->device_rails[rail].fabric = std::move(fabric_result.resource);
	}

	this->info = this->device_rails[0].info;
	this->prov_name = this->info->fabric_attr->prov_name;

	int ret = this->sendrecv_device_prepare_for_connection();
	if (ret != 0) {
		NCCL_OFI_WARN("preparing for connection failed: %s",
			      strerror(-ret));
		throw std::runtime_error("SENDRECV device constructor: connection prep failed");
	}
}

/**
 * Create a physical sendrecv device object
 */
nccl_net_ofi_sendrecv_device_t::nccl_net_ofi_sendrecv_device_t(nccl_net_ofi_plugin_t *plugin_arg,
							       int device_id,
							       struct fi_info *info_arg)
	: nccl_net_ofi_device_t(plugin_arg, device_id, info_arg),
	  num_rails(1)
{
	this->init_rails({info_arg});
}

/**
 * Create a virtual sendrecv device object
 */
nccl_net_ofi_sendrecv_device_t::nccl_net_ofi_sendrecv_device_t(
	nccl_net_ofi_plugin_t *plugin_arg, int device_id,
	const std::vector<int> &backing_devs_arg, const std::vector<struct fi_info *> &infos)
	: nccl_net_ofi_device_t(plugin_arg, device_id, infos.at(0)),
	  num_rails(static_cast<uint16_t>(infos.size())),
	  backing_devs(backing_devs_arg)
{
	if (this->num_rails < 2 || this->num_rails > SENDRECV_MAX_NUM_RAILS ||
	    this->backing_devs.size() != this->num_rails) {
		throw std::runtime_error("SENDRECV virtual device constructor: invalid rail count");
	}
	this->init_rails(infos);
}

static void sendrecv_get_hints(struct fi_info *hints, int req_gdr)
{
	hints->caps = FI_LOCAL_COMM | FI_REMOTE_COMM | FI_TAGGED | FI_MSG;
	hints->domain_attr->mr_mode = FI_MR_LOCAL | FI_MR_ENDPOINT;
	hints->domain_attr->mr_key_size = (size_t) ofi_nccl_mr_key_size();

	if (req_gdr) {
		hints->caps |= FI_HMEM;
		if (!nccl_ofi_use_cuda_flush) {
			hints->caps |= FI_RMA | FI_READ;
		}
		/*
		 * Set MR mode bits to indicate that application allows
		 * registration of both local and device memory buffers
		 * and can support the endpoint memory registration model
		 */
		hints->domain_attr->mr_mode |= FI_MR_HMEM;
	}

	hints->mode = FI_CONTEXT | FI_CONTEXT2;

	hints->ep_attr->type = FI_EP_RDM;

	hints->domain_attr->threading = FI_THREAD_SAFE;

	/* We hard poll for completion, but if a provider is faster with async
	 * progress, then we don't really care and should let it do that. At
	 * least one provider has an issue with progress manual and internal
	 * acks during shutdown, so allow users to override requested model. */
	hints->domain_attr->control_progress = nccl_ofi_translate_progress_enum(ofi_nccl_progress_model.get());
	hints->domain_attr->data_progress = nccl_ofi_translate_progress_enum(ofi_nccl_progress_model.get());

	/* Set MR mode bits to indicate FI_MR_BASIC registration */
	hints->domain_attr->mr_mode |= FI_MR_VIRT_ADDR | FI_MR_ALLOCATED | FI_MR_PROV_KEY;

	hints->tx_attr->msg_order = FI_ORDER_SAS;
	hints->rx_attr->msg_order = FI_ORDER_SAS;
}


nccl_net_ofi_sendrecv_plugin_t::~nccl_net_ofi_sendrecv_plugin_t()
{
	if (this->provider_list != nullptr) {
		fi_freeinfo(this->provider_list);
	}
}


int nccl_net_ofi_sendrecv_plugin_t::complete_init()
{
	struct fi_info *info;
	size_t dev_id = 0;
	int ret;

	/* Allocate and initialize nccl_net devices */
	info = this->provider_list;
	while (dev_id != this->get_num_physical_devices()) {
		if (!info) {
			NCCL_OFI_WARN("Insufficient Libfabric devices found");
			return -EINVAL;
		}

		auto *device = new nccl_net_ofi_sendrecv_device_t(this,
								  static_cast<int>(dev_id),
								  info);

		ret = this->assign_device(dev_id, device);
		if (ret != 0) {
			NCCL_OFI_WARN("Assigning device %li failed", dev_id);
			return ret;
		}

		dev_id++;
		info = info->next;
	}

	if (ofi_nccl_sendrecv_auto_fusion() && nccl_net_ofi_net_api_version >= 12 &&
	    this->supports_vdevices()) {
		this->configure_auto_fusion();
	}

	return 0;
}


bool nccl_net_ofi_sendrecv_plugin_t::supports_vdevices() const
{
	/* Duplicated provider entries share a NIC and carry no PCI information,
	 * so NCCL cannot place a vNIC built from them */
	return ofi_nccl_nic_dup_conns.get() <= 1;
}


int nccl_net_ofi_sendrecv_plugin_t::validate_vdevice(const std::vector<int> &backing_devs,
						     std::vector<struct fi_info *> *infos) const
{
	const size_t num_physical = this->get_num_physical_devices();

	infos->clear();

	if (backing_devs.size() < 2 || backing_devs.size() > SENDRECV_MAX_NUM_RAILS) {
		NCCL_OFI_WARN("Rejecting virtual device of %zu NICs: SENDRECV fuses 2 to %d NICs",
			      backing_devs.size(), SENDRECV_MAX_NUM_RAILS);
		return -EINVAL;
	}

	for (size_t i = 0; i < backing_devs.size(); i++) {
		const int id = backing_devs[i];
		if (id < 0 || static_cast<size_t>(id) >= num_physical) {
			NCCL_OFI_WARN("Rejecting virtual device: %d is not a physical device", id);
			return -EINVAL;
		}
		if (std::find(backing_devs.begin(), backing_devs.begin() + i, id) !=
		    backing_devs.begin() + i) {
			NCCL_OFI_WARN("Rejecting virtual device: physical device %d is listed twice", id);
			return -EINVAL;
		}

		auto *device = static_cast<nccl_net_ofi_sendrecv_device_t *>(this->get_device(id));
		if (OFI_UNLIKELY(device == nullptr)) {
			NCCL_OFI_WARN("Rejecting virtual device: physical device %d is not initialized", id);
			return -EINVAL;
		}
		const char *reason = nullptr;
		if (!sendrecv_vdevice_rail_supported(device->info, &reason)) {
			NCCL_OFI_WARN("Rejecting virtual device: physical device %d cannot carry a STRIPE rail (%s)",
				      id, reason);
			return -EINVAL;
		}
		infos->push_back(device->info);
	}

	return 0;
}


int nccl_net_ofi_sendrecv_plugin_t::make_vdevice(const std::vector<int> &backing_devs,
						 int *dev_id)
{
    NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "Making virtual device with backing devices: %s",
                  [&backing_devs]() {
                      std::string members;
                      for (int id : backing_devs) {
                          members += (members.empty() ? "" : ",") + std::to_string(id);
                      }
                      return members.c_str();
                  }());
	std::vector<struct fi_info *> infos;
	int ret = this->validate_vdevice(backing_devs, &infos);
	if (ret != 0) {
		return ret;
	}

	ret = this->add_vdevice(backing_devs, [&](int new_id) -> nccl_net_ofi_device_t * {
		return new nccl_net_ofi_sendrecv_device_t(this, new_id, backing_devs, infos);
	}, dev_id);
	if (ret == 0) {
		std::string members;
		for (int id : backing_devs) {
			members += (members.empty() ? "" : ",") + std::to_string(id);
		}
		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "Virtual device %d fuses physical devices %s",
			      *dev_id, members.c_str());
	}
	return ret;
}


/* Name NCCL sees in getProperties(), and matches against NCCL_NET_FORCE_MERGE */
static const char *sendrecv_info_device_name(const struct fi_info *info)
{
	if (info->nic != nullptr && info->nic->device_attr != nullptr &&
	    info->nic->device_attr->name != nullptr) {
		return info->nic->device_attr->name;
	}
	return info->domain_attr->name;
}


static bool sendrecv_info_numa_node(const struct fi_info *info, int *numa_node)
{
	if (info->nic == nullptr || info->nic->bus_attr == nullptr ||
	    info->nic->bus_attr->bus_type != FI_BUS_PCI) {
		return false;
	}

	const struct fi_pci_attr &pci = info->nic->bus_attr->attr.pci;
	char path[128];
	snprintf(path, sizeof(path), "/sys/bus/pci/devices/%04x:%02x:%02x.%01x/numa_node",
		 pci.domain_id, pci.bus_id, pci.device_id, pci.function_id);

	FILE *file = fopen(path, "r");
	if (file == nullptr) {
		return false;
	}
	int matched = fscanf(file, "%d", numa_node);
	fclose(file);
	return matched == 1;
}


void nccl_net_ofi_sendrecv_plugin_t::configure_auto_fusion()
{
	if (getenv("NCCL_NET_FORCE_MERGE") != nullptr || getenv("NCCL_NET_MERGE_LEVEL") != nullptr) {
		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET,
			      "Automatic NIC fusion skipped: NCCL merge settings are user-set");
		return;
	}

	const size_t num_physical = this->get_num_physical_devices();
	std::vector<std::string> names(num_physical);
	std::map<std::string, int> id_by_domain;
	for (size_t id = 0; id < num_physical; id++) {
		auto *device = static_cast<nccl_net_ofi_sendrecv_device_t *>(this->get_device(id));
		if (OFI_UNLIKELY(device == nullptr)) {
			NCCL_OFI_INFO(NCCL_INIT | NCCL_NET,
				      "Automatic NIC fusion skipped: device %zu is not initialized", id);
			return;
		}
		names[id] = sendrecv_info_device_name(device->info);
		id_by_domain[device->info->domain_attr->name] = static_cast<int>(id);
	}
	if (std::set<std::string>(names.begin(), names.end()).size() != num_physical ||
	    id_by_domain.size() != num_physical) {
		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET,
			      "Automatic NIC fusion skipped: device names are not unique");
		return;
	}

	/* A scratch topology assigns each GPU its closest NICs; devices are not rebuilt from it */
	std::vector<std::vector<int>> groups;
	nccl_ofi_topo_t *scratch = nccl_ofi_topo_create();
	int ret = scratch != nullptr ? nccl_ofi_topo_populate(scratch, this->provider_list) : -ENOMEM;
	if (ret == 0) {
		ret = nccl_ofi_topo_group(scratch);
	}
	if (ret == 0) {
		nccl_ofi_topo_data_iterator_t iter;
		ret = nccl_ofi_topo_set_to_begin(scratch, &iter);
		struct fi_info *list;
		while (ret == 0 && (list = nccl_ofi_topo_next_info_list(&iter)) != nullptr) {
			std::vector<int> group;
			for (struct fi_info *info = list; info != nullptr; info = info->next) {
				auto it = id_by_domain.find(info->domain_attr->name);
				if (it != id_by_domain.end()) {
					group.push_back(it->second);
				}
			}
			groups.push_back(std::move(group));
		}
	}
	nccl_ofi_topo_free(scratch);
	if (ret != 0) {
		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET,
			      "Automatic NIC fusion skipped: unable to build the NIC topology (%d)", ret);
		return;
	}

	/* A force-merge failure is fatal in NCCL, so only emit groups makeVDevice accepts */
	std::vector<std::vector<std::string>> merge_groups;
	for (const auto &chunk : sendrecv_fusion_split_groups(groups)) {
		std::vector<struct fi_info *> infos;
		if (this->validate_vdevice(chunk, &infos) != 0) {
			continue;
		}

		int first_numa = 0;
		bool same_numa = sendrecv_info_numa_node(infos[0], &first_numa);
		for (size_t i = 1; same_numa && i < infos.size(); i++) {
			int numa = 0;
			same_numa = sendrecv_info_numa_node(infos[i], &numa) && numa == first_numa;
		}
		if (!same_numa) {
			NCCL_OFI_INFO(NCCL_INIT | NCCL_NET,
				      "Automatic NIC fusion: not fusing %s, NICs are not on one known NUMA node",
				      names[chunk[0]].c_str());
			continue;
		}

		std::vector<std::string> group_names;
		for (int id : chunk) {
			group_names.push_back(names[id]);
		}
		merge_groups.push_back(std::move(group_names));
	}

	if (merge_groups.empty()) {
		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "Automatic NIC fusion: no GPU has several NICs");
		return;
	}

	std::string value = sendrecv_fusion_force_merge_value(merge_groups);
	env_manager::getInstance().insert_envvar("NCCL_NET_FORCE_MERGE", value, false);
	NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "Automatic NIC fusion: NCCL_NET_FORCE_MERGE=%s",
		      value.c_str());
}


int nccl_net_ofi_sendrecv_init(const char *provider_filter,
			       nccl_net_ofi_plugin_t **plugin_p,
			       const nccl_ofi_topo_t *topo)
{
	int ret = 0;
	struct fi_info *provider_list = NULL;
	unsigned int num_providers;
	nccl_net_ofi_sendrecv_plugin_t *plugin = NULL;
	struct fi_info *hints;

	hints = fi_allocinfo();
	if (hints == NULL) {
		NCCL_OFI_WARN("Allocation of fi_info failed");
		return -FI_ENOMEM;
	}

	if (nccl_ofi_dmabuf_viable()) {
		sendrecv_get_hints(hints, true);
		ret = nccl_ofi_ofiutils_get_providers(provider_filter,
						      FI_VERSION(1, 20),
						      hints,
						      &provider_list,
						      &num_providers);
		if (ret == 0) {
			NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET, "Using Libfabric 1.20 API, with DMA-BUF support");
			support_gdr = GDR_UNKNOWN;
			goto found;
		}
	}

	sendrecv_get_hints(hints, true);
	ret = nccl_ofi_ofiutils_get_providers(provider_filter, FI_VERSION(1, 18), hints,
					      &provider_list, &num_providers);
	if (ret == 0) {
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
		goto found;
	}

	sendrecv_get_hints(hints, true);
	ret = nccl_ofi_ofiutils_get_providers(provider_filter, FI_VERSION(1, 6), hints,
					      &provider_list, &num_providers);
	if (ret == 0) {
		NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET,
			       "Using Libfabric 1.6 API, with GPUDirect RDMA support");
		support_gdr = GDR_SUPPORTED;
		goto found;
	}

	sendrecv_get_hints(hints, false);
	ret = nccl_ofi_ofiutils_get_providers(provider_filter, FI_VERSION(1, 6), hints,
					      &provider_list, &num_providers);
	if (ret == 0) {
		NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET,
			       "Using Libfabric 1.6 API, without GPUDirect RDMA support");
		support_gdr = GDR_UNSUPPORTED;
		goto found;
	}

	ret = -FI_ENODATA;
found:
	fi_freeinfo(hints);
	if (ret != 0 && ret != -FI_ENODATA) {
		NCCL_OFI_WARN("OFI fi_getinfo() call failed: %s", fi_strerror(ret));
		return ret;
	}
	if (provider_list == NULL) {
		return -FI_ENODATA;
	}

	/* The TCP provider in Libfabric versions prior to 2.2.0
	 * erroneously requires a unique MR key even when FI_RMA
	 * capabilities are not requested. Because we use local MRs
	 * even if the provider does not require FI_MR_LOCAL and
	 * because Libfabric clears the FI_MR_PROV_KEY mr_mode when
	 * FI_RMA is not requested, we pass 0 as the mr key for all
	 * registrations, tripping the TCP bug.
	 * On versions of Libfabric before the bug is fixed, we
	 * request FI_RMA capabilities from the tcp provider even
	 * though we don't need it, so that we see the cleared
	 * FI_MR_PROV_KEY, fi_mr_key() returns the passed key, and
	 * everyone is happy (modulo a potential slight performance
	 * hit for having the emulated RMA operations loaded).
	 */
	if (FI_VERSION_LT(fi_version(), FI_VERSION(2, 2)) &&
			strcmp(provider_list->fabric_attr->prov_name, "tcp") == 0) {
		struct fi_info *iter = provider_list;
		while (iter != NULL) {
			iter->caps |= FI_RMA;
			iter = iter->next;
		}
	}
	support_fi_rma = ((provider_list->caps & FI_RMA) != 0);

	/* Allow for multiple virtual nics per nic to increase
	 * throughput for NICs that do not handle single QP situations
	 * well. */
	if (ofi_nccl_nic_dup_conns.get() > 1) {
		struct fi_info *input_iter, *tmp, *output_head, *output_tail;

		/* The goal of the next chunk of code is to make
		 * provider_list contain the existing providr
		 * structures nic_dup_conns times each.  We start by
		 * multiplying the number of devices (ie, the size of
		 * the provider_list array) by nic_dup_conns.  We then
		 * iterate over a new info list, adding that number of
		 * devices by repeatedly copying the entries in the
		 * original list.
		 *
		 * If the input list was info objects A, B, C and
		 * dup_conns was 2, the output array (ie, provider_list
		 * at the end) will be A, B, C, A, B, C.
		 *
		 * Note that this isn't entirely sufficient to get
		 * NCCL to use all the connections.  We must also fake
		 * the locality of the info structures so that they
		 * look like more appealing paths; see the dup_conns
		 * code in the PCIe path discovery logic.
		 */
		num_providers *= ofi_nccl_nic_dup_conns.get();

		input_iter = NULL;
		output_head = output_tail = NULL;
		for (size_t i = 0 ; i < num_providers ; i++) {
			/* note that because we'll iterate through
			   provider_list multiple times (because
			   num_providers is already multiplied by
			   nic_dup_conns), this check has to be in the
			   for loop.  Each time we reach the end of
			   the list, we'll see iter as NULL and
			   restart. */
			if (!input_iter)
				input_iter = provider_list;

			tmp = fi_dupinfo(input_iter);
			if (!tmp) {
				NCCL_OFI_WARN("DUP_CONNS fi_dupinfo failed.");
				return -ENOMEM;
			}
			/* just in case */
			tmp->next = NULL;

			/* locality doesn't really make sense for dup_conns
			 * usage (such as P3dn), and having a bunch of NICs have
			 * the same PCI path confuses NCCL into thinking they're
			 * the same NIC).  So dump the PCI information.
			 */
			tmp->nic = NULL;

			if (!output_head)
				output_head = tmp;

			if (!output_tail) {
				output_tail = tmp;
			} else {
				output_tail->next = tmp;
				output_tail = tmp;
			}

			input_iter = input_iter->next;
		}

		fi_freeinfo(provider_list);
		provider_list = output_head;

		NCCL_OFI_INFO(NCCL_INIT, "DUP_CONNS of %d changing device count to %d",
			      ofi_nccl_nic_dup_conns.get(), num_providers);
	}

	ret = nccl_net_ofi_query_provider_capabilities(provider_list, num_providers);
	if (ret != 0) {
		NCCL_OFI_WARN("Querying provider capabilities failed: %d", ret);
		return ret;
	}

	plugin = new nccl_net_ofi_sendrecv_plugin_t(num_providers, provider_list, topo);

	*plugin_p = plugin;

	return ret;
}
