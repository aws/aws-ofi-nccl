/*
 * Copyright (c) 2026      Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <algorithm>
#include <mutex>
#include <thread>

#include "rdma/gin/nccl_ofi_gin.h"

#include "nccl_ofi_assert.h"
#include "nccl_ofi_cuda.h"
#include "nccl_ofi_gdrcopy.h"
#include "nccl_ofi_ofiutils.h"
#include "nccl_ofi_param.h"
#include "nccl_ofi_rdma.h"
#include "nccl_ofi_topo.h"
#include "nccl_ofi_tracepoint.h"

#include <system_error>
#include <vector>

/* Max signal work items the gdrcopy worker drains and folds per pass. */
#define OFI_NCCL_MAX_GDR_COPY_BATCH 512

struct gin_connect_handle {
	/* Number of rails */
	uint16_t num_rails;
	uint8_t posted_recv;
	uint8_t rank_in_cq_data;

	/* A comm identifier that uniquely identifies the comm on the sender
	   side. The receiver must use this ID when sending messages to sender */
	uint32_t comm_id;

	/* Arrays of `MAX_NUM_RAILS` `nccl_ofi_addr`
	 * structs. The member `num_rails` indicates
	 * the number of entries that are in use. */
	nccl_ofi_addr ep_names[MAX_NUM_RAILS];
};

static inline int gin_flow_progress_tx(nccl_ofi_rdma_gin_put_comm &comm);

nccl_ofi_rdma_gin_put_comm::nccl_ofi_rdma_gin_put_comm(std::shared_ptr<nccl_ofi_gin_resources> resources_arg, int rank_, int nranks_,
				     nccl_ofi_gin_ring_send_comm s_comm_,
				     nccl_ofi_gin_ring_recv_comm r_comm_,
				     nccl_ofi_gin_abort_token abort_)
    : resources_sp(std::move(resources_arg)),
      resource_releaser(*resources_sp),
      metadata_fl(nullptr, &freelist_deleter), dev(s_comm_->dev_id),
      rank(rank_), nranks(nranks_),
      ag_comm(std::move(s_comm_), std::move(r_comm_), rank_, nranks_, abort_)
{
	auto &ep = get_resources().get_ep();

	/* GDRCopy signal writes must use the path selected for this logical GIN
	 * device. The GIN API does not expose NCCL's CUDA DMA-BUF mapping, so
	 * NCCL must export symmetric buffers with a mapping compatible with this
	 * path. Rail 0 is the representative NIC for the logical device's
	 * topology. */
	auto *device = ep.get_domain().get_device();
	const nccl_ofi_topo_t *topo = device->plugin->get_topo();
	int ret = nccl_ofi_topo_nic_gpu_share_pcie_switch(
		topo, device->get_ofi_info(0), &selected_nic_uses_pcie);
	if (ret != 0) {
		NCCL_OFI_WARN("Unable to determine GDRCopy mapping: %d", ret);
		throw std::runtime_error("Unable to determine GDRCopy mapping");
	}

	std::lock_guard scoped_ep_lock(ep.ep_lock);

	nccl_ofi_freelist *metadata_fl_ptr = nullptr;
	metadata_fl_ptr = new nccl_ofi_freelist(
		sizeof(nccl_net_ofi_gin_signal_metadata_msg_t), 16, 16, 0, nullptr, nullptr,
		ep.freelist_regmr_fn, ep.freelist_deregmr_fn, &ep, 1, "GIN Metadata", true);

	metadata_fl.reset(metadata_fl_ptr);

	size_t comm_id = get_resources().alloc_comm_id();
	if (OFI_UNLIKELY(comm_id == FI_KEY_NOTAVAIL)) {
		NCCL_OFI_WARN("No GIN communicator IDs remain for this endpoint resource lifetime");
		throw std::runtime_error("No GIN communicator IDs remain for this "
					"endpoint resource lifetime");
	}
	this->local_comm_id = static_cast<uint32_t>(comm_id);
	auto &resources = get_resources();
	bool comm_registered = false;
	bool ref_counted = false;
	try {
#if HAVE_NVTX_TRACING
		if (ofi_nccl_nvtx_trace_dimension() == NVTX_TRACE_DIMENSION::PER_COMM) {
			for (int i = 0; i < NCCL_OFI_N_NVTX_DOMAIN_PER_COMM; ++i) {
				char name[64];
				snprintf(name, 64, "aws-ofi-nccl gin_comm %p_%d", this, i);
				this->nvtx_domain[i] = nvtxDomainCreateA(name);
			}
		}
#endif
		flow_policy = resources.get_ep().make_flow_policy(resources, nranks);
		flow_ctx.conservative_refresh_window = 1;
		flow_ctx.progress_comm = this;
		flow_ctx.progress_fn = gin_flow_progress_tx;

		resources.set_comm(local_comm_id, *this);
		comm_registered = true;

#if HAVE_CUDA
		/* Capture the app's context on this context-bearing thread so discovery
		 * can rebind it on NCCL's context-less GIN progress thread. The app owns
		 * it and it outlives this comm. */
		if (nccl_net_ofi_gpu_get_current_context(&gdrcopy_cuda_ctx) != 0 ||
		    gdrcopy_cuda_ctx == nullptr) {
			NCCL_OFI_WARN("Could not capture a CUDA context; "
			       "GPU signal delivery may fail");
			gdrcopy_cuda_ctx = nullptr;
		}
#endif

		/* Ensure the single process-wide gdrcopy worker exists. It is spawned
		 * lazily on the first comm and runs until process teardown; later comms
		 * just attach to it. A spawn failure (thread/FD exhaustion) is fatal:
		 * rather than silently fall back to running gdrcopy on the proxy thread,
		 * fail comm creation so we never run in that degraded configuration.
		 * The outer handler undoes the comm registration before rethrowing so
		 * resources teardown does not see a dangling comm. */
		try {
			(void)nccl_ofi_gin_gdrcopy_worker::get();
		} catch (const std::exception &err) {
			NCCL_OFI_WARN("Failed to start GIN gdrcopy worker: %s", err.what());
			throw;
		}

		ref_counted = true;
		resources.increment_ref_cnt();
		rank_comms.resize(nranks);
		for (auto &peer : rank_comms) {
			flow_policy->init_peer(peer, nranks);
		}
		resource_releaser.activate();
	} catch (...) {
		if (comm_registered) {
			resources.remove_comm(local_comm_id);
		}
		if (ref_counted) {
			resources.release();
		}
		resources.rollback_unpublished_comm_id(comm_id);
#if HAVE_NVTX_TRACING
		for (int i = 0; i < NCCL_OFI_N_NVTX_DOMAIN_PER_COMM; ++i) {
			if (this->nvtx_domain[i] != nullptr) {
				nvtxDomainDestroy(this->nvtx_domain[i]);
				this->nvtx_domain[i] = nullptr;
			}
		}
#endif
		throw;
	}
}

nccl_ofi_rdma_gin_put_comm::~nccl_ofi_rdma_gin_put_comm()
{
	/* The shared gdrcopy worker is not joined here — it outlives every
	 * comm. closeColl() has already quiesced it for this comm (drained
	 * outstanding_gdrcopy to zero under ep_lock and emptied the done
	 * queue), so by the time we get here no work entry references this
	 * comm and nothing more will be pushed into its done queue. */

#if HAVE_NVTX_TRACING
	if (ofi_nccl_nvtx_trace_dimension() == NVTX_TRACE_DIMENSION::PER_COMM) {
		for (int i = 0; i < NCCL_OFI_N_NVTX_DOMAIN_PER_COMM; ++i) {
			nvtxDomainDestroy(this->nvtx_domain[i]);
		}
	}
#endif
}

static inline void set_rail_address(nccl_ofi_gin_ep_rail_t &rail, nccl_ofi_addr &out_addr)
{
	out_addr.addr_len = MAX_EP_ADDR;
	int ret = fi_getname(&rail.ofi_ep.get()->fid, out_addr.addr, &out_addr.addr_len);
	if (ret != 0) {
		NCCL_OFI_WARN("fi_getname failed; RC: %d", ret);
		throw std::runtime_error("fi_getname failed");
	}
}

static inline int rail_addr_insert(nccl_ofi_gin_ep_rail_t &rail, const nccl_ofi_addr &ep_addr,
				   uint32_t peer_rank, fi_addr_t &ofi_addr,
				   std::vector<uint32_t> &rank_map_rail)
{
	int ret = fi_av_insert(rail.av.get(), ep_addr.addr, 1, &ofi_addr, 0, nullptr);
	/* fi_av_insert() returns the number of addresses that were successfully inserted */
	if (ret != 1) {
		NCCL_OFI_WARN("Failed to insert address for peer rank %d rail %hu", peer_rank,
			      rail.rail_id);
		return -EIO;
	}

	/* Validate that fi_addr_t is a dense index (FI_AV_TABLE assumption) */
	if (OFI_UNLIKELY(ofi_addr >= rank_map_rail.size())) {
		NCCL_OFI_WARN("fi_addr %lu out of range (size %zu) for peer rank %d. "
			      "Is the address vector using FI_AV_TABLE?",
			      ofi_addr, rank_map_rail.size(), peer_rank);
		return -EIO;
	}
	if (OFI_UNLIKELY((rank_map_rail[ofi_addr] != UINT32_MAX))) {
		NCCL_OFI_WARN("Invalid duplicate address %lu for peer rank %d", ofi_addr,
			      peer_rank);
		return -EIO;
	}
	rank_map_rail[ofi_addr] = peer_rank;

	return 0;
}

int nccl_ofi_rdma_gin_listen_comm::connect(nccl_net_ofi_conn_handle_t *handles[], int nranks, int rank,
				      nccl_ofi_gin_put_comm_t **gin_comm_out,
				      nccl_ofi_gin_abort_token abort)
{
	int ret = 0;

	NCCL_OFI_TRACE(NCCL_NET, "gin: connect() nranks %d rank %d", nranks, rank);

	if (OFI_UNLIKELY(!gin_rank_count_is_valid(nranks))) {
		NCCL_OFI_WARN("GIN communicator size %d exceeds the sender rank field",
			      nranks);
		return -EINVAL;
	}

	/* Owned from the moment each half is established, so every early return
	 * below closes whatever was built; ownership then moves to the put_comm. */
	nccl_ofi_gin_ring_send_comm s_comm;
	nccl_ofi_gin_ring_recv_comm r_comm;

	const int next_rank = (rank + 1) % nranks;
	auto *connect_handle = static_cast<nccl_net_ofi_conn_handle_t *>(handles[next_rank]);

	/**
	 * Connect bootstrap ring for AllGather
	 *
	 * The bootstrap ring will be used to exchange connection establishment
	 * and memory registration metadata
	 *
	 * Both halves complete only once our ring neighbours arrive, so poll the
	 * abort token: a peer that never shows up would otherwise spin here
	 * forever.
	 */
	while (s_comm == nullptr || r_comm == nullptr) {
		if (OFI_UNLIKELY(abort.requested())) {
			if (s_comm == nullptr) {
				auto *rdma_ep = static_cast<nccl_net_ofi_rdma_ep_t *>(ep.get());
				ret = rdma_ep->abort_connect(connect_handle);
				if (ret != 0) {
					NCCL_OFI_WARN("gin: failed to clean up aborted bootstrap ring connect: %d",
						      ret);
					return ret;
				}
			}
			NCCL_OFI_WARN("gin: connect() aborted establishing the bootstrap ring");
			return -ECANCELED;
		}

		if (s_comm == nullptr) {
			nccl_net_ofi_send_comm *comm = nullptr;
			ret = ep->connect(connect_handle, &comm, -1);
			if (ret != 0) {
				NCCL_OFI_WARN("Error in bootstrap ring connect: %d", ret);
				return ret;
			}
			s_comm.reset(comm);
		}
		if (r_comm == nullptr) {
			nccl_net_ofi_recv_comm *comm = nullptr;
			ret = l_comm->accept(&comm);
			if (ret != 0) {
				NCCL_OFI_WARN("Error in bootstrap ring accept: %d", ret);
				return ret;
			}
			r_comm.reset(comm);
		}
	}

	/* Look up (or create on first use) the GIN resources for this endpoint.
	   GIN owns this association; the net endpoint does not know about GIN. */
	std::shared_ptr<nccl_ofi_gin_resources> resources =
		gin_resources_registry().get(ep, nranks);

	std::unique_ptr<nccl_ofi_rdma_gin_put_comm> gin_comm(new nccl_ofi_rdma_gin_put_comm(
		resources, rank, nranks, std::move(s_comm), std::move(r_comm), abort));

	{
		std::lock_guard scoped_ep_lock(gin_comm->get_ep_lock());
		try {
			ret = gin_comm->exchange_connect_info();
		} catch (...) {
			gin_comm->get_resources().remove_comm(gin_comm->get_local_comm_id());
			throw;
		}
		if (ret != 0) {
			/* Unlink before deleting, as closeColl() does: the destructor
			 * leaves the comm table entry in place. */
			gin_comm->get_resources().remove_comm(gin_comm->get_local_comm_id());
		}
	}

	/* On failure the comm is deleted here, after ep_lock is released, since
	 * its resource releaser acquires ep_lock in its destructor. */
	if (ret != 0) {
		return ret;
	}

	(*gin_comm_out) = gin_comm.release();
	return 0;
}

int nccl_ofi_rdma_gin_put_comm::exchange_connect_info()
{
	std::vector<gin_connect_handle> all_handles(nranks, gin_connect_handle {});
	gin_connect_handle &my_gin_handle = all_handles[rank];

	auto &gin_ep = get_resources().get_ep();
	const int num_rails = static_cast<int>(gin_ep.get_num_rails());

	my_gin_handle.comm_id = local_comm_id;
	my_gin_handle.num_rails = num_rails;
	/* The high bit also rejects peers using the older rank encoding. */
	my_gin_handle.posted_recv = 0x80 | gin_ep.get_uses_posted_recv_flow();
	my_gin_handle.rank_in_cq_data = gin_ep.get_rank_in_cq_data();
	for (int i = 0; i < num_rails; ++i) {
		set_rail_address(gin_ep.get_rail(i), my_gin_handle.ep_names[i]);
	}

	/* Pre-allocate rank_map vectors for direct fi_addr_t indexing.
	 * UINT32_MAX serves as "not populated" sentinel. */
	for (int r = 0; r < num_rails; ++r) {
		rank_map[r].assign(nranks, UINT32_MAX);
	}

	/**
	 * Exchange connection metadata with all ranks using bootstrap ring
	 */
	int ret = ag_comm.all_gather(all_handles.data(), sizeof(gin_connect_handle), nullptr);
	if (ret != 0) {
		NCCL_OFI_WARN("Failed to exchange connect metadata: %d", ret);
		return ret;
	}

	/**
	 * Populate local lookup table with connection metadata from all remote
	 * ranks
	 */
	for (int i = 0; i < nranks; ++i) {
		const gin_connect_handle &gin_handle = all_handles[i];
		if (gin_handle.num_rails != num_rails ||
		    gin_handle.posted_recv != my_gin_handle.posted_recv ||
		    gin_handle.rank_in_cq_data != my_gin_handle.rank_in_cq_data) {
			NCCL_OFI_WARN("GIN peer %d has an incompatible completion contract", i);
			return -EINVAL;
		}
		nccl_ofi_gin_peer_rank_info &remote_rank_comm = rank_comms[i];
		remote_rank_comm.comm_id = gin_handle.comm_id;

		for (int r = 0; r < num_rails; ++r) {
			ret = rail_addr_insert(gin_ep.get_rail(r),
					       gin_handle.ep_names[r],
					       static_cast<uint32_t>(i),
					       remote_rank_comm.address[r],
					       rank_map[r]);
			if (ret != 0) {
				return ret;
			}
		}
	}

	return 0;
}

int nccl_ofi_rdma_gin_put_comm::send_ack(uint32_t peer_rank, const gin_ack_msg &ack_msg)
{
	/* For now, always send acks on rail 0.
	   TODO round-robin this like the payload data itself. */
	const int rail_id = 0;

	auto &rank_comm = rank_comms[peer_rank];

	auto &ep = get_resources().get_ep();
	auto *ack_fl = get_resources().get_ack_send_fl();

	auto *ack_elem = ack_fl->entry_alloc();
	if (!ack_elem) {
		NCCL_OFI_WARN("Failed to allocate ACK send buffer");
		return -ENOMEM;
	}

	auto *ack_buf = static_cast<gin_ack_msg *>(ack_elem->ptr);
	*ack_buf = ack_msg;
	ack_buf->src_rank = static_cast<uint64_t>(rank);

	auto *ofi_ep = ep.get_rail(rail_id).ofi_ep.get();

	nccl_net_ofi_gin_sendack_req_t *req;
	try {
		req = get_resources().get_req_from_pool<nccl_net_ofi_gin_sendack_req_t>(
			*this, ofi_ep, rail_id, ack_elem,
			rank_comm.address[rail_id], ack_fl);
	} catch (...) {
		ack_fl->entry_free(ack_elem);
		throw;
	}

	NCCL_OFI_TRACE_GIN_ACK_SEND(dev, rail_id, this, peer_rank, ack_msg.rx_consumed);

	int ret = req->post();
	if (ret == -FI_EAGAIN) {
		get_resources().add_pending_req(req);
		ret = 0;
	} else if (ret != 0) {
		get_resources().return_req_to_pool(req);
	}

	return ret;
}

/**
 * Translate NCCL's MR flags into libfabric MR flags. This is the only place NCCL's flag space
 * meets libfabric's; the registration path below it takes libfabric flags (0 = none).
 *
 * GIN symmetric buffers use PCIe relaxed ordering unless NCCL asks for strong ordering
 * (NCCL_NET_MR_FLAG_FORCE_SO), as it does for ordering-sensitive MRs such as signals.
 */
static uint64_t gin_mr_flags_to_fi(uint64_t mrFlags)
{
	return (mrFlags & NCCL_NET_MR_FLAG_FORCE_SO) ? 0 : OFI_NCCL_EFA_MR_RELAXED_ORDERING;
}

int nccl_ofi_rdma_gin_put_comm::regMrSymDmaBuf(nccl_ofi_mr_ckey_ref ckey, void *data_ptr, size_t size,
				      int type, uint64_t mrFlags, nccl_ofi_gin_symm_mr_handle_t **mr_handle_out)
{
	std::lock_guard<std::mutex> scoped_ep_lock(get_ep_lock());

	/* Shared core: dedup/refcount, local EFA registration, MR-map insert,
	   per-rank key all-gather. */
	nccl_ofi_rdma_gin_symm_mr_handle *mr_handle = nullptr;
	int ret = regMrSymDmaBufCommon(ckey, data_ptr, size, type, &mr_handle, mrFlags);
	if (ret != 0) {
		return ret;
	}

	/* Signal pins are taken lazily per-segment in ensure_signal_seg, not
	   here. Only set up the never-reset shadow here. regMrSymDmaBuf can be
	   called more than once for the same buffer (duplicate / refcounted
	   registration -- see gin_duplicate_mr), so the empty() check makes this
	   idempotent: a repeat call must not re-initialize the shadow. It is
	   sized from the MR so a smaller duplicate registration cannot shrink
	   it. */
	if (type == NCCL_PTR_CUDA && mr_handle->signal_shadow.empty()) {
		if (mrFlags & NCCL_NET_MR_FLAG_SIGNAL_NEVER_RESET) {
			mr_handle->signal_never_reset = true;
			mr_handle->signal_shadow.assign(
				mr_handle->size / sizeof(uint64_t), 0);
		}
	}

	*mr_handle_out = mr_handle;
	return 0;
}

int nccl_ofi_rdma_gin_put_comm::regMrSymLocal(nccl_ofi_mr_ckey_ref ckey, void *data_ptr, size_t size,
				      int type, nccl_ofi_rdma_gin_symm_mr_handle **mr_handle_out,
				      uint64_t mrFlags)
{
	auto &gin_ep = get_resources().get_ep();

	auto *mr_handle = new nccl_ofi_rdma_gin_symm_mr_handle {};

	NCCL_OFI_TRACE(NCCL_NET,
		       "regMrSymDmaBuf ptr %p size %zu type %d handle %p ckey %s "
		       "base %p len %zu align_off %zu",
		       data_ptr,
		       size,
		       type,
		       mr_handle,
		       nccl_ofi_mr_ckey_type_str(ckey),
		       (void *)nccl_ofi_mr_ckey_baseaddr(ckey),
		       (size_t)nccl_ofi_mr_ckey_len(ckey),
		       (size_t)((uintptr_t)data_ptr % mr_cache_alignment));

	/**
	 * Local registration with the endpoint
	 *
	 * NCCL's GIN proxy treats a rejected explicit DMA-BUF registration as a
	 * probe and retries with a different CUDA mapping, so log that failure
	 * at INFO. reg_mr() logs the failure once; it is not logged again here.
	 */
	nccl_ofi_mr_reg_log_level log_level = nccl_ofi_mr_reg_log_level::WARN;
#if HAVE_DECL_FI_MR_DMABUF
	if (ckey->type == NCCL_OFI_MR_CKEY_DMABUF) {
		log_level = nccl_ofi_mr_reg_log_level::INFO;
	}
#endif

	int ret = gin_ep.reg_mr(ckey, type, &mr_handle->local_handle,
				gin_mr_flags_to_fi(mrFlags), log_level);
	if (ret != 0) {
		delete mr_handle;
		return ret;
	}

	mr_handle->input_address = data_ptr;
	mr_handle->size = size;
	mr_handle->remote_mr.resize(nranks, {});
	mr_handle->type = type;
	gin_remote_mr &my_remote_mr = mr_handle->remote_mr[rank];

	/**
	 * Populate this rank's metadata lookup table entry
	 */
	my_remote_mr.address = reinterpret_cast<uintptr_t>(mr_handle->input_address);
	if (virt_addr_mr) {
		my_remote_mr.address_offset = my_remote_mr.address;
	} else {
		/* The registration may begin before the user's buffer due to MR alignment. */
		my_remote_mr.address_offset =
			my_remote_mr.address - nccl_ofi_mr_ckey_baseaddr(ckey);
	}
	my_remote_mr.num_rails = gin_ep.get_num_rails();

	auto *local_handle = mr_handle->local_handle;
	for (unsigned i = 0; i < gin_ep.get_num_rails(); ++i) {
		my_remote_mr.mr_key[i] = fi_mr_key(local_handle->get_mr(i));
		if (my_remote_mr.mr_key[i] == FI_KEY_NOTAVAIL) {
			NCCL_OFI_WARN("Memory registration key is not available");
			delete mr_handle;
			return -EIO;
		}
	}

	*mr_handle_out = mr_handle;
	return 0;
}

int nccl_ofi_rdma_gin_put_comm::regMrSymDmaBufCommon(nccl_ofi_mr_ckey_ref ckey, void *data_ptr, size_t size,
				      int type, nccl_ofi_rdma_gin_symm_mr_handle **mr_handle_out,
				      uint64_t mrFlags)
{
	nccl_ofi_rdma_gin_symm_mr_handle *mr_handle = nullptr;
	int ret = 0;

	/* Check for duplicate registration */
	auto it = mr_handle_map.find(data_ptr);
	if (it != mr_handle_map.end()) {
		if (it->second.handle->size < size) {
			/* Existing MR is too small. We do not support upgrading
			   an existing registration to a larger size. */
			NCCL_OFI_WARN("regMrSym for ptr %p with size %zu but existing registration "
				      "has size %zu", data_ptr, size, it->second.handle->size);
			return -EINVAL;
		}
		/* Existing MR covers the requested region */
		it->second.refcnt++;
		mr_handle = it->second.handle;
	} else {
		ret = regMrSymLocal(ckey, data_ptr, size, type, &mr_handle, mrFlags);
		if (ret != 0) {
			return ret;
		}
		mr_handle_map.insert(std::make_pair(data_ptr,
						   nccl_ofi_rdma_gin_mr_map_entry{mr_handle, 1}));
	}

	/* Exchange MR metadata with all ranks using AG ring.
	 *
	 * Symmetric registration is collective, so every rank must reach this
	 * all-gather
	 */
	ret = ag_comm.all_gather(mr_handle->remote_mr.data(), sizeof(gin_remote_mr));
	if (ret != 0) {
		int dereg_ret = deregMrSymLocked(mr_handle);
		if (dereg_ret != 0) {
			NCCL_OFI_WARN("Failed to release symmetric registration for ptr %p after "
				      "a failed all-gather: %d", data_ptr, dereg_ret);
		}
		return ret;
	}

	*mr_handle_out = mr_handle;
	return 0;
}

int nccl_ofi_rdma_gin_put_comm::deregMrSym(nccl_ofi_gin_symm_mr_handle_t *mr_handle_base)
{
	auto *mr_handle = static_cast<nccl_ofi_rdma_gin_symm_mr_handle *>(mr_handle_base);
	NCCL_OFI_TRACE(NCCL_NET, "deregMrSym handle %p", mr_handle);

	std::lock_guard<std::mutex> scoped_ep_lock(get_ep_lock());

	return deregMrSymLocked(mr_handle);
}

int nccl_ofi_rdma_gin_put_comm::deregMrSymLocked(nccl_ofi_rdma_gin_symm_mr_handle *mr_handle)
{
	auto it = mr_handle_map.find(mr_handle->input_address);
	if (it == mr_handle_map.end()) {
		return -ENOENT;
	}

	if (--it->second.refcnt > 0) {
		/* Still in use by other registrations */
		return 0;
	}

	if (mr_handle->type == NCCL_PTR_CUDA) {
		/* The gdrcopy worker may still hold queued signal work that points
		   into the segments released below (a peer's last signals can land
		   after the window is torn down locally). Let it finish first; this
		   is the same drain closeColl does before deleting the comm. New
		   hand-offs cannot start meanwhile: they need ep_lock, which we hold. */
		while (has_outstanding_gdrcopy()) {
			if (OFI_UNLIKELY(drain_gdrcopy_done_queue() != 0)) {
				break;
			}
			std::this_thread::yield();
		}

		/* Release the lazily-pinned segments under the worker's append
		   lock. Best-effort: log and continue on error, never bail out. */
		std::lock_guard<std::mutex> seg_lock(signal_segs_mtx);
		for (auto &seg : mr_handle->signal_segs) {
			if (seg.gdr_handle != nullptr) {
				int ret = get_device_copy().deregister_region(
					seg.gdr_handle);
				if (ret != 0) {
					NCCL_OFI_WARN("GDRCopy segment deregister "
						      "failed: %d", ret);
				}
				delete seg.gdr_handle;
				seg.gdr_handle = nullptr;
			}
		}
		mr_handle->signal_segs.clear();
	}

	mr_handle_map.erase(it);

	delete mr_handle->local_handle;
	mr_handle->local_handle = nullptr;

	delete mr_handle;
	return 0;
}

int nccl_ofi_rdma_gin_put_comm::await_pending_requests()
{
	int ret = 0;
	auto &ep_lock = get_resources().get_ep().ep_lock;

	NCCL_OFI_TRACE(NCCL_NET, "GIN communicator: awaiting pending acks");

	/* Wait until all ACKs we requested have been received. Only ops
	   that set is_ack_requested on the wire will generate a standalone
	   ACK from the receiver. We track the sequence number of the last
	   request and compare against the last received ACK's rx_consumed.
	   If we never requested any ACKs, this loop is a no-op.

	   This intentionally replaces the former outstanding_ack_counter
	   progress loop: per-peer has_pending_ack_request gives precise
	   drain semantics without requiring a global counter, avoiding the
	   deadlock where sequential comm teardown within a single process
	   would stall waiting for a peer whose progress cannot run. */
	while (true) {
		bool any_pending = false;
		{
			std::lock_guard<std::mutex> lock(ep_lock);
			for (auto &rank_comm : rank_comms) {
				if (rank_comm.has_pending_ack_request) {
					any_pending = true;
					break;
				}
			}
			if (any_pending) {
				ret = get_resources().progress();
				if (OFI_UNLIKELY(ret != 0)) {
					return ret;
				}
			}
		}
		if (!any_pending) {
			break;
		}
		/* Let peer's progress thread run (single-process case shares EP). */
		std::this_thread::yield();
	}

	return ret;
}

static inline void clear_write_reqs_pending_back_pointers(
	std::array<nccl_net_ofi_gin_write_req_t *, MAX_NUM_RAILS> &write_reqs)
{
	/* For posted write requests, clear their back-pointers only */
	for (uint16_t i = 0; i < MAX_NUM_RAILS; i++) {
		if (write_reqs[i]) {
			write_reqs[i]->pending_flag = nullptr;
		}
	}
}

void nccl_ofi_rdma_gin_put_comm::update_pin(bool defer, uint16_t rail_id)
{
	if (defer) {
		/* This op withheld its doorbell (FI_MORE) on rail_id. Hold the
		   rail so the next op batches onto it, and count it toward the
		   rotation interval. */
		pinned_rail_id = static_cast<int>(rail_id);
		pinned_rail_run++;
	} else {
		/* This op rang its doorbell, so nothing is left deferred on the
		   pinned rail. Release the pin: the next op starts a fresh batch
		   on whatever rail the scheduler hands it. This keeps the
		   invariant that an open pin always means a waiting doorbell. */
		pinned_rail_id = -1;
		pinned_rail_run = 0;
	}
}

int nccl_ofi_rdma_gin_put_comm::iputSignal(uint64_t srcOff, nccl_ofi_gin_symm_mr_handle_t *srcMhandle, size_t size,
				  uint64_t dstOff, nccl_ofi_gin_symm_mr_handle_t *dstMhandle, uint32_t dst_rank,
				  uint64_t signalOff, nccl_ofi_gin_symm_mr_handle_t *signalMhandle,
				  uint64_t signalValue, uint32_t signalOp, uint32_t optFlags,
				  nccl_ofi_gin_req_t **request)
{
	/* NCCL's hint that more ops for this peer follow (see the defer decision below). */
	const bool aggregate = (optFlags & ncclRmaOptFlagsAggregateRequests) != 0;
	auto *src_mr = static_cast<nccl_ofi_rdma_gin_symm_mr_handle *>(srcMhandle);
	auto *dst_mr = static_cast<nccl_ofi_rdma_gin_symm_mr_handle *>(dstMhandle);
	auto *sig_mr = static_cast<nccl_ofi_rdma_gin_symm_mr_handle *>(signalMhandle);

	if (signalOp != 0 && signalOp != NCCL_NET_SIGNAL_OP_INC &&
	    signalOp != NCCL_NET_SIGNAL_OP_ADD) {
		NCCL_OFI_WARN("Only support signal add/increment");
		return -EINVAL;
	}

	auto &gin_ep = get_resources().get_ep();
	std::unique_lock<std::mutex> scoped_ep_lock(get_ep_lock());
	auto &rank_comm = rank_comms[dst_rank];
	uint32_t remote_comm_id = rank_comm.comm_id;
	auto scheduler = gin_ep.get_scheduler();
	/* Rail for this op's write(s) and metadata send; assigned in the
	   size branch below (both size>0 and signal-only paths set it). */
	uint16_t rail_id;

	gin_tx_flow_decision flow = {};
	int ret = flow_policy->prepare_tx(rank_comm, flow, flow_ctx, scoped_ep_lock);
	if (OFI_UNLIKELY(ret != 0)) {
		return ret;
	}

	bool has_signal = (signalOp != 0);
	bool is_ack_requested = flow.request_ack;
	uint16_t msg_seq_num = rank_comm.tx_head & GIN_IMM_SEQ_MASK;

	if (is_ack_requested) {
		rank_comm.last_ack_requested_seq = rank_comm.tx_head;
		rank_comm.has_pending_ack_request = true;
	}

	/* Two flags drive doorbell coalescing on providers other than CXI:

	     aggregate  NCCL's per-op hint that another op for this peer is already
	                queued, so batching this op's doorbell is worthwhile.
	                (Derived from optFlags at the top of the function.)

	     defer      This op withholds its doorbell (posts FI_MORE) so a later
	                op on the pinned rail rings it. Set for a single-stripe op
	                that is aggregating, EXCEPT on the rotation-boundary op
	                (every GIN_REQS_PER_DOORBELL) which rings instead, to
	                flush the rail so the pin can move to a fresh rail.

	   A single-stripe op also rides the open pinned rail (if any) so its
	   doorbell batches with the ops already queued there. A multi-stripe
	   (large) op never defers or pins: it stripes across rails and rings
	   each one.

	   The flush relies on NCCL ending each batch with a non-aggregate op.
	   That op does not defer and is forced onto the pinned rail, so it
	   rings the deferred doorbell. The rotation boundary is a second flush
	   point. CXI does not defer or pin. */
	bool defer = false;

	/* Determine how many segments to send */
	uint16_t nseg = 0;
	if (has_signal) {
		/* For signal operations (putSignal or signal only), send
		   metadata message */
		nseg += 1;
	}

	NCCL_OFI_TRACE(NCCL_NET,
		       "iputSignal srcOff %lu srcMhandle %p size %zu dstOff %lu"
		       " dstMhandle %p dst_rank %u signalOff %lu signalMhandle %p"
		       " signalValue %lu signalOp %u seq_num %hu is_ack_requested %d",
		       srcOff, srcMhandle, size, dstOff, dstMhandle, dst_rank, signalOff,
		       signalMhandle, signalValue, signalOp, msg_seq_num, is_ack_requested);


	/* Create umbrella request for tracing */
	auto *req = get_resources().get_req_from_pool<nccl_ofi_rdma_gin_iputsignal_req>(
		*this, dst_rank, msg_seq_num);
	/* Hold write_reqs for error clean up */
	std::array<nccl_net_ofi_gin_write_req_t *, MAX_NUM_RAILS> write_reqs {};

	ret = 0;

	NCCL_OFI_TRACE_GIN_IPUT_SIGNAL_BEGIN(dev, size, this, dst_rank, msg_seq_num, req);

	if (OFI_LIKELY(size > 0)) {
		void *src = static_cast<uint8_t *>(src_mr->input_address) + srcOff;
		auto *src_mhandle = src_mr->local_handle;
		auto &dest_remote_mr = dst_mr->remote_mr[dst_rank];
		uint64_t dest = dest_remote_mr.address_offset + dstOff;

		/* Let the scheduler lay out the stripes. A multi-stripe (large) message
		   stripes across rails and never defers; a single-stripe (small)
		   message may ride one pinned rail when aggregating (or when a pin
		   is already open). */
		nccl_net_ofi_schedule_t *schedule =
			scheduler->get_schedule(size, gin_ep.get_num_rails());
		if (OFI_UNLIKELY(schedule == nullptr)) {
			clear_write_reqs_pending_back_pointers(write_reqs);
			get_resources().return_req_to_pool(req);
			return -ENOMEM;
		}
		nccl_net_ofi_xfer_info_t *xfers = schedule->rail_xfer_infos;
		uint16_t num_xfers = schedule->num_xfer_infos;

		if (!gin_ep.get_is_cxi()) {
			if (num_xfers == 1 && pinned_rail_id >= 0) {
				/* A pin is open: a prior op left a deferred (un-rung)
				   doorbell on pinned_rail_id. Land this single-stripe op on
				   that same rail so the batch continues and the eventual
				   non-deferring op (the rotation boundary, or the app
				   clearing the aggregate hint) flushes it there; otherwise
				   the scheduler would round-robin us elsewhere and strand
				   the pinned rail. Overwriting xfers[0] is safe: num_xfers
				   == 1, so there is no second stripe to collide with here. */
				xfers[0].rail_id = static_cast<uint16_t>(pinned_rail_id);
			} else if (num_xfers > 1 && pinned_rail_id >= 0) {
				/* A multi-stripe op ran while a pin was open. It does not
				   defer, so update_pin() releases the pin below; the pinned
				   rail's deferred doorbell must be rung now or it strands. A
				   striped op rings a doorbell on every rail it touches -- but
				   with num_stripes < num_rails it may not touch pinned_rail_id.
				   If so, redirect one stripe onto it (stripes carry distinct
				   rails, so this only swaps a rail, never doubles one). */
				bool touches_pin = false;
				for (uint16_t i = 0; i < num_xfers; i++) {
					if (xfers[i].rail_id == pinned_rail_id) {
						touches_pin = true;
						break;
					}
				}
				if (!touches_pin) {
					xfers[0].rail_id = static_cast<uint16_t>(pinned_rail_id);
				}
			}
			defer = (num_xfers == 1) && aggregate &&
				(pinned_rail_run + 1 < GIN_REQS_PER_DOORBELL);
		}

		nseg += num_xfers;
		assert_always(nseg > 0);
		uint64_t data = GIN_IMM_SEG_DATA(remote_comm_id, msg_seq_num, nseg, is_ack_requested);
		if (gin_ep.get_rank_in_cq_data()) {
			data |= static_cast<uint64_t>(this->rank) << 32;
		}

		/* The metadata send (if any) colocates with the first stripe's rail. */
		rail_id = xfers[0].rail_id;

		for (uint16_t rail_it = 0; rail_it < num_xfers; rail_it++) {
			nccl_net_ofi_xfer_info_t *xfer_info = &xfers[rail_it];
			const uint16_t rail = xfer_info->rail_id;
			void *desc = fi_mr_desc(src_mhandle->get_mr(rail));

			/* On providers other than CXI, FI_MORE defers this rail's
			   doorbell: for the first stripe of a put+signal (the metadata
			   send that follows flushes it), or while deferring, to batch
			   with the next op on the pinned rail. A striped op never
			   defers to a later operation. */
			uint64_t wr_flags = FI_REMOTE_CQ_DATA;
			if (!gin_ep.get_is_cxi() && ((has_signal && rail_it == 0) || defer)) {
				wr_flags |= FI_MORE;
			}

			auto write_req = gin_ep.make_write_req(
				get_resources(),
				gin_ep.get_rail(rail).ofi_ep.get(),
				(void *)((uintptr_t)src + xfer_info->offset), xfer_info->msg_size,
				desc, data, rank_comm.address[rail],
				dest + xfer_info->offset, dest_remote_mr.mr_key[rail],
				this, wr_flags);

			write_req->pending_flag = &(req->reqs_pending[rail_it]);
#if HAVE_NVTX_TRACING || HAVE_LIBLTTNG_UST
			write_req->set_info(dev, dst_rank, msg_seq_num);
#endif
			req->reqs_pending[rail_it] = true;
			write_reqs[rail_it] = write_req;

			NCCL_OFI_TRACE_GIN_WRITE_BEGIN(dev, rail, xfer_info->msg_size, this,
						       dst_rank, msg_seq_num, write_req);
			ret = write_req->post();
			if (OFI_UNLIKELY(ret != 0)) {
				if (ret == -FI_EAGAIN) {
					/* SQ full: queue for retry (fi_writemsg drops FI_MORE). */
					get_resources().add_pending_req(write_req);
					continue;
				}
				NCCL_OFI_WARN("Write failed for seq_num %hu", msg_seq_num);
				/* Drop our slot's back-pointer before returning the req to
				   the pool, so clear_write_reqs_pending_back_pointers() below
				   does not write through a pooled pointer. */
				write_reqs[rail_it] = nullptr;
				get_resources().return_req_to_pool(write_req);
				scheduler->release_schedule(schedule);
				clear_write_reqs_pending_back_pointers(write_reqs);
				get_resources().return_req_to_pool(req);
				return ret;
			}
		}
		scheduler->release_schedule(schedule);
	} else {
		/* Signal-only: no data write, inherently single rail (pin-eligible
		   except on CXI). */
		rail_id = (!gin_ep.get_is_cxi() && pinned_rail_id >= 0)
			? static_cast<uint16_t>(pinned_rail_id)
			: get_resources().get_next_rail();
		defer = !gin_ep.get_is_cxi() && aggregate &&
			(pinned_rail_run + 1 < GIN_REQS_PER_DOORBELL);
	}

	if (has_signal) {
		/* Post metadata send with signal information */
		nccl_ofi_freelist::fl_entry *metadata_elem = nullptr;

		metadata_elem = metadata_fl.get()->entry_alloc();
		if (!metadata_elem) {
			NCCL_OFI_WARN("Failed to allocate metadata freelist entry");
			clear_write_reqs_pending_back_pointers(write_reqs);
			get_resources().return_req_to_pool(req);
			return -ENOMEM;
		}

		auto *metadata_send =
			static_cast<nccl_net_ofi_gin_signal_metadata_msg_t *>(metadata_elem->ptr);

		metadata_send->header.msg_type = GIN_MSG_TYPE_METADATA;
		metadata_send->header.remote_comm_id = remote_comm_id;
		metadata_send->header.seq_num = msg_seq_num;
		metadata_send->header.seq_seg_cnt = nseg;
		metadata_send->header.ack_req = is_ack_requested ? 1 : 0;
		metadata_send->header.src_rank = static_cast<uint64_t>(this->rank);
		metadata_send->signal_base_address =
			(sig_mr ? sig_mr->remote_mr[dst_rank].address : 0);
		metadata_send->signal_offset = signalOff;
		if (signalOp == NCCL_NET_SIGNAL_OP_INC) {
			metadata_send->signal_value = 1;
		} else if (signalOp == NCCL_NET_SIGNAL_OP_ADD) {
			metadata_send->signal_value = signalValue;
		} else {
			metadata_send->signal_value = 0;
		}

		/* On providers other than CXI, the metadata send rings the pinned
		   write's doorbell too -- unless this op is deferring, in which case
		   the send is also deferred and flushed by a later op on this rail.
		   CXI sends do not defer. */
		const bool defer_doorbell = defer;
		nccl_net_ofi_gin_metadata_send_req_t *send_req;
		send_req = get_resources().get_req_from_pool<nccl_net_ofi_gin_metadata_send_req_t>(
			gin_ep.get_rail(rail_id).ofi_ep.get(), rail_id, metadata_elem,
			rank_comm.address[rail_id], metadata_fl.get(), this,
			defer_doorbell ? (uint64_t)FI_MORE : 0);

		NCCL_OFI_TRACE_GIN_METADATA_SEND_BEGIN(dev, rail_id, sizeof(nccl_net_ofi_gin_signal_metadata_msg_t), this, dst_rank, msg_seq_num,
						       send_req);
		ret = send_req->post();
		if (OFI_UNLIKELY(ret != 0)) {
			if (ret == -FI_EAGAIN) {
				get_resources().add_pending_req(send_req);
				ret = 0;
			} else {
				NCCL_OFI_WARN("Metadata send failed for seq_num %hu", msg_seq_num);
				get_resources().return_req_to_pool(send_req);
				get_resources().return_req_to_pool(req);
				clear_write_reqs_pending_back_pointers(write_reqs);
				return ret;
			}
		}
		send_req->pending_flag = &(req->reqs_pending[MAX_NUM_RAILS]); // last one
#if HAVE_NVTX_TRACING || HAVE_LIBLTTNG_UST
		send_req->set_info(dev, dst_rank, msg_seq_num);
#endif
		req->reqs_pending[MAX_NUM_RAILS] = true;
	}

	if (!gin_ep.get_is_cxi()) {
		/* Clang cannot infer the capability held by std::unique_lock. */
		assert_always(scoped_ep_lock.owns_lock());
		assert_ep_lock_held(*scoped_ep_lock.mutex());
		update_pin(defer, rail_id);
	}

	rank_comm.tx_head = gin_cursor_inc(rank_comm.tx_head);

	*request = req;
	return 0;
}

/* Walk all MAX_NUM_RAILS slots — including any subreqs that returned -FI_EAGAIN
   on post() and got queued via add_pending_req — so none retain a pending_flag
   pointing into the umbrella iget_req we are about to free. */
static inline void clear_read_reqs_pending_back_pointers(
	std::array<nccl_net_ofi_gin_read_req_t *, MAX_NUM_RAILS> &read_reqs)
{
	for (uint16_t i = 0; i < MAX_NUM_RAILS; i++) {
		if (read_reqs[i]) {
			read_reqs[i]->pending_flag = nullptr;
		}
	}
}

int nccl_ofi_rdma_gin_put_comm::iget(uint64_t remoteOff,
				      nccl_ofi_gin_symm_mr_handle_t *remoteMhandle,
				      size_t size, uint64_t localOff,
				      nccl_ofi_gin_symm_mr_handle_t *localMhandle,
				      uint32_t dst_rank, uint32_t optFlags, nccl_ofi_gin_req_t **request)
{
	/* iget uses fi_read — not part of the FI_MORE write-doorbell path. */
	(void)optFlags;
	auto *remote_mr_handle = static_cast<nccl_ofi_rdma_gin_symm_mr_handle *>(remoteMhandle);
	auto *local_mr_handle = static_cast<nccl_ofi_rdma_gin_symm_mr_handle *>(localMhandle);
	auto &gin_ep = get_resources().get_ep();
	auto &rank_comm = rank_comms[dst_rank];
	auto &remote_mr = remote_mr_handle->remote_mr[dst_rank];
	auto *local_handle = local_mr_handle->local_handle;
	auto *scheduler = gin_ep.get_scheduler();

	std::lock_guard scoped_ep_lock(gin_ep.ep_lock);

	auto *iget_req = get_resources().get_req_from_pool<nccl_ofi_gin_iget_req>(get_resources());
	std::array<nccl_net_ofi_gin_read_req_t *, MAX_NUM_RAILS> read_reqs {};

	const auto schedule = scheduler->get_schedule(size, gin_ep.get_num_rails());
	auto &xfers = schedule->rail_xfer_infos;
	uint16_t num_xfers = schedule->num_xfer_infos;

	for (uint16_t i = 0; i < num_xfers; i++) {
		nccl_net_ofi_xfer_info_t *xfer_info = &xfers[i];
		void *local_buf = static_cast<uint8_t *>(local_mr_handle->input_address) +
				  localOff + xfer_info->offset;
		void *desc = fi_mr_desc(local_handle->get_mr(xfer_info->rail_id));
		uint64_t remote_offset = remote_mr.address_offset + remoteOff + xfer_info->offset;

		auto *read_req = get_resources().get_req_from_pool<nccl_net_ofi_gin_read_req_t>(
			get_resources(),
			gin_ep.get_rail(xfer_info->rail_id).ofi_ep.get(),
			local_buf, xfer_info->msg_size, desc,
			rank_comm.address[xfer_info->rail_id],
			remote_offset, remote_mr.mr_key[xfer_info->rail_id]);

		read_req->pending_flag = &(iget_req->reqs_pending[i]);
		iget_req->reqs_pending[i] = true;
		read_reqs[i] = read_req;

		int ret = read_req->post();
		if (ret == -FI_EAGAIN) {
			get_resources().add_pending_req(read_req);
		} else if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("fi_read iget failed on rail %u: %d",
				      xfer_info->rail_id, ret);
			scheduler->release_schedule(schedule);
			clear_read_reqs_pending_back_pointers(read_reqs);
			get_resources().return_req_to_pool(iget_req);
			return ret;
		}
	}

	scheduler->release_schedule(schedule);

	*request = iget_req;
	return 0;
}

int nccl_ofi_rdma_gin_put_comm::iflush(nccl_ofi_gin_symm_mr_handle_t * /*mhandle*/,
					uint32_t /*dst_rank*/,
					nccl_ofi_gin_req_t **request)
{
	/* mhandle and dst_rank are unused — flush is a local loopback fi_read
	   that fences all prior igets on every rail, regardless of peer or MR. */
	auto &gin_ep = get_resources().get_ep();
	auto *flush_host_buff = get_resources().get_flush_buff();
	auto *flush_host_mr = get_resources().get_flush_buff_mr_handle();
	auto *flush_gpu_mr = get_resources().get_flush_buff_gpu_mr_handle();
	auto &self_rank_comm = rank_comms[rank];
	const uint16_t num_rails = gin_ep.get_num_rails();

	std::lock_guard scoped_ep_lock(gin_ep.ep_lock);

	/* Clear host buffer slots so we can detect when the sentinel arrives */
	for (uint16_t rail_id = 0; rail_id < num_rails; rail_id++) {
		auto *slot = reinterpret_cast<volatile uint64_t *>(
			static_cast<uint8_t *>(flush_host_buff) +
			(NCCL_OFI_DEFAULT_CPU_CACHE_LINE_SIZE * rail_id));
		*slot = 0;
	}

	auto *iflush_req = get_resources().get_req_from_pool<nccl_ofi_gin_iflush_req>(
		get_resources(), flush_host_buff, num_rails);

	for (uint16_t rail_id = 0; rail_id < num_rails; rail_id++) {
		/* Destination: per-rail slot in host flush buffer */
		void *local_buf = static_cast<uint8_t *>(flush_host_buff) +
				  (NCCL_OFI_DEFAULT_CPU_CACHE_LINE_SIZE * rail_id);
		void *desc = fi_mr_desc(flush_host_mr->get_mr(rail_id));

		/* Source: local GPU flush buffer via loopback (own rank's AV entry).
		   GPU buffer is pre-filled with sentinel value. */
		uint64_t gpu_key = fi_mr_key(flush_gpu_mr->get_mr(rail_id));
		fi_addr_t loopback_addr = self_rank_comm.address[rail_id];
		uint64_t remote_offset = virt_addr_mr
			? (uintptr_t)get_resources().get_flush_buff_gpu()
			: 0;

		auto *read_req = get_resources().get_req_from_pool<nccl_net_ofi_gin_read_req_t>(
			get_resources(),
			gin_ep.get_rail(rail_id).ofi_ep.get(),
			local_buf, NCCL_OFI_DEFAULT_CPU_CACHE_LINE_SIZE, desc,
			loopback_addr, remote_offset, gpu_key);

		/* No pending_flag — completion detected via sentinel polling */
		read_req->pending_flag = nullptr;

		int ret = read_req->post();
		if (ret == -FI_EAGAIN) {
			get_resources().add_pending_req(read_req);
		} else if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("fi_read iflush failed on rail %u: %d",
				      rail_id, ret);
			get_resources().return_req_to_pool(iflush_req);
			return ret;
		}
	}

	*request = iflush_req;
	return 0;
}

static inline uint32_t get_peer_rank(fi_addr_t src_addr,
				     const std::vector<uint32_t> &rank_map_rail)
{
	const uint32_t peer_rank = gin_rank_from_source(src_addr, rank_map_rail);
	if (OFI_UNLIKELY(peer_rank == UINT32_MAX)) {
		NCCL_OFI_WARN("Failed to find rank for src addr %lu", src_addr);
		throw std::runtime_error("Failed to find rank");
	}
	return peer_rank;
}

static inline uint64_t get_req_map_key(uint32_t peer_rank, uint16_t msg_seq_num)
{
	return (static_cast<uint64_t>(peer_rank) << 16) | static_cast<uint64_t>(msg_seq_num);
}

static inline int gin_flow_progress_tx(nccl_ofi_rdma_gin_put_comm &comm)
{
	std::lock_guard<std::mutex> lock(comm.get_ep_lock());
	int ret = comm.get_resources().progress();
	if (OFI_UNLIKELY(ret != 0)) {
		return ret;
	}
	ret = comm.drain_gdrcopy_done_queue();
	if (OFI_UNLIKELY(ret != 0)) {
		return ret;
	}
	return 0;
}

signal_seg_t *nccl_ofi_rdma_gin_put_comm::find_signal_seg(
	nccl_ofi_rdma_gin_symm_mr_handle *mr, uintptr_t signal_va)
{
	/* Linear scan: a CUDA signal region spans one segment in the common case,
	   a few at most. Steady-state signals hit an already-discovered segment.
	   Testing only signal_va (the counter's start) is sufficient: the 8-byte
	   counter cannot straddle a segment boundary because VMM segments are
	   allocation-granularity aligned (>= 2 MiB, divisible by 8). */
	for (auto &seg : mr->signal_segs) {
		if (signal_va >= seg.seg_base &&
		    signal_va < seg.seg_base + seg.seg_size) {
			return &seg;
		}
	}
	return nullptr;
}

int nccl_ofi_rdma_gin_put_comm::ensure_signal_seg(
	nccl_ofi_rdma_gin_symm_mr_handle *mr, uintptr_t signal_va,
	signal_seg_t **out)
{
	/* Fast path, no lock: the segment is already discovered. deregMrSym
	   cannot run against a live signal (the req stays in_flight until the
	   proxy reaps this work), so the lock-free read is safe. */
	signal_seg_t *seg = find_signal_seg(mr, signal_va);
	if (seg != nullptr) {
		*out = seg;
		return 0;
	}

	/* Slow path: first signal to this segment -- discover, classify, pin. */
	std::lock_guard<std::mutex> lock(signal_segs_mtx);
	seg = find_signal_seg(mr, signal_va);  /* re-check under lock */
	if (seg != nullptr) {
		*out = seg;
		return 0;
	}

#if HAVE_CUDA
	/* cuMemGetAddressRange needs a current context; the GIN progress thread
	 * has none. Bind the comm's captured context -- per comm, not per thread,
	 * since one thread serves comms across GPUs. No restore needed. */
	if (gdrcopy_cuda_ctx != nullptr) {
		nccl_net_ofi_gpu_set_current_context(gdrcopy_cuda_ctx);
	}
#endif

	void *seg_base_ptr = nullptr;
	size_t seg_size = 0;
	int ret = nccl_net_ofi_gpu_get_address_range(
		reinterpret_cast<void *>(signal_va), &seg_base_ptr, &seg_size);
	if (ret != 0) {
		NCCL_OFI_WARN("cuMemGetAddressRange failed for signal VA %p: %d",
			      reinterpret_cast<void *>(signal_va), ret);
		return ret;
	}

	/* Clamp to the MR: cuMemGetAddressRange returns the whole containing
	   allocation, which can be far larger than the registered region. */
	uintptr_t seg_base = reinterpret_cast<uintptr_t>(seg_base_ptr);
	uintptr_t seg_end = seg_base + seg_size;
	uintptr_t mr_start = reinterpret_cast<uintptr_t>(mr->input_address);
	uintptr_t mr_end = mr_start + mr->size;
	uintptr_t pin_base = seg_base > mr_start ? seg_base : mr_start;
	uintptr_t pin_end = seg_end < mr_end ? seg_end : mr_end;
	if (pin_end <= pin_base) {
		NCCL_OFI_WARN("Signal VA %p outside MR range",
			      reinterpret_cast<void *>(signal_va));
		return -EINVAL;
	}
	size_t pin_len = pin_end - pin_base;

	/* Host-NUMA segments can't be GDRCopy-pinned and are updated with a CPU
	   atomic instead (gdr_handle stays null). We only reach this for a
	   NCCL_PTR_CUDA MR, so the memory is either a VMM allocation (classified
	   here) or a plain cudaMalloc buffer. classification via
	   cuMemRetainAllocationHandle only works for VMM allocations, so a
	   failure means the latter -- device memory that is GDRCopy-pinnable --
	   hence we treat classify-failure as device (not host). */
	bool is_host = false;
	if (nccl_net_ofi_gpu_seg_is_host(reinterpret_cast<void *>(seg_base),
					 &is_host) != 0) {
		is_host = false;
	}

	nccl_ofi_device_copy::RegHandle *gdr = nullptr;
	if (!is_host) {
		ret = get_device_copy().register_region(
			reinterpret_cast<void *>(pin_base), pin_len,
			selected_nic_uses_pcie, gdr);
		if (ret != 0) {
			NCCL_OFI_WARN("GDRCopy segment pin failed for %p (len %zu): %d",
				      reinterpret_cast<void *>(pin_base), pin_len, ret);
			return ret;
		}
	}

	/* gdr is null for a host segment, non-null for a pinned device segment;
	   that null-ness is what do_gin_signal keys off. */
	mr->signal_segs.push_back(signal_seg_t{pin_base, pin_len, gdr});
	*out = &mr->signal_segs.back();
	return 0;
}

/* Fill `work` with everything the worker needs to apply this signal's
 * read-modify-write. The mr_handle_map lookup and segment discovery happen
 * here, on the proxy thread under ep_lock, so the worker never touches the
 * map (which a concurrent deregMrSym could mutate) or needs a CUDA context
 * (ensure_signal_seg uses cuMemGetAddressRange). */
int nccl_ofi_rdma_gin_put_comm::build_signal_work(
	const nccl_net_ofi_gin_signal_metadata_msg_t &metadata, gin_signal_work_entry &work)
{
	void *signal_base = reinterpret_cast<void *>(metadata.signal_base_address);

	auto it = this->mr_handle_map.find(signal_base);
	if (OFI_UNLIKELY(it == this->mr_handle_map.end())) {
		NCCL_OFI_WARN("Signal base address %p not found in MR handle map", signal_base);
		return -EINVAL;
	}
	nccl_ofi_rdma_gin_symm_mr_handle *mr_handle = it->second.handle;

	work.signal_base_address = metadata.signal_base_address;
	work.signal_value = metadata.signal_value;
	work.type = mr_handle->type;
	work.signal_never_reset = mr_handle->signal_never_reset;

	/* Reject a peer-supplied offset that would place the 8-byte counter
	   outside the MR (overflow- and underflow-safe) before we use it. */
	if (OFI_UNLIKELY(metadata.signal_offset > mr_handle->size ||
			 mr_handle->size - metadata.signal_offset < sizeof(uint64_t))) {
		NCCL_OFI_WARN("Signal offset %lu out of range for MR of size %zu",
			      metadata.signal_offset, mr_handle->size);
		return -EINVAL;
	}

	if (mr_handle->type == NCCL_PTR_CUDA) {
		uintptr_t signal_va = metadata.signal_base_address +
				      metadata.signal_offset;

		/* Lazily discover and pin the segment this signal lands in;
		   ensure_signal_seg binds the comm's context for the lookup. */
		signal_seg_t *seg = nullptr;
		int ret = ensure_signal_seg(mr_handle, signal_va, &seg);
		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("Failed to ensure signal segment for VA %p",
				      reinterpret_cast<void *>(signal_va));
			return ret;
		}

		work.gdr_handle = seg->gdr_handle;  /* null for host-NUMA segment */
		work.signal_offset = signal_va - seg->seg_base;  /* segment-relative */
		work.host_signal_va = signal_va;  /* for host-NUMA CPU-atomic path */

		if (mr_handle->signal_never_reset && seg->gdr_handle != nullptr) {
			uint64_t idx = metadata.signal_offset / sizeof(uint64_t);
			work.signal_shadow_slot = &mr_handle->signal_shadow[idx];
		} else {
			work.signal_shadow_slot = nullptr;
		}
	} else {
		/* Host path: worker uses a CPU atomic at the signal VA. */
		work.gdr_handle = nullptr;
		work.signal_offset = metadata.signal_offset;
		work.host_signal_va = metadata.signal_base_address + metadata.signal_offset;
		work.signal_shadow_slot = nullptr;
	}
	return 0;
}

/* Apply one signal read-modify-write from the captured work-entry fields.
 * Static: it needs no comm state (the segment gdr handle and offsets are all
 * in the entry), which is what lets the shared worker run it without touching
 * any comm's mr_handle_map or calling ensure_signal_seg. */
int nccl_ofi_rdma_gin_put_comm::apply_signal_work(const gin_signal_work_entry &work,
						  std::unordered_map<uintptr_t, uint64_t> &written)
{
	uint64_t add_value = work.signal_value;

	if (work.type == NCCL_PTR_CUDA) {

		if (work.gdr_handle == nullptr) {
			/* Host-NUMA segment within a CUDA MR: not GDRCopy-pinnable,
			   update with a CPU atomic at the host-accessible signal VA. The
			   counter is foreign (non-std::atomic) storage, so wrap it with
			   std::atomic_ref. Relaxed: only atomicity is needed, ordering is
			   handled by the put-before-signal protocol upstream. */
			auto *dest = reinterpret_cast<uint64_t *>(work.host_signal_va);
			std::atomic_ref<uint64_t>(*dest).fetch_add(add_value,
								   std::memory_order_relaxed);
			return 0;
		}

		uint64_t new_value;
		int ret;

		if (work.signal_never_reset) {
			/* Fast path: the signal is never reset, so our host-side
			   shadow is authoritative. Add to the shadow and do a
			   one-way write to the device, skipping the device read.
			   apply_signal_work only ever runs on the gdrcopy worker
			   thread, so the shadow needs no additional locking. */
			new_value = (*work.signal_shadow_slot += add_value);
		} else {
			/* Slow path: the signal may have been reset out from under
			   us (e.g. VA signals), so read the current value back from
			   the device before adding. A slot this batch already wrote
			   still holds that value, because a reset must not race with
			   signal updates and every entry of the batch is one. */
			uint64_t old_value;
			auto it = written.find(work.host_signal_va);

			if (it != written.end()) {
				old_value = it->second;
			} else {
				ret = get_device_copy().copy_from_device(*work.gdr_handle,
									 work.signal_offset,
									 &old_value,
									 sizeof(old_value));
				if (OFI_UNLIKELY(ret != 0)) {
					NCCL_OFI_WARN("Failed to read current signal value");
					return -ret;
				}
			}

			new_value = old_value + add_value;
		}

		/* Write using GDRcopy. */
		ret = get_device_copy().copy_to_device(&new_value, *work.gdr_handle,
						       work.signal_offset, sizeof(new_value));
		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("Failed to update signal value");
			return -ret;
		}

		if (!work.signal_never_reset) {
			written[work.host_signal_va] = new_value;
		}

	} else {
		assert(work.type == NCCL_PTR_HOST);
		/* Foreign (non-std::atomic) storage wrapped with std::atomic_ref.
		   Relaxed as above -- see the host-NUMA path. */
		auto *dest = reinterpret_cast<uint64_t *>(work.host_signal_va);
		std::atomic_ref<uint64_t>(*dest).fetch_add(add_value,
							   std::memory_order_relaxed);
	}

	return 0;
}

int nccl_ofi_rdma_gin_put_comm::do_gin_signal_and_trace(uint32_t peer_rank,
					      nccl_net_ofi_gin_iputsignal_recv_req *req)
{
	NCCL_OFI_TRACE_GIN_SIGNAL_DELIVERY_BEGIN(dev, this, peer_rank,
						 req->metadata.header.seq_num, req);

	/* Build this signal's work item and hand it to the shared worker. The
	 * proxy reaps via drain_gdrcopy_done_queue() each progress tick, which
	 * emits the matching DELIVERY_END trace once the gdrcopy has landed. */
	gin_signal_work_entry work;
	int ret = build_signal_work(req->metadata, work);
	if (OFI_UNLIKELY(ret != 0)) {
		return ret;
	}
	return hand_off_signal_work(work, req, peer_rank);
}

/* Hand a signal-delivery work item to the single process-wide gdrcopy worker.
 * `gate_req` carries the in-flight gate (its done entry re-runs retire); for a
 * folded run `work` already holds the summed value, for a single signal the
 * caller built `work` from that req's metadata.
 *
 * On the teardown (closing) path the worker is already quiesced for this comm,
 * so apply the signal synchronously on the proxy and complete gate_req inline.
 * This cannot race the worker's read-modify-write: closeColl sets `closing` and
 * then drains outstanding_gdrcopy to zero before proceeding, so once any signal
 * reaches this branch the worker provably holds no entry for this comm (and
 * `closing` stops new entries reaching it), making the proxy the sole writer of
 * the counter. Otherwise mark gate_req in-flight, account the hand-off, and spin
 * until the worker takes it. */
int nccl_ofi_rdma_gin_put_comm::hand_off_signal_work(
	gin_signal_work_entry &work, nccl_net_ofi_gin_iputsignal_recv_req *gate_req,
	uint32_t peer_rank)
{
	work.comm = this;
	work.req = gate_req;
	work.peer_rank = peer_rank;
	work.seq_num = gate_req->metadata.header.seq_num;

	if (OFI_UNLIKELY(closing.load(std::memory_order_acquire))) {
		std::unordered_map<uintptr_t, uint64_t> batch_of_one;
		gate_req->gdrcopy_status = apply_signal_work(work, batch_of_one);
		gate_req->gdrcopy_in_flight = false;
		NCCL_OFI_TRACE_GIN_SIGNAL_DELIVERY_END(dev, this, work.peer_rank, work.seq_num,
						       gate_req);
		return gate_req->gdrcopy_status;
	}

	gate_req->gdrcopy_in_flight = true;
	gate_req->gdrcopy_status = 0;

	/* Count the outstanding hand-off before publishing it to the worker.
	 * Release so this increment happens-before the enqueue, without relying on
	 * the ring's internal ordering: the worker must never observe the queued
	 * item before the count reflects it. */
	outstanding_gdrcopy.fetch_add(1, std::memory_order_release);

	auto &worker = nccl_ofi_gin_gdrcopy_worker::get();
	while (!worker.enqueue(work)) {
		nccl_ofi_cpu_relax();
	}
	return 0;
}

/* Hand a signal-delivery work item to the single process-wide gdrcopy worker.
 *
 * During teardown (closing set) the worker has already been quiesced for this
 * comm, so we apply the signal synchronously on the proxy instead of handing
 * it to the worker — this keeps outstanding_gdrcopy from rising again after
 * closeColl drove it to zero, and is race-free because the worker provably
 * holds no entry for this comm at that point.
 *
 * On a full work ring the proxy must not run the gdrcopy itself in steady
 * state: the worker is the sole owner of that read-modify-write, and two
 * concurrent r-m-w against a PCIe-mapped counter can lose increments. We spin
 * instead until the worker makes room, which it does without our help.
 *
 * The req is marked in_flight before enqueue so retire_completed_peer_iput_ops
 * will not advance past it, return it to the pool, or stash an ACK while the
 * gdrcopy is outstanding. */
/* Drain this comm's done queue. Each entry is a signal whose gdrcopy has
 * already been applied by the worker. Clearing gdrcopy_in_flight here is what
 * unblocks retire_completed_peer_iput_ops for this seq num: ACK stash, map
 * erase and request pool return all run after this point. Returns the first
 * nonzero worker status so callers can propagate failures. */
int nccl_ofi_rdma_gin_put_comm::drain_gdrcopy_done_queue()
{
	gin_signal_done_entry done;
	int ret = 0;
	while (gdrcopy_done_queue.pop(done)) {
		NCCL_OFI_TRACE_GIN_SIGNAL_DELIVERY_END(dev, this, done.peer_rank,
						       done.seq_num, done.req);

		auto *req = done.req;
		req->gdrcopy_status = done.status;
		/* Release so the proxy thread observes gdrcopy_status before
		 * it sees in_flight cleared. */
		std::atomic_thread_fence(std::memory_order_release);
		req->gdrcopy_in_flight = false;

		if (OFI_UNLIKELY(done.status != 0)) {
			NCCL_OFI_WARN("gdrcopy worker failed for signal seq_num %hu (rc=%d)",
				      done.seq_num, done.status);
			if (ret == 0) {
				ret = done.status;
			}
		}

		if (req->gdrcopy_pool_return_deferred) {
			req->gdrcopy_pool_return_deferred = false;
			this->get_resources().return_req_to_pool(req);
		}

		int retire_ret = retire_completed_peer_iput_ops(done.peer_rank);
		if (OFI_UNLIKELY(retire_ret != 0) && ret == 0) {
			ret = retire_ret;
		}
	}
	return ret;
}

/* ---- Single process-wide gdrcopy worker ---- */

nccl_ofi_gin_gdrcopy_worker &nccl_ofi_gin_gdrcopy_worker::get()
{
	static nccl_ofi_gin_gdrcopy_worker instance;
	return instance;
}

nccl_ofi_gin_gdrcopy_worker::nccl_ofi_gin_gdrcopy_worker()
{
	/* Throws std::system_error on spawn failure; the first comm's ctor
	 * catches it and aborts comm creation (we never run the r-m-w on a
	 * proxy thread in steady state). */
	thread = std::thread(&nccl_ofi_gin_gdrcopy_worker::run_loop, this);
}

nccl_ofi_gin_gdrcopy_worker::~nccl_ofi_gin_gdrcopy_worker()
{
	stop.store(1, std::memory_order_release);
	/* The constructor always spawns the worker and the class is non-copyable,
	   non-movable, and never detaches, so the thread is always joinable here. */
	thread.join();
}

/* Apply a batch of work items in ring order. The ring holds each comm's
 * entries in the order its proxy handed them off, so applying in order keeps
 * each peer's signals in order. An entry that hits the same slot as the next
 * entry is folded into it, which moves no signal past another. One done
 * entry is pushed per request, after the whole batch is applied. */
void nccl_ofi_gin_gdrcopy_worker::apply_and_complete(gin_signal_work_entry *batch, size_t n)
{
	size_t first = 0;

	written_values.clear();
	fold_status.resize(n);

	for (size_t i = 0; i < n; ++i) {
		if (i + 1 < n && batch[i + 1].comm == batch[i].comm &&
		    batch[i + 1].host_signal_va == batch[i].host_signal_va) {
			batch[i + 1].signal_value += batch[i].signal_value;
			continue;
		}
		int ret = nccl_ofi_rdma_gin_put_comm::apply_signal_work(batch[i], written_values);
		for (; first <= i; ++first) {
			fold_status[first] = ret;
		}
	}

	for (size_t i = 0; i < n; ++i) {
		gin_signal_work_entry &member = batch[i];
		gin_signal_done_entry done;
		done.req = member.req;
		done.peer_rank = member.peer_rank;
		done.seq_num = member.seq_num;
		done.status = fold_status[i];
		deliver_done(member.comm, done);
	}
}

/* Route one completed signal to its comm's done queue. The worker must never
 * block here: a comm whose proxy has momentarily stopped draining (e.g. it is
 * in await_pending_requests at closeColl) would otherwise head-of-line block
 * delivery for every other comm and deadlock the process. So on a full done
 * queue we stash the entry and move on; flush_done_entries retries it later.
 *
 * The outstanding_gdrcopy decrement happens only once the entry is actually in
 * the comm's done queue (here or in the flush), never while it is stashed:
 * closeColl reads that count to decide the comm is safe to delete, so the
 * worker must still hold a reference for any entry it has not yet handed off. */
void nccl_ofi_gin_gdrcopy_worker::deliver_done(nccl_ofi_rdma_gin_put_comm *comm,
					       const gin_signal_done_entry &done)
{
	if (!done_entries.empty() || !comm->gdrcopy_done_queue.push(done)) {
		/* Either this comm (or an earlier one) already has stashed
		 * entries — push here would jump ahead of them and break
		 * per-comm FIFO — or the queue is full right now. Stash. */
		done_entries.push_back({comm, done});
		return;
	}
	comm->outstanding_gdrcopy.fetch_sub(1, std::memory_order_release);
}

/* Retry stashed done entries in FIFO order. A comm whose queue is still full
 * is marked blocked for this pass and all its later stashed entries are kept
 * (preserving per-comm order) while other comms continue to drain. */
void nccl_ofi_gin_gdrcopy_worker::flush_done_entries()
{
	if (done_entries.empty()) {
		return;
	}

	blocked_comms.clear();
	size_t kept = 0;
	for (size_t i = 0; i < done_entries.size(); ++i) {
		deferred_done &s = done_entries[i];

		bool blocked = false;
		for (auto *c : blocked_comms) {
			if (c == s.comm) {
				blocked = true;
				break;
			}
		}

		if (!blocked && s.comm->gdrcopy_done_queue.push(s.done)) {
			s.comm->outstanding_gdrcopy.fetch_sub(1, std::memory_order_release);
			continue;
		}

		/* Could not deliver: keep it, and block this comm so we do not
		 * reorder its later entries ahead of this one. */
		blocked_comms.push_back(s.comm);
		done_entries[kept++] = s;
	}
	done_entries.resize(kept);
}

void nccl_ofi_gin_gdrcopy_worker::run_loop()
{
	/* Drain up to OFI_NCCL_MAX_GDR_COPY_BATCH work items each iteration and hand
	 * them to apply_and_complete, which coalesces adjacent same-slot entries
	 * within the batch. static (not on the stack) because the buffer is large
	 * and the worker is the sole thread touching it. */
	static gin_signal_work_entry batch[OFI_NCCL_MAX_GDR_COPY_BATCH];

	while (true) {
		/* Retry any done entries a full comm queue made us stash on a
		 * previous iteration before producing more. */
		flush_done_entries();

		size_t n = 0;
		while (n < OFI_NCCL_MAX_GDR_COPY_BATCH && work_queue.pop(batch[n])) {
			++n;
		}

		if (n == 0) {
			/* Nothing new to apply. After stop is set, exit once both
			 * the work ring and the done stash are fully drained, so
			 * no completed signal is left undelivered. Otherwise
			 * busy-poll: we deliberately busy-poll rather than block on
			 * a condition variable because signal delivery is
			 * latency-critical and a wakeup syscall round-trip would
			 * show up directly in the critical path, so the worker pegs
			 * one core instead. */
			if (stop.load(std::memory_order_acquire) && done_entries.empty()) {
				break;
			}
			asm volatile("" ::: "memory");
			continue;
		}

		apply_and_complete(batch, n);
	}
}

int nccl_ofi_rdma_gin_put_comm::iput_signal_recv_req_completion(uint32_t peer_rank, uint64_t map_key,
						       nccl_net_ofi_gin_iputsignal_recv_req *req)
{
	int ret = 0;

	NCCL_OFI_TRACE(NCCL_NET, "Completed iputSignal seq num %hu on target",
		       req->metadata.header.seq_num);

	if (req->metadata_received) {
		ret = do_gin_signal_and_trace(peer_rank, req);
		if (ret != 0) {
			return ret;
		}
	}

	/* Remove this request entry from the map */
	size_t n_removed = this->outstanding_iput_signal_recv_reqs.erase(map_key);
	assert_always(n_removed == 1);

	return ret;
}

/* Receiver-side ACK emission. Called from the metadata/write CQ handlers
   after rx_consumed has been advanced by retire_completed_peer_iput_ops.

   Emits a standalone ACK only when the sender explicitly requested one
   (the ack_req bit was set in either the data immediate or the metadata
   header for any of this peer's in-flight ops). Writedata-routed providers
   include a grant based on the shared CQ and target EQ budgets. */
int nccl_ofi_rdma_gin_put_comm::maybe_send_ack(uint32_t peer_rank, bool sender_requested)
{
	if (!sender_requested) {
		return 0;
	}

	auto &rank_comm = this->rank_comms[peer_rank];
	gin_ack_msg ack_msg = {};
	flow_policy->prepare_ack(rank_comm, rank_comm.rx_consumed, ack_msg);
	int ret = send_ack(peer_rank, ack_msg);
	if (OFI_UNLIKELY(ret != 0)) {
		return ret;
	}
	return 0;
}

int nccl_ofi_rdma_gin_put_comm::retire_completed_peer_iput_ops(uint32_t peer_rank)
{
	int ret = 0;
	bool ack_requested = false;

	/* Walk in-order delivered ops, advancing rx_consumed as we go. The
	   sender's flow-control window opens once we send back a standalone
	   ACK (maybe_send_ack at the end of this function).

	   Producer-side coalescing (strong ordering): rather than post one
	   gdrcopy work item per signal, we greedily fold a maximal run of
	   consecutive ready signals targeting the SAME (base,offset) slot into
	   a single +N read-modify-write, posted once to the worker. Signal adds
	   commute, so summing the run's values and applying them as one r-m-w
	   lands the counter on the same value while collapsing the run to one
	   PCIe write and one ring slot. Only the run's last req carries the
	   in-flight gate; its done entry re-runs retire for the whole run. */
	while (true) {
		auto &rank_comm = this->rank_comms[peer_rank];
		uint16_t next_seq_num = rank_comm.next_delivered_signal_seq_num;

		uint64_t map_key = get_req_map_key(peer_rank, next_seq_num);
		auto it = this->outstanding_iput_signal_recv_reqs.find(map_key);
		if (it == this->outstanding_iput_signal_recv_reqs.end()) {
			/* No more signals to deliver */
			break;
		}
		auto *req = it->second;
		if (req->num_seg_completions != req->total_segments) {
			/* No more signals to deliver */
			break;
		}

		if (req->gdrcopy_in_flight) {
			/* Hand-off to worker hasn't completed; cannot ACK
			 * or recycle this seq num yet. Strict ordering means
			 * later seq nums also have to wait. */
			break;
		}

		if (OFI_UNLIKELY(req->gdrcopy_status != 0)) {
			ret = req->gdrcopy_status;
			return ret;
		}

		/* Fall back to the original per-req completion path when the
		   req has no metadata yet (a write-only completion can mark
		   a req segment-complete before its metadata message arrives,
		   so signal_base_address is not populated) — the per-req path
		   correctly skips the gdrcopy in that case.
		   Folding only applies with metadata in hand, which is also the
		   only case build_signal_work can resolve the slot. */
		if (!req->metadata_received) {
			ack_requested = ack_requested || req->is_ack_requested;
			rank_comm.rx_consumed = gin_cursor_inc(rank_comm.rx_consumed);
			rank_comm.next_delivered_signal_seq_num =
				(rank_comm.next_delivered_signal_seq_num + 1) & GIN_IMM_SEQ_MASK;
			ret = iput_signal_recv_req_completion(peer_rank, map_key, req);
			if (OFI_UNLIKELY(ret != 0)) {
				return ret;
			}
			this->get_resources().return_req_to_pool(req);
			continue;
		}

		/* Strong ordering: build the work item for this slot once, then
		   greedily extend the run over consecutive same-slot ready
		   signals. For each member of the run we sum its value into the
		   fold, advance the cursor, erase it from the outstanding map and
		   recycle it inline — the same per-req lifecycle as before, except
		   the whole run posts a single +N work item (below) instead of K.

		   Recycling reqs that the fold's gdrcopy still covers is safe for
		   the same reason the per-signal path could recycle an in-flight
		   req: the worker captured the folded work by value, so the done
		   entry's req pointer is never dereferenced (status travels by
		   value). */
		gin_signal_work_entry folded {};
		ret = build_signal_work(req->metadata, folded);
		if (OFI_UNLIKELY(ret != 0)) {
			return ret;
		}
		folded.signal_value = 0;

		/* First pass: extend the run over consecutive same-slot ready
		   signals, summing values and advancing the cursor / erasing /
		   recycling each member EXCEPT the last (gate) req. The gate req
		   stays live until after we post, so hand_off_signal_work can
		   set its in-flight gate before it returns to the pool — matching
		   the original mark-in-flight-then-recycle ordering. */
		nccl_net_ofi_gin_iputsignal_recv_req *gate_req = req;
		uint64_t gate_key = map_key;
		uint16_t cur_seq = next_seq_num;
		uint64_t cur_key = map_key;
		auto *cur_req = req;

		while (true) {
			folded.signal_value += cur_req->metadata.signal_value;
			ack_requested = ack_requested || cur_req->is_ack_requested;
			rank_comm.rx_consumed = gin_cursor_inc(rank_comm.rx_consumed);
			rank_comm.next_delivered_signal_seq_num =
				(rank_comm.next_delivered_signal_seq_num + 1) & GIN_IMM_SEQ_MASK;

			/* Peek the next consecutive seq; fold only if it is ready and
			   hits the same slot. */
			uint16_t peek_seq = (cur_seq + 1) & GIN_IMM_SEQ_MASK;
			uint64_t peek_key = get_req_map_key(peer_rank, peek_seq);
			auto peek_it = this->outstanding_iput_signal_recv_reqs.find(peek_key);
			bool extend = peek_it != this->outstanding_iput_signal_recv_reqs.end();
			nccl_net_ofi_gin_iputsignal_recv_req *peek_req = nullptr;
			if (extend) {
				peek_req = peek_it->second;
				extend = peek_req->num_seg_completions == peek_req->total_segments &&
					 peek_req->metadata_received &&
					 !peek_req->gdrcopy_in_flight &&
					 peek_req->gdrcopy_status == 0 &&
					 peek_req->metadata.signal_base_address ==
						 folded.signal_base_address &&
					 peek_req->metadata.signal_offset == folded.signal_offset;
			}

			if (!extend) {
				/* cur_req is the gate; leave it in the map + live and
				   stop. */
				gate_req = cur_req;
				gate_key = cur_key;
				break;
			}

			/* cur_req is an interior member: erase + recycle it now. */
			size_t n_removed = this->outstanding_iput_signal_recv_reqs.erase(cur_key);
			assert_always(n_removed == 1);
			this->get_resources().return_req_to_pool(cur_req);

			cur_seq = peek_seq;
			cur_key = peek_key;
			cur_req = peek_req;
		}

		/* Post the single folded +N work item, gated on the run's last
		   req (its done entry re-runs retire for the whole run). The gate
		   req is still in the map and live here. */
		ret = hand_off_signal_work(folded, gate_req, peer_rank);
		if (OFI_UNLIKELY(ret != 0)) {
			return ret;
		}

		/* Now retire the gate req: erase + recycle, mirroring the original
		   post-then-recycle for an in-flight req (benign: the worker holds
		   the folded work by value). */
		size_t n_removed = this->outstanding_iput_signal_recv_reqs.erase(gate_key);
		assert_always(n_removed == 1);

		/* If the worker still has the gate req's gdrcopy in flight, defer its
		   return to the pool: the done entry will re-run retire and recycle it
		   then. Otherwise (synchronous closing-path apply) recycle it now. */
		if (gate_req->gdrcopy_in_flight) {
			gate_req->gdrcopy_pool_return_deferred = true;
			break;
		}

		this->get_resources().return_req_to_pool(gate_req);
	}

	/* If the sender requested an ACK, emit a standalone ACK now. */
	return maybe_send_ack(peer_rank, ack_requested);
}

int nccl_ofi_rdma_gin_put_comm::handle_signal_metadata_completion(
	const nccl_net_ofi_gin_signal_metadata_msg_t *metadata_msg,
	fi_addr_t /*src_addr*/, uint16_t rail_id)
{
	int ret = 0;

	uint16_t msg_seq_num = metadata_msg->header.seq_num;
	uint16_t num_segments = metadata_msg->header.seq_seg_cnt;

	const uint64_t peer_rank_value = metadata_msg->header.src_rank;
	if (OFI_UNLIKELY(!gin_peer_rank_is_valid(peer_rank_value, nranks))) {
		NCCL_OFI_WARN("Invalid GIN metadata source rank %llu (nranks=%d) on rail %u",
			      static_cast<unsigned long long>(peer_rank_value), nranks, rail_id);
		return -EINVAL;
	}
	const uint32_t peer_rank = static_cast<uint32_t>(peer_rank_value);

	NCCL_OFI_TRACE_GIN_HANDLE_SIGNAL_METADATA_COMPLETION_FUNC_START(
		dev, this, rail_id, peer_rank, msg_seq_num, num_segments);

	uint64_t map_key = get_req_map_key(peer_rank, msg_seq_num);

	const bool meta_ack_req = (metadata_msg->header.ack_req != 0);

	auto it = outstanding_iput_signal_recv_reqs.find(map_key);
	nccl_net_ofi_gin_iputsignal_recv_req *req;
	if (it == outstanding_iput_signal_recv_reqs.end()) {
		req = get_resources().get_req_from_pool<nccl_net_ofi_gin_iputsignal_recv_req>();

		req->num_seg_completions = 1;
		req->total_segments = num_segments;
		req->metadata = *metadata_msg;
		req->metadata_received = true;
		req->is_ack_requested = meta_ack_req;
		outstanding_iput_signal_recv_reqs[map_key] = req;
	} else {
		req = it->second;

		req->metadata = *metadata_msg;
		req->metadata_received = true;
		req->num_seg_completions += 1;
		/* OR across submission paths: data-imm or metadata header may
		   request the ACK; honor either. */
		req->is_ack_requested = req->is_ack_requested || meta_ack_req;
	}

	if (req->num_seg_completions == req->total_segments) {
		// If this packet is not full there is no reason to try and retire packets.
		ret = retire_completed_peer_iput_ops(peer_rank);
	}

	NCCL_OFI_TRACE_GIN_HANDLE_SIGNAL_METADATA_COMPLETION_FUNC_END(
		dev, this, rail_id, peer_rank, msg_seq_num, ret);

	return ret;
}

int nccl_ofi_rdma_gin_put_comm::handle_ack_completion(const gin_ack_msg *ack_msg,
						      fi_addr_t /*src_addr*/, uint16_t rail_id)
{
	const uint64_t peer_rank_value = ack_msg->src_rank;
	if (OFI_UNLIKELY(!gin_peer_rank_is_valid(peer_rank_value, nranks))) {
		NCCL_OFI_WARN("Invalid GIN ACK source rank %llu (nranks=%d) on rail %u",
			      static_cast<unsigned long long>(peer_rank_value), nranks, rail_id);
		return -EINVAL;
	}
	const uint32_t peer_rank = static_cast<uint32_t>(peer_rank_value);
	uint32_t rx_consumed = ack_msg->rx_consumed;

	NCCL_OFI_TRACE_GIN_HANDLE_ACK_COMPLETION_FUNC_START(dev, this, rail_id, peer_rank, rx_consumed);

	NCCL_OFI_TRACE_GIN_ACK_RECV(dev, rail_id, this, peer_rank, rx_consumed);

	/* The wire ACK carries the receiver's full rx_consumed cursor.
	   apply_rx_consumed() advances tx_tail wrap-safely; older ACKs
	   arriving after newer ones don't move tx_tail forward, and the
	   flow policy must not let them widen the sender window. */
	const bool is_newest_ack = apply_rx_consumed(peer_rank, rx_consumed);
	flow_policy->process_ack(rank_comms[peer_rank], *ack_msg, is_newest_ack);

	NCCL_OFI_TRACE_GIN_HANDLE_ACK_COMPLETION_FUNC_END(dev, this, rail_id, peer_rank,
						  rx_consumed, 0);
	return 0;
}

int nccl_ofi_rdma_gin_put_comm::handle_signal_write_completion(struct fi_cq_data_entry * cq_entry,
						      fi_addr_t src_addr, uint16_t rail_id)
{
	/* RDMA write-immediate completion */
	uint64_t total_segms = GIN_IMM_GET_SEG_CNT(cq_entry->data);
	uint16_t msg_seq_num = GIN_IMM_GET_SEQ_NUM(cq_entry->data);
	bool is_ack_requested = GIN_IMM_GET_ACK_REQUESTED(cq_entry->data);

	const uint64_t peer_rank_value = get_resources().get_ep().get_rank_in_cq_data()
		? (cq_entry->data >> 32) : get_peer_rank(src_addr, rank_map[rail_id]);
	if (OFI_UNLIKELY(!gin_peer_rank_is_valid(peer_rank_value, nranks))) {
		NCCL_OFI_WARN("Invalid GIN write source rank %llu (nranks=%d) on rail %u",
			      static_cast<unsigned long long>(peer_rank_value), nranks, rail_id);
		return -EINVAL;
	}
	const uint32_t peer_rank = static_cast<uint32_t>(peer_rank_value);

	NCCL_OFI_TRACE_GIN_HANDLE_SIGNAL_WRITE_COMPLETION_FUNC_START(dev, this, rail_id, peer_rank,
								     msg_seq_num, total_segms,
								     cq_entry->len,
								     (int)is_ack_requested);

	uint64_t map_key = get_req_map_key(peer_rank, msg_seq_num);

	int ret = 0;

	auto it = outstanding_iput_signal_recv_reqs.find(map_key);
	nccl_net_ofi_gin_iputsignal_recv_req *req;
	if (it == outstanding_iput_signal_recv_reqs.end()) {
		req = get_resources().get_req_from_pool<nccl_net_ofi_gin_iputsignal_recv_req>();

		req->num_seg_completions = 1;
		req->total_segments = total_segms;
		req->is_ack_requested = is_ack_requested;
		outstanding_iput_signal_recv_reqs[map_key] = req;
	} else {
		req = it->second;
		assert(req->total_segments == total_segms);
		/* OR across submission paths: data-imm or metadata header may
		   request the ACK; honor either. */
		req->is_ack_requested = req->is_ack_requested || is_ack_requested;
		req->num_seg_completions += 1;
	}
	NCCL_OFI_TRACE_GIN_RECV_WRITE(dev, rail_id, cq_entry->len, this, peer_rank, msg_seq_num, req);

	if (req->num_seg_completions == req->total_segments) {
		/* Fill in the fields related to metadata */
		req->metadata.header.seq_num = msg_seq_num;
		req->metadata.header.seq_seg_cnt = req->total_segments;
		req->metadata.header.msg_type = GIN_MSG_TYPE_METADATA;

		// If this packet is not full there is no reason to try and retire packets.
		ret = retire_completed_peer_iput_ops(peer_rank);
	}

	NCCL_OFI_TRACE_GIN_HANDLE_SIGNAL_WRITE_COMPLETION_FUNC_END(dev, this, rail_id, peer_rank,
								   msg_seq_num, ret);

	return ret;
}
