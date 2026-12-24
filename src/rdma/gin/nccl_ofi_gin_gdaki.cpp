/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 *
 * GDAKI plugin for the GIN API. Shared APIs (init, devices, listen, connect,
 * regMrSym[DmaBuf], deregMrSym, closeColl, closeListen, ginProgress, finalize)
 * are reused from the proxy-side implementations in nccl_ofi_gin_api.cpp.
 * Only the GDAKI-specific APIs (createContext/destroyContext/get_properties/
 * queryLastError) live here.
 *
 * Lifecycle-managed ctx resources are implemented as standalone owner
 * classes in rdma/gin/nccl_ofi_gin_gdaki_resources.{h,cpp}; this file
 * orchestrates them.
 */

#include "config.h"

#include "rdma/gin/nccl_ofi_gin_gdaki.h"
#include "nccl_ofi.h"
#include "nccl_ofi_api.h"
#include "nccl_ofi_platform.h"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <rdma/fi_cm.h>
#include <rdma/fi_ext_efa.h>

#include "cm/nccl_ofi_cm_types.h"
#include "rdma/gin/nccl_ofi_gin.h"
#include "rdma/gin/nccl_ofi_gin_api.h"
#include "rdma/gin/nccl_ofi_gin_gdaki_resources.h"
#if HAVE_CUDA
#include "nccl_ofi_cuda.h"
#endif
#include "nccl_ofi_ofiutils.h"
#include "nccl_ofi_param.h"

/*
 * GDAKI contexts tracked by collComm so we can clean them up at
 * closeColl time. NCCL's GIN call sequence is supposed to be
 *   createContext -> destroyContext -> closeColl
 * but in practice (verified on alltoall_perf shutdown) destroyContext
 * is sometimes never called, leaving libfabric EPs / hardware counters
 * / scratch MRs open on the proxy domain. The proxy plugin then closes
 * its fabric/domain with our resources still alive, producing
 * "Failed to close fid_domain/fid_fabric: Device or resource busy"
 * warnings.
 *
 * The closeColl wrapper below sweeps any contexts created against this
 * collComm before delegating to the shared closeColl, ensuring our
 * resources are released before the proxy domain goes away.
 *
 * The map + mutex are bundled into a class so callers don't have to
 * remember to take the lock when manipulating the map.
 */
class gdaki_context_registry {
public:
	/** Register a newly-created context against its collComm. */
	void add(void *collComm, nccl_ofi_gin_gdaki_context *ctx)
	{
		std::lock_guard<std::mutex> lock(mu);
		map[collComm].push_back(ctx);
	}

	/**
	 * Deregister a context from whichever collComm bucket it lives in.
	 * Called from destroyContext, which is invoked either by NCCL or
	 * by our own closeColl sweep — both paths must remove the entry
	 * to avoid a double-free.
	 */
	void remove(nccl_ofi_gin_gdaki_context *ctx)
	{
		std::lock_guard<std::mutex> lock(mu);
		for (auto it = map.begin(); it != map.end(); ) {
			auto &vec = it->second;
			vec.erase(std::remove(vec.begin(), vec.end(), ctx), vec.end());
			if (vec.empty()) {
				it = map.erase(it);
			} else {
				++it;
			}
		}
	}

	/**
	 * Atomically take and remove all contexts for a given collComm.
	 * Used by closeColl to sweep any contexts that NCCL forgot to
	 * destroyContext.
	 */
	std::vector<nccl_ofi_gin_gdaki_context *> take_all(void *collComm)
	{
		std::lock_guard<std::mutex> lock(mu);
		auto it = map.find(collComm);
		if (it == map.end()) {
			return {};
		}
		auto leftover = std::move(it->second);
		map.erase(it);
		return leftover;
	}

private:
	std::mutex mu;
	std::unordered_map<void *, std::vector<nccl_ofi_gin_gdaki_context *>> map;
};

static gdaki_context_registry gdaki_contexts;

static ncclResult_t nccl_ofi_gin_gdaki_get_properties(int dev, ncclNetProperties_v12_t *props)
{
	nccl_ofi_properties_t ofi_properties;
	ncclResult_t ret = nccl_net_ofi_get_properties(dev, &ofi_properties);
	if (ret != ncclSuccess) {
		return ret;
	}

	props->name = ofi_properties.name;
	props->pciPath = ofi_properties.pci_path;
	props->guid = ofi_properties.guid;
	props->ptrSupport = NCCL_PTR_HOST;
	if (ofi_properties.hmem_support) {
		props->ptrSupport |= NCCL_PTR_CUDA;
	}
	if (ofi_properties.dmabuf_support) {
		props->ptrSupport |= NCCL_PTR_DMABUF;
	}

	props->regIsGlobal = ofi_properties.regIsGlobal;
	props->forceFlush = 0;
	props->speed = ofi_properties.port_speed;
	props->port = ofi_properties.port_number;
	props->latency = ofi_properties.latency;
	props->maxComms = ofi_properties.max_communicators;
	/* This should not matter for GDAKI, but for completeness it should be set to
	* ofi_properties.max_group_receives once the perf regression in proxy mode
	* is resolved
	*/
	props->maxRecvs = 1;
	props->netDeviceType = NCCL_NET_DEVICE_GIN_EFA_GDA;
	props->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
	props->vProps.ndevs = 1;
	props->vProps.devs[0] = dev;
	props->maxP2pBytes = ofi_properties.max_p2p_bytes;
	props->maxCollBytes = ofi_properties.max_coll_bytes;
	props->maxMultiRequestSize = 1;
	props->railId = -1;
	props->planeId = -1;

	return ncclSuccess;
}

/*
 * Allgather every endpoint address of one context in a SINGLE collective.
 *
 * `eps` lists this rank's endpoints for the context in slot order
 * (slot 0 = data EP, slots 1..global_n_sc = sc EPs). A nullptr slot is an
 * endpoint this rank does not have (asymmetric counts): it contributes a
 * zero-filled address so peers that DO have an endpoint at that slot still
 * exchange correctly. The collective is called once with a per-rank record
 * of all slots, instead of one allgather per endpoint.
 *
 * Returns a buffer of nranks * total_slots * ep_addr_len bytes laid out
 * rank-major then slot-major:
 *   addr(peer, slot) = &buf[(peer * total_slots + slot) * ep_addr_len]
 * Each poster endpoint's gdaki_target_addressing::populate() consumes this
 * buffer directly to build its [total_slots * nranks] target table.
 *
 * Throws std::runtime_error on fi_getname / allgather failure.
 */
/**
 * Run one of createContext's setup allgathers.
 *
 * createContext performs 1 + 2*effective_rails + nContexts of these in series,
 * every one of which waits on all peers, so each is a place the job can hang if
 * a peer dies. all_gather() polls the communicator's abort token and returns
 * -ECANCELED when it fires; say so in the message, since the application is the
 * one that aborted and only the log needs to tell the two apart.
 */
static void gdaki_setup_allgather(nccl_ofi_rdma_gin_put_comm *put_comm, void *data, size_t size,
				  const std::string &what)
{
	int ret = put_comm->get_ag_comm().all_gather(data, size);
	if (OFI_UNLIKELY(ret == -ECANCELED)) {
		throw std::runtime_error("communicator aborted during " + what);
	}
	if (OFI_UNLIKELY(ret != 0)) {
		throw std::runtime_error(what + " failed: " + std::to_string(ret));
	}
}

static std::vector<uint8_t> allgather_ep_addrs_batched(
	const std::vector<struct fid_ep *> &eps,
	nccl_ofi_rdma_gin_put_comm *put_comm,
	int nranks, int rank, size_t ep_addr_len)
{
	const size_t total_slots = eps.size();
	const size_t rec_len = total_slots * ep_addr_len;
	std::vector<uint8_t> all(nranks * rec_len, 0);

	uint8_t *my_rec = all.data() + (size_t)rank * rec_len;
	for (size_t s = 0; s < total_slots; s++) {
		if (eps[s] == nullptr) {
			continue; /* absent slot stays zero-filled */
		}
		size_t addrlen = ep_addr_len;
		int ret = fi_getname(&eps[s]->fid, my_rec + s * ep_addr_len, &addrlen);
		if (ret != 0) {
			throw std::runtime_error("fi_getname failed: " +
						 std::string(fi_strerror(-ret)));
		}
	}

	gdaki_setup_allgather(put_comm, all.data(), rec_len, "batched allgather of ep addresses");
	return all;
}

/*
 * Exchange each rank's (nSignals, nCounters) for this context across the
 * team and derive the asymmetric-count quantities the rest of
 * createContext needs. Ranks are NOT required to request the same counts.
 *
 * Fills ctx->global_n_sc = max over ranks of max(nSignals, nCounters),
 * which sizes the per-poster target table (total_slots = 1 +
 * global_n_sc) and the per-context endpoint-address allgather.
 *
 * Throws std::runtime_error on allgather failure.
 */
static void exchange_signal_counter_counts(nccl_ofi_gin_gdaki_context *ctx,
					    nccl_ofi_rdma_gin_put_comm *put_comm,
					    int nranks, int rank)
{
	/* allGather a 2-int record {nSignals, nCounters} per rank. Each rank
	 * fills its own slot; the collective fills the rest. */
	std::vector<int32_t> counts(nranks * 2, 0);
	counts[rank * 2 + 0] = ctx->nSignals;
	counts[rank * 2 + 1] = ctx->nCounters;
	gdaki_setup_allgather(put_comm, counts.data(), 2 * sizeof(int32_t),
			      "allgather of signal/counter counts");

	ctx->global_n_sc = 0;
	for (int p = 0; p < nranks; p++) {
		const int p_nSignals = counts[p * 2 + 0];
		const int p_nCounters = counts[p * 2 + 1];
		ctx->global_n_sc = std::max(ctx->global_n_sc,
					    std::max(p_nSignals, p_nCounters));
	}
}

/*
 * Allocate the per-context signal-only scratch buffer, register it on each
 * used rail's domain, and allgather (addr, rkey) per rail across ranks.
 * Each rail's results are stored in rail_shared[r] so the device handle for
 * a context on rail r points directly at that rail's [nranks] arrays.
 *
 * The kernel uses this for net.signal()-style writes that have no payload
 * (hasWins=false, bytes=0) — EFA still needs a registered remote address
 * to bump the receiver's FI_REMOTE_WRITE counter.
 *
 * Throws std::runtime_error on any libfabric / allgather failure; the
 * caller's catch handler unwinds via the ctx's RAII members.
 */
static void setup_scratch_buffer(nccl_ofi_gin_gdaki_context *ctx,
				 nccl_ofi_rdma_gin_put_comm *put_comm,
				 int nranks, int rank)
{
	constexpr size_t kScratchBytes = sizeof(uint64_t);
	ctx->scratch_buf = calloc(1, kScratchBytes);
	if (ctx->scratch_buf == nullptr) {
		throw std::runtime_error("scratch calloc failed");
	}
	ctx->scratch_local_addr = (uint64_t)ctx->scratch_buf;

	auto &domain = put_comm->get_resources().get_ep().get_domain();

	/* Register the shared scratch buffer on each used rail's domain,
	 * allgather per-rail, and populate GPU buffers. */
	for (uint16_t r = 0; r < ctx->effective_rails; r++) {
		struct fid_domain *dom_r = domain.get_ofi_domain(r).get();
		if (dom_r == nullptr) {
			throw std::runtime_error(
				"scratch: rail " + std::to_string(r) + " domain is null");
		}
		auto &rs = *ctx->rail_shared[r];

		struct iovec iov = { .iov_base = ctx->scratch_buf,
				     .iov_len = kScratchBytes };
		struct fi_mr_attr mr_attr = {};
		mr_attr.mr_iov = &iov;
		mr_attr.iov_count = 1;
		mr_attr.access = FI_REMOTE_WRITE | FI_WRITE;
		mr_attr.iface = FI_HMEM_SYSTEM;

		int mret = fi_mr_regattr(dom_r, &mr_attr, 0, &rs.scratch_mr);
		if (mret != 0) {
			throw std::runtime_error(
				"scratch fi_mr_regattr (rail " + std::to_string(r) +
				") failed: " + std::string(fi_strerror(-mret)));
		}
		rs.scratch_lkey = (uint32_t)fi_mr_key(rs.scratch_mr);

		std::vector<uint64_t> scratch_all_addrs(nranks, 0);
		std::vector<uint32_t> scratch_all_rkeys(nranks, 0);
		scratch_all_addrs[rank] = ctx->scratch_local_addr;
		scratch_all_rkeys[rank] = rs.scratch_lkey;

		gdaki_setup_allgather(put_comm, scratch_all_addrs.data(), sizeof(uint64_t),
				      "scratch allgather addrs (rail " + std::to_string(r) + ")");
		gdaki_setup_allgather(put_comm, scratch_all_rkeys.data(), sizeof(uint32_t),
				      "scratch allgather rkeys (rail " + std::to_string(r) + ")");

		rs.scratch_remote_addrs_buf.allocate(nranks);
		rs.scratch_remote_rkeys_buf.allocate(nranks);
		for (int i = 0; i < nranks; i++) {
			rs.scratch_remote_addrs_buf.host[i] = scratch_all_addrs[i];
			rs.scratch_remote_rkeys_buf.host[i] = scratch_all_rkeys[i];
		}
		rs.scratch_remote_addrs_buf.commit();
		rs.scratch_remote_rkeys_buf.commit();
	}
}

/*
 * Set up the PutValue source slot pool, shared across every logical
 * context's data endpoint and signal/counter (sc) endpoints.
 *
 * EFA's RDMA_WRITE WQE cannot use inline data, so PutValue stages each
 * value through a registered local source slot then RDMA-writes the
 * slot to the user's destination. The same WQE arrival on the receiver's
 * sc_endpoint bumps that endpoint's FI_REMOTE_WRITE counter, giving us
 * value-and-signal in one WQE; routing matches Put.
 *
 * No QP/EP is opened here: the WQE rides on whichever endpoint the
 * kernel selects (data or sc). The pool is one contiguous GPU-VMM
 * region registered as a single FI_HMEM_CUDA / FI_MR_DMABUF MR, sized
 * to the sum over all contexts of (data.sq_size + sum sc_endpoints[i].
 * sq_size) slots. Per-endpoint slice descriptors are uploaded so the
 * kernel can locate its slot range without sharing an allocator across
 * endpoints.
 *
 * Must be called after every context's data and sc_endpoints have been
 * populated so each sq_size is finalized.
 */
static void setup_putvalue_pool(nccl_ofi_gin_gdaki_context *ctx,
				nccl_ofi_rdma_gin_put_comm *put_comm)
{
	const int nContexts = ctx->nContexts;

	/* One pool slice per context, holding pvdata[c].sq_size slots. Total =
	 * sum over contexts of pvdata[c].sq_size. */
	uint64_t total_slots = 0;
	for (int c = 0; c < nContexts; c++) {
		if (ctx->pvdata[c]->base.sq_size == 0) {
			throw std::runtime_error(
				"putvalue: pvdata endpoint sq_size is zero (ctx " +
				std::to_string(c) + ")");
		}
		total_slots += ctx->pvdata[c]->base.sq_size;
	}

	ctx->putvalue_slot_size = NCCL_OFI_GDAKI_PUTVALUE_SLOT_SIZE;
	const size_t requested_bytes = (size_t)total_slots * ctx->putvalue_slot_size;

	/* Allocate GPU memory via VMM (cuMemCreate + cuMemMap with
	 * gpuDirectRDMACapable) so we can export a DMA-BUF for libfabric
	 * MR registration. The actual size returned is rounded up to the
	 * VMM granularity (typically 2 MiB on B200) — store that back so
	 * vmm_free in the destructor passes the correct size. */
	void *gpu_pool = nullptr;
	size_t actual_size = 0;
	if (nccl_net_ofi_gpu_vmm_alloc(&gpu_pool, requested_bytes, &actual_size) != 0) {
		throw std::runtime_error("putvalue gpu_vmm_alloc failed");
	}
	ctx->putvalue_buf = gpu_pool;
	ctx->putvalue_pool_bytes = actual_size;

	/* Get DMA-BUF fd. The DMA-BUF must cover the full mapped region
	 * (rounded to VMM granularity), not just the bytes we use. */
	int pv_fd = -1;
	size_t pv_fd_offset = 0;
	if (nccl_net_ofi_gpu_get_dma_buf_fd(gpu_pool, actual_size, false,
					    &pv_fd, &pv_fd_offset) != 0) {
		/* putvalue_buf / putvalue_pool_bytes are already set, so the ctx
		 * destructor frees the VMM allocation on this throw path, the
		 * same way it does for the get_gpu_device_for_addr and
		 * fi_mr_regattr failures below. No manual free here. */
		throw std::runtime_error("putvalue get_dma_buf_fd failed");
	}
	ctx->putvalue_dmabuf_fd = pv_fd;

	/* CUDA device id for FI_HMEM_CUDA */
	int cuda_dev = 0;
	if (nccl_net_ofi_get_gpu_device_for_addr(gpu_pool, &cuda_dev) != 0) {
		throw std::runtime_error("putvalue get_gpu_device_for_addr failed");
	}

	ctx->putvalue_local_addr = (uint64_t)gpu_pool;

	/* Register the one shared pool on each used rail's domain. The
	 * pool's GPU VA (and hence every endpoint's slice base) is the same
	 * across rails; only the lkey differs per rail. A logical context
	 * bound to rail r reads its putvalue lkey from rail_shared[r]. */
	auto &domain = put_comm->get_resources().get_ep().get_domain();
	for (uint16_t r = 0; r < ctx->effective_rails; r++) {
		struct fid_domain *dom_r = domain.get_ofi_domain(r).get();
		if (dom_r == nullptr) {
			throw std::runtime_error(
				"putvalue: rail " + std::to_string(r) + " domain is null");
		}
		auto &rs = *ctx->rail_shared[r];

		struct fi_mr_dmabuf pv_dmabuf = {};
		pv_dmabuf.fd        = pv_fd;
		pv_dmabuf.offset    = pv_fd_offset;
		pv_dmabuf.len       = actual_size;
		pv_dmabuf.base_addr = gpu_pool;

		struct fi_mr_attr pv_mr_attr = {};
		pv_mr_attr.dmabuf      = &pv_dmabuf;
		pv_mr_attr.iov_count   = 1;
		pv_mr_attr.access      = FI_WRITE;
		pv_mr_attr.iface       = FI_HMEM_CUDA;
		pv_mr_attr.device.cuda = cuda_dev;
		pv_mr_attr.requested_key = 0;

		int ret = fi_mr_regattr(dom_r, &pv_mr_attr, FI_MR_DMABUF, &rs.putvalue_mr);
		if (ret != 0) {
			throw std::runtime_error(
				"putvalue fi_mr_regattr (rail " + std::to_string(r) +
				", FI_MR_DMABUF, FI_HMEM_CUDA) failed: " +
				std::string(fi_strerror(-ret)));
		}
		rs.putvalue_lkey = (uint32_t)fi_mr_key(rs.putvalue_mr);
	}

	/* Assign each context's pool slice to its dedicated PutValue endpoint
	 * (pvdata). The slice base is stashed on pvdata's host state and uploaded
	 * later by populate_dev_handle into dev_handle.pvdata.putvalue_slice_base.
	 * Slices are laid out context-major, each pvdata[c].sq_size slots. */
	uint64_t cursor = ctx->putvalue_local_addr;
	for (int c = 0; c < nContexts; c++) {
		ctx->pvdata[c]->set_putvalue_slice_base(cursor);
		cursor += (uint64_t)ctx->pvdata[c]->base.sq_size * ctx->putvalue_slot_size;
	}
}


/*
 * Fill one entry of the contiguous dev_handles[] GPU array for logical
 * context `ctx_id`. Caller (createContext) owns the GPU buffer; this
 * function only writes the host-side copy. The whole array is committed
 * to GPU memory once after every entry is filled.
 */
static void populate_dev_handle(nccl_ofi_gin_gdaki_dev_handle &h,
				const nccl_ofi_gin_gdaki_context *ctx,
				int ctx_id,
				int nranks, int rank)
{
	h.data.qp = ctx->data[ctx_id]->base.gpu_qp.dev();
	h.data.cq = ctx->data[ctx_id]->base.gpu_cq.dev();
	h.data.target_address_handles = ctx->data[ctx_id]->base.targets.ahs.dev;
	h.data.target_remote_qpns     = ctx->data[ctx_id]->base.targets.qpns.dev;
	h.data.target_qkey            = ctx->data[ctx_id]->base.targets.qkeys.dev;
	h.data.sq_lock = 0;
	h.data.local_cntr_value = ctx->data[ctx_id]->local_cntr.gpu_ptr();
	h.data.submitted_count = 0;
	h.data.sq_size = ctx->data[ctx_id]->base.sq_size;

	/* Dedicated PutValue poster endpoint: same field set as data. Its target
	 * table resolves the same peer target slots (built in populate above). */
	h.pvdata.qp = ctx->pvdata[ctx_id]->base.gpu_qp.dev();
	h.pvdata.cq = ctx->pvdata[ctx_id]->base.gpu_cq.dev();
	h.pvdata.target_address_handles = ctx->pvdata[ctx_id]->base.targets.ahs.dev;
	h.pvdata.target_remote_qpns     = ctx->pvdata[ctx_id]->base.targets.qpns.dev;
	h.pvdata.target_qkey            = ctx->pvdata[ctx_id]->base.targets.qkeys.dev;
	h.pvdata.sq_lock = 0;
	h.pvdata.local_cntr_value = ctx->pvdata[ctx_id]->local_cntr.gpu_ptr();
	h.pvdata.submitted_count = 0;
	h.pvdata.sq_size = ctx->pvdata[ctx_id]->base.sq_size;
	h.pvdata.putvalue_slice_base = ctx->pvdata[ctx_id]->putvalue_slice_base;

	h.counter_handles = (ctx->nCounters > 0) ? ctx->d_counter_handles[ctx_id]->dev : nullptr;
	h.signal_handles  = (ctx->nSignals  > 0) ? ctx->d_signal_handles[ctx_id]->dev  : nullptr;
	h.nCounters = ctx->nCounters;
	h.nSignals  = ctx->nSignals;
	h.nranks = nranks;
	h.rank = rank;

	/* Multi-rail: bind this logical context to rail (ctx_id % num_rails).
	 * The kernel reads rail_id to select the matching per-rail mr_handle
	 * from the window; the scratch / putvalue keys below are pulled from
	 * this rail's shared registration so they're already rail-resolved. */
	const uint16_t rail_id = (uint16_t)(ctx_id % ctx->num_rails);
	const auto &rs = *ctx->rail_shared[rail_id];
	h.rail_id = rail_id;

	h.scratch_lkey         = rs.scratch_lkey;
	h.scratch_pad          = 0;
	h.scratch_local_addr   = ctx->scratch_local_addr;
	h.scratch_remote_addrs = rs.scratch_remote_addrs_buf.dev;
	h.scratch_remote_rkeys = rs.scratch_remote_rkeys_buf.dev;
	/* PutValue slot pool. slot_size and the pool base are rail-independent
	 * (one pool, same GPU VA on every rail); the per-context pool base lives
	 * on pvdata (set above from ctx->pvdata[ctx_id]->putvalue_slice_base).
	 * Only the lkey is per-rail (from rail_shared[rail_id]). No commit here —
	 * the caller commits the whole dev_handles[] array once after every entry
	 * is filled. */
	h.putvalue_lkey            = rs.putvalue_lkey;
	h.putvalue_slot_size       = (uint32_t)ctx->putvalue_slot_size;
}

/* `peers`: the ranks to resolve. */
static ncclResult_t nccl_ofi_gin_gdaki_createContext(void *collComm, ncclGinConfig_v13_t *config,
						     int backend_version,
						     std::span<const int> peers,
						     void **ginCtx,
						     ncclNetDeviceHandle_v11_t **devHandle)
{
	if (collComm == nullptr || config == nullptr || ginCtx == nullptr || devHandle == nullptr) {
		NCCL_OFI_WARN("gin GDAKI: createContext received NULL argument");
		return ncclInvalidArgument;
	}

	/*
	 * backendVersion selects the efa-dp-direct QP/CQ device-struct layout
	 * that NCCL was built to drive. NCCL picks it from efaGdaBackendMinVersions[]
	 * and passes it here; the plugin must build exactly that layout or refuse.
	 * Building a layout NCCL did not request would hand its kernel a struct it
	 * drives with the wrong field offsets -> silent memory corruption.
	 *
	 * backendVersion 1 selects the original efa-dp-direct layout;
	 * backendVersion 2 selects the version-1 layout.
	 */
	if (backend_version < NCCL_OFI_GDAKI_MIN_BACKEND_VERSION ||
	    backend_version > NCCL_OFI_GDAKI_MAX_BACKEND_VERSION) {
		NCCL_OFI_WARN("gin GDAKI: unsupported backendVersion %d "
			      "(plugin supports %d..%d); refusing rather than "
			      "building a mismatched device struct",
			      backend_version,
			      NCCL_OFI_GDAKI_MIN_BACKEND_VERSION,
			      NCCL_OFI_GDAKI_MAX_BACKEND_VERSION);
		return ncclInvalidArgument;
	}

	/*
	 * NCCL binds this op-table directly; there is no plugin-side mode
	 * selection. This is the only capability gate on the GDAKI path —
	 * verify here so failure is early and actionable rather than an
	 * obscure cntr_open_ext error mid-setup.
	 */
	if (!nccl_ofi_gin_gdaki_capable()) {
		NCCL_OFI_WARN(
			"gin GDAKI: createContext on a non-GDA-capable "
			"environment (requires an EFA provider, runtime "
			"libfabric >= 2.5, and viable DMA-BUF); GDAKI is "
			"unavailable here");
		return ncclInvalidUsage;
	}

	NCCL_OFI_INFO(NCCL_NET,
		      "gin GDAKI: createContext request: nSignals=%d nCounters=%d "
		      "nContexts=%d queueDepth=%d",
		      config->nSignals, config->nCounters,
		      config->nContexts, config->queueDepth);

	auto *put_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(collComm);
	int nranks = put_comm->get_nranks();
	int rank = put_comm->get_rank();

	/* Honor config->nContexts (NCCL's GIN API contract: createContext
	 * returns one ncclNetDeviceHandle whose .handle points at an array
	 * of nContexts per-context dev handles, indexed by ctx.contextId
	 * from the kernel). Defend against pathological zero/negative
	 * values by clamping to 1. */
	int nContexts = (config->nContexts > 0) ? config->nContexts : 1;

	/*
	 * TODO: Upfront EFA hardware-counter capacity check.
	 *
	 * Each ctx allocates 1 FI_WRITE counter on the data EP plus
	 * (FI_WRITE + FI_REMOTE_WRITE) on each of its
	 * max(nSignals, nCounters) sc EPs. When the total request exceeds
	 * the per-NIC counter budget, cntr_open_ext returns -FI_ENOMEM
	 * mid-loop and we tear down a partially-built ctx via the
	 * exception path with a generic error.
	 *
	 * Today libfabric reports domain_attr->cntr_cnt = 0 on EFA because
	 * the EFA driver does not populate ibv_query_device_ex's
	 * max_comp_cntr field. Once it does, add an upfront check here so
	 * we can reject early with an actionable error instead of failing
	 * partway through the per-context loop.
	 */

	/*
	 * The ctx holds every lifecycle-managed resource. Per-logical-context
	 * state is held in vectors of size nContexts; the device-visible
	 * dev_handles[] array is contiguous so the kernel can index by
	 * ctx.contextId.
	 *
	 * RAII unwinds members in reverse declaration order if anything
	 * throws below.
	 */
	auto ctx = std::unique_ptr<nccl_ofi_gin_gdaki_context>(
		new (std::nothrow) nccl_ofi_gin_gdaki_context());
	if (ctx == nullptr) {
		NCCL_OFI_WARN("gin GDAKI: createContext failed to allocate ctx");
		return ncclSystemError;
	}
	ctx->nContexts = nContexts;
	ctx->nranks = nranks;
	ctx->rank = rank;
	ctx->nSignals = config->nSignals;
	ctx->nCounters = config->nCounters;
	ctx->backend_version = backend_version;

	ncclNetDeviceHandle_v11_t *dev_handle_out = nullptr;

	try {
		/*
		 * Step 1: Reuse the proxy plugin's libfabric domains, one per
		 * rail (EFA NIC).
		 *
		 * On libfabric 2.4+ the proxy plugin selects the "efa-direct"
		 * fabric (see nccl_ofi_ofiutils_get_providers +
		 * prov_filter_by_match against the first entry, which is
		 * efa-direct). Each rail's domain exposes FI_EFA_GDA_OPS.
		 * Reusing them ensures MR keys registered via extGin->regMrSym
		 * are valid on the endpoints we open here.
		 *
		 * Multi-rail: logical context c is bound to rail
		 * c % num_rails, so its data + sc endpoints open on that rail's
		 * domain. effective_rails = min(nContexts, num_rails) is how
		 * many rails get used (and get the shared scratch/putvalue MRs).
		 */
		auto &gin_ep = put_comm->get_resources().get_ep();
		auto &domain = gin_ep.get_domain();
		uint16_t num_rails = gin_ep.get_num_rails();
		if (num_rails == 0) {
			throw std::runtime_error("gin endpoint reports zero rails");
		}
		if (num_rails > NCCL_OFI_GDAKI_MAX_RAILS) {
			NCCL_OFI_INFO(NCCL_NET,
				      "gin GDAKI: capping num_rails %u -> %d (MAX_RAILS)",
				      num_rails, NCCL_OFI_GDAKI_MAX_RAILS);
			num_rails = NCCL_OFI_GDAKI_MAX_RAILS;
		}
		ctx->num_rails = num_rails;
		ctx->effective_rails =
			(uint16_t)std::min<int>(nContexts, num_rails);
		for (uint16_t r = 0; r < ctx->effective_rails; r++) {
			ctx->rail_shared[r] = std::make_unique<gdaki_rail_shared>();
		}

		auto *plugin = nccl_net_ofi_get_plugin();
		auto *device = plugin->get_device(put_comm->get_dev());
		if (device == nullptr) {
			throw std::runtime_error("get_device returned null");
		}

		/*
		 * Step 2: Per-rail GDA ops table and fi_info, indexed by rail
		 * id. Open FI_EFA_GDA_OPS on each used rail's domain (used by
		 * data EPs to bind the FI_WRITE counter, data.populate(), and
		 * sc EPs).
		 */
		struct fi_efa_ops_gda *gda_ops_rail[NCCL_OFI_GDAKI_MAX_RAILS] = {};
		struct fi_info *proxy_info_rail[NCCL_OFI_GDAKI_MAX_RAILS] = {};
		for (uint16_t r = 0; r < ctx->effective_rails; r++) {
			struct fid_domain *dom_r = domain.get_ofi_domain(r).get();
			if (dom_r == nullptr) {
				throw std::runtime_error(
					"rail " + std::to_string(r) + " domain is null");
			}
			struct fi_info *info_r = device->get_ofi_info(r);
			if (info_r == nullptr) {
				throw std::runtime_error(
					"rail " + std::to_string(r) + " fi_info is null");
			}

			/*
			 * Per-platform gate, applied to each rail's domain
			 * before we open GDA ops / endpoints / counters on it.
			 * The GDAKI hardware completion counter is a
			 * domain-scoped capability (opened on the domain, before
			 * any endpoint exists), so the platform authorizes each
			 * domain the data path will use. Refusing here with a
			 * direct return keeps it as ncclInvalidUsage before
			 * anything is built on this domain (dev_handle_out is
			 * null, ctx unwinds via RAII). A platform that authorizes
			 * but still cannot open the counter surfaces later as
			 * ncclSystemError.
			 */
			if (PlatformManager::get_global().get_platform().config_gdaki_domain(
				    dom_r, info_r) != 0) {
				NCCL_OFI_WARN("gin GDAKI: not supported on this platform; "
					      "cannot create a GDAKI context here");
				return ncclInvalidUsage;
			}

			struct fi_efa_ops_gda *ops_r = nullptr;
			int ret = fi_open_ops(&dom_r->fid, FI_EFA_GDA_OPS, 0,
					      reinterpret_cast<void **>(&ops_r), nullptr);
			if (ret != 0 || ops_r == nullptr) {
				throw std::runtime_error(
					"fi_open_ops FI_EFA_GDA_OPS on rail " +
					std::to_string(r) + " failed "
					"(libfabric too old, or proxy selected non-efa-direct fabric): " +
					std::string(ret ? fi_strerror(-ret) : "no ops table"));
			}
			gda_ops_rail[r] = ops_r;
			proxy_info_rail[r] = info_r;
		}

		/* Pre-size all per-ctx vectors and the contiguous dev_handles[]
		 * GPU array. data / d_counter_handles / d_signal_handles hold
		 * unique_ptrs whose targets are constructed inside the per-ctx
		 * loop below; sc_endpoints holds vectors-of-unique_ptr too.
		 * Resizing here just creates the slots (default-initialized
		 * empty unique_ptrs); endpoints / GPU buffers are allocated
		 * later only after we successfully open them. */
		ctx->data.resize(nContexts);
		for (int ctx_id = 0; ctx_id < nContexts; ctx_id++)
			ctx->data[ctx_id] = std::make_unique<gdaki_data_endpoint>();
		ctx->pvdata.resize(nContexts);
		for (int ctx_id = 0; ctx_id < nContexts; ctx_id++)
			ctx->pvdata[ctx_id] = std::make_unique<gdaki_data_endpoint>();
		ctx->sc_endpoints.resize(nContexts);
		ctx->d_counter_handles.resize(nContexts);
		ctx->d_signal_handles.resize(nContexts);
		for (int ctx_id = 0; ctx_id < nContexts; ctx_id++) {
			ctx->d_counter_handles[ctx_id] =
			    std::make_unique<gdaki_gpu_buf<nccl_ofi_gin_gdaki_dev_counter_handle *>>();
			ctx->d_signal_handles[ctx_id] =
			    std::make_unique<gdaki_gpu_buf<nccl_ofi_gin_gdaki_dev_counter_handle *>>();
		}
		ctx->dev_handles.allocate(nContexts);

		/*
		 * Step 3: Allocate the signal-only scratch buffer once per
		 * createContext (not per logical ctx). Shared across all ctxs
		 * on this rank. Registered on each used rail's domain (one MR /
		 * lkey per rail), and all_gathered so remote ranks can target it.
		 */
		setup_scratch_buffer(ctx.get(), put_comm, nranks, rank);

		/*
		 * Step 3b: Exchange each rank's (nSignals, nCounters) so we can
		 * support asymmetric counts. Derives global_n_sc (max over ranks
		 * of max(nSignals, nCounters)).
		 */
		exchange_signal_counter_counts(ctx.get(), put_comm, nranks, rank);

		/*
		 * Per-context loop: build (data EP + sc EPs + counter/signal
		 * handle arrays) for each logical context. The dev_handles[]
		 * slots are filled in a second loop below, after the PutValue
		 * pool is allocated and slice bases are assigned.
		 *
		 * local_n_sc  = this rank's sc-endpoint count.
		 * global_n_sc = max over ranks; every rank must run this many
		 *               collective allgather rounds (a surplus round
		 *               contributes a zero address), and it is the
		 *               sc-endpoint span of every poster's target
		 *               target table.
		 */
		constexpr size_t ep_addr_len = MAX_EP_ADDR;
		const int local_n_sc = std::max(config->nSignals, config->nCounters);
		const int global_n_sc = ctx->global_n_sc;
		const uint32_t putvalue_inline_size =
			backend_version >= NCCL_OFI_GDAKI_BACKEND_VERSION_2
				? NCCL_OFI_GDAKI_PUTVALUE_SLOT_SIZE
				: 0;
		/* Endpoint slot layout within one context's batched allgather:
		 * slot 0 = data EP, slots [1, 1+global_n_sc) = sc EPs. A rank
		 * with fewer than global_n_sc sc EPs leaves the surplus slots
		 * as nullptr (zero address). This is also the target-slot layout
		 * of each poster's target addressing table. */
		const size_t total_slots = 1 + (size_t)global_n_sc;
		for (int ctx_id = 0; ctx_id < nContexts; ctx_id++) {
			/* One allgather per context runs below, so check between
			 * contexts as well: an abort raised while an earlier
			 * context was being built should not open the rest. */
			if (OFI_UNLIKELY(put_comm->get_abort_token().requested())) {
				throw std::runtime_error("communicator aborted during context " +
							 std::to_string(ctx_id) +
							 " endpoint setup");
			}

			/* This context's endpoints open on rail
			 * (ctx_id % num_rails)'s domain. Distinct contextIds
			 * therefore spread across the GPU's NICs. */
			const uint16_t rail_id = (uint16_t)(ctx_id % num_rails);
			struct fid_domain *ofi_domain = domain.get_ofi_domain(rail_id).get();
			struct fi_info *proxy_info = proxy_info_rail[rail_id];
			struct fi_efa_ops_gda *gda_ops = gda_ops_rail[rail_id];

			/*
			 * Step 4: Open this ctx's endpoints — data EP (slot 0) and
			 * this rank's local sc EPs (slots 1..local_n_sc). Surplus sc
			 * slots have no local endpoint. All open on this ctx's rail
			 * domain (ofi_domain / proxy_info / gda_ops selected above by
			 * rail_id = ctx_id % num_rails).
			 */
			/* The data endpoint issues both Put and Get, so it counts reads too. */
			/* Put and Get carry their payload through the SGE, so the data
			 * endpoint keeps the 64B entry and the full SQ depth. */
			ctx->data[ctx_id]->open(ofi_domain,
						proxy_info,
						gda_ops,
						FI_WRITE | FI_READ,
						/* inline_write_size */ 0);
			if (local_n_sc > 0) {
				ctx->sc_endpoints[ctx_id].reserve(local_n_sc);
			}
			for (int i = 0; i < local_n_sc; i++) {
				ctx->sc_endpoints[ctx_id].push_back(std::make_unique<gdaki_sc_endpoint>());
				/* Slot i serves as counter i while i < nCounters and as
				 * signal i while i < nSignals, so it takes a counter for
				 * each role it fills. */
				ctx->sc_endpoints[ctx_id][i]->open(ofi_domain, proxy_info, gda_ops,
								   i < config->nCounters,
								   i < config->nSignals);
			}
			/* Dedicated PutValue poster endpoint. */
			/* PutValue only writes. */
			/* Backend version 2 and later carry up to eight bytes as WQE
			 * inline data, so their PutValue endpoint takes the wide entry
			 * (at half SQ depth). Backend version 1 keeps the narrow entry. */
			ctx->pvdata[ctx_id]->open(
				ofi_domain, proxy_info, gda_ops, FI_WRITE, putvalue_inline_size);

			/*
			 * Step 5: Exchange ALL of this ctx's endpoint addresses in a
			 * SINGLE collective (data EP + every sc slot), instead of one
			 * allgather per endpoint. The allgather is collective, so the
			 * per-rank record covers global_n_sc sc slots even when this
			 * rank created fewer; surplus slots are nullptr (zero address)
			 * and peers skip them. ctx ctx_id on rank A pairs with ctx
			 * ctx_id on rank B for cross-rank symmetric communication.
			 */
			std::vector<struct fid_ep *> eps;
			eps.reserve(total_slots);
			eps.push_back(ctx->data[ctx_id]->base.endpoint.ep); /* slot 0 = data EP */
			for (int i = 0; i < global_n_sc; i++) {
				/* slots 1..global_n_sc: this rank's sc EP if it has one
				 * at this index, else nullptr (surplus / absent slot). */
				eps.push_back(i < local_n_sc
					? ctx->sc_endpoints[ctx_id][i]->base.endpoint.ep
					: nullptr);
			}
			std::vector<uint8_t> all_addrs = allgather_ep_addrs_batched(
				eps, put_comm, nranks, rank, ep_addr_len);

			/*
			 * Step 6: Target addressing. Every poster endpoint
			 * (the data EP and all local sc EPs — any may post a
			 * Put/PutValue) builds one [total_slots * nranks] table that
			 * resolves, through its OWN AV, every peer endpoint slot:
			 *     slot 0       -> peer's data EP (plain put / counter-only
			 *                     "quiet sink" target — no FI_REMOTE_WRITE)
			 *     slot 1 + s   -> peer's sc EP s (signal id s target,
			 *                     whose FI_REMOTE_WRITE the GIN waitSignal
			 *                     observes)
			 * The device side selects the slot per write: 0 for a plain
			 * or counter-only put, 1+signalId for a signalling put. A
			 * (slot, peer) a peer doesn't expose (asymmetric counts) is a
			 * zero address, skipped by populate(); a correct caller never
			 * directs a signalId at a peer that did not create it.
			 *
			 * populate() consumes the peer-major all_addrs buffer
			 * directly (addr(peer, slot) = all_addrs[(peer*total_slots +
			 * slot)...]) and transposes it into the targetSlot-major
			 * device table.
			 */
			ctx->data[ctx_id]->populate(ctx->backend_version, gda_ops,
						    all_addrs, ep_addr_len,
						    (int)total_slots, nranks, peers);
			/* pvdata's target table resolves the same peer target slots as
			 * data (through its own AV), so signalled PutValue can address the
			 * peer sc EP and no-signal PutValue the peer data EP. */
			ctx->pvdata[ctx_id]->populate(ctx->backend_version, gda_ops,
						      all_addrs, ep_addr_len,
						      (int)total_slots, nranks, peers);
			for (int i = 0; i < local_n_sc; i++) {
				ctx->sc_endpoints[ctx_id][i]->populate(
					ctx->backend_version, gda_ops,
					all_addrs, ep_addr_len,
					(int)total_slots, nranks, peers);
			}

			/* Build this rank's own counter/signal handle arrays from
			 * its LOCAL counts (these are the endpoints this rank
			 * exposes as targets / uses as counters). */
			auto build_handle_array = [&](gdaki_gpu_buf<nccl_ofi_gin_gdaki_dev_counter_handle *> &buf,
						      int count, auto get_dev_handle) {
				if (count > 0) {
					buf.allocate(count);
					for (int i = 0; i < count; i++)
						buf.host[i] = get_dev_handle(i);
					buf.commit();
				}
			};
			build_handle_array(*ctx->d_counter_handles[ctx_id], config->nCounters,
				[&](int i) { return ctx->sc_endpoints[ctx_id][i]->counter_dev_handle.dev; });
			build_handle_array(*ctx->d_signal_handles[ctx_id], config->nSignals,
				[&](int i) { return ctx->sc_endpoints[ctx_id][i]->signal_dev_handle.dev; });
		}

		NCCL_OFI_INFO(NCCL_NET,
			      "gin GDAKI: backendVersion %d, data SQ %u entries x %u bytes, "
			      "PutValue SQ %u entries x %u bytes",
			      ctx->backend_version, ctx->data[0]->base.sq_size,
			      ctx->data[0]->base.sq_entry_size,
			      ctx->pvdata[0]->base.sq_size,
			      ctx->pvdata[0]->base.sq_entry_size);

		/*
		 * Step 7: PutValue source slot pool. Must run after every
		 * context's data and sc endpoints are populated so their
		 * sq_sizes are finalized. Allocates the shared GPU-VMM pool
		 * and assigns each endpoint's slice base (the sc endpoints
		 * commit their counter/signal dev handles inline; the data
		 * endpoint's slice base is stashed for populate_dev_handle).
		 */
		setup_putvalue_pool(ctx.get(), put_comm);

		/*
		 * Step 8: Fill every context's slot in dev_handles[]. Done in
		 * a second pass because populate_dev_handle reads the data
		 * endpoint's putvalue_slice_base, which setup_putvalue_pool
		 * only assigns once all sq_sizes are known. Don't commit per
		 * entry — the whole array is committed once below.
		 */
		for (int ctx_id = 0; ctx_id < nContexts; ctx_id++) {
			populate_dev_handle(ctx->dev_handles.host[ctx_id], ctx.get(),
					    ctx_id, nranks, rank);
		}

		/* Commit the whole dev_handles[] array (host → GPU) once. */
		ctx->dev_handles.commit();

		/*
		 * Step 9: Publish the host-side ncclNetDeviceHandle_v11_t.
		 * The kernel indexes dev_handles[ctx.contextId] to pick the
		 * per-ctx state. .size is the size of one entry, per the
		 * NCCL GIN device-handle contract.
		 */
		dev_handle_out = static_cast<ncclNetDeviceHandle_v11_t *>(
			calloc(1, sizeof(ncclNetDeviceHandle_v11_t)));
		if (dev_handle_out == nullptr) {
			throw std::runtime_error("calloc ncclNetDeviceHandle failed");
		}
		dev_handle_out->netDeviceType = NCCL_NET_DEVICE_GIN_EFA_GDA;
		dev_handle_out->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
		dev_handle_out->handle = ctx->dev_handles.dev;
		dev_handle_out->size = sizeof(nccl_ofi_gin_gdaki_dev_handle);
		dev_handle_out->needsProxyProgress = 0;

		NCCL_OFI_INFO(NCCL_NET,
			      "gin GDAKI: createContext done (nranks=%d rank=%d "
			      "nSignals=%d nCounters=%d nContexts=%d num_rails=%u "
			      "effective_rails=%u)",
			      nranks, rank,
			      config->nSignals, config->nCounters, nContexts,
			      ctx->num_rails, ctx->effective_rails);

		*ginCtx = ctx.release();
		*devHandle = dev_handle_out;

		gdaki_contexts.add(collComm,
				   static_cast<nccl_ofi_gin_gdaki_context *>(*ginCtx));

		return ncclSuccess;

	} catch (const std::exception &e) {
		NCCL_OFI_WARN("gin GDAKI: createContext failed: %s", e.what());
		free(dev_handle_out);
		/* unique_ptr destructor runs ctx's member destructors in
		 * reverse declaration order, unwinding whatever was built. */
		return ncclSystemError;
	}
}

static ncclResult_t nccl_ofi_gin_gdaki_destroyContext(void *ginCtx)
{
	/* The ctx's member destructors tear down every owned resource in
	 * reverse construction order: device handle + target addressing
	 * table + GPU QP/CQ first, then the MMIO BAR mappings, finally the
	 * libfabric endpoint (after the BAR mappings are gone, as
	 * required). */
	auto *ctx = static_cast<nccl_ofi_gin_gdaki_context *>(ginCtx);

	/* Deregister from the per-collComm tracking map (if present).
	 * destroyContext may be called by NCCL or by our own closeColl
	 * sweep — either path needs to remove the entry to avoid a
	 * double-free. */
	gdaki_contexts.remove(ctx);

	delete ctx;
	return ncclSuccess;
}

/*
 * GDAKI closeColl: sweep any GDAKI contexts that NCCL forgot to
 * destroyContext for this collComm, then delegate to the shared
 * closeColl. See gdaki_contexts comment above for rationale.
 */
static ncclResult_t nccl_ofi_gin_gdaki_closeColl(void *collComm)
{
	auto leftover = gdaki_contexts.take_all(collComm);

	for (auto *ctx : leftover) {
		nccl_ofi_gin_gdaki_destroyContext(ctx);
	}

	return nccl_ofi_gin_closeColl(collComm);
}

/*
 * GDAKI regMrSymBase: build the registration cache key, then run the shared
 * core registration (comm->regMrSymDmaBufCommon) under the endpoint lock with
 * no GDRCopy — signals are delivered GPU-side via HW counters, and GDRCopy
 * cannot pin multi-segment VMM allocations. (The proxy path adds GDRCopy on top
 * of the same core.)
 *
 * This only registers the memory. It does not build the GDAKI device handle;
 * see nccl_ofi_gin_gdaki_regMrSymDmaBuf.
 */
static ncclResult_t nccl_ofi_gin_gdaki_regMrSymBase(void *collComm, void *data, size_t size,
						int type, uint64_t offset, int fd, uint64_t mrFlags,
						void **mhandle, void **ginHandle)
{
	auto *comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(collComm);

	nccl_ofi_mr_ckey_t cache_key;
	ncclResult_t cret = nccl_ofi_gin_make_ckey(data, size, offset, fd, &cache_key);
	if (cret != ncclSuccess) {
		return cret;
	}

	nccl_ofi_rdma_gin_symm_mr_handle *mr_handle = nullptr;
	int ret;
	{
		std::lock_guard scoped_ep_lock(comm->get_ep_lock());
		/* mrFlags are NCCL's; translated to libfabric flags downstream. */
		ret = comm->regMrSymDmaBufCommon(&cache_key, data, size, type, &mr_handle,
						 mrFlags);
	}
	if (ret != 0) {
		return nccl_net_ofi_retval_translate(ret);
	}

	*mhandle = mr_handle;
	*ginHandle = mr_handle;
	return ncclSuccess;
}

static void nccl_ofi_gin_gdaki_build_mr_handle(nccl_ofi_rdma_gin_put_comm *put_comm,
					       nccl_ofi_rdma_gin_symm_mr_handle *sym, void *data);

/*
 * GDAKI regMrSymDmaBuf (also backs regMrSym, with fd = -1):
 *
 *   1. Call regMrSymBase to register the memory (without GDRCopy). Because
 *      createContext opens the GDAKI endpoint on the same fid_domain that
 *      regMrSymBase registers the MR on, the resulting keys are directly usable
 *      on the GDAKI endpoint; no second registration is needed.
 *   2. Reach through the plugin mhandle to obtain the underlying fid_mr*.
 *   3. Query the local key via gda_ops->get_mr_lkey().
 *   4. Read the plugin's already-allgathered per-peer rkeys from
 *      mhandle->remote_mr[i].mr_key[0] — no second MPI allgather needed.
 *   5. Package lkey + rkeys[nranks] into an nccl_ofi_gin_gdaki_mr_handle
 *      (the layout declared in nccl_ofi_gin_gdaki_dev.h) and return it via
 *      ginHandle. The GPU kernel reads lkey for local SGEs and rkeys[peer]
 *      for remote RDMA writes.
 *
 * The device-visible handle owns no libfabric resources — the underlying
 * fid_mr is owned by the regMrSymBase registration and torn down by the
 * shared deregMrSym.
 * We stash it on the mhandle's gin_device_handle field so deregMrSym can
 * free it with only the mhandle: NCCL's ncclGinDeregister does not pass
 * ginHandle back to deregMrSym.
 */
static ncclResult_t nccl_ofi_gin_gdaki_regMrSymDmaBuf(void *collComm, void *data, size_t size,
						int type, uint64_t offset, int fd, uint64_t mrFlags,
						void **mhandle, void **ginHandle)
{
	/* Step 1: delegate to regMrSymBase (skips GDRCopy) for the
	 * actual memory registration and per-peer rkey allgather. */
	ncclResult_t nret = nccl_ofi_gin_gdaki_regMrSymBase(collComm, data, size, type,
						  offset, fd, mrFlags, mhandle, ginHandle);
	if (nret != ncclSuccess) {
		return nret;
	}

	auto *put_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(collComm);

	/* Step 2: reach through the plugin mhandle. regMrSymBase has
	 * registered this window's memory on every rail's domain, so
	 * sym->local_handle->get_mr(r) is the fid_mr on rail r and
	 * sym->remote_mr[i].mr_key[r] is peer i's rkey on rail r. */
	auto *sym = static_cast<nccl_ofi_rdma_gin_symm_mr_handle *>(*mhandle);

	/* Steps 3-5 build the device handle and can fail. Step 1 has already
	 * registered the window and all-gathered its rkeys to every peer, and
	 * NCCL does not deregister a failed registration, so on failure we must
	 * deregister it here before returning. */
	try {
		nccl_ofi_gin_gdaki_build_mr_handle(put_comm, sym, data);
	} catch (const std::exception &e) {
		NCCL_OFI_WARN("gin GDAKI: regMrSym failed: %s", e.what());
		ncclResult_t dret = nccl_ofi_gin_deregMrSym(collComm, sym);
		if (dret != ncclSuccess) {
			NCCL_OFI_WARN("gin GDAKI: deregMrSym after failed regMrSym "
				      "failed: %d", dret);
		}
		*mhandle = nullptr;
		*ginHandle = nullptr;
		return ncclSystemError;
	}

	*ginHandle = sym->gin_device_handle;
	return ncclSuccess;
}

/*
 * Steps 3-5 of nccl_ofi_gin_gdaki_regMrSymDmaBuf(): build the device-visible
 * mr_handle block for sym and stash it on sym. Throws std::runtime_error on
 * failure. Until the stash at the end both copies of the block are owned by
 * the gdaki_gpu_buf, so a throw frees them.
 */
static void nccl_ofi_gin_gdaki_build_mr_handle(nccl_ofi_rdma_gin_put_comm *put_comm,
					       nccl_ofi_rdma_gin_symm_mr_handle *sym, void *data)
{
	int nranks = put_comm->get_nranks();
	auto &gin_ep = put_comm->get_resources().get_ep();
	auto &domain = gin_ep.get_domain();
	uint16_t num_rails = gin_ep.get_num_rails();
	if (num_rails > NCCL_OFI_GDAKI_MAX_RAILS) {
		num_rails = NCCL_OFI_GDAKI_MAX_RAILS;
	}

	/* Step 3: allocate the per-rail mr_handle pointer array + its
	 * per-rail mr_handles as ONE contiguous block, GPU-resident.
	 *
	 * The device dereferences this handle directly from the kernel (the
	 * returned pointer reaches the GPU as the ncclGinWindow_t argument and
	 * is read on the GPU). The ginHandle must therefore live in GPU
	 * memory. A single self-contained allocation is not required for
	 * correctness (separate per-rail device allocations would also be
	 * GPU-dereferenceable), but it is simpler and cheaper: the pointer
	 * array and every per-rail handle are published with ONE host-to-device
	 * copy into ONE device allocation, rather than 1 + num_rails of each.
	 * So we lay out:
	 *
	 *   [ mr_handle*[num_rails] ][ mr_handle+peers (rail 0) ][ ... rail 1 ] ...
	 *
	 * built on a host staging block, with each rail_handles[r] holding the
	 * DEVICE address of its sub-handle, then copied whole into the device
	 * block. The returned ginHandle is the device block; the kernel reads
	 * ((mr_handle **)win)[dev->rail_id] and dereferences it, all on the
	 * GPU. */
	const size_t handle_size = sizeof(nccl_ofi_gin_gdaki_mr_handle) +
				   (size_t)nranks * sizeof(nccl_ofi_gin_gdaki_mr_peer);
	/* mr_handle contains a uint64_t, so 8-byte align each sub-handle.
	 * The pointer-array header is num_rails*sizeof(ptr) = a multiple of
	 * 8, and handle_size is already a multiple of 8. */
	const size_t header_size = (size_t)num_rails * sizeof(nccl_ofi_gin_gdaki_mr_handle *);
	const size_t window_size = header_size + (size_t)num_rails * handle_size;

	/* block.host is the host staging copy; block.dev is the device-resident
	 * copy the returned ginHandle points at. The staging copy holds the
	 * pointer-array header with DEVICE addresses (so the GPU can follow
	 * rail_handles[r]) and the per-rail handles. */
	/* If anything below throws, ~gdaki_gpu_buf frees both copies. */
	gdaki_gpu_buf<uint8_t> block;
	block.allocate(window_size);
	auto *rail_handles = reinterpret_cast<nccl_ofi_gin_gdaki_mr_handle **>(block.host);

	/* Step 4: populate each rail's device-visible handle (lkey + flex
	 * peers[nranks]) into the host staging block, with rail_handles[r]
	 * pointing at the DEVICE address of its sub-handle. The whole block
	 * is copied to the device below. */
	for (uint16_t r = 0; r < num_rails; r++) {
		/* Open GDA ops on rail r's domain and query rail r's lkey.
		 * fi_open_ops is cheap (returns a static ops table). */
		struct fid_domain *dom_r = domain.get_ofi_domain(r).get();
		if (dom_r == nullptr) {
			throw std::runtime_error("rail " + std::to_string(r) + " domain is null");
		}
		struct fi_efa_ops_gda *gda_ops = nullptr;
		int ret = fi_open_ops(&dom_r->fid, FI_EFA_GDA_OPS, 0,
				      reinterpret_cast<void **>(&gda_ops), nullptr);
		if (ret != 0 || gda_ops == nullptr) {
			throw std::runtime_error("fi_open_ops FI_EFA_GDA_OPS on rail " +
						 std::to_string(r) + " failed: " +
						 (ret ? fi_strerror(-ret) : "no ops table"));
		}

		struct fid_mr *mr_r = sym->local_handle->get_mr(r);
		uint32_t lkey_r = (uint32_t)gda_ops->get_mr_lkey(mr_r);

		/* rail_handles[r] points INTO the DEVICE block (after the
		 * pointer-array header, at the r-th handle slot), so the GPU can
		 * follow it. The handle CONTENTS are written into the host
		 * staging block at the same offset; the whole block is copied
		 * to the device below. */
		const size_t rail_off = header_size + (size_t)r * handle_size;
		auto *gdaki_handle = reinterpret_cast<nccl_ofi_gin_gdaki_mr_handle *>(
			block.host + rail_off);
		gdaki_handle->lkey = lkey_r;
		gdaki_handle->nranks = nranks;
		gdaki_handle->local_addr = (uint64_t)data;
		for (int i = 0; i < nranks; i++) {
			gdaki_handle->peers[i].remote_addr =
				(uint64_t)sym->remote_mr[i].address;
			gdaki_handle->peers[i].rkey =
				(uint32_t)sym->remote_mr[i].mr_key[r];
		}
		rail_handles[r] = reinterpret_cast<nccl_ofi_gin_gdaki_mr_handle *>(
			block.dev + rail_off);
	}

	/* Stage the host block (pointer-array header now holding DEVICE
	 * addresses + per-rail handle contents) into the device block. The
	 * returned ginHandle is the DEVICE block, which the Put kernel
	 * dereferences as ((mr_handle **)win)[rail_id]; both the pointer
	 * array and the pointed-to handles are now GPU-resident. */
	block.commit();

	/* Stash on the mhandle so deregMrSym can free both. gin_device_handle
	 * is GPU memory (gpu_mem_alloc); gin_device_handle_host is the plain
	 * heap staging copy. From here sym owns them, not `block`, so clear
	 * block's pointers to stop its destructor freeing them. */
	sym->gin_device_handle      = block.dev;   /* GPU-visible */
	sym->gin_device_handle_host = block.host;  /* host staging */
	block.dev = nullptr;
	block.host = nullptr;
}

/*
 * GDAKI regMrSym: the non-DMA-BUF form of nccl_ofi_gin_gdaki_regMrSymDmaBuf.
 */
static ncclResult_t nccl_ofi_gin_gdaki_regMrSym(void *collComm, void *data, size_t size,
						int type, uint64_t mrFlags,
						void **mhandle, void **ginHandle)
{
	return nccl_ofi_gin_gdaki_regMrSymDmaBuf(collComm, data, size, type, 0, -1,
						 mrFlags, mhandle, ginHandle);
}

static ncclResult_t nccl_ofi_gin_gdaki_deregMrSym(void *collComm, void *mhandle)
{
	/* Free the GDAKI device-visible per-rail handle block and its host
	 * staging copy. Both embed every per-rail mr_handle in one contiguous
	 * window. gin_device_handle is GPU memory (nccl_net_ofi_gpu_mem_alloc);
	 * gin_device_handle_host is plain heap. The underlying per-rail fid_mrs
	 * are torn down by the shared deregMrSym call that follows. */
	auto *sym = static_cast<nccl_ofi_rdma_gin_symm_mr_handle *>(mhandle);
	if (sym->gin_device_handle != nullptr) {
		nccl_net_ofi_gpu_mem_free(sym->gin_device_handle);
		sym->gin_device_handle = nullptr;
	}
	free(sym->gin_device_handle_host);
	sym->gin_device_handle_host = nullptr;

	return nccl_ofi_gin_deregMrSym(collComm, mhandle);
}

static ncclResult_t nccl_ofi_gin_gdaki_queryLastError(void *ginCtx, bool *hasError)
{
	*hasError = false;
	return ncclSuccess;
}

/* v14 GIN op-table: control-plane + device handle only (host data path is in
 * the RMA op-table). Exported as the GDAKI backend; built only with GDAKI. */

static ncclResult_t nccl_ofi_gin_gdaki_getGinProperties_v14(ncclGinProperties_v14_t *ginProps)
{
	ginProps->supportsStrongSignals = false;
	ginProps->supportsVASignals = false;
	return ncclSuccess;
}

static ncclResult_t nccl_ofi_gin_gdaki_createContext_v14(void *collComm, ncclGinConfig_v14_t *config,
							 void **ginCtx,
							 ncclNetDeviceHandle_v11_t **devHandle)
{
	if (config == nullptr) {
		NCCL_OFI_WARN("gin GDAKI: createContext_v14 received NULL config");
		return ncclInvalidArgument;
	}
	if (collComm == nullptr) {
		NCCL_OFI_WARN("gin GDAKI: createContext_v14 received NULL collComm");
		return ncclInvalidArgument;
	}

	/* The v14 config has no peer array: resolve every rank. */
	std::vector<int> peers;
	try {
		peers.resize(static_cast<nccl_ofi_rdma_gin_put_comm *>(collComm)->get_nranks());
	} catch (const std::exception &e) {
		NCCL_OFI_WARN("gin GDAKI: createContext_v14 failed: %s", e.what());
		return ncclSystemError;
	}
	std::iota(peers.begin(), peers.end(), 0);

	ncclGinConfig_v13_t config_v13;
	memset(&config_v13, 0, sizeof(config_v13));
	config_v13.nSignals = config->nSignals;
	config_v13.nCounters = config->nCounters;
	config_v13.nContexts = config->nContexts;
	config_v13.queueDepth = config->queueDepth;
	config_v13.trafficClass = config->trafficClass;
	return nccl_ofi_gin_gdaki_createContext(collComm, &config_v13,
						config->backendVersion, peers, ginCtx,
						devHandle);
}

NCCL_OFI_EXPORT_SYMBOL ncclGin_v14_t ncclGinPlugin_v14 = {
	.name = "Libfabric_GDAKI",
	.init = nccl_ofi_gin_init,
	.devices = nccl_ofi_gin_devices,
	.getGinProperties = nccl_ofi_gin_gdaki_getGinProperties_v14,
	.getProperties = nccl_ofi_gin_gdaki_get_properties,
	.listen = nccl_ofi_gin_listen,
	.connect = nccl_ofi_gin_connect_v14,
	.createContext = nccl_ofi_gin_gdaki_createContext_v14,
	.regMrSym = nccl_ofi_gin_gdaki_regMrSym,
	.regMrSymDmaBuf = nccl_ofi_gin_gdaki_regMrSymDmaBuf,
	.deregMrSym = nccl_ofi_gin_gdaki_deregMrSym,
	.destroyContext = nccl_ofi_gin_gdaki_destroyContext,
	.closeColl = nccl_ofi_gin_gdaki_closeColl,
	.closeListen = nccl_ofi_gin_closeListen,
	.ginProgress = nccl_ofi_gin_ginProgress,
	.queryLastError = nccl_ofi_gin_gdaki_queryLastError,
	.finalize = nccl_ofi_gin_finalize
};

/* v15 GIN op-table. Three things changed from v14:
 *   - ncclGinProperties gains barrierOptions, the barrier algorithm the backend
 *     wants NCCL to run;
 *   - connect() takes an abortFlag, which this backend stores on the put_comm
 *     so every setup collective it owns can be interrupted;
 *   - ncclGinConfig replaces rankStride with peerArray/peerArrayCount, which
 *     name the peers that this rank sends to.
 * NCCL probes the tables in the order v15, v14, v13 and uses the first it
 * finds, so this one supersedes ncclGinPlugin_v14 above on NCCL 2.32.4+.
 */

static ncclResult_t nccl_ofi_gin_gdaki_getGinProperties_v15(ncclGinProperties_v15_t *ginProps)
{
	ginProps->supportsStrongSignals = false;
	ginProps->supportsVASignals = false;
	/* EFA completion counters are a fixed per-NIC resource (fi_info reports
	 * cntr_cnt), and the default barrier spends one signal per peer per
	 * barrier, so the per-context request grows with both the team size and
	 * the barrier count until fi_enable() returns ENOMEM. Ask instead for the
	 * barrier that spends two signals whatever the team size. This has to
	 * agree with ncclGinApi_BarrierOptions<NCCL_NET_DEVICE_GIN_EFA_GDA> in
	 * NCCL's device code, which already returns SIGNAL_EFFICIENT: NCCL sizes
	 * the signals from what is reported here, while the kernel strides them by
	 * what its device specialization returns. */
	ginProps->barrierOptions = NCCL_GIN_BARRIER_SIGNAL_EFFICIENT;
	return ncclSuccess;
}

static ncclResult_t nccl_ofi_gin_gdaki_createContext_v15(void *collComm, ncclGinConfig_v15_t *config,
							 void **ginCtx,
							 ncclNetDeviceHandle_v11_t **devHandle)
{
	if (config == nullptr) {
		NCCL_OFI_WARN("gin GDAKI: createContext_v15 received NULL config");
		return ncclInvalidArgument;
	}

	ncclGinConfig_v13_t config_v13;
	memset(&config_v13, 0, sizeof(config_v13));
	config_v13.nSignals = config->nSignals;
	config_v13.nCounters = config->nCounters;
	config_v13.nContexts = config->nContexts;
	config_v13.queueDepth = config->queueDepth;
	config_v13.trafficClass = config->trafficClass;
	/* NCCL passes a null pointer with a count of 0 for an empty list. */
	const std::span<const int> peers(config->peerArray, (size_t)config->peerArrayCount);
	return nccl_ofi_gin_gdaki_createContext(collComm, &config_v13,
						config->backendVersion, peers, ginCtx,
						devHandle);
}

NCCL_OFI_EXPORT_SYMBOL ncclGin_v15_t ncclGinPlugin_v15 = {
	.name = "Libfabric_GDAKI",
	.init = nccl_ofi_gin_init,
	.devices = nccl_ofi_gin_devices,
	.getGinProperties = nccl_ofi_gin_gdaki_getGinProperties_v15,
	.getProperties = nccl_ofi_gin_gdaki_get_properties,
	.listen = nccl_ofi_gin_listen,
	.connect = nccl_ofi_gin_connect,
	.createContext = nccl_ofi_gin_gdaki_createContext_v15,
	.regMrSym = nccl_ofi_gin_gdaki_regMrSym,
	.regMrSymDmaBuf = nccl_ofi_gin_gdaki_regMrSymDmaBuf,
	.deregMrSym = nccl_ofi_gin_gdaki_deregMrSym,
	.destroyContext = nccl_ofi_gin_gdaki_destroyContext,
	.closeColl = nccl_ofi_gin_gdaki_closeColl,
	.closeListen = nccl_ofi_gin_closeListen,
	.ginProgress = nccl_ofi_gin_ginProgress,
	.queryLastError = nccl_ofi_gin_gdaki_queryLastError,
	.finalize = nccl_ofi_gin_finalize
};
