/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <atomic>
#include <cstring>
#include <thread>

#include "rdma/gin/nccl_ofi_gin.h"
#include "rdma/gin/nccl_ofi_gin_api.h"
#include "rdma/gin/nccl_ofi_gin_types.h"
#include "nccl_ofi.h"
#include "nccl_ofi_api.h"
#include "nccl_ofi_param.h"

struct nccl_ofi_gin_context {
	/* Per-init() sequence number used as endpoint cache key so that the
	 * RMA and GIN proxy layers get separate endpoints. */
	static inline std::atomic<uint64_t> next_seq{0};

	uint64_t seq = next_seq.fetch_add(1, std::memory_order_relaxed);

	/* Per-connection listen counter; listen_seq incremented in each listen()
	 * call gives the connection index within this context. */
	int listen_count = 0;

	/* Number of NCCL GIN proxy progress threads. Set once in init(). */
	int nthreads = 1;
};

ncclResult_t nccl_ofi_gin_init(void **ctx, uint64_t commId, ncclDebugLogger_t logFunction)
{
	if (ofi_log_function == nullptr) {
		ofi_log_function = logFunction;
	}

	/* GIN requires the OFI NET plugin to be initialized first. If NCCL
	   selected a different NET transport (e.g. NCCL_NET=Socket), the
	   plugin will be NULL and GIN cannot operate. */
	if (nccl_net_ofi_get_plugin() == NULL) {
		NCCL_OFI_WARN("gin: OFI NET plugin has not been initialized. "
		              "GIN requires the OFI NET plugin to be active.");
		return ncclInternalError;
	}

	/* GIN only supports RDMA transport protocol */
	if (ofi_nccl_protocol.get() != PROTOCOL::RDMA) {
		NCCL_OFI_WARN("GIN only supports RDMA transport protocol.");
		return ncclInternalError;
	}

	/* We make the global MR assumption in various places. */
	if (endpoint_mr) {
		NCCL_OFI_WARN("GIN plugin does not support FI_MR_ENDPOINT");
		return ncclInternalError;
	}

	/* GDR copy context is now a singleton, lazily initialized on first use.
	 * GIN requires GDRCopy 2.5+ for forced PCIe copy support. */
	try {
		nccl_ofi_device_copy &gdr = get_device_copy();
		if (!gdr.supports_forced_pcie_copy()) {
			NCCL_OFI_WARN("GIN requires GDRCopy 2.5+ for forced PCIe copy support");
			return ncclInternalError;
		}
	} catch (const std::exception &e) {
		NCCL_OFI_WARN("Failed to initialize GDRCopy: %s", e.what());
		return ncclInternalError;
	}

	/* Create per-communicator context with a unique endpoint key. */
	try {
		nccl_ofi_gin_context *context = new nccl_ofi_gin_context();

		/* Read NCCL_GIN_PROXY_NTHREADS (default 1) for per-thread
		 * EP assignment in listen(). */
		const char *env = getenv("NCCL_GIN_PROXY_NTHREADS");
		static constexpr int default_nthreads = 1;
		int n = (env && atoi(env) > 0) ? atoi(env) : default_nthreads;
		context->nthreads = std::min(n, NCCL_GIN_MAX_CONNECTIONS);

		*ctx = context;
	} catch (const std::exception &e) {
		NCCL_OFI_WARN("Failed to allocate GIN context: %s", e.what());
		return ncclSystemError;
	}

	return ncclSuccess;
}

ncclResult_t nccl_ofi_gin_devices(int *ndev)
{
	return nccl_net_ofi_devices(ndev);
}

static ncclResult_t nccl_ofi_gin_getProperties(int dev, ncclNetProperties_v11_t *props)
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
	props->speed = ofi_properties.port_speed;
	props->port = ofi_properties.port_number;
	props->latency = ofi_properties.latency;
	props->maxComms = NCCL_GIN_MAX_COMMS;
	/* This should be set to ofi_properties.max_group_receives once
	* the perf regression is resolved
	*/
	props->maxRecvs = 1;
	props->netDeviceType = NCCL_NET_DEVICE_GIN_PROXY;
	props->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
	props->vProps.ndevs = 1;
	props->vProps.devs[0] = dev;
	props->maxP2pBytes = ofi_properties.max_p2p_bytes;
	/* Note: NCCL-GIN doesn't appear to check maxCollBytes currently. */
	props->maxCollBytes = ofi_properties.max_coll_bytes;

	return ncclSuccess;
}

ncclResult_t nccl_ofi_gin_listen(void *ctx, int dev, void *handle, void **listenComm)
{
	/* Extract communicator ID from GIN context */
	nccl_ofi_gin_context *context = static_cast<nccl_ofi_gin_context *>(ctx);
	if (context == nullptr) {
		NCCL_OFI_WARN("GIN listen: ctx is NULL");
		return ncclInternalError;
	}

	/* Bucket connections across endpoints by their owning GIN progress
	   thread, so each progress thread drives its own endpoint instead of
	   contending on a shared completion queue.

	   NCCL calls listen() ginCommCount times (once per collComm).
	   listen_seq % NCCL_GIN_PROXY_NTHREADS maps each connection to its
	   owning thread's endpoint:
	   - When ginCommCount == NTHREADS (typical): each listen gets a unique
	     thread_idx, yielding one dedicated EP per thread.
	   - When ginCommCount > NTHREADS: multiple connections share an EP
	     (thread t round-robins connections t, t+T, t+2T, ... and they all
	     land on the same endpoint_key).
	   - NCCL_GIN_PROXY_NTHREADS=1 (default): all connections share the
	     single per-init seq endpoint (legacy behavior). */
	const int listen_seq = context->listen_count++;
	int thread_idx = listen_seq % context->nthreads;

	const long endpoint_key = static_cast<long>(context->seq)
				^ (static_cast<long>(thread_idx) << 32);

	NCCL_OFI_TRACE(NCCL_NET, "gin listen(): seq=%lu listen_seq=%d nthreads=%d "
		      "thread_idx=%d ep_key=0x%lx",
		      (unsigned long)context->seq, listen_seq, context->nthreads,
		      thread_idx, endpoint_key);

	auto plugin = nccl_net_ofi_get_plugin();
	if (plugin == nullptr) {
		NCCL_OFI_WARN("Error accessing plugin: plugin has not been initialized.");
		return ncclInternalError;
	}

	nccl_net_ofi_device_t *device = plugin->get_device(dev);
	if (device == nullptr) {
		NCCL_OFI_WARN("Error accessing device %i.", dev);
		return ncclInternalError;
	}

	try {
		/* Use seq as endpoint key so that the RMA and GIN layers
		   don't share one endpoint/lock. */
		auto ep = device->get_ep(0, endpoint_key);

		nccl_net_ofi_listen_comm *l_comm = nullptr;
		int ret = ep->listen(static_cast<nccl_net_ofi_conn_handle_t *>(handle), &l_comm);
		if (ret != 0) {
			NCCL_OFI_WARN("GIN: error listening on device %i.", dev);
			return nccl_net_ofi_retval_translate(ret);
		}

		*listenComm = new nccl_ofi_rdma_gin_listen_comm(dev, ep, l_comm);
	} catch (const std::exception &e) {
		NCCL_OFI_WARN("Caught exception in GIN listen: %s", e.what());
		return ncclSystemError;
	}

	return ncclSuccess;
}

ncclResult_t nccl_ofi_gin_connect(void *ctx, void *handles[], int nranks, int rank,
				  void *listenComm, void **collComm,
				  volatile uint32_t *abortFlag)
{
	auto *gin_handles = reinterpret_cast<nccl_net_ofi_conn_handle_t **>(handles);
	auto *gin_l_comm = static_cast<nccl_ofi_rdma_gin_listen_comm *>(listenComm);

	int ret = 0;

	try {
		ret = gin_l_comm->connect(gin_handles, nranks, rank,
					  reinterpret_cast<nccl_ofi_gin_put_comm_t **>(collComm),
					  nccl_ofi_gin_abort_token(abortFlag));
	} catch (const std::exception &e) {
		NCCL_OFI_WARN("Caught exception in GIN connect: %s", e.what());
		ret = -EINVAL;
	}

	return nccl_net_ofi_retval_translate(ret);
}

ncclResult_t nccl_ofi_gin_connect_v14(void *ctx, void *handles[], int nranks, int rank,
				      void *listenComm, void **collComm)
{
	/* The pre-v15 op tables have no abort flag, so this never aborts. */
	return nccl_ofi_gin_connect(ctx, handles, nranks, rank, listenComm, collComm, nullptr);
}

ncclResult_t nccl_ofi_gin_make_ckey(void *data, size_t size, uint64_t offset, int fd,
				    nccl_ofi_mr_ckey_t *ckey_out)
{
#if HAVE_DECL_FI_MR_DMABUF
	*ckey_out = (fd == -1) ? nccl_ofi_mr_ckey_mk_vec(data, size, nullptr)
			       : nccl_ofi_mr_ckey_mk_dmabuf(fd, offset, size, data, nullptr);
#else
	if (fd != -1) {
		NCCL_OFI_WARN("Passed fd handle, but not compiled with DMA-BUF support.");
		return nccl_net_ofi_retval_translate(-EINVAL);
	}
	*ckey_out = nccl_ofi_mr_ckey_mk_vec(data, size, nullptr);
#endif
	return ncclSuccess;
}

ncclResult_t nccl_ofi_gin_regMrSymDmaBuf(void *collComm, void *data, size_t size, int type,
						uint64_t offset, int fd, uint64_t mrFlags,
						void **mhandle, void **ginHandle)
{
	auto *comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(collComm);

	nccl_ofi_mr_ckey_t cache_key;
	ncclResult_t cret = nccl_ofi_gin_make_ckey(data, size, offset, fd, &cache_key);
	if (cret != ncclSuccess) {
		return cret;
	}

	nccl_ofi_gin_symm_mr_handle_t *mr_handle = nullptr;
	int ret = comm->regMrSymDmaBuf(&cache_key, data, size, type, mrFlags, &mr_handle);
	if (ret != 0) {
		return nccl_net_ofi_retval_translate(ret);
	}

	*mhandle = mr_handle;
	*ginHandle = mr_handle;
	return ncclSuccess;
}

ncclResult_t nccl_ofi_gin_regMrSym(void *collComm, void *data, size_t size, int type,
					  uint64_t mrFlags, void **mhandle, void **ginHandle)
{
	return nccl_ofi_gin_regMrSymDmaBuf(collComm, data, size, type, 0, -1, mrFlags, mhandle,
					   ginHandle);
}

ncclResult_t nccl_ofi_gin_deregMrSym(void *collComm, void *mhandle)
{
	auto *comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(collComm);
	auto *mr_handle = static_cast<nccl_ofi_gin_symm_mr_handle_t *>(mhandle);

	int ret = comm->deregMrSym(mr_handle);
	if (ret != 0) {
		return nccl_net_ofi_retval_translate(ret);
	}

	return ncclSuccess;
}

ncclResult_t nccl_ofi_gin_ginProgress(void *collComm)
{
	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(collComm);
	std::lock_guard<std::mutex> lock(gin_comm->get_ep_lock());
	int ret = gin_comm->get_resources().progress();
	if (OFI_UNLIKELY(ret != 0)) {
		return nccl_net_ofi_retval_translate(ret);
	}

	/* Reap signal-delivery completions from the gdrcopy worker every
	   progress tick so gdrcopy_in_flight clears and retire can advance. */
	ret = gin_comm->drain_gdrcopy_done_queue();
	return nccl_net_ofi_retval_translate(ret);
}

ncclResult_t nccl_ofi_gin_closeColl(void *collComm)
{
	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(collComm);

	int ret = 0;

	/* Phase 1 — quiesce the shared gdrcopy worker for this comm. The worker
	   outlives every comm and is never joined here, so before we can free
	   this comm we must guarantee it holds no work entry referencing it. We
	   set `closing` (so the CQ-completion paths stop handing this comm new
	   async work) and then drain outstanding_gdrcopy to zero WITHOUT calling
	   progress(): the worker decrements autonomously as it finishes this
	   comm's entries, and not calling progress() means no new entry can be
	   enqueued and no synchronous apply can race the worker's r-m-w. The
	   final drain after the count hits zero reaps the last done entry (frees
	   its req and clears in_flight) — the release/acquire on the counter
	   guarantees that last done push is visible to it. */
	gin_comm->begin_closing();
	while (true) {
		std::lock_guard<std::mutex> lock(gin_comm->get_ep_lock());
		/* Drain first so we both pump the worker toward zero and reap the
		   final done entry in the iteration that observes the count at zero. */
		ret = gin_comm->drain_gdrcopy_done_queue();
		if (OFI_UNLIKELY(ret != 0)) {
			return nccl_net_ofi_retval_translate(ret);
		}
		if (!gin_comm->has_outstanding_gdrcopy()) {
			break;
		}
		std::this_thread::yield();
	}

	/* Phase 2 — drain the send requests of this comm (each one references this
	   comm), then atomically remove + delete. progress() here is now safe:
	   `closing` routes any late inbound signal through the synchronous
	   teardown apply (enqueue_gdrcopy_work), which never hands work to the
	   worker, so outstanding_gdrcopy stays zero and the worker can never
	   reference this comm again. Call progress() on every pass while a send
	   request exists: it reads the CQ and posts receive buffers again, so a
	   peer that closes at the same time can complete its sends to this rank. */
	while (true) {
		{
			std::lock_guard<std::mutex> lock(gin_comm->get_ep_lock());
			if (gin_comm->has_outstanding_send_reqs()) {
				ret = gin_comm->get_resources().progress();
				if (OFI_UNLIKELY(ret != 0)) {
					return nccl_net_ofi_retval_translate(ret);
				}
				continue;
			}
			gin_comm->get_resources().remove_comm(gin_comm->get_local_comm_id());
		}
		/* Delete outside ep_lock: the comm may hold the last shared_ptr to the
		   resources, so ~gin_comm can destroy gin_ep and with it the very
		   ep_lock we would otherwise still be holding. remove_comm above already
		   unlinked the comm from the resources under the lock, so no CQ path can
		   reach it once the lock is dropped. */
		delete gin_comm;
		break;
	}

	return ncclSuccess;
}

ncclResult_t nccl_ofi_gin_closeListen(void *listenComm)
{
	delete static_cast<nccl_ofi_rdma_gin_listen_comm *>(listenComm);
	return ncclSuccess;
}

static ncclResult_t nccl_ofi_gin_test(void *collComm, void *request, int *done)
{
	auto *req = static_cast<nccl_ofi_gin_req_t *>(request);
	int ret = req->test(done);
	return nccl_net_ofi_retval_translate(ret);
}

static ncclResult_t nccl_ofi_gin_iputSignal(void *collComm, uint64_t srcOff, void *srcMhandle,
					    size_t size, uint64_t dstOff, void *dstMhandle,
					    uint32_t rank, uint64_t signalOff, void *signalMhandle,
					    uint64_t signalValue, uint32_t signalOp, uint32_t optFlags,
					    void **request)
{
	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(collComm);
	auto *src_mr_handle = static_cast<nccl_ofi_gin_symm_mr_handle_t *>(srcMhandle);
	auto *dst_mr_handle = static_cast<nccl_ofi_gin_symm_mr_handle_t *>(dstMhandle);
	auto *signal_mr_handle = static_cast<nccl_ofi_gin_symm_mr_handle_t *>(signalMhandle);

	nccl_ofi_gin_req_t *req = nullptr;
	int ret = gin_comm->iputSignal(srcOff, src_mr_handle, size, dstOff, dst_mr_handle, rank,
				       signalOff, signal_mr_handle, signalValue, signalOp, optFlags,
				       &req);
	if (ret != 0) {
		return nccl_net_ofi_retval_translate(ret);
	}

	*request = req;
	return ncclSuccess;
}

static ncclResult_t nccl_ofi_gin_iput(void *collComm, uint64_t srcOff, void *srcMhandle,
				      size_t size, uint64_t dstOff, void *dstMhandle, uint32_t rank,
				      uint32_t optFlags, void **request)
{
	/* Currently, due to ordering requirements, iput is just implemented as an
	   iputSignal with a zero'd signal address (instead of a write-without-immediate) */
	return nccl_ofi_gin_iputSignal(collComm, srcOff, srcMhandle, size, dstOff, dstMhandle, rank,
				       0, nullptr, 0, 0, optFlags, request);
}

static ncclResult_t nccl_ofi_gin_iget(void *collComm, uint64_t remoteOff, void *remoteMhandle,
				      size_t size, uint64_t localOff, void *localMhandle,
				      uint32_t rank, uint32_t optFlags, void **request)
{
	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(collComm);
	auto *remote_mr = static_cast<nccl_ofi_gin_symm_mr_handle_t *>(remoteMhandle);
	auto *local_mr = static_cast<nccl_ofi_gin_symm_mr_handle_t *>(localMhandle);

	nccl_ofi_gin_req_t *req = nullptr;
	int ret = gin_comm->iget(remoteOff, remote_mr, size, localOff, local_mr, rank, optFlags, &req);
	if (ret != 0) {
		return nccl_net_ofi_retval_translate(ret);
	}

	*request = req;
	return ncclSuccess;
}

ncclResult_t nccl_ofi_gin_finalize(void *ctx)
{
	/* Clean up the GIN context structure.
	   If ctx is NULL, init() was never called or failed, so there's
	   nothing to clean up. This can happen when child communicators
	   inherit a NULL context from a parent whose init() failed. */
	if (ctx == nullptr) {
		NCCL_OFI_TRACE(NCCL_NET | NCCL_INIT, "GIN finalize called with NULL context, nothing to clean up");
		return ncclSuccess;
	}

	nccl_ofi_gin_context *context = static_cast<nccl_ofi_gin_context *>(ctx);
	delete context;

	return ncclSuccess;
}

static ncclResult_t nccl_ofi_gin_getProperties_v13(int dev, ncclNetProperties_v12_t *props)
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
	props->maxComms = NCCL_GIN_MAX_COMMS;
	/* This should be set to ofi_properties.max_group_receives once
	* the perf regression is resolved.
	*/
	props->maxRecvs = 1;
	props->netDeviceType = NCCL_NET_DEVICE_GIN_PROXY;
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

static void nccl_ofi_gin_check_context_count(int nContexts)
{
	int max_contexts = (GIN_IMM_SEQ_MASK + 1) / NCCL_NET_MAX_REQUESTS;
	if (nContexts > max_contexts) {
		NCCL_OFI_INFO(NCCL_INIT, "GIN: requested %d contexts exceeds max %d "
			      "(seq space %d / max_requests %d)",
			      nContexts,
			      max_contexts,
			      GIN_IMM_SEQ_MASK + 1,
			      NCCL_NET_MAX_REQUESTS);
	}
}

/* A receiver maps the source address of each completion to a rank, so it must
 * insert a sender before that sender's first message arrives. Each rank inserts
 * every rank that can send to it: all ranks, or its peer list, which the API
 * requires to be symmetric. The API does not promise that a peer waits for these
 * inserts, so this collective keeps every rank in createContext until all ranks
 * have done them. */
static int nccl_ofi_gin_wait_for_peer_inserts(nccl_ofi_rdma_gin_put_comm *gin_comm)
{
	std::vector<uint8_t> token(static_cast<size_t>(gin_comm->get_nranks()), 0);
	return gin_comm->get_ag_comm().all_gather(token.data(), sizeof(uint8_t));
}

static ncclResult_t nccl_ofi_gin_createContext_v13(void *collComm, ncclGinConfig_v13_t *config,
						   void **ginCtx, ncclNetDeviceHandle_v11_t **devHandle)
{
	nccl_ofi_gin_check_context_count(config->nContexts);

	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(collComm);
	int ret = gin_comm->insert_all_peer_addresses();
	if (ret != 0) {
		return nccl_net_ofi_retval_translate(ret);
	}
	ret = nccl_ofi_gin_wait_for_peer_inserts(gin_comm);
	if (ret != 0) {
		return nccl_net_ofi_retval_translate(ret);
	}

	*ginCtx = collComm;
	if (devHandle != nullptr)
		*devHandle = nullptr;
	return ncclSuccess;
}

static ncclResult_t nccl_ofi_gin_destroyContext_v13(void *ginCtx)
{
	return ncclSuccess;
}

static ncclResult_t nccl_ofi_gin_iput_v13(void *ginCtx, int context, uint64_t srcOff,
					  void *srcMhandle, size_t size, uint64_t dstOff,
					  void *dstMhandle, uint32_t rank, void **request)
{
	return nccl_ofi_gin_iput(ginCtx, srcOff, srcMhandle, size,
				 dstOff, dstMhandle, rank, /*optFlags*/ 0, request);
}

static ncclResult_t nccl_ofi_gin_iputSignal_v13(void *ginCtx, int context, uint64_t srcOff,
						void *srcMhandle, size_t size, uint64_t dstOff,
						void *dstMhandle, uint32_t rank, uint64_t signalOff,
						void *signalMhandle, uint64_t signalValue,
						uint32_t signalOp, void **request)
{
	return nccl_ofi_gin_iputSignal(ginCtx, srcOff, srcMhandle, size,
				       dstOff, dstMhandle, rank, signalOff, signalMhandle,
				       signalValue, signalOp, /*optFlags*/ 0, request);
}

static ncclResult_t nccl_ofi_gin_iget_v13(void *ginCtx, int context, uint64_t remoteOff,
					  void *remoteMhandle, size_t size, uint64_t localOff,
					  void *localMhandle, uint32_t rank, void **request)
{
	return nccl_ofi_gin_iget(ginCtx, remoteOff, remoteMhandle, size,
				 localOff, localMhandle, rank, /*optFlags*/ 0, request);
}

static ncclResult_t nccl_ofi_gin_iflush_v13(void *ginCtx, int context, void *mhandle,
					    uint32_t rank, void **request)
{
	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(ginCtx);
	auto *mr_handle = static_cast<nccl_ofi_gin_symm_mr_handle_t *>(mhandle);

	nccl_ofi_gin_req_t *req = nullptr;
	int ret = gin_comm->iflush(mr_handle, rank, &req);
	if (ret != 0) {
		return nccl_net_ofi_retval_translate(ret);
	}

	*request = req;
	return ncclSuccess;
}

/* The v11 GIN op-table has no optFlags argument; forward the default (0). */
static ncclResult_t nccl_ofi_gin_iput_v11(void *collComm, uint64_t srcOff, void *srcMhandle, size_t size,
					  uint64_t dstOff, void *dstMhandle, uint32_t rank, void **request)
{
	return nccl_ofi_gin_iput(collComm, srcOff, srcMhandle, size, dstOff, dstMhandle, rank,
				 /*optFlags*/ 0, request);
}

static ncclResult_t nccl_ofi_gin_iputSignal_v11(void *collComm, uint64_t srcOff, void *srcMhandle,
						size_t size, uint64_t dstOff, void *dstMhandle,
						uint32_t rank, uint64_t signalOff, void *signalMhandle,
						uint64_t signalValue, uint32_t signalOp, void **request)
{
	return nccl_ofi_gin_iputSignal(collComm, srcOff, srcMhandle, size, dstOff, dstMhandle, rank,
				       signalOff, signalMhandle, signalValue, signalOp,
				       /*optFlags*/ 0, request);
}

/* v11 has no createContext, so its connect retains full-communicator insertion. */
static ncclResult_t nccl_ofi_gin_connect_v11(void *ctx, void *handles[], int nranks, int rank,
					     void *listenComm, void **collComm)
{
	ncclResult_t ret = nccl_ofi_gin_connect_v14(ctx, handles, nranks, rank, listenComm,
						    collComm);
	if (ret != ncclSuccess) {
		return ret;
	}

	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(*collComm);
	int insert_ret = gin_comm->insert_all_peer_addresses();
	if (insert_ret != 0) {
		ncclResult_t close_ret = nccl_ofi_gin_closeColl(*collComm);
		*collComm = nullptr;
		return close_ret != ncclSuccess
			? close_ret
			: nccl_net_ofi_retval_translate(insert_ret);
	}
	return ncclSuccess;
}

NCCL_OFI_EXPORT_SYMBOL ncclGin_v11_t ncclGinPlugin_v11 = {
	/* Since there is no equivalent of NCCL_NET for GIN, currently we don't
	   have name fixup depending on env var like nvidia_plugin_name_fixup().
	   Also, NCCL-GIN doesn't actually look at this name parameter. */
	.name = "Libfabric",
	.init = nccl_ofi_gin_init,
	.devices = nccl_ofi_gin_devices,
	.getProperties = nccl_ofi_gin_getProperties,
	.listen = nccl_ofi_gin_listen,
	.connect = nccl_ofi_gin_connect_v11,
	/* createContext is only relevant for GDAKI, not proxy mode */
	.createContext = nullptr,
	.regMrSym = nccl_ofi_gin_regMrSym,
	.regMrSymDmaBuf = nccl_ofi_gin_regMrSymDmaBuf,
	.deregMrSym = nccl_ofi_gin_deregMrSym,
	/* see createContext */
	.destroyContext = nullptr,
	.closeColl = nccl_ofi_gin_closeColl,
	.closeListen = nccl_ofi_gin_closeListen,
	.iput = nccl_ofi_gin_iput_v11,
	.iputSignal = nccl_ofi_gin_iputSignal_v11,
	.test = nccl_ofi_gin_test,
	.ginProgress = nccl_ofi_gin_ginProgress,
	/* Not used by NCCL in proxy mode */
	.queryLastError = nullptr,
	.finalize = nccl_ofi_gin_finalize
};

/* GIN v13 was introduced in NCCL v2.30 */
NCCL_OFI_EXPORT_SYMBOL ncclGin_v13_t ncclGinPlugin_v13 = {
	.name = "Libfabric",
	.init = nccl_ofi_gin_init,
	.devices = nccl_ofi_gin_devices,
	.getProperties = nccl_ofi_gin_getProperties_v13,
	.listen = nccl_ofi_gin_listen,
	.connect = nccl_ofi_gin_connect_v14,
	.createContext = nccl_ofi_gin_createContext_v13,
	.regMrSym = nccl_ofi_gin_regMrSym,
	.regMrSymDmaBuf = nccl_ofi_gin_regMrSymDmaBuf,
	.deregMrSym = nccl_ofi_gin_deregMrSym,
	.destroyContext = nccl_ofi_gin_destroyContext_v13,
	.closeColl = nccl_ofi_gin_closeColl,
	.closeListen = nccl_ofi_gin_closeListen,
	.iput = nccl_ofi_gin_iput_v13,
	.iputSignal = nccl_ofi_gin_iputSignal_v13,
	.iget = nccl_ofi_gin_iget_v13,
	.iflush = nccl_ofi_gin_iflush_v13,
	.test = nccl_ofi_gin_test,
	.ginProgress = nccl_ofi_gin_ginProgress,
	.queryLastError = nullptr,
	.finalize = nccl_ofi_gin_finalize
};

/* v14 moves the host data path to the RMA op-table, exported here as
   ncclRmaPlugin_v14. The GIN v14 op-table is GDAKI-only and lives in
   nccl_ofi_gin_gdaki.cpp. */

static ncclResult_t nccl_ofi_rma_createContext(void *collComm, int nContexts,
						int trafficClass, void **rmaCtx)
{
	ncclGinConfig_v13_t config_v13;
	memset(&config_v13, 0, sizeof(config_v13));
	config_v13.nContexts = nContexts;
	config_v13.trafficClass = trafficClass;
	return nccl_ofi_gin_createContext_v13(collComm, &config_v13, rmaCtx, /*devHandle*/ nullptr);
}

static ncclResult_t nccl_ofi_rma_createContext_v14(void *collComm, ncclRmaConfig_v14_t *config,
						   void **rmaCtx)
{
	/* config->rankStride is unused by the proxy path. */
	return nccl_ofi_rma_createContext(collComm, config->nContexts, config->trafficClass,
					  rmaCtx);
}

static ncclResult_t nccl_ofi_rma_createContext_v17(void *collComm, ncclRmaConfig_v17_t *config,
						   void **rmaCtx)
{
	nccl_ofi_gin_check_context_count(config->nContexts);
	auto *gin_comm = static_cast<nccl_ofi_rdma_gin_put_comm *>(collComm);

	const std::span<const int> peers(config->peerArray,
					 static_cast<size_t>(config->peerArrayCount));
	int ret = gin_comm->insert_peer_addresses(peers);
	if (ret != 0) {
		return nccl_net_ofi_retval_translate(ret);
	}
	ret = nccl_ofi_gin_wait_for_peer_inserts(gin_comm);
	if (ret != 0) {
		return nccl_net_ofi_retval_translate(ret);
	}
	*rmaCtx = collComm;
	return ncclSuccess;
}

/* RMA regMrSym* have no ginHandle out-param; discard it. */
static ncclResult_t nccl_ofi_rma_regMrSym_v14(void *collComm, void *data, size_t size, int type,
					      uint64_t mrFlags, void **mhandle)
{
	void *unusedGinHandle = nullptr;
	return nccl_ofi_gin_regMrSym(collComm, data, size, type, mrFlags, mhandle, &unusedGinHandle);
}

static ncclResult_t nccl_ofi_rma_regMrSymDmaBuf_v14(void *collComm, void *data, size_t size,
						    int type, uint64_t offset, int fd,
						    uint64_t mrFlags, void **mhandle)
{
	void *unusedGinHandle = nullptr;
	return nccl_ofi_gin_regMrSymDmaBuf(collComm, data, size, type, offset, fd, mrFlags, mhandle,
					   &unusedGinHandle);
}

/* v14 iputSignal adds a trailing isStrongSignal; the plugin's signals are always strong. */
static ncclResult_t nccl_ofi_rma_iputSignal_v14(void *rmaCtx, int context, uint64_t srcOff,
						void *srcMhandle, size_t size, uint64_t dstOff,
						void *dstMhandle, uint32_t rank, uint64_t signalOff,
						void *signalMhandle, uint64_t signalValue,
						uint32_t signalOp, bool isStrongSignal,
						void **request)
{
	(void)isStrongSignal;
	return nccl_ofi_gin_iputSignal_v13(rmaCtx, context, srcOff, srcMhandle, size, dstOff,
					   dstMhandle, rank, signalOff, signalMhandle, signalValue,
					   signalOp, request);
}

/* RMA v14 export. NCCL's GIN proxy binds this directly (via rma_v14.cc). */
NCCL_OFI_EXPORT_SYMBOL ncclRma_v14_t ncclRmaPlugin_v14 = {
	.name = "Libfabric",
	.init = nccl_ofi_gin_init,
	.devices = nccl_ofi_gin_devices,
	.getProperties = nccl_ofi_gin_getProperties_v13,
	.listen = nccl_ofi_gin_listen,
	.connect = nccl_ofi_gin_connect_v14,
	.createContext = nccl_ofi_rma_createContext_v14,
	.regMrSym = nccl_ofi_rma_regMrSym_v14,
	.regMrSymDmaBuf = nccl_ofi_rma_regMrSymDmaBuf_v14,
	.deregMrSym = nccl_ofi_gin_deregMrSym,
	.destroyContext = nccl_ofi_gin_destroyContext_v13,
	.closeColl = nccl_ofi_gin_closeColl,
	.closeListen = nccl_ofi_gin_closeListen,
	.iput = nccl_ofi_gin_iput_v13,
	.iputSignal = nccl_ofi_rma_iputSignal_v14,
	.iget = nccl_ofi_gin_iget_v13,
	.iflush = nccl_ofi_gin_iflush_v13,
	.test = nccl_ofi_gin_test,
	.rmaProgress = nccl_ofi_gin_ginProgress,
	.queryLastError = nullptr,
	.finalize = nccl_ofi_gin_finalize
};

/* RMA v15 export. Extends v14 by carrying optFlags (ncclRmaOptFlags) end-to-end so the
 * caller's ncclRmaOptFlagsAggregateRequests hint reaches the doorbell-coalescing path.
 * createContext/regMrSym/regMrSymDmaBuf are unchanged from v14 (ncclRmaConfig_v15_t is a
 * typedef of ncclRmaConfig_v14_t), so those wrappers are reused directly. */
static ncclResult_t nccl_ofi_rma_iput_v15(void *rmaCtx, int context, uint64_t srcOff,
					  void *srcMhandle, size_t size, uint64_t dstOff,
					  void *dstMhandle, uint32_t rank, uint32_t optFlags,
					  void **request)
{
	(void)context;
	/* Forward optFlags into the doorbell-coalescing path. */
	return nccl_ofi_gin_iput(rmaCtx, srcOff, srcMhandle, size, dstOff, dstMhandle, rank,
				 optFlags, request);
}

static ncclResult_t nccl_ofi_rma_iputSignal_v15(void *rmaCtx, int context, uint64_t srcOff,
						void *srcMhandle, size_t size, uint64_t dstOff,
						void *dstMhandle, uint32_t rank, uint64_t signalOff,
						void *signalMhandle, uint64_t signalValue,
						uint32_t signalOp, bool isStrongSignal,
						uint32_t optFlags, void **request)
{
	(void)context;
	/* v15 iputSignal adds a trailing isStrongSignal; the plugin's signals are always strong. */
	(void)isStrongSignal;
	return nccl_ofi_gin_iputSignal(rmaCtx, srcOff, srcMhandle, size, dstOff, dstMhandle, rank,
				       signalOff, signalMhandle, signalValue, signalOp, optFlags,
				       request);
}

static ncclResult_t nccl_ofi_rma_iget_v15(void *rmaCtx, int context, uint64_t remoteOff,
					  void *remoteMhandle, size_t size, uint64_t localOff,
					  void *localMhandle, uint32_t rank, uint32_t optFlags,
					  void **request)
{
	(void)context;
	return nccl_ofi_gin_iget(rmaCtx, remoteOff, remoteMhandle, size, localOff, localMhandle,
				 rank, optFlags, request);
}

/* RMA v15 op-table. NCCL's GIN proxy binds this in preference to v14 (via rma_v15.cc),
 * so the aggregate hint is not dropped. */
NCCL_OFI_EXPORT_SYMBOL ncclRma_v15_t ncclRmaPlugin_v15 = {
	.name = "Libfabric",
	.init = nccl_ofi_gin_init,
	.devices = nccl_ofi_gin_devices,
	.getProperties = nccl_ofi_gin_getProperties_v13,
	.listen = nccl_ofi_gin_listen,
	.connect = nccl_ofi_gin_connect_v14,
	.createContext = nccl_ofi_rma_createContext_v14,
	.regMrSym = nccl_ofi_rma_regMrSym_v14,
	.regMrSymDmaBuf = nccl_ofi_rma_regMrSymDmaBuf_v14,
	.deregMrSym = nccl_ofi_gin_deregMrSym,
	.destroyContext = nccl_ofi_gin_destroyContext_v13,
	.closeColl = nccl_ofi_gin_closeColl,
	.closeListen = nccl_ofi_gin_closeListen,
	.iput = nccl_ofi_rma_iput_v15,
	.iputSignal = nccl_ofi_rma_iputSignal_v15,
	.iget = nccl_ofi_rma_iget_v15,
	.iflush = nccl_ofi_gin_iflush_v13,
	.test = nccl_ofi_gin_test,
	.rmaProgress = nccl_ofi_gin_ginProgress,
	.queryLastError = nullptr,
	.finalize = nccl_ofi_gin_finalize
};

/* RMA flush provides remote ordering: when a signal to a rank happens after
 * a put to that rank and a completed flush on the put's initiator, observing
 * the signal guarantees the put is visible, even when the put and signal
 * originate from different peers. Both v16 and v17 advertise this capability
 * through the shared callback below. */
static ncclResult_t nccl_ofi_rma_getRmaProperties_v16(void *collComm,
						      ncclRmaProperties_v16_t *rmaProps)
{
	(void)collComm;
	rmaProps->flushesAllPutsOnAnySignal = true;
	return ncclSuccess;
}

/* RMA v16 op-table. v16 only adds getRmaProperties over v15, so every other
 * entry reuses the v15/v14 wrappers unchanged. */
NCCL_OFI_EXPORT_SYMBOL ncclRma_v16_t ncclRmaPlugin_v16 = {
	.name = "Libfabric",
	.init = nccl_ofi_gin_init,
	.devices = nccl_ofi_gin_devices,
	.getRmaProperties = nccl_ofi_rma_getRmaProperties_v16,
	.getProperties = nccl_ofi_gin_getProperties_v13,
	.listen = nccl_ofi_gin_listen,
	.connect = nccl_ofi_gin_connect_v14,
	.createContext = nccl_ofi_rma_createContext_v14,
	.regMrSym = nccl_ofi_rma_regMrSym_v14,
	.regMrSymDmaBuf = nccl_ofi_rma_regMrSymDmaBuf_v14,
	.deregMrSym = nccl_ofi_gin_deregMrSym,
	.destroyContext = nccl_ofi_gin_destroyContext_v13,
	.closeColl = nccl_ofi_gin_closeColl,
	.closeListen = nccl_ofi_gin_closeListen,
	.iput = nccl_ofi_rma_iput_v15,
	.iputSignal = nccl_ofi_rma_iputSignal_v15,
	.iget = nccl_ofi_rma_iget_v15,
	.iflush = nccl_ofi_gin_iflush_v13,
	.test = nccl_ofi_gin_test,
	.rmaProgress = nccl_ofi_gin_ginProgress,
	.queryLastError = nullptr,
	.finalize = nccl_ofi_gin_finalize
};

/* RMA v17 adds abort-aware connect and replaces rankStride with an optional
 * per-context peer list. The proxy path connects the full communicator. */
NCCL_OFI_EXPORT_SYMBOL ncclRma_v17_t ncclRmaPlugin_v17 = {
	.name = "Libfabric",
	.init = nccl_ofi_gin_init,
	.devices = nccl_ofi_gin_devices,
	.getRmaProperties = nccl_ofi_rma_getRmaProperties_v16,
	.getProperties = nccl_ofi_gin_getProperties_v13,
	.listen = nccl_ofi_gin_listen,
	.connect = nccl_ofi_gin_connect,
	.createContext = nccl_ofi_rma_createContext_v17,
	.regMrSym = nccl_ofi_rma_regMrSym_v14,
	.regMrSymDmaBuf = nccl_ofi_rma_regMrSymDmaBuf_v14,
	.deregMrSym = nccl_ofi_gin_deregMrSym,
	.destroyContext = nccl_ofi_gin_destroyContext_v13,
	.closeColl = nccl_ofi_gin_closeColl,
	.closeListen = nccl_ofi_gin_closeListen,
	.iput = nccl_ofi_rma_iput_v15,
	.iputSignal = nccl_ofi_rma_iputSignal_v15,
	.iget = nccl_ofi_rma_iget_v15,
	.iflush = nccl_ofi_gin_iflush_v13,
	.test = nccl_ofi_gin_test,
	.rmaProgress = nccl_ofi_gin_ginProgress,
	.queryLastError = nullptr,
	.finalize = nccl_ofi_gin_finalize
};
