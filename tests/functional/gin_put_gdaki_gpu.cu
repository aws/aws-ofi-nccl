/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 *
 * GDAKI createContext + regMrSym validation via a GPU-issued RDMA write.
 *
 * GPU counterpart of the CPU gin_put_gdaki test this commit replaces.
 * Exercises the same plugin path (createContext on the reused proxy
 * domain, regMrSym for src + dst on the same domain), but builds and
 * posts the WQE and polls the CQ from a CUDA kernel using efa-dp-direct,
 * so the CPU-side WQE encoding and arch-specific MMIO fence handling
 * that broke aarch64 are gone. Buffers are GPU-resident.
 *
 * Built only when configure finds nvcc (HAVE_NVCC). Reuses the existing
 * functional-test scaffolding (CUDACHECK, OFINCCLCHECK, plugin loaders,
 * functional_test_logger) from functional_test.{h,cpp}. The peer
 * destination address is allgathered out-of-band over MPI to keep the
 * test free of plugin-internal mhandle reach-through.
 *
 * Run with at least 2 MPI ranks on an EFA (GDA-capable) provider. With 3 or
 * more ranks the test then creates a second GIN context with four logical
 * contexts and peer arrays: ranks 0 and 1 list {0, 1}, rank 2 lists no rank,
 * every other rank lists itself. Rank 0 creates two signals and every other
 * rank one.
 * Rank 0 must resolve ranks 0 and 1 and hold 0xFFFF, 0, 0 for rank 2, and
 * rank 2 must hold 0xFFFF, 0, 0 for every rank. Of the signal 1 rows, rank 0
 * resolves only its own. On each rail, a listed peer's data endpoint QPN must
 * differ between contexts. A write from rank 0 to rank 2 must fail with
 * INVALID_AH and write no data.
 */

#include "functional_test.h"
#include "rdma/gin/nccl_ofi_gin_gdaki_dev.h"

#include "efa_cuda_dp_impl.cuh"

struct proc_handle {
	char handle[NCCL_NET_HANDLE_MAXSIZE];
};

/*
 * GPU kernel: build, post, and poll a single RDMA_WRITE WQE through the
 * GDAKI QP/CQ that the plugin already populated in GPU memory.
 *
 * Single-thread (gridDim=1, blockDim=1). All other lanes early-return.
 * Output values:
 *   *out_status:  efa_io_comp_status_* (EFA_IO_COMP_STATUS_OK on success)
 *   *out_q_type:  efa_io_queue_type, expected EFA_IO_SEND_QUEUE on a
 *                 completed TX
 *   *out_op_type: efa_cuda_wc_opcode, expected EFA_CUDA_WC_RDMA_WRITE
 *   *out_done:    1 on completion, 0 on timeout
 */
__global__ void gin_put_gpu_kernel(nccl_ofi_gin_gdaki_dev_handle *dev,
				   int peer,
				   uint64_t dst_addr,
				   uint32_t dst_rkey,
				   uint64_t src_addr,
				   uint32_t src_lkey,
				   uint32_t bytes,
				   int max_iters,
				   uint8_t *out_status,
				   uint8_t *out_q_type,
				   uint8_t *out_op_type,
				   uint32_t *out_done)
{
	if (threadIdx.x != 0 || blockIdx.x != 0) return;

	/* The vendored unversioned device API is the backend-v2 layout. */
	auto *qp = reinterpret_cast<efa_cuda_qp *>(dev->data.qp);
	auto *cq = reinterpret_cast<efa_cuda_cq *>(dev->data.cq);

	/* Max-sized scratch storage; wr_ctx selects the actual WQE width. */
	efa_io_tx_wqe_128 wr;
	EfaCudaWrBuilder wr_builder(&qp->sq.wr_ctx, reinterpret_cast<uint8_t *>(&wr));
	if (wr_builder.init_rdma_write(/*wr_id=*/0, dst_rkey, dst_addr) != 0) return;
	if (wr_builder.set_sge(src_lkey, src_addr, bytes) != 0) return;
	wr_builder.set_remote(
		/* slot 0 = peer's data EP: target idx = 0*nranks + peer */
		dev->data.target_address_handles[peer],
		(uint32_t)dev->data.target_remote_qpns[peer],
		dev->data.target_qkey[peer]);

	efa_cuda_start_sq_batch(qp, 1);
	efa_cuda_sq_batch_place_wr(qp, 0, &wr);
	efa_cuda_flush_sq_wrs(qp);

	*out_done = 0;
	for (int i = 0; i < max_iters; i++) {
		void *wc = efa_cuda_cq_poll(cq, /*position=*/0);
		if (wc != nullptr) {
			auto *cqe = reinterpret_cast<efa_io_cdesc_common *>(wc);
			*out_status = cqe->status;
			/* q_type lives in bits [2:1] of cqe->flags. */
			*out_q_type = (uint8_t)((cqe->flags >> 1) & 0x3);
			*out_op_type = efa_cuda_wc_read_opcode(wc);
			efa_cuda_cq_pop(cq, 1);
			*out_done = 1;
			return;
		}
	}
}

int main(int argc, char *argv[])
{
	int rank, nranks, proc_name_len, local_rank = 0;

	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &nranks);

	if (nranks < 2) {
		NCCL_OFI_WARN("Need at least 2 ranks");
		MPI_Finalize();
		return ncclInvalidArgument;
	}

	std::vector<char> all_proc_name(nranks * MPI_MAX_PROCESSOR_NAME);
	MPI_Get_processor_name(&all_proc_name[PROC_NAME_IDX(rank)], &proc_name_len);
	MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, all_proc_name.data(),
		      MPI_MAX_PROCESSOR_NAME, MPI_BYTE, MPI_COMM_WORLD);
	for (int i = 0; i < nranks; i++) {
		if (!strcmp(&all_proc_name[PROC_NAME_IDX(rank)],
			    &all_proc_name[PROC_NAME_IDX(i)])) {
			if (i < rank) ++local_rank;
		}
	}
	CUDACHECK(cudaSetDevice(local_rank));

	set_system_page_size();
	auto *net_plugin_handle = load_netPlugin();
	auto *extNet = get_netPlugin_symbol(net_plugin_handle);
	auto *extGin = get_ginPlugin_symbol(net_plugin_handle);
	if (!extNet || !extGin) { MPI_Finalize(); return ncclInternalError; }

	void *netCtx = nullptr;
	ncclNetCommConfig_v11_t netConfig = {};
	OFINCCLCHECK(extNet->init(&netCtx, 0, &netConfig, &functional_test_logger, nullptr));

	void *ginCtx = nullptr;
	OFINCCLCHECK(extGin->init(&ginCtx, 0, &functional_test_logger));

	int ndev;
	OFINCCLCHECK(extGin->devices(&ndev));
	int dev = local_rank % ndev;

	std::vector<proc_handle> handles(nranks);
	std::vector<void *> handles_ptrs(nranks);
	void *listenComm = nullptr;
	OFINCCLCHECK(extGin->listen(ginCtx, dev, handles[rank].handle, &listenComm));

	MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, handles.data(),
		      NCCL_NET_HANDLE_MAXSIZE, MPI_CHAR, MPI_COMM_WORLD);
	for (int i = 0; i < nranks; i++) handles_ptrs[i] = &handles[i];

	void *collComm = nullptr;
	/* v15 connect() polls this while it waits on peers. Nothing sets it
	 * here, so setup proceeds exactly as it did under v14 while still
	 * exercising the poll with a live pointer. */
	uint32_t abort_flag = 0;
	OFINCCLCHECK(extGin->connect(ginCtx, handles_ptrs.data(), nranks, rank,
				     listenComm, &collComm, &abort_flag));

	test_nccl_gin_config_t ginConfig = {};
	ginConfig.nContexts = 1;
	ginConfig.queueDepth = 64;
	ginConfig.trafficClass = -1;
	ginConfig.backendVersion = 2;
	/* Address every rank: a zeroed peer array names no peer. */
	std::vector<int> peers(nranks);
	for (int i = 0; i < nranks; i++) peers[i] = i;
	ginConfig.peerArray = peers.data();
	ginConfig.peerArrayCount = nranks;

	void *proxyCtx = nullptr;
	ncclNetDeviceHandle_v11_t *devHandle = nullptr;
	OFINCCLCHECK(extGin->createContext(collComm, &ginConfig, &proxyCtx, &devHandle));
	NCCL_OFI_INFO(NCCL_NET, "Rank %d: createContext done", rank);

	const size_t BUF_SIZE = 64;
	const uint8_t PATTERN = 0xAB;
	void *src_gpu = nullptr;
	void *dst_gpu = nullptr;
	CUDACHECK(cudaMalloc(&src_gpu, BUF_SIZE));
	CUDACHECK(cudaMalloc(&dst_gpu, BUF_SIZE));
	CUDACHECK(cudaMemset(dst_gpu, 0, BUF_SIZE));
	if (rank == 0) {
		std::vector<uint8_t> tmp(BUF_SIZE, PATTERN);
		CUDACHECK(cudaMemcpy(src_gpu, tmp.data(), BUF_SIZE, cudaMemcpyHostToDevice));
	}

	void *src_mhandle = nullptr, *src_ginhandle = nullptr;
	void *dst_mhandle = nullptr, *dst_ginhandle = nullptr;
	OFINCCLCHECK(extGin->regMrSym(collComm, src_gpu, BUF_SIZE, NCCL_PTR_CUDA, 0,
				      &src_mhandle, &src_ginhandle));
	OFINCCLCHECK(extGin->regMrSym(collComm, dst_gpu, BUF_SIZE, NCCL_PTR_CUDA, 0,
				      &dst_mhandle, &dst_ginhandle));
	NCCL_OFI_INFO(NCCL_NET, "Rank %d: regMrSym (src,dst) done", rank);

	if (!src_ginhandle || !dst_ginhandle) {
		NCCL_OFI_WARN("regMrSym returned null ginHandle");
		MPI_Finalize();
		return ncclInternalError;
	}

	/* regMrSym returns a GPU-resident per-rail pointer array:
	 *   [ mr_handle*[num_rails] ][ mr_handle_rail0 ][ mr_handle_rail1 ] ...
	 * The kernel indexes it as ((mr_handle**)win)[rail_id].
	 * For this test we use context 0 → rail_id = 0. Copy just the first
	 * pointer to get the device address of rail 0's handle, then copy
	 * that handle to host. */
	const size_t mr_handle_bytes =
		sizeof(nccl_ofi_gin_gdaki_mr_handle) +
		(size_t)nranks * sizeof(nccl_ofi_gin_gdaki_mr_peer);

	/* Step A: copy rail 0's pointer from the pointer-array header */
	nccl_ofi_gin_gdaki_mr_handle *src_rail0_ptr = nullptr;
	nccl_ofi_gin_gdaki_mr_handle *dst_rail0_ptr = nullptr;
	CUDACHECK(cudaMemcpy(&src_rail0_ptr, src_ginhandle,
			     sizeof(nccl_ofi_gin_gdaki_mr_handle *),
			     cudaMemcpyDeviceToHost));
	CUDACHECK(cudaMemcpy(&dst_rail0_ptr, dst_ginhandle,
			     sizeof(nccl_ofi_gin_gdaki_mr_handle *),
			     cudaMemcpyDeviceToHost));

	/* Step B: copy rail 0's handle from GPU to host */
	std::vector<uint8_t> src_mr_host(mr_handle_bytes), dst_mr_host(mr_handle_bytes);
	CUDACHECK(cudaMemcpy(src_mr_host.data(), src_rail0_ptr,
			     mr_handle_bytes, cudaMemcpyDeviceToHost));
	CUDACHECK(cudaMemcpy(dst_mr_host.data(), dst_rail0_ptr,
			     mr_handle_bytes, cudaMemcpyDeviceToHost));

	auto *src_gin_mr = reinterpret_cast<nccl_ofi_gin_gdaki_mr_handle *>(src_mr_host.data());
	auto *dst_gin_mr = reinterpret_cast<nccl_ofi_gin_gdaki_mr_handle *>(dst_mr_host.data());
	uint32_t src_lkey = src_gin_mr->lkey;
	std::vector<uint32_t> all_rkeys(nranks);
	for (int i = 0; i < nranks; i++) all_rkeys[i] = dst_gin_mr->peers[i].rkey;

	/* Allgather destination buffer GPU addresses out-of-band over MPI so
	 * rank 0 knows rank 1's RDMA-write target without reaching into any
	 * plugin-internal mhandle. The plugin's GDAKI domain advertises
	 * FI_MR_VIRT_ADDR, so the absolute virtual address is what we want. */
	std::vector<uint64_t> all_dst_addrs(nranks, 0);
	uint64_t my_dst_addr = (uint64_t)dst_gpu;
	MPI_Allgather(&my_dst_addr, 1, MPI_UINT64_T, all_dst_addrs.data(), 1,
		      MPI_UINT64_T, MPI_COMM_WORLD);

	MPI_Barrier(MPI_COMM_WORLD);

	int local_pass = 1;
	if (rank == 0) {
		const int tgt = 1;
		NCCL_OFI_INFO(NCCL_NET,
			      "R0: GPU writing to R%d lkey=0x%x rkey=0x%x addr=0x%lx",
			      tgt, src_lkey, all_rkeys[tgt], all_dst_addrs[tgt]);

		struct kernel_result {
			uint8_t  status;
			uint8_t  q_type;
			uint8_t  op_type;
			uint8_t pad0;
			uint32_t done;
		};
		kernel_result *d_result = nullptr;
		CUDACHECK(cudaMalloc(&d_result, sizeof(kernel_result)));
		CUDACHECK(cudaMemset(d_result, 0, sizeof(kernel_result)));

		auto *dev_h = reinterpret_cast<nccl_ofi_gin_gdaki_dev_handle *>(devHandle->handle);

		gin_put_gpu_kernel<<<1, 1>>>(
			dev_h, tgt,
			all_dst_addrs[tgt], all_rkeys[tgt],
			(uint64_t)src_gpu, src_lkey,
			(uint32_t)BUF_SIZE,
			/*max_iters=*/100000000,
			&d_result->status, &d_result->q_type, &d_result->op_type,
			&d_result->done);
		CUDACHECK(cudaDeviceSynchronize());

		kernel_result h_result = {};
		CUDACHECK(cudaMemcpy(&h_result, d_result, sizeof(h_result), cudaMemcpyDeviceToHost));
		CUDACHECK(cudaFree(d_result));

		if (!h_result.done) {
			NCCL_OFI_WARN("R0: CQ poll timeout");
			local_pass = 0;
		} else {
			NCCL_OFI_INFO(NCCL_NET,
				      "R0: CQ completion status=%u op_type=%u q_type=%u",
				      h_result.status,
				      h_result.op_type,
				      h_result.q_type);
			if (h_result.status != EFA_IO_COMP_STATUS_OK ||
			    h_result.op_type != EFA_CUDA_WC_RDMA_WRITE ||
			    h_result.q_type != EFA_IO_SEND_QUEUE) {
				NCCL_OFI_WARN("R0: unexpected CQ completion");
				local_pass = 0;
			}
		}
	}

	MPI_Barrier(MPI_COMM_WORLD);

	if (rank == 1) {
		std::vector<uint8_t> verify(BUF_SIZE);
		CUDACHECK(cudaMemcpy(verify.data(), dst_gpu, BUF_SIZE, cudaMemcpyDeviceToHost));
		bool ok = true;
		for (size_t i = 0; i < BUF_SIZE; i++) {
			if (verify[i] != PATTERN) {
				NCCL_OFI_WARN("R1: FAIL byte %zu: 0x%02x != 0x%02x",
					      i, verify[i], PATTERN);
				ok = false;
				break;
			}
		}
		NCCL_OFI_INFO(NCCL_NET, "R1: %s", ok ? "PASS" : "FAIL");
		if (!ok) local_pass = 0;
	}

	if (nranks >= 3) {
		OFINCCLCHECK(extGin->destroyContext(proxyCtx));
		ginConfig.nContexts = 4;
		/* Rank 0 creates two signals and the other ranks one, so each context
		 * has three endpoint slots and only rank 0 has signal 1. */
		ginConfig.nSignals = (rank == 0) ? 2 : 1;
		if (rank < 2) {
			peers = {0, 1};
		} else if (rank == 2) {
			peers.clear();
		} else {
			peers = {rank};
		}
		ginConfig.peerArray = peers.empty() ? nullptr : peers.data();
		ginConfig.peerArrayCount = (int)peers.size();
		OFINCCLCHECK(extGin->createContext(collComm, &ginConfig, &proxyCtx, &devHandle));
		auto *dev_h = reinterpret_cast<nccl_ofi_gin_gdaki_dev_handle *>(devHandle->handle);
		CUDACHECK(cudaMemset(dst_gpu, 0, BUF_SIZE));
		MPI_Barrier(MPI_COMM_WORLD);

		uint16_t data_qpn[4][3] = {};
		uint32_t rail_id[4] = {};
		if (rank == 0 || rank == 2) {
			/* Data endpoint rows of ranks 0 to 2 in target slots 0 to 2
			 * (data EP, signal 0, signal 1). Rank 0 lists ranks 0 and 1;
			 * rank 2 lists no rank. Only rank 0 has signal 1. */
			const int nslots = 3;
			const size_t table_len = (size_t)nslots * nranks;
			for (int context = 0; context < ginConfig.nContexts; context++) {
				nccl_ofi_gin_gdaki_dev_handle h = {};
				CUDACHECK(cudaMemcpy(&h, dev_h + context, sizeof(h),
						     cudaMemcpyDeviceToHost));
				std::vector<uint16_t> ah(table_len), qpn(table_len);
				std::vector<uint32_t> qkey(table_len);
				CUDACHECK(cudaMemcpy(ah.data(), h.data.target_address_handles,
						     table_len * sizeof(uint16_t),
						     cudaMemcpyDeviceToHost));
				CUDACHECK(cudaMemcpy(qpn.data(), h.data.target_remote_qpns,
						     table_len * sizeof(uint16_t),
						     cudaMemcpyDeviceToHost));
				CUDACHECK(cudaMemcpy(qkey.data(), h.data.target_qkey,
						     table_len * sizeof(uint32_t),
						     cudaMemcpyDeviceToHost));
				rail_id[context] = h.rail_id;
				for (int slot = 0; slot < nslots; slot++) {
					for (int p = 0; p < 3; p++) {
						const size_t i = (size_t)slot * nranks + p;
						const bool listed = (rank == 0 && p < 2) &&
							(slot < 2 || p == 0);
						const bool ok = listed
							? (ah[i] != NCCL_OFI_GDAKI_INVALID_AH &&
							   qpn[i] != 0)
							: (ah[i] == NCCL_OFI_GDAKI_INVALID_AH &&
							   qpn[i] == 0 && qkey[i] == 0);
						NCCL_OFI_INFO(
							NCCL_NET,
							"R%d: context %d slot %d peer R%d "
							"ah=0x%x qpn=%u qkey=%u (%s)",
							rank, context, slot, p, ah[i], qpn[i],
							qkey[i], ok ? "PASS" : "FAIL");
						if (!ok) local_pass = 0;
					}
				}
				for (int p = 0; p < 3; p++) data_qpn[context][p] = qpn[p];
			}
		}

		if (rank == 0) {
			/* Each context opens its own data endpoint, so a listed peer's
			 * QPN differs between contexts. A QPN is unique only on one NIC,
			 * so compare contexts on the same rail. */
			for (int p = 0; p < 2; p++) {
				for (int c1 = 0; c1 < ginConfig.nContexts; c1++) {
					for (int c2 = c1 + 1; c2 < ginConfig.nContexts; c2++) {
						if (rail_id[c1] != rail_id[c2]) continue;
						const bool ok = data_qpn[c1][p] != data_qpn[c2][p];
						NCCL_OFI_INFO(NCCL_NET,
							      "R0: peer R%d contexts %d and %d "
							      "qpn=%u and %u (%s)",
							      p, c1, c2, data_qpn[c1][p],
							      data_qpn[c2][p],
							      ok ? "PASS" : "FAIL");
						if (!ok) local_pass = 0;
					}
				}
			}
		}

		if (rank == 0) {
			uint8_t *d_status = nullptr, *d_byte = nullptr;
			uint32_t *d_done = nullptr;
			CUDACHECK(cudaMalloc(&d_status, 3));
			CUDACHECK(cudaMalloc(&d_byte, 3));
			CUDACHECK(cudaMalloc(&d_done, sizeof(uint32_t)));
			for (int context = 0; context < ginConfig.nContexts; context++) {
				nccl_ofi_gin_gdaki_dev_handle h = {};
				CUDACHECK(cudaMemcpy(&h, dev_h + context, sizeof(h),
						     cudaMemcpyDeviceToHost));

				nccl_ofi_gin_gdaki_mr_handle *src_rail_ptr = nullptr;
				nccl_ofi_gin_gdaki_mr_handle *dst_rail_ptr = nullptr;
				auto **src_rails = static_cast<nccl_ofi_gin_gdaki_mr_handle **>(
					src_ginhandle);
				auto **dst_rails = static_cast<nccl_ofi_gin_gdaki_mr_handle **>(
					dst_ginhandle);
				CUDACHECK(cudaMemcpy(&src_rail_ptr, src_rails + h.rail_id,
						     sizeof(src_rail_ptr), cudaMemcpyDeviceToHost));
				CUDACHECK(cudaMemcpy(&dst_rail_ptr, dst_rails + h.rail_id,
						     sizeof(dst_rail_ptr), cudaMemcpyDeviceToHost));
				std::vector<uint8_t> context_src_mr(mr_handle_bytes);
				std::vector<uint8_t> context_dst_mr(mr_handle_bytes);
				CUDACHECK(cudaMemcpy(context_src_mr.data(), src_rail_ptr,
						     mr_handle_bytes, cudaMemcpyDeviceToHost));
				CUDACHECK(cudaMemcpy(context_dst_mr.data(), dst_rail_ptr,
						     mr_handle_bytes, cudaMemcpyDeviceToHost));
				auto *context_src =
					reinterpret_cast<nccl_ofi_gin_gdaki_mr_handle *>(
						context_src_mr.data());
				auto *context_dst =
					reinterpret_cast<nccl_ofi_gin_gdaki_mr_handle *>(
						context_dst_mr.data());

				for (int tgt = 1; tgt <= 2; tgt++) {
					gin_put_gpu_kernel<<<1, 1>>>(
						dev_h + context, tgt, all_dst_addrs[tgt],
						context_dst->peers[tgt].rkey,
						(uint64_t)src_gpu, context_src->lkey,
						(uint32_t)BUF_SIZE, /*max_iters=*/100000000,
						d_status, d_byte + 1, d_byte + 2, d_done);
					CUDACHECK(cudaDeviceSynchronize());
					uint8_t status = 0;
					uint32_t done = 0;
					CUDACHECK(cudaMemcpy(&status, d_status, 1,
							     cudaMemcpyDeviceToHost));
					CUDACHECK(cudaMemcpy(&done, d_done, sizeof(done),
							     cudaMemcpyDeviceToHost));
					const uint8_t want = (tgt == 1)
						? EFA_IO_COMP_STATUS_OK
						: EFA_IO_COMP_STATUS_LOCAL_ERROR_INVALID_AH;
					NCCL_OFI_INFO(
						NCCL_NET,
						"R0: context %d write to R%d done=%u status=%u",
						context, tgt, done, status);
					if (!done || status != want) {
						NCCL_OFI_WARN(
							"R0: context %d write to R%d: "
							"want status %u",
							context, tgt, want);
						local_pass = 0;
					}
				}
			}
			CUDACHECK(cudaFree(d_status));
			CUDACHECK(cudaFree(d_byte));
			CUDACHECK(cudaFree(d_done));
		}

		MPI_Barrier(MPI_COMM_WORLD);
		if (rank == 1 || rank == 2) {
			/* Rank 1 is listed and gets the data; rank 2 is not and gets none. */
			const uint8_t want = (rank == 1) ? PATTERN : 0;
			std::vector<uint8_t> verify(BUF_SIZE);
			CUDACHECK(cudaMemcpy(verify.data(), dst_gpu, BUF_SIZE,
					     cudaMemcpyDeviceToHost));
			for (size_t i = 0; i < BUF_SIZE; i++) {
				if (verify[i] != want) {
					NCCL_OFI_WARN("R%d: peerArray byte %zu: 0x%02x != 0x%02x",
						      rank, i, verify[i], want);
					local_pass = 0;
					break;
				}
			}
		}
	}

	OFINCCLCHECK(extGin->deregMrSym(collComm, src_mhandle));
	OFINCCLCHECK(extGin->deregMrSym(collComm, dst_mhandle));
	CUDACHECK(cudaFree(src_gpu));
	CUDACHECK(cudaFree(dst_gpu));

	OFINCCLCHECK(extGin->destroyContext(proxyCtx));
	OFINCCLCHECK(extGin->closeColl(collComm));
	OFINCCLCHECK(extGin->closeListen(listenComm));
	OFINCCLCHECK(extGin->finalize(ginCtx));
	OFINCCLCHECK(extNet->finalize(netCtx));
	dlclose(net_plugin_handle);

	int global_pass = 0;
	MPI_Allreduce(&local_pass, &global_pass, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

	MPI_Barrier(MPI_COMM_WORLD);
	MPI_Finalize();
	NCCL_OFI_INFO(
		NCCL_NET, "Rank %d: test completed (%s)", rank, global_pass ? "PASS" : "FAIL");
	return global_pass ? ncclSuccess : ncclSystemError;
}
