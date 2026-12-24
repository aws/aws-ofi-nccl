/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

/*
 * Overlapping iflush test.
 *
 * NCCL's GIN proxy issues flushes without waiting for earlier ones to
 * complete, so several iflushes may be outstanding on one endpoint, from the
 * same or different collComms. Each iflush must keep its own completion
 * state: a later iflush must not hide or satisfy an earlier one's
 * completion. Every rank runs the flush cases on its own endpoint:
 *
 * - same-comm overlap: issue F1, let its reads land, issue F2 on the same
 *   comm, then test(F1) once. F1 must be done.
 * - cross-comm overlap: same, with F2 on a second collComm. With the default
 *   NCCL_GIN_PROXY_NTHREADS=1, both comms share one endpoint.
 * - many outstanding: issue MANY_FLUSHES flushes without testing them, then
 *   drive all of them to completion.
 * - data: iget from a peer and iflush per round, several flushes
 *   outstanding, then verify each round's bytes once its flush is done.
 */

#include "config.h"

#include "functional_test.h"

#include <assert.h>
#include <chrono>
#include <deque>
#include <vector>

/* Long enough for a flush's loopback reads to land */
static constexpr auto SETTLE_TIME = std::chrono::milliseconds(200);
static constexpr auto FLUSH_TIMEOUT = std::chrono::seconds(30);
static constexpr int CONTROL_ITERS = 5;
static constexpr int OVERLAP_ITERS = 20;
/* More than the 64 slot blocks the flush freelist starts with */
static constexpr int MANY_FLUSHES = 256;
static constexpr int DATA_ROUNDS = 8;

struct proc_handle {
	char handle[NCCL_NET_HANDLE_MAXSIZE];
};

struct test_comm {
	void *listenComm = nullptr;
	void *collComm = nullptr;
	void *rmaCtx = nullptr;
	/* The plugin keeps this pointer and polls it in later collectives */
	volatile uint32_t abortFlag = 0;
};

[[noreturn]] static void abort_test()
{
	/* A plain return can hang the other ranks in a barrier */
	fflush(stdout);
	MPI_Abort(MPI_COMM_WORLD, ncclSystemError);
	abort();
}

static ncclResult_t connect_comm(test_nccl_rma_t *extRma, void *context, int dev, int rank,
				 int nranks, test_comm *comm)
{
	std::vector<proc_handle> handles(nranks);
	std::vector<void *> handles_ptrs(nranks);

	OFINCCLCHECK(extRma->listen(context, dev, handles[rank].handle, &comm->listenComm));
	assert(comm->listenComm != nullptr);

	MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, handles.data(), NCCL_NET_HANDLE_MAXSIZE,
		      MPI_CHAR, MPI_COMM_WORLD);
	for (int i = 0; i < nranks; ++i) {
		handles_ptrs[i] = &(handles[i]);
	}

	OFINCCLCHECK(extRma->connect(context, handles_ptrs.data(), nranks, rank, comm->listenComm,
				     &comm->collComm, &comm->abortFlag));
	assert(comm->collComm != nullptr);

	/* All ranks are peers */
	std::vector<int> peers(nranks);
	for (int i = 0; i < nranks; ++i) {
		peers[i] = i;
	}
	test_nccl_rma_config_t rmaConfig = {};
	rmaConfig.nContexts = 1;
	rmaConfig.trafficClass = -1;
	rmaConfig.peerArray = peers.data();
	rmaConfig.peerArrayCount = nranks;
	OFINCCLCHECK(extRma->createContext(comm->collComm, &rmaConfig, &comm->rmaCtx));
	assert(comm->rmaCtx != nullptr);

	return ncclSuccess;
}

static ncclResult_t close_comm(test_nccl_rma_t *extRma, test_comm *comm)
{
	OFINCCLCHECK(extRma->destroyContext(comm->rmaCtx));
	comm->rmaCtx = nullptr;
	OFINCCLCHECK(extRma->closeColl(comm->collComm));
	comm->collComm = nullptr;
	OFINCCLCHECK(extRma->closeListen(comm->listenComm));
	comm->listenComm = nullptr;
	return ncclSuccess;
}

/* Drive progress for duration, so that posted operations land */
static ncclResult_t progress_for(test_nccl_rma_t *extRma, void *rmaCtx,
				 std::chrono::milliseconds duration)
{
	const auto end = std::chrono::steady_clock::now() + duration;
	while (std::chrono::steady_clock::now() < end) {
		OFINCCLCHECK(extRma->rmaProgress(rmaCtx));
	}
	return ncclSuccess;
}

/* Poll request until done; fails after FLUSH_TIMEOUT */
static ncclResult_t wait_done(test_nccl_rma_t *extRma, test_comm *comm, void *request)
{
	const auto end = std::chrono::steady_clock::now() + FLUSH_TIMEOUT;
	int done = 0;
	while (true) {
		OFINCCLCHECK(extRma->test(comm->collComm, request, &done));
		if (done) {
			return ncclSuccess;
		}
		if (std::chrono::steady_clock::now() > end) {
			NCCL_OFI_WARN("Request %p did not complete within %ld s", request,
				      (long)FLUSH_TIMEOUT.count());
			return ncclSystemError;
		}
		OFINCCLCHECK(extRma->rmaProgress(comm->rmaCtx));
	}
}

static ncclResult_t progress_barrier(test_nccl_rma_t *extRma, test_comm *comm1,
				     test_comm *comm2)
{
	MPI_Request barrier_req;
	MPI_Ibarrier(MPI_COMM_WORLD, &barrier_req);
	int barrier_done = 0;
	while (!barrier_done) {
		OFINCCLCHECK(extRma->rmaProgress(comm1->rmaCtx));
		OFINCCLCHECK(extRma->rmaProgress(comm2->rmaCtx));
		MPI_Test(&barrier_req, &barrier_done, MPI_STATUS_IGNORE);
	}
	return ncclSuccess;
}

/*
 * A solo flush must be done at its first test() after SETTLE_TIME. Validates
 * the assumption the overlap cases rely on.
 */
static ncclResult_t run_control(test_nccl_rma_t *extRma, test_comm *comm, int *not_done)
{
	*not_done = 0;
	for (int i = 0; i < CONTROL_ITERS; ++i) {
		void *f1 = nullptr;
		OFINCCLCHECK(extRma->iflush(comm->rmaCtx, 0, nullptr, 0, &f1));
		assert(f1 != nullptr);
		OFINCCLCHECK(progress_for(extRma, comm->rmaCtx, SETTLE_TIME));

		int done = 0;
		OFINCCLCHECK(extRma->test(comm->collComm, f1, &done));
		if (!done) {
			(*not_done)++;
			OFINCCLCHECK(wait_done(extRma, comm, f1));
		}
	}
	return ncclSuccess;
}

/*
 * F1 on comm1 lands, then F2 is issued on comm2 before F1 is tested. F1 must
 * still be done at its first test(), independent of F2's reads.
 */
static ncclResult_t run_overlap(test_nccl_rma_t *extRma, test_comm *comm1, test_comm *comm2,
				int *not_done)
{
	*not_done = 0;
	for (int i = 0; i < OVERLAP_ITERS; ++i) {
		void *f1 = nullptr;
		void *f2 = nullptr;
		OFINCCLCHECK(extRma->iflush(comm1->rmaCtx, 0, nullptr, 0, &f1));
		assert(f1 != nullptr);
		OFINCCLCHECK(progress_for(extRma, comm1->rmaCtx, SETTLE_TIME));

		OFINCCLCHECK(extRma->iflush(comm2->rmaCtx, 0, nullptr, 0, &f2));
		assert(f2 != nullptr);

		int done = 0;
		OFINCCLCHECK(extRma->test(comm1->collComm, f1, &done));
		if (!done) {
			(*not_done)++;
			OFINCCLCHECK(wait_done(extRma, comm1, f1));
		}
		OFINCCLCHECK(wait_done(extRma, comm2, f2));
	}
	return ncclSuccess;
}

/* Many flushes outstanding at once, spread over both comms */
static ncclResult_t run_many(test_nccl_rma_t *extRma, test_comm *comm1, test_comm *comm2)
{
	std::vector<void *> flushes(MANY_FLUSHES, nullptr);
	for (int i = 0; i < MANY_FLUSHES; ++i) {
		test_comm *comm = (i % 2 == 0) ? comm1 : comm2;
		OFINCCLCHECK(extRma->iflush(comm->rmaCtx, 0, nullptr, 0, &flushes[i]));
		assert(flushes[i] != nullptr);
	}
	for (int i = 0; i < MANY_FLUSHES; ++i) {
		test_comm *comm = (i % 2 == 0) ? comm1 : comm2;
		OFINCCLCHECK(wait_done(extRma, comm, flushes[i]));
	}
	return ncclSuccess;
}

static ncclResult_t verify_region(int rank, int round, const uint8_t *buff, size_t size,
				  int expected)
{
	std::vector<uint8_t> host(size);
	CUDACHECK(cudaMemcpy(host.data(), buff, size, cudaMemcpyDefault));
	for (size_t i = 0; i < size; ++i) {
		if (host[i] != expected) {
			NCCL_OFI_WARN("Rank %d, round %d, index %zu: expected %d but got %hhu",
				      rank, round, i, expected, host[i]);
			return ncclSystemError;
		}
	}
	return ncclSuccess;
}

/*
 * Per round: iget region k from the peer, wait for it, then iflush without
 * testing. Once all rounds are issued, wait for each flush in order and
 * verify its region.
 */
static ncclResult_t run_data(test_nccl_rma_t *extRma, test_comm *comm, int rank, int nranks,
			     int buffer_type)
{
	constexpr uint64_t mrFlags = 0;
	const size_t region_size = SEND_SIZE;
	const size_t buff_size = region_size * DATA_ROUNDS;
	const uint32_t peer = static_cast<uint32_t>((rank + 1) % nranks);
	auto region_val = [](int round) { return 100 + round; };

	void *src_buff = nullptr;
	void *dst_buff = nullptr;
	void *src_mhandle = nullptr;
	void *dst_mhandle = nullptr;
	OFINCCLCHECK(allocate_buff(&src_buff, buff_size, buffer_type));
	OFINCCLCHECK(allocate_buff(&dst_buff, buff_size, buffer_type));
	for (int k = 0; k < DATA_ROUNDS; ++k) {
		OFINCCLCHECK(initialize_buff(static_cast<uint8_t *>(src_buff) + k * region_size,
					     region_size, buffer_type, region_val(k)));
	}
	OFINCCLCHECK(initialize_buff(dst_buff, buff_size, buffer_type, 0));
	OFINCCLCHECK(extRma->regMrSym(comm->collComm, src_buff, buff_size, buffer_type, mrFlags,
				      &src_mhandle));
	OFINCCLCHECK(extRma->regMrSym(comm->collComm, dst_buff, buff_size, buffer_type, mrFlags,
				      &dst_mhandle));
	MPI_Barrier(MPI_COMM_WORLD);

	std::deque<void *> flushes;
	for (int k = 0; k < DATA_ROUNDS; ++k) {
		const uint64_t off = k * region_size;
		void *get_req = nullptr;
		OFINCCLCHECK(extRma->iget(comm->rmaCtx, 0, off, src_mhandle, region_size, off,
					  dst_mhandle, peer, 0, &get_req));
		assert(get_req != nullptr);
		OFINCCLCHECK(wait_done(extRma, comm, get_req));

		void *flush_req = nullptr;
		OFINCCLCHECK(extRma->iflush(comm->rmaCtx, 0, dst_mhandle, peer, &flush_req));
		assert(flush_req != nullptr);
		flushes.push_back(flush_req);
	}
	for (int k = 0; k < DATA_ROUNDS; ++k) {
		OFINCCLCHECK(wait_done(extRma, comm, flushes.front()));
		flushes.pop_front();
		const auto *region = static_cast<uint8_t *>(dst_buff) + k * region_size;
		OFINCCLCHECK(verify_region(rank, k, region, region_size, region_val(k)));
	}

	MPI_Barrier(MPI_COMM_WORLD);
	OFINCCLCHECK(extRma->deregMrSym(comm->collComm, dst_mhandle));
	OFINCCLCHECK(extRma->deregMrSym(comm->collComm, src_mhandle));
	OFINCCLCHECK(deallocate_buffer(dst_buff, buffer_type));
	OFINCCLCHECK(deallocate_buffer(src_buff, buffer_type));
	return ncclSuccess;
}

int main(int argc, char *argv[])
{
	ncclResult_t res = ncclSuccess;
	int rank, nranks, proc_name_len, local_rank = 0;
	int ndev, dev;

	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &nranks);

	if (nranks < 2) {
		NCCL_OFI_WARN("Expected at least two ranks but got %d. "
			      "The gin_iflush_overlap test should be run with at least two ranks.",
			      nranks);
		res = ncclInvalidArgument;
		return res;
	}

	/* All processors IDs, used to find out the local rank */
	std::vector<char> all_proc_name(nranks * MPI_MAX_PROCESSOR_NAME);
	MPI_Get_processor_name(&all_proc_name[PROC_NAME_IDX(rank)], &proc_name_len);
	MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, all_proc_name.data(),
		      MPI_MAX_PROCESSOR_NAME, MPI_BYTE, MPI_COMM_WORLD);
	for (int i = 0; i < rank; i++) {
		if (!strcmp(&all_proc_name[PROC_NAME_IDX(rank)],
			    &all_proc_name[PROC_NAME_IDX(i)])) {
			++local_rank;
		}
	}

	/* The plugin's flush source buffer is in GPU memory */
	CUDACHECK(cudaSetDevice(local_rank));

	set_system_page_size();
	auto *net_plugin_handle = load_netPlugin();
	auto *extNet = get_netPlugin_symbol(net_plugin_handle);
	auto *extRma = get_rmaPlugin_symbol(net_plugin_handle);
	if (extNet == nullptr || extRma == nullptr) {
		res = ncclInternalError;
		return res;
	}

	/* GIN requires the net plugin to be initialized first, as in NCCL */
	void *netCtx = nullptr;
	ncclNetCommConfig_v11_t netConfig = {};
	OFINCCLCHECK(extNet->init(&netCtx, 0, &netConfig, &functional_test_logger, nullptr));

	void *context = nullptr;
	OFINCCLCHECK(extRma->init(&context, 0, &functional_test_logger));
	OFINCCLCHECK(extRma->devices(&ndev));
	dev = local_rank % ndev;

	ncclNetProperties_v12_t props = {};
	OFINCCLCHECK(extRma->getProperties(dev, &props));
	if (!is_gdr_supported_nic(props.ptrSupport)) {
		/* We aren't currently interested in the non-GDR use case for GIN */
		NCCL_OFI_WARN("Network does not support communication using CUDA buffers. Dev: %d",
			      dev);
		return 1;
	}
	const int buffer_type = NCCL_PTR_CUDA;

	NCCL_OFI_INFO(NCCL_NET, "Rank %d uses device %d on %s", rank, dev,
		      &all_proc_name[PROC_NAME_IDX(rank)]);

	/* Two collComms from the same context share one endpoint */
	test_comm comm1, comm2;
	OFINCCLCHECK(connect_comm(extRma, context, dev, rank, nranks, &comm1));
	OFINCCLCHECK(connect_comm(extRma, context, dev, rank, nranks, &comm2));

	int control_not_done = 0;
	OFINCCLCHECK(run_control(extRma, &comm1, &control_not_done));
	NCCL_OFI_INFO(NCCL_NET, "Rank %d control: %d/%d solo flushes not done at first test",
		      rank, control_not_done, CONTROL_ITERS);
	if (control_not_done > 0) {
		NCCL_OFI_WARN("Rank %d: solo flushes did not land within %ld ms; the overlap "
			      "cases cannot be checked",
			      rank, (long)SETTLE_TIME.count());
		abort_test();
	}

	int same_not_done = 0;
	int cross_not_done = 0;
	OFINCCLCHECK(run_overlap(extRma, &comm1, &comm1, &same_not_done));
	OFINCCLCHECK(run_overlap(extRma, &comm1, &comm2, &cross_not_done));
	NCCL_OFI_INFO(NCCL_NET, "Rank %d same-comm overlap: %d/%d first flushes not done", rank,
		      same_not_done, OVERLAP_ITERS);
	NCCL_OFI_INFO(NCCL_NET, "Rank %d cross-comm overlap: %d/%d first flushes not done", rank,
		      cross_not_done, OVERLAP_ITERS);
	if (same_not_done > 0 || cross_not_done > 0) {
		NCCL_OFI_WARN("Rank %d: a second iflush hid an earlier flush's completion", rank);
		abort_test();
	}

	OFINCCLCHECK(run_many(extRma, &comm1, &comm2));
	NCCL_OFI_INFO(NCCL_NET, "Rank %d many outstanding: %d flushes completed", rank,
		      MANY_FLUSHES);

	OFINCCLCHECK(progress_barrier(extRma, &comm1, &comm2));

	OFINCCLCHECK(run_data(extRma, &comm1, rank, nranks, buffer_type));
	NCCL_OFI_INFO(NCCL_NET, "Rank %d data: %d iget+iflush rounds verified", rank,
		      DATA_ROUNDS);

	/* Let outstanding flush reads complete before closing */
	OFINCCLCHECK(progress_barrier(extRma, &comm1, &comm2));

	OFINCCLCHECK(close_comm(extRma, &comm2));
	OFINCCLCHECK(close_comm(extRma, &comm1));

	OFINCCLCHECK(extRma->finalize(context));
	OFINCCLCHECK(extNet->finalize(netCtx));

	dlclose(net_plugin_handle);

	MPI_Barrier(MPI_COMM_WORLD);
	MPI_Finalize();

	NCCL_OFI_INFO(NCCL_NET, "Test completed successfully for rank %d", rank);

	return res;
}
