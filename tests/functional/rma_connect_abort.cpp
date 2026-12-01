/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include "functional_test.h"

#include <chrono>
#include <thread>
#include <vector>

struct proc_handle {
	char handle[NCCL_NET_HANDLE_MAXSIZE];
};

class RmaConnectAbortTest : public TestScenario {
public:
	explicit RmaConnectAbortTest(test_nccl_rma_t *rma)
		: TestScenario("RMA Connect Abort Test"), ext_rma(rma)
	{
	}

	void setup(ThreadContext& ctx) override
	{
		int nranks = 0;
		MPITHROW(MPI_Comm_rank(ctx.thread_comm, &ctx.rank));
		MPITHROW(MPI_Comm_size(ctx.thread_comm, &nranks));
		if (nranks != 2) {
			throw std::runtime_error("RMA connect abort test requires two ranks");
		}

		if (ext_rma == nullptr) {
			throw std::runtime_error("Could not find RMA plugin symbol");
		}
		OFINCCLTHROW(ext_rma->init(&rma_context, 0, &functional_test_logger));

		int ndev = 0;
		OFINCCLTHROW(ext_rma->devices(&ndev));
		if (ndev <= 0) {
			throw std::runtime_error("No RMA-capable devices found");
		}
		int dev = local_rank % ndev;

		handles.resize(nranks);
		handles_ptrs.resize(nranks);
		OFINCCLTHROW(ext_rma->listen(rma_context, dev, handles[ctx.rank].handle,
					    &listen_comm));

		MPITHROW(MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, handles.data(),
				       NCCL_NET_HANDLE_MAXSIZE, MPI_CHAR, ctx.thread_comm));
		for (int i = 0; i < nranks; ++i) {
			handles_ptrs[i] = &handles[i];
		}
	}

	void run(ThreadContext& ctx) override
	{
		int failed = 0;
		if (ctx.rank == 0) {
			volatile uint32_t abort_flag = 0;
			std::thread abort_thread([&abort_flag]() {
				std::this_thread::sleep_for(std::chrono::seconds(1));
				__atomic_store_n(&abort_flag, uint32_t(1), __ATOMIC_RELEASE);
			});

			auto start = std::chrono::steady_clock::now();
			ncclResult_t connect_result = ext_rma->connect(
				rma_context, handles_ptrs.data(), static_cast<int>(handles_ptrs.size()),
				ctx.rank, listen_comm, &coll_comm, &abort_flag);
			auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
				std::chrono::steady_clock::now() - start);
			abort_thread.join();

			if (connect_result == ncclSuccess) {
				NCCL_OFI_WARN("RMA connect unexpectedly succeeded after abort");
				failed = 1;
			}
			if (coll_comm != nullptr) {
				NCCL_OFI_WARN("RMA connect returned a collComm after abort");
				failed = 1;
			}
			NCCL_OFI_INFO(NCCL_NET, "RMA connect returned %d after abort in %ld ms",
				      connect_result, elapsed.count());
		}

		int global_failed = 0;
		MPITHROW(MPI_Allreduce(&failed, &global_failed, 1, MPI_INT, MPI_MAX,
				       ctx.thread_comm));
		if (global_failed) {
			throw std::runtime_error("RMA connect abort failed");
		}
	}

	void teardown(ThreadContext& ctx) override
	{
		(void)ctx;
		if (coll_comm != nullptr) {
			OFINCCLTHROW(ext_rma->closeColl(coll_comm));
			coll_comm = nullptr;
		}
		if (listen_comm != nullptr) {
			OFINCCLTHROW(ext_rma->closeListen(listen_comm));
			listen_comm = nullptr;
		}
		if (rma_context != nullptr) {
			OFINCCLTHROW(ext_rma->finalize(rma_context));
			rma_context = nullptr;
		}
	}

private:
	test_nccl_rma_t *ext_rma = nullptr;
	void *rma_context = nullptr;
	void *listen_comm = nullptr;
	void *coll_comm = nullptr;
	std::vector<proc_handle> handles;
	std::vector<void *> handles_ptrs;
};

int main()
{
	TestSuite suite;
	RmaConnectAbortTest test(suite.get_rma_plugin());
	suite.add(&test);
	return suite.run_all();
}
