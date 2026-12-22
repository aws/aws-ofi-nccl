/*
 * Copyright (c) 2026      Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef NCCL_OFI_RDMA_GIN_ALLGATHER_H
#define NCCL_OFI_RDMA_GIN_ALLGATHER_H

#include <memory>
#include <vector>

#include "nccl_ofi.h"
#include "nccl_ofi_gin_base.h"

/**
 * Closes a bootstrap ring comm. The two halves of the ring are owned through
 * this from the moment connect() establishes them, so a setup failure at any
 * point releases them exactly once.
 */
struct nccl_ofi_gin_ring_comm_closer {
	void operator()(nccl_net_ofi_send_comm *comm) const;
	void operator()(nccl_net_ofi_recv_comm *comm) const;
};

using nccl_ofi_gin_ring_send_comm =
	std::unique_ptr<nccl_net_ofi_send_comm, nccl_ofi_gin_ring_comm_closer>;
using nccl_ofi_gin_ring_recv_comm =
	std::unique_ptr<nccl_net_ofi_recv_comm, nccl_ofi_gin_ring_comm_closer>;

/**
 * Communicator to perform a ring-based allgather.
 */
class nccl_ofi_gin_allgather_comm {
private:
	/* Deregisters one of the staging-buffer registrations when the allgather
	 * comm is destroyed. deregMr() needs the comm the buffer was registered on
	 * as well as the handle, and a unique_ptr deleter only receives the handle,
	 * so it carries the comm. The handles are declared after the buffers and
	 * transport comms, so each is deregistered before its buffer and comm are
	 * destroyed. */
	struct mr_deregistrar {
		void *comm;
		void operator()(nccl_net_ofi_mr_handle_t *mhandle) const;
	};

	using mr_ptr = std::unique_ptr<nccl_net_ofi_mr_handle_t, mr_deregistrar>;

	/* Setup records are capped at one MiB per rank, enough for more than
	 * 18,000 MAX_EP_ADDR endpoint addresses. */
	static constexpr size_t buffer_size = 1024 * 1024;

	nccl_ofi_gin_ring_send_comm s_comm;
	nccl_ofi_gin_ring_recv_comm r_comm;
	std::vector<uint8_t> send_buffer;
	std::vector<uint8_t> recv_buffer;
	mr_ptr smhandle;
	mr_ptr rmhandle;
	size_t rank;
	size_t nranks;
	nccl_ofi_gin_abort_token abort;

	int register_buffers();

public:
	nccl_ofi_gin_allgather_comm(nccl_ofi_gin_ring_send_comm s_comm_arg,
				    nccl_ofi_gin_ring_recv_comm r_comm_arg, size_t rank_arg,
				    size_t nranks_arg, nccl_ofi_gin_abort_token abort_arg = {})
	    : s_comm(std::move(s_comm_arg)), r_comm(std::move(r_comm_arg)),
	      send_buffer(buffer_size), recv_buffer(buffer_size),
	      smhandle(nullptr, mr_deregistrar{s_comm.get()}),
	      rmhandle(nullptr, mr_deregistrar{r_comm.get()}), rank(rank_arg),
	      nranks(nranks_arg), abort(abort_arg)
	{
	}

	/**
	 * Perform the all_gather operation
	 *
	 * @param data: a buffer of size (size * nranks) bytes
	 * @param size: the size of each data element in bytes
	 *
	 * size must not exceed 1 MiB; a larger record returns -E2BIG. Not
	 * thread-safe: callers must serialize all_gather() on a comm, which NCCL
	 * does per communicator.
	 *
	 * @return: 0 on success, -ECANCELED if the communicator aborted while
	 *          waiting, -errno on failure
	 */
	int all_gather(void *data, size_t size);

	nccl_ofi_gin_abort_token get_abort_token() const
	{
		return abort;
	}
};

#endif /* NCCL_OFI_RDMA_GIN_ALLGATHER_H */
