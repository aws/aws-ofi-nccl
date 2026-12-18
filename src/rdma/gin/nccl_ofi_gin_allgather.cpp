/*
 * Copyright (c) 2026      Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include "rdma/gin/nccl_ofi_gin_allgather.h"

#include <cstring>

#include "nccl_ofi_api.h"

void nccl_ofi_gin_ring_comm_closer::operator()(nccl_net_ofi_send_comm *comm) const
{
	if (comm->close() != 0) {
		NCCL_OFI_WARN("Failed to close transport send comm");
	}
}

void nccl_ofi_gin_ring_comm_closer::operator()(nccl_net_ofi_recv_comm *comm) const
{
	if (comm->close() != 0) {
		NCCL_OFI_WARN("Failed to close transport recv comm");
	}
}

void nccl_ofi_gin_allgather_comm::mr_deregistrar::operator()(nccl_net_ofi_mr_handle_t *mhandle) const
{
	if (OFI_UNLIKELY(nccl_net_ofi_deregMr(comm, mhandle) != ncclSuccess)) {
		NCCL_OFI_WARN("bootstrap allgather dereg failed");
	}
}

int nccl_ofi_gin_allgather_comm::register_buffers()
{
	nccl_net_ofi_mr_handle_t *mhandle = nullptr;
	ncclResult_t nret = ncclSuccess;

	if (smhandle == nullptr) {
		nret = nccl_net_ofi_regMrDmaBuf(s_comm.get(), send_buffer.data(),
						buffer_size, NCCL_PTR_HOST, 0, -1,
						reinterpret_cast<void **>(&mhandle));
		if (OFI_UNLIKELY(nret != ncclSuccess)) {
			NCCL_OFI_WARN("bootstrap allgather send reg failed");
			return -EIO;
		}
		smhandle.reset(mhandle);
	}

	if (rmhandle == nullptr) {
		nret = nccl_net_ofi_regMrDmaBuf(r_comm.get(), recv_buffer.data(),
						buffer_size, NCCL_PTR_HOST, 0, -1,
						reinterpret_cast<void **>(&mhandle));
		if (OFI_UNLIKELY(nret != ncclSuccess)) {
			NCCL_OFI_WARN("bootstrap allgather recv reg failed");
			return -EIO;
		}
		rmhandle.reset(mhandle);
	}

	return 0;
}

int nccl_ofi_gin_allgather_comm::all_gather(void *data, size_t size)
{
	nccl_net_ofi_req *rreq = nullptr, *sreq = nullptr;
	int srank, rrank;
	int done, req_size, tag;
	void *buf = NULL;
	int ret = 0;

	if (OFI_UNLIKELY(size > buffer_size)) {
		NCCL_OFI_WARN("bootstrap allgather record of %zu bytes exceeds %zu-byte buffer",
			      size, buffer_size);
		return -E2BIG;
	}

	ret = register_buffers();
	if (OFI_UNLIKELY(ret != 0)) {
		return ret;
	}
	nccl_net_ofi_mr_handle_t *recv_mhandle = rmhandle.get();

	memcpy(send_buffer.data(), static_cast<char *>(data) + rank * size, size);

	/**
	 * The allgather is performed using a ring, using the net plugin's
	 * send/recv functions. The registered staging buffers remain with the
	 * communicator; each received record is copied to the caller's buffer and
	 * then forwarded from the send staging buffer.
	 *
	 * Both wait loops below poll the communicator's abort token. A peer that
	 * dies or is aborted never completes its leg of the ring, so without the
	 * check these loops spin forever.
	 */
	srank = rank;
	for (size_t i = 0; i < nranks - 1; i++) {
		rrank = (srank - 1 + nranks) % nranks;
		tag = 0; /* ignored by plugin */
		while (!rreq || !sreq) {
			if (OFI_UNLIKELY(abort.requested())) {
				NCCL_OFI_WARN("bootstrap allgather aborted while posting (step %zu/%zu)",
					      i, nranks - 1);
				return -ECANCELED;
			}

			if (!rreq) {
				buf = recv_buffer.data();
				ret = r_comm->recv(1, &buf, &size, &tag, &recv_mhandle, &rreq);
				if (OFI_UNLIKELY(ret != 0)) {
					NCCL_OFI_WARN("bootstrap allgather irecv failed");
					return ret;
				}
			}

			if (!sreq) {
				ret = s_comm->send(send_buffer.data(), size, tag,
						   smhandle.get(), &sreq);
				if (OFI_UNLIKELY(ret != 0)) {
					NCCL_OFI_WARN("bootstrap allgather isend failed");
					return ret;
				}
			}
		}

		while (rreq || sreq) {
			if (OFI_UNLIKELY(abort.requested())) {
				NCCL_OFI_WARN("bootstrap allgather aborted while waiting (step %zu/%zu)",
					      i, nranks - 1);
				return -ECANCELED;
			}

			done = 0;
			req_size = 0;
			if (rreq) {
				ret = rreq->test(&done, &req_size);
				if (OFI_UNLIKELY(ret != 0)) {
					NCCL_OFI_WARN("bootstrap allgather test failed");
					return ret;
				}
				if (done) {
					done = 0;
					rreq = NULL;
				}
			}
			if (sreq) {
				ret = sreq->test(&done, &req_size);
				if (OFI_UNLIKELY(ret != 0)) {
					NCCL_OFI_WARN("bootstrap allgather test failed");
					return ret;
				}
				if (done) {
					done = 0;
					sreq = NULL;
				}
			}
		}

		memcpy(static_cast<char *>(data) + rrank * size, recv_buffer.data(), size);
		memcpy(send_buffer.data(), recv_buffer.data(), size);
		srank = rrank;
	}

	return ret;
}
