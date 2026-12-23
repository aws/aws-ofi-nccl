/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

/*
 * Two-rank functional/security coverage for the RDMA CLOSE protocol.
 *
 * Rank 0 and rank 1 establish real plugin communicators. Either rank can also
 * create independent raw-libfabric endpoints which never participated in the
 * plugin connect/accept exchange. Those endpoints inject malformed, forged,
 * wrong-source, and rail/type-confused packets into the plugin's wildcard
 * receive buffers.
 *
 * Modes:
 *   legit      multi-communicator traffic and legitimate CLOSE enabled/disabled
 *   malformed  malformed/source/comm-ID/rail/type drops, repost and throttling
 *   disabled   locally-disabled CLOSE cannot change communicator state
 *   timeout    close-enabled waiter versus disabled peer, bounded error and reinit
 *   bad-connect invalid peer address length leaves no resolvable comm ID
 *   cross-endpoint source collision across endpoint-local AVs
 */

#include "config.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <mpi.h>
#include <rdma/fabric.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <unistd.h>

#if HAVE_CUDA
#include <cuda_runtime.h>
#endif

#include "nccl_ofi_rdma.h"
#include "cm/nccl_ofi_cm_types.h"

extern "C" ncclNet_v11_t ncclNetPlugin_v11;

namespace {

using test_nccl_net_t = ncclNet_v11_t;
using test_nccl_properties_t = ncclNetProperties_v11_t;
using test_nccl_device_handle_t = ncclNetDeviceHandle_v11_t;
using test_nccl_config_t = ncclNetCommConfig_v11_t;

constexpr int TAG_BASE = 100;
constexpr size_t LARGE_SIZE = 1024 * 1024;
constexpr size_t SMALL_SIZE = 4096;
constexpr size_t EAGER_SIZE = 1024;
constexpr int NUM_COMMS = 8;

std::atomic<uint64_t> drop_log_count{0};
std::atomic<bool> count_drop_logs{false};
bool verbose = false;

#define CHECK_TRUE(cond, msg)                                                        \
	do {                                                                           \
		if (!(cond)) {                                                        \
			throw std::runtime_error(std::string(msg) + " at line " +     \
						     std::to_string(__LINE__));              \
		}                                                                    \
	} while (0)

__attribute__((format(printf, 5, 0)))
void test_logger(ncclDebugLogLevel level, unsigned long flags,
		 const char *filefunc, int line, const char *fmt, ...)
{
	(void)flags;
	(void)filefunc;
	(void)line;

	char message[2048];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(message, sizeof(message), fmt, ap);
	va_end(ap);

	if (count_drop_logs.load(std::memory_order_relaxed) &&
	    strstr(message, "Dropped rx packet") != nullptr) {
		drop_log_count.fetch_add(1, std::memory_order_relaxed);
	}

	if (verbose || level == NCCL_LOG_WARN) {
		fprintf(stderr, "[rank log %d] %s\n", level, message);
	}
}

test_nccl_net_t *load_plugin()
{
	/* Use the statically linked plugin rather than dlopen(libnccl-net.so).
	 * The test inspects and progresses internal objects directly, so the
	 * public API and those internals must be the same plugin instance. */
	return &ncclNetPlugin_v11;
}

struct EndpointName {
	uint32_t len;
	uint8_t bytes[MAX_EP_ADDR];
};

static_assert(sizeof(EndpointName) == 60, "unexpected MPI endpoint-name payload");

class RawEndpoint {
public:
	RawEndpoint() = default;
	~RawEndpoint()
	{
		close();
	}

	void init()
	{
		struct fi_info *hints = fi_allocinfo();
		CHECK_TRUE(hints != nullptr, "fi_allocinfo failed");
		hints->caps = FI_MSG;
		hints->mode = FI_CONTEXT | FI_CONTEXT2;
		hints->ep_attr->type = FI_EP_RDM;
		hints->domain_attr->cq_data_size = 4;
		if (getenv("POC_FORCE_EFA_FABRIC") != nullptr) {
			hints->fabric_attr->name = strdup("efa");
		} else {
			hints->fabric_attr->prov_name = strdup("efa");
		}

		int rc = fi_getinfo(FI_VERSION(1, 18), nullptr, nullptr, 0,
				   hints, &info);
		fi_freeinfo(hints);
		CHECK_TRUE(rc == 0, "raw fi_getinfo failed");

		rc = fi_fabric(info->fabric_attr, &fabric, nullptr);
		CHECK_TRUE(rc == 0, "raw fi_fabric failed");
		rc = fi_domain(fabric, info, &domain, nullptr);
		CHECK_TRUE(rc == 0, "raw fi_domain failed");

		struct fi_cq_attr cq_attr = {};
		cq_attr.format = FI_CQ_FORMAT_DATA;
		rc = fi_cq_open(domain, &cq_attr, &cq, nullptr);
		CHECK_TRUE(rc == 0, "raw fi_cq_open failed");

		struct fi_av_attr av_attr = {};
		rc = fi_av_open(domain, &av_attr, &av, nullptr);
		CHECK_TRUE(rc == 0, "raw fi_av_open failed");

		rc = fi_endpoint(domain, info, &ep, nullptr);
		CHECK_TRUE(rc == 0, "raw fi_endpoint failed");
		rc = fi_ep_bind(ep, &av->fid, 0);
		CHECK_TRUE(rc == 0, "raw fi_ep_bind(AV) failed");
		rc = fi_ep_bind(ep, &cq->fid, FI_SEND | FI_RECV);
		CHECK_TRUE(rc == 0, "raw fi_ep_bind(CQ) failed");
		rc = fi_enable(ep);
		CHECK_TRUE(rc == 0, "raw fi_enable failed");

		rc = fi_mr_reg(domain, send_buf.data(), send_buf.size(), FI_SEND,
			      0, 0, 0, &mr, nullptr);
		CHECK_TRUE(rc == 0, "raw fi_mr_reg failed");
		desc = fi_mr_desc(mr);

		size_t name_len = sizeof(local_name.bytes);
		rc = fi_getname(&ep->fid, local_name.bytes, &name_len);
		CHECK_TRUE(rc == 0, "raw fi_getname failed");
		local_name.len = static_cast<uint32_t>(name_len);
		CHECK_TRUE(local_name.len > 0 && local_name.len <= MAX_EP_ADDR,
			   "raw endpoint address length out of range");
	}

	void insert_peer(const EndpointName &name)
	{
		fi_addr_t addr = FI_ADDR_UNSPEC;
		int rc = fi_av_insert(av, name.bytes, 1, &addr, 0, nullptr);
		CHECK_TRUE(rc == 1, "raw fi_av_insert failed");
	}

	fi_addr_t insert_peer_with_addr(const EndpointName &name)
	{
		fi_addr_t addr = FI_ADDR_UNSPEC;
		int rc = fi_av_insert(av, name.bytes, 1, &addr, 0, nullptr);
		CHECK_TRUE(rc == 1, "raw fi_av_insert failed");
		return addr;
	}

	int send_packet(const void *data, size_t len, bool remote_cq_data,
			uint64_t immediate, fi_addr_t dest)
	{
		CHECK_TRUE(len <= send_buf.size(), "raw packet exceeds send buffer");
		if (len != 0) {
			memcpy(send_buf.data(), data, len);
		}

		struct iovec iov = {};
		iov.iov_base = send_buf.data();
		iov.iov_len = len;

		struct fi_msg msg = {};
		msg.msg_iov = &iov;
		msg.desc = &desc;
		msg.iov_count = 1;
		msg.addr = dest;
		msg.data = immediate;
		struct fi_context2 ctx = {};
		msg.context = &ctx;

		uint64_t flags = remote_cq_data ? FI_REMOTE_CQ_DATA : 0;
		int rc = 0;
		int tries = 0;
		for (; tries < 100000; ++tries) {
			rc = static_cast<int>(fi_sendmsg(ep, &msg, flags));
			if (rc == 0) {
				break;
			}
			if (rc != -FI_EAGAIN) {
				return rc;
			}
			drain_cq();
		}
		if (rc != 0) {
			return rc;
		}

		for (tries = 0; tries < 2000000; ++tries) {
			struct fi_cq_data_entry cqe;
			ssize_t n = fi_cq_read(cq, &cqe, 1);
			if (n == 1) {
				return 0;
			}
			if (n != -FI_EAGAIN) {
				struct fi_cq_err_entry err = {};
				fi_cq_readerr(cq, &err, 0);
				fprintf(stderr, "raw CQ error: err=%d prov=%d\n",
					err.err, err.prov_errno);
				return -EIO;
			}
		}
		return -ETIMEDOUT;
	}

	const EndpointName &name() const
	{
		return local_name;
	}

private:
	void drain_cq()
	{
		struct fi_cq_data_entry cqe;
		while (fi_cq_read(cq, &cqe, 1) > 0) {
		}
	}

	void close()
	{
		if (mr != nullptr) {
			fi_close(&mr->fid);
			mr = nullptr;
		}
		if (ep != nullptr) {
			fi_close(&ep->fid);
			ep = nullptr;
		}
		if (av != nullptr) {
			fi_close(&av->fid);
			av = nullptr;
		}
		if (cq != nullptr) {
			fi_close(&cq->fid);
			cq = nullptr;
		}
		if (domain != nullptr) {
			fi_close(&domain->fid);
			domain = nullptr;
		}
		if (fabric != nullptr) {
			fi_close(&fabric->fid);
			fabric = nullptr;
		}
		if (info != nullptr) {
			fi_freeinfo(info);
			info = nullptr;
		}
	}

	struct fi_info *info = nullptr;
	struct fid_fabric *fabric = nullptr;
	struct fid_domain *domain = nullptr;
	struct fid_ep *ep = nullptr;
	struct fid_av *av = nullptr;
	struct fid_cq *cq = nullptr;
	struct fid_mr *mr = nullptr;
	void *desc = nullptr;
	EndpointName local_name = {};
	std::array<uint8_t, 1024> send_buf = {};
};

struct Peer {
	test_nccl_net_t *net = nullptr;
	void *ctx = nullptr;
	std::vector<void *> listen_comms;
	int rank = 0;
	int peer_rank = 0;
	int dev_id = 0;
	std::vector<void *> scomms;
	std::vector<void *> rcomms;

	void init()
	{
		net = load_plugin();
		test_nccl_config_t config = {};
		config.trafficClass = 0;
		ncclResult_t rc = net->init(&ctx, 0, &config, test_logger, nullptr);
		CHECK_TRUE(rc == ncclSuccess, "plugin init failed");
		int ndev = 0;
		rc = net->devices(&ndev);
		CHECK_TRUE(rc == ncclSuccess && ndev > 0, "no plugin devices");
		/* The plugin creates a temporary endpoint on getpid() % ndev during
		 * init, before querying properties. Use another device so this test's
		 * endpoint observes the queried eager capability. */
		dev_id = (static_cast<int>(getpid()) + 1) % ndev;
		test_nccl_properties_t props = {};
		rc = net->getProperties(dev_id, &props);
		CHECK_TRUE(rc == ncclSuccess, "getProperties failed");
	}

	void connect(int num_comms)
	{
		scomms.assign(num_comms, nullptr);
		rcomms.assign(num_comms, nullptr);
		listen_comms.assign(num_comms, nullptr);
		std::vector<test_nccl_device_handle_t *> shandles(num_comms, nullptr);
		std::vector<test_nccl_device_handle_t *> rhandles(num_comms, nullptr);
		std::vector<std::array<char, NCCL_NET_HANDLE_MAXSIZE>> local_handles(num_comms);
		std::vector<std::array<char, NCCL_NET_HANDLE_MAXSIZE>> peer_handles(num_comms);

		/* Each connection needs a fresh handle. All listeners use the same
		 * device, so the communicators share the endpoint and its AVs. */
		for (int i = 0; i < num_comms; ++i) {
			ncclResult_t rc = net->listen(ctx, dev_id, local_handles[i].data(),
						      &listen_comms[i]);
			CHECK_TRUE(rc == ncclSuccess, "listen failed");

			MPI_Sendrecv(local_handles[i].data(), NCCL_NET_HANDLE_MAXSIZE, MPI_CHAR,
				     peer_rank, TAG_BASE + i,
				     peer_handles[i].data(), NCCL_NET_HANDLE_MAXSIZE, MPI_CHAR,
				     peer_rank, TAG_BASE + i, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
		}

		for (int i = 0; i < num_comms; ++i) {
			for (int tries = 0; tries < 1000000 && (!scomms[i] || !rcomms[i]); ++tries) {
				if (!scomms[i]) {
					ncclResult_t rc = net->connect(ctx, dev_id, peer_handles[i].data(),
								      &scomms[i], &shandles[i]);
					CHECK_TRUE(rc == ncclSuccess, "connect failed");
				}
				if (!rcomms[i]) {
					ncclResult_t rc = net->accept(listen_comms[i], &rcomms[i],
								      &rhandles[i]);
					CHECK_TRUE(rc == ncclSuccess, "accept failed");
				}
			}
			CHECK_TRUE(scomms[i] != nullptr && rcomms[i] != nullptr,
				   "communicator did not establish");
		}
	}

	nccl_net_ofi_rdma_send_comm *send_comm(int idx = 0) const
	{
		return static_cast<nccl_net_ofi_rdma_send_comm *>(scomms.at(idx));
	}

	nccl_net_ofi_rdma_recv_comm *recv_comm(int idx = 0) const
	{
		return static_cast<nccl_net_ofi_rdma_recv_comm *>(rcomms.at(idx));
	}

	nccl_net_ofi_rdma_ep_t *endpoint(int idx = 0) const
	{
		return static_cast<nccl_net_ofi_rdma_ep_t *>(send_comm(idx)->ep.get());
	}

	int close_all(bool allow_send_error, int64_t *last_close_ms = nullptr,
		     const std::function<void()> &before_send_close = {})
	{
		int close_rc = 0;
		MPI_Barrier(MPI_COMM_WORLD);

		for (size_t i = 0; i < rcomms.size(); ++i) {
			ncclResult_t rc = net->closeRecv(rcomms[i]);
			rcomms[i] = nullptr;
			CHECK_TRUE(rc == ncclSuccess, "closeRecv failed");
		}

		MPI_Barrier(MPI_COMM_WORLD);
		for (auto &listen_comm : listen_comms) {
			ncclResult_t rc = net->closeListen(listen_comm);
			listen_comm = nullptr;
			CHECK_TRUE(rc == ncclSuccess, "closeListen failed");
		}
		listen_comms.clear();

		MPI_Barrier(MPI_COMM_WORLD);
		if (before_send_close) {
			before_send_close();
		}
		for (size_t i = 0; i < scomms.size(); ++i) {
			auto start = std::chrono::steady_clock::now();
			ncclResult_t send_rc = net->closeSend(scomms[i]);
			auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
				std::chrono::steady_clock::now() - start).count();
			scomms[i] = nullptr;
			if (i + 1 == scomms.size()) {
				close_rc = send_rc;
				if (last_close_ms != nullptr) {
					*last_close_ms = elapsed;
				}
			}
			if (send_rc != ncclSuccess && !allow_send_error) {
				throw std::runtime_error("closeSend failed");
			}
		}

		MPI_Barrier(MPI_COMM_WORLD);
		return close_rc;
	}

	void finalize()
	{
		ncclResult_t rc = net->finalize(ctx);
		CHECK_TRUE(rc == ncclSuccess, "plugin finalize failed");
		ctx = nullptr;
	}

	void reinitialize()
	{
		test_nccl_config_t config = {};
		config.trafficClass = 0;
		ncclResult_t rc = net->init(&ctx, 0, &config, test_logger, nullptr);
		CHECK_TRUE(rc == ncclSuccess, "plugin reinit failed");
		int ndev = 0;
		rc = net->devices(&ndev);
		CHECK_TRUE(rc == ncclSuccess && ndev > 0, "no devices after reinit");
	}
};

struct CloseState {
	bool received_close_message;
	uint64_t n_ctrl_expected;
	uint64_t n_ctrl_received;
};

CloseState close_state(const nccl_net_ofi_rdma_send_comm *s_comm)
{
	return {s_comm->received_close_message, s_comm->n_ctrl_expected,
		s_comm->n_ctrl_received};
}

void assert_close_state(const nccl_net_ofi_rdma_send_comm *s_comm,
			const CloseState &state)
{
	CHECK_TRUE(s_comm->received_close_message == state.received_close_message,
		   "received_close_message changed on rejected packet");
	CHECK_TRUE(s_comm->n_ctrl_expected == state.n_ctrl_expected,
		   "n_ctrl_expected changed on rejected packet");
	CHECK_TRUE(s_comm->n_ctrl_received == state.n_ctrl_received,
		   "n_ctrl_received changed on rejected packet");
}

void progress_until_dropped(nccl_net_ofi_rdma_ep_t *ep, uint64_t previous,
			    const char *what)
{
	auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
	while (std::chrono::steady_clock::now() < deadline) {
		{
			std::lock_guard<nccl_ofi_spinlock> lock(ep->ep_lock);
			int ret = ep->ofi_process_cq();
			CHECK_TRUE(ret >= 0, "CQ progress failed after rejected packet");
		}
		if (ep->dropped_rx_packets.load(std::memory_order_relaxed) > previous) {
			return;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	throw std::runtime_error(std::string("packet was not dropped/reposted: ") + what);
}

nccl_net_ofi_rdma_close_msg_t make_close(uint64_t counter, uint32_t comm_id,
					 uint16_t type = NCCL_OFI_RDMA_MSG_CLOSE)
{
	nccl_net_ofi_rdma_close_msg_t msg = {};
	msg.type = type;
	msg.ctrl_counter = counter;
	msg.send_comm_id = comm_id;
	return msg;
}

uint64_t eager_immediate(uint32_t comm_id)
{
	return (static_cast<uint64_t>(comm_id) << NCCL_OFI_RDMA_SEQ_BITS) | 1;
}

void *post_recv_one(test_nccl_net_t *net, void *rcomm, void *buffer,
		    size_t size, int tag, void *mhandle)
{
	void *req = nullptr;
	do {
		ncclResult_t rc = net->irecv(rcomm, 1, &buffer, &size, &tag,
					     &mhandle, nullptr, &req);
		CHECK_TRUE(rc == ncclSuccess, "irecv failed");
	} while (req == nullptr);
	return req;
}

void wait_request(test_nccl_net_t *net, void *req, const char *what)
{
	int done = 0;
	while (!done) {
		CHECK_TRUE(net->test(req, &done, nullptr) == ncclSuccess, what);
	}
}

void send_malformed_case(Peer &peer, RawEndpoint &raw, fi_addr_t dest,
			 uint32_t comm_id, size_t len, uint16_t type,
			 bool remote_cq_data, uint64_t immediate,
			 const char *name)
{
	uint64_t drops = peer.endpoint()->dropped_rx_packets.load(
		std::memory_order_relaxed);
	CloseState state = close_state(peer.send_comm());

	std::array<uint8_t, 600> payload = {};
	auto close_msg = make_close(0, comm_id, type);
	memcpy(payload.data(), &close_msg, std::min(len, sizeof(close_msg)));
	payload[0] = static_cast<uint8_t>(type & 0x0f);

	MPI_Barrier(MPI_COMM_WORLD);
	if (peer.rank == 1) {
		int rc = raw.send_packet(payload.data(), len, remote_cq_data,
					 immediate, dest);
		CHECK_TRUE(rc == 0, "raw malformed send failed");
	}
	MPI_Barrier(MPI_COMM_WORLD);

	if (peer.rank == 0) {
		progress_until_dropped(peer.endpoint(), drops, name);
		assert_close_state(peer.send_comm(), state);
		CHECK_TRUE(peer.endpoint()->dropped_rx_packets.load(
				   std::memory_order_relaxed) == drops + 1,
			   "unexpected drop count for malformed case");
	}
	MPI_Barrier(MPI_COMM_WORLD);
}

void run_legit(Peer &peer)
{
	peer.init();
	peer.connect(NUM_COMMS);

	/* Exercise eager delivery when the selected fabric supports it (EFA SRD
	 * reports mixed_hmem_iov=0 and disables eager, so post the receive first
	 * there). efa-direct supports eager, so send before the receiver posts. */
	bool eager_first = peer.endpoint()->eager_send_size > 0;
	std::array<uint8_t, EAGER_SIZE> eager_send = {};
	std::array<uint8_t, EAGER_SIZE> eager_recv = {};
	eager_send.fill(0x5a);
	void *smh = nullptr;
	void *rmh = nullptr;
	CHECK_TRUE(peer.net->regMr(peer.scomms[0], eager_send.data(),
				   eager_send.size(), NCCL_PTR_HOST, &smh) == ncclSuccess,
		   "regMr eager send failed");
	CHECK_TRUE(peer.net->regMr(peer.rcomms[0], eager_recv.data(),
				   eager_recv.size(), NCCL_PTR_HOST, &rmh) == ncclSuccess,
		   "regMr eager recv failed");

	if (eager_first) {
		if (peer.rank == 0) {
			void *req = nullptr;
			do {
				CHECK_TRUE(peer.net->isend(peer.scomms[0], eager_send.data(),
							  eager_send.size(), 1, smh, nullptr,
							  &req) == ncclSuccess,
					   "eager isend failed");
			} while (req == nullptr);
			/* Tell the receiver the eager send is posted, then let both
			 * sides progress until their requests complete. */
			char posted = 1;
			MPI_Send(&posted, 1, MPI_CHAR, peer.peer_rank,
				 TAG_BASE + 200, MPI_COMM_WORLD);
			wait_request(peer.net, req, "eager send test failed");
		} else {
			char posted = 0;
			MPI_Recv(&posted, 1, MPI_CHAR, peer.peer_rank,
				 TAG_BASE + 200, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
			void *req = post_recv_one(peer.net, peer.rcomms[0],
						  eager_recv.data(), eager_recv.size(),
						  1, rmh);
			wait_request(peer.net, req, "eager recv test failed");
			CHECK_TRUE(eager_recv == eager_send, "eager data mismatch");
		}
		MPI_Barrier(MPI_COMM_WORLD);
	} else {
		void *req = nullptr;
		MPI_Barrier(MPI_COMM_WORLD);
		if (peer.rank == 1) {
			req = post_recv_one(peer.net, peer.rcomms[0],
					    eager_recv.data(), eager_recv.size(),
					    1, rmh);
			wait_request(peer.net, req, "small-message recv test failed");
			CHECK_TRUE(eager_recv == eager_send,
				   "small-message data mismatch");
		} else {
			do {
				CHECK_TRUE(peer.net->isend(peer.scomms[0], eager_send.data(),
							  eager_send.size(), 1, smh, nullptr,
							  &req) == ncclSuccess,
					   "small-message isend failed");
			} while (req == nullptr);
			wait_request(peer.net, req, "small-message send test failed");
		}
		MPI_Barrier(MPI_COMM_WORLD);
	}
	MPI_Barrier(MPI_COMM_WORLD);
	CHECK_TRUE(peer.net->deregMr(peer.scomms[0], smh) == ncclSuccess,
		   "deregMr eager send failed");
	CHECK_TRUE(peer.net->deregMr(peer.rcomms[0], rmh) == ncclSuccess,
		   "deregMr eager recv failed");

	/* Grouped receive: one irecv with four sub-receives and four sends. */
	std::array<std::array<uint8_t, 256>, 4> group_send = {};
	std::array<std::array<uint8_t, 256>, 4> group_recv = {};
	std::array<void *, 4> group_smh = {};
	std::array<void *, 4> group_rmh = {};
	for (int i = 0; i < 4; ++i) {
		group_send[i].fill(static_cast<uint8_t>(0x30 + i));
		CHECK_TRUE(peer.net->regMr(peer.scomms[0], group_send[i].data(),
					   group_send[i].size(), NCCL_PTR_HOST,
					   &group_smh[i]) == ncclSuccess,
			   "regMr grouped send failed");
		CHECK_TRUE(peer.net->regMr(peer.rcomms[0], group_recv[i].data(),
					   group_recv[i].size(), NCCL_PTR_HOST,
					   &group_rmh[i]) == ncclSuccess,
			   "regMr grouped recv failed");
	}

	if (peer.rank == 1) {
		std::array<void *, 4> buffers = {group_recv[0].data(), group_recv[1].data(),
						 group_recv[2].data(), group_recv[3].data()};
		std::array<size_t, 4> sizes = {256, 256, 256, 256};
		std::array<int, 4> tags = {11, 12, 13, 14};
		std::array<void *, 4> handles = {group_rmh[0], group_rmh[1],
						 group_rmh[2], group_rmh[3]};
		void *req = nullptr;
		do {
			CHECK_TRUE(peer.net->irecv(peer.rcomms[0], 4, buffers.data(),
						  sizes.data(), tags.data(), handles.data(),
						  nullptr, &req) == ncclSuccess,
				   "grouped irecv failed");
		} while (req == nullptr);
		MPI_Barrier(MPI_COMM_WORLD);
		int done = 0;
		while (!done) {
			CHECK_TRUE(peer.net->test(req, &done, nullptr) == ncclSuccess,
				   "grouped recv test failed");
		}
	} else {
		MPI_Barrier(MPI_COMM_WORLD);
	}

	if (peer.rank == 0) {
		std::array<void *, 4> reqs = {};
		for (int i = 0; i < 4; ++i) {
			do {
				CHECK_TRUE(peer.net->isend(peer.scomms[0], group_send[i].data(),
							  group_send[i].size(), 11 + i,
							  group_smh[i], nullptr, &reqs[i]) == ncclSuccess,
					   "grouped isend failed");
			} while (reqs[i] == nullptr);
		}
		for (int i = 0; i < 4; ++i) {
			int done = 0;
			while (!done) {
				CHECK_TRUE(peer.net->test(reqs[i], &done, nullptr) == ncclSuccess,
					   "grouped send test failed");
			}
		}
	}
	MPI_Barrier(MPI_COMM_WORLD);
	if (peer.rank == 1) {
		CHECK_TRUE(group_recv == group_send, "grouped data mismatch");
	}
	for (int i = 0; i < 4; ++i) {
		CHECK_TRUE(peer.net->deregMr(peer.scomms[0], group_smh[i]) == ncclSuccess,
			   "deregMr grouped send failed");
		CHECK_TRUE(peer.net->deregMr(peer.rcomms[0], group_rmh[i]) == ncclSuccess,
				   "deregMr grouped recv failed");
	}


	/* Rendezvous transfer through the control mailbox. */
	std::vector<uint8_t> large_send(LARGE_SIZE, 0xa5);
	std::vector<uint8_t> large_recv(LARGE_SIZE, 0);
	void *large_smh = nullptr;
	void *large_rmh = nullptr;
	CHECK_TRUE(peer.net->regMr(peer.scomms[0], large_send.data(),
				   large_send.size(), NCCL_PTR_HOST, &large_smh) == ncclSuccess,
		   "regMr rendezvous send failed");
	CHECK_TRUE(peer.net->regMr(peer.rcomms[0], large_recv.data(),
				   large_recv.size(), NCCL_PTR_HOST, &large_rmh) == ncclSuccess,
		   "regMr rendezvous recv failed");

	if (peer.rank == 1) {
		void *req = post_recv_one(peer.net, peer.rcomms[0], large_recv.data(),
					  large_recv.size(), 21, large_rmh);
		MPI_Barrier(MPI_COMM_WORLD);
		int done = 0;
		while (!done) {
			CHECK_TRUE(peer.net->test(req, &done, nullptr) == ncclSuccess,
				   "rendezvous recv test failed");
		}
	} else {
		MPI_Barrier(MPI_COMM_WORLD);
	}
	if (peer.rank == 0) {
		void *req = nullptr;
		do {
			CHECK_TRUE(peer.net->isend(peer.scomms[0], large_send.data(),
						  large_send.size(), 21, large_smh,
						  nullptr, &req) == ncclSuccess,
				   "rendezvous isend failed");
		} while (req == nullptr);
		int done = 0;
		while (!done) {
			CHECK_TRUE(peer.net->test(req, &done, nullptr) == ncclSuccess,
				   "rendezvous send test failed");
		}
	}
	MPI_Barrier(MPI_COMM_WORLD);
	if (peer.rank == 1) {
		CHECK_TRUE(large_recv == large_send, "rendezvous data mismatch");
	}
	CHECK_TRUE(peer.net->deregMr(peer.scomms[0], large_smh) == ncclSuccess,
		   "deregMr rendezvous send failed");
	CHECK_TRUE(peer.net->deregMr(peer.rcomms[0], large_rmh) == ncclSuccess,
		   "deregMr rendezvous recv failed");


	/* All communicators share the endpoint/AV. Use each one. */
	for (size_t i = 0; i < peer.scomms.size(); ++i) {
		std::array<uint8_t, SMALL_SIZE> send_buf = {};
		std::array<uint8_t, SMALL_SIZE> recv_buf = {};
		send_buf.fill(static_cast<uint8_t>(i + 1));
		void *send_mh = nullptr;
		void *recv_mh = nullptr;
		CHECK_TRUE(peer.net->regMr(peer.scomms[i], send_buf.data(),
					   send_buf.size(), NCCL_PTR_HOST, &send_mh) == ncclSuccess,
			   "regMr multi-comm send failed");
		CHECK_TRUE(peer.net->regMr(peer.rcomms[i], recv_buf.data(),
					   recv_buf.size(), NCCL_PTR_HOST, &recv_mh) == ncclSuccess,
			   "regMr multi-comm recv failed");

		MPI_Barrier(MPI_COMM_WORLD);
		if (peer.rank == 0) {
			void *req = nullptr;
			do {
				CHECK_TRUE(peer.net->isend(peer.scomms[i], send_buf.data(),
							  send_buf.size(), 30 + i, send_mh,
							  nullptr, &req) == ncclSuccess,
					   "multi-comm isend failed");
			} while (req == nullptr);
			wait_request(peer.net, req, "multi-comm send test failed");
		} else {
			void *req = post_recv_one(peer.net, peer.rcomms[i], recv_buf.data(),
						  recv_buf.size(), 30 + i, recv_mh);
			wait_request(peer.net, req, "multi-comm recv test failed");
			CHECK_TRUE(send_buf == recv_buf, "multi-comm data mismatch");
		}
		MPI_Barrier(MPI_COMM_WORLD);
		CHECK_TRUE(peer.net->deregMr(peer.scomms[i], send_mh) == ncclSuccess,
			   "deregMr multi-comm send failed");
		CHECK_TRUE(peer.net->deregMr(peer.rcomms[i], recv_mh) == ncclSuccess,
				   "deregMr multi-comm recv failed");
	}

	int64_t close_ms = 0;
	int close_rc = peer.close_all(false, &close_ms);
	CHECK_TRUE(close_rc == ncclSuccess, "legitimate close did not succeed");
	peer.finalize();
	if (peer.rank == 0) {
		printf("PASS legit: %zu comms, eager/grouped/rendezvous, eager_first=%d, "
		       "close_rc=%d close_ms=%" PRId64 "\n",
		       peer.scomms.size(), eager_first, close_rc, close_ms);
	}
}

struct AttackContext {
	EndpointName victim_control_name = {};
	EndpointName victim_data_name = {};
	EndpointName raw_a_name = {};
	EndpointName raw_b_name = {};
	uint32_t victim_send_comm_id = 0;
	uint32_t victim_recv_comm_id = 0;
	fi_addr_t raw_a_ctrl_av = FI_ADDR_NOTAVAIL;
	fi_addr_t raw_a_data_av = FI_ADDR_NOTAVAIL;
	fi_addr_t victim_ctrl_raw = FI_ADDR_NOTAVAIL;
	fi_addr_t victim_data_raw = FI_ADDR_NOTAVAIL;
	fi_addr_t victim_ctrl_raw_b = FI_ADDR_NOTAVAIL;
	fi_addr_t victim_data_raw_b = FI_ADDR_NOTAVAIL;
};

void exchange_attack_context(Peer &peer, RawEndpoint &raw_a, RawEndpoint &raw_b,
			     AttackContext &ac)
{
	if (peer.rank == 0) {
		auto *s_comm = peer.send_comm();
		auto *r_comm = peer.recv_comm();
		auto *ep = peer.endpoint();
		ac.victim_control_name.len = ep->control_rails[0].local_ep_name_len;
		memcpy(ac.victim_control_name.bytes,
		       ep->control_rails[0].local_ep_name,
		       ep->control_rails[0].local_ep_name_len);
		ac.victim_data_name.len = ep->rails[0].local_ep_name_len;
		memcpy(ac.victim_data_name.bytes, ep->rails[0].local_ep_name,
		       ep->rails[0].local_ep_name_len);
		ac.victim_send_comm_id = s_comm->local_comm_id;
		ac.victim_recv_comm_id = r_comm->local_comm_id;
	}

	MPI_Bcast(&ac.victim_control_name, sizeof(ac.victim_control_name),
		  MPI_BYTE, 0, MPI_COMM_WORLD);
	MPI_Bcast(&ac.victim_data_name, sizeof(ac.victim_data_name),
		  MPI_BYTE, 0, MPI_COMM_WORLD);
	MPI_Bcast(&ac.victim_send_comm_id, 1, MPI_UINT32_T, 0, MPI_COMM_WORLD);
	MPI_Bcast(&ac.victim_recv_comm_id, 1, MPI_UINT32_T, 0, MPI_COMM_WORLD);

	if (peer.rank == 1) {
		raw_a.init();
		raw_b.init();
		ac.raw_a_name = raw_a.name();
		ac.raw_b_name = raw_b.name();
		ac.victim_ctrl_raw = raw_a.insert_peer_with_addr(ac.victim_control_name);
		ac.victim_data_raw = raw_a.insert_peer_with_addr(ac.victim_data_name);
		ac.victim_ctrl_raw_b = raw_b.insert_peer_with_addr(ac.victim_control_name);
		ac.victim_data_raw_b = raw_b.insert_peer_with_addr(ac.victim_data_name);
	}

	MPI_Bcast(&ac.raw_a_name, sizeof(ac.raw_a_name), MPI_BYTE, 1, MPI_COMM_WORLD);
	MPI_Bcast(&ac.raw_b_name, sizeof(ac.raw_b_name), MPI_BYTE, 1, MPI_COMM_WORLD);

	if (peer.rank == 0) {
		auto *ep = peer.endpoint();
		std::lock_guard<nccl_ofi_spinlock> lock(ep->ep_lock);
		int rc = fi_av_insert(ep->control_rails[0].av.get(),
				      ac.raw_a_name.bytes, 1, &ac.raw_a_ctrl_av, 0, nullptr);
		CHECK_TRUE(rc == 1, "victim AV insert of raw A control failed");
		rc = fi_av_insert(ep->rails[0].av.get(), ac.raw_a_name.bytes, 1,
				  &ac.raw_a_data_av, 0, nullptr);
		CHECK_TRUE(rc == 1, "victim AV insert of raw A data failed");
	}
	MPI_Barrier(MPI_COMM_WORLD);
}

/*
 * Accepted expected-source EAGER while CLOSE is enabled.
 *
 * The victim's data-rail expected source is temporarily the raw endpoint's
 * canonical AV address. This proves that FI_SOURCE authentication accepts a
 * legitimate EAGER packet instead of dropping all EAGER traffic, and that the
 * packet is delivered through a posted receive.
 */
void run_eager_accept_case(Peer &peer, RawEndpoint &raw_a, AttackContext &ac)
{
	constexpr int eager_tag = 7;
	constexpr size_t eager_payload = 64;
	std::array<uint8_t, eager_payload> send_data = {};
	std::array<uint8_t, eager_payload> recv_data = {};
	send_data.fill(0xa5);
	uint64_t drops = peer.endpoint()->dropped_rx_packets.load(
		std::memory_order_relaxed);
	MPI_Barrier(MPI_COMM_WORLD);
	if (peer.rank == 0) {
		peer.recv_comm()->data_rails[0].remote_addr = ac.raw_a_data_av;
		/* The injected EAGER causes a receiver-driven control write for a
		 * message the peer's send comm never sent. Restore the control
		 * counters afterward so the legitimate CLOSE handshake remains
		 * consistent. */
		uint64_t saved_ctrl_sent = peer.recv_comm()->n_ctrl_sent;
		uint64_t saved_ctrl_delivered = peer.recv_comm()->n_ctrl_delivered;
		void *rmh = nullptr;
		CHECK_TRUE(peer.net->regMr(peer.rcomms[0], recv_data.data(),
					   recv_data.size(), NCCL_PTR_HOST, &rmh) == ncclSuccess,
			   "regMr expected-source eager recv failed");
		void *req = post_recv_one(peer.net, peer.rcomms[0],
					  recv_data.data(), recv_data.size(),
					  eager_tag, rmh);
		char posted = 1;
		MPI_Send(&posted, 1, MPI_CHAR, peer.peer_rank,
			 TAG_BASE + 201, MPI_COMM_WORLD);
		int done = 0;
		auto deadline = std::chrono::steady_clock::now() +
				std::chrono::seconds(10);
		while (!done && std::chrono::steady_clock::now() < deadline) {
			CHECK_TRUE(peer.net->test(req, &done, nullptr) == ncclSuccess,
				   "expected-source EAGER recv test failed");
			if (!done) {
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			}
		}
		char done_msg = 1;
		MPI_Send(&done_msg, 1, MPI_CHAR, peer.peer_rank,
			 TAG_BASE + 202, MPI_COMM_WORLD);
		CHECK_TRUE(done, "expected-source EAGER was not delivered");
		CHECK_TRUE(recv_data == send_data,
			   "expected-source EAGER data mismatch");
		CHECK_TRUE(peer.endpoint()->dropped_rx_packets.load(
				   std::memory_order_relaxed) == drops,
			   "expected-source EAGER was dropped");
		CHECK_TRUE(peer.net->deregMr(peer.rcomms[0], rmh) == ncclSuccess,
			   "deregMr expected-source eager recv failed");
		peer.recv_comm()->n_ctrl_sent = saved_ctrl_sent;
		peer.recv_comm()->n_ctrl_delivered = saved_ctrl_delivered;
	} else {
		char posted = 0;
		MPI_Recv(&posted, 1, MPI_CHAR, peer.peer_rank,
			 TAG_BASE + 201, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
		nccl_ofi_eager_msg_header_t hdr = {};
		hdr.eager_offset = 0;
		hdr.prev_batch_count = 0;
		hdr.eager_seq = 0;
		hdr.tag = eager_tag;
		std::array<uint8_t, NCCL_OFI_EAGER_HEADER_SIZE + eager_payload> pkt = {};
		memcpy(pkt.data(), &hdr, sizeof(hdr));
		memcpy(pkt.data() + sizeof(hdr), send_data.data(), send_data.size());
		CHECK_TRUE(raw_a.send_packet(pkt.data(), pkt.size(), true,
					     eager_immediate(ac.victim_recv_comm_id),
					     ac.victim_data_raw) == 0,
			   "expected-source EAGER send failed");
		/* Progress the receive endpoint until rank 0 observes completion so
		 * the receiver-driven control write is acknowledged. */
		auto *progress_ep = static_cast<nccl_net_ofi_rdma_ep_t *>(
			peer.recv_comm()->ep.get());
		MPI_Request done_req = MPI_REQUEST_NULL;
		char done_msg = 0;
		MPI_Irecv(&done_msg, 1, MPI_CHAR, peer.peer_rank,
			  TAG_BASE + 202, MPI_COMM_WORLD, &done_req);
		int done_flag = 0;
		while (!done_flag) {
			{
				std::lock_guard<nccl_ofi_spinlock> lock(progress_ep->ep_lock);
				int ret = progress_ep->ofi_process_cq();
				CHECK_TRUE(ret >= 0, "peer CQ progress failed during EAGER");
			}
			MPI_Test(&done_req, &done_flag, MPI_STATUS_IGNORE);
			std::this_thread::sleep_for(std::chrono::microseconds(100));
		}
	}
	MPI_Barrier(MPI_COMM_WORLD);
	if (peer.rank == 0) {
		printf("PASS expected-source EAGER accepted and delivered\n");
	}
}

/*
 * Establish one send and one receive communicator between two explicit
 * endpoints. The two ranks run this helper concurrently. No MPI calls are
 * made in the worker: connection-manager traffic drives both operations to
 * completion while the other rank does the same.
 */
void establish_direct_pair(nccl_net_ofi_rdma_ep_t *ep,
			   nccl_net_ofi_rdma_listen_comm *listener,
			   nccl_net_ofi_conn_handle_t *remote_handle,
			   nccl_net_ofi_rdma_send_comm **send_comm,
			   nccl_net_ofi_rdma_recv_comm **recv_comm)
{
	std::exception_ptr worker_error;
	std::thread worker([&]() {
		try {
			nccl_net_ofi_send_comm *s_base = nullptr;
			nccl_net_ofi_recv_comm *r_base = nullptr;
			auto deadline = std::chrono::steady_clock::now() +
					std::chrono::seconds(30);
			while (s_base == nullptr || r_base == nullptr) {
				if (s_base == nullptr) {
					int ret = ep->connect(remote_handle, &s_base, 0);
					if (ret != 0) {
						throw std::runtime_error("direct connect failed: " +
								 std::to_string(ret));
					}
				}
				if (r_base == nullptr) {
					int ret = listener->accept(&r_base);
					if (ret != 0) {
						throw std::runtime_error("direct accept failed: " +
								 std::to_string(ret));
					}
				}
				if (s_base == nullptr || r_base == nullptr) {
					if (std::chrono::steady_clock::now() >= deadline) {
						throw std::runtime_error("direct pair establishment timed out");
					}
					std::this_thread::yield();
				}
			}
			*send_comm = static_cast<nccl_net_ofi_rdma_send_comm *>(s_base);
			*recv_comm = static_cast<nccl_net_ofi_rdma_recv_comm *>(r_base);
		} catch (...) {
			worker_error = std::current_exception();
		}
	});
	worker.join();
	if (worker_error) {
		std::rethrow_exception(worker_error);
	}
}

/*
 * Regression for source authentication across endpoint-local AVs.
 *
 * Rank 0 has two independent endpoints. The attack packet arrives on
 * attack_ep, while its communicator ID names a send/receive communicator on
 * target_ep. A dummy address is inserted first in each AV so raw A maps to
 * the same numeric fi_addr_t as the legitimate peer in the other endpoint's
 * AV. Without an endpoint ownership check, that collision would make the
 * source comparison succeed even though the packet belongs to attack_ep.
 */
void run_cross_endpoint(Peer &peer)
{
	peer.init();

	RawEndpoint raw_a;
	RawEndpoint raw_dummy;
	EndpointName raw_a_name = {};
	EndpointName raw_dummy_name = {};
	if (peer.rank == 1) {
		raw_a.init();
		raw_dummy.init();
		raw_a_name = raw_a.name();
		raw_dummy_name = raw_dummy.name();
	}
	MPI_Bcast(&raw_a_name, sizeof(raw_a_name), MPI_BYTE, 1, MPI_COMM_WORLD);
	MPI_Bcast(&raw_dummy_name, sizeof(raw_dummy_name), MPI_BYTE, 1,
		  MPI_COMM_WORLD);
	CHECK_TRUE(raw_a_name.len > 0 && raw_dummy_name.len > 0,
		   "invalid raw endpoint names");

	nccl_net_ofi_rdma_listen_comm *attack_listener = nullptr;
	nccl_net_ofi_rdma_ep_t *attack_ep = nullptr;
	nccl_net_ofi_conn_handle_t attack_handle = {};
	if (peer.rank == 0) {
		void *listener = nullptr;
		CHECK_TRUE(peer.net->listen(peer.ctx, peer.dev_id, &attack_handle,
					    &listener) == ncclSuccess,
			   "cross-endpoint attack listen failed");
		attack_listener = static_cast<nccl_net_ofi_rdma_listen_comm *>(listener);
		attack_ep = static_cast<nccl_net_ofi_rdma_ep_t *>(attack_listener->ep.get());
	}

	/* The target endpoint is explicit on rank 0 and the listener's ordinary
	 * endpoint on rank 1. Both ranks also create an incoming listener on
	 * this endpoint so the direct pair establishes send and receive comms
	 * in each direction. */
	std::shared_ptr<nccl_net_ofi_ep_t> second_ep_holder;
	nccl_net_ofi_rdma_ep_t *target_ep = nullptr;
	nccl_net_ofi_rdma_listen_comm *target_listener = nullptr;
	nccl_net_ofi_conn_handle_t target_handle = {};
	if (peer.rank == 0) {
		auto *device = attack_ep->rdma_endpoint_get_device();
		second_ep_holder = device->get_ep(0, 0x4f4649L);
		CHECK_TRUE(second_ep_holder != nullptr,
			   "failed to create second RDMA endpoint");
		target_ep = static_cast<nccl_net_ofi_rdma_ep_t *>(second_ep_holder.get());
		CHECK_TRUE(target_ep != attack_ep,
			   "second endpoint aliases attack endpoint");

		nccl_net_ofi_listen_comm *base_listener = nullptr;
		int ret = target_ep->listen(&target_handle, &base_listener);
		CHECK_TRUE(ret == 0 && base_listener != nullptr,
			   "second endpoint listen failed");
		target_listener = static_cast<nccl_net_ofi_rdma_listen_comm *>(base_listener);
	} else {
		void *listener = nullptr;
		CHECK_TRUE(peer.net->listen(peer.ctx, peer.dev_id, &target_handle,
					    &listener) == ncclSuccess,
			   "cross-endpoint peer listen failed");
		target_listener = static_cast<nccl_net_ofi_rdma_listen_comm *>(listener);
		target_ep = static_cast<nccl_net_ofi_rdma_ep_t *>(target_listener->ep.get());
	}

	nccl_net_ofi_conn_handle_t remote_handle = {};
	MPI_Sendrecv(&target_handle, sizeof(target_handle), MPI_BYTE,
		     peer.peer_rank, TAG_BASE + 300,
		     &remote_handle, sizeof(remote_handle), MPI_BYTE,
		     peer.peer_rank, TAG_BASE + 300,
		     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

	EndpointName attack_control_name = {};
	EndpointName attack_data_name = {};
	if (peer.rank == 0) {
		attack_control_name.len = attack_ep->control_rails[0].local_ep_name_len;
		memcpy(attack_control_name.bytes,
		       attack_ep->control_rails[0].local_ep_name,
		       attack_control_name.len);
		attack_data_name.len = attack_ep->rails[0].local_ep_name_len;
		memcpy(attack_data_name.bytes, attack_ep->rails[0].local_ep_name,
		       attack_data_name.len);
	}
	MPI_Bcast(&attack_control_name, sizeof(attack_control_name), MPI_BYTE, 0,
		  MPI_COMM_WORLD);
	MPI_Bcast(&attack_data_name, sizeof(attack_data_name), MPI_BYTE, 0,
		  MPI_COMM_WORLD);
	CHECK_TRUE(attack_control_name.len > 0 && attack_data_name.len > 0,
		   "invalid attack endpoint names");

	fi_addr_t attack_control_dest = FI_ADDR_NOTAVAIL;
	fi_addr_t attack_data_dest = FI_ADDR_NOTAVAIL;
	fi_addr_t attack_control_src = FI_ADDR_NOTAVAIL;
	fi_addr_t attack_data_src = FI_ADDR_NOTAVAIL;

	if (peer.rank == 0) {
		/* One dummy first in each AV makes the attacker's mapping in
		 * attack_ep and the legitimate peer's mapping in target_ep both
		 * resolve to the same AV-relative value. */
		{
			std::lock_guard<nccl_ofi_spinlock> lock(attack_ep->ep_lock);
			fi_addr_t dummy_addr = FI_ADDR_NOTAVAIL;
			CHECK_TRUE(attack_ep->control_rails[0].av_insert(
					   raw_dummy_name.bytes, raw_dummy_name.len,
					   &dummy_addr) == 0,
				   "attack control AV dummy insert failed");
			CHECK_TRUE(attack_ep->control_rails[0].av_insert(
					   raw_a_name.bytes, raw_a_name.len,
					   &attack_control_src) == 0,
				   "attack control AV raw-A insert failed");
			dummy_addr = FI_ADDR_NOTAVAIL;
			CHECK_TRUE(attack_ep->rails[0].av_insert(
					   raw_dummy_name.bytes, raw_dummy_name.len,
					   &dummy_addr) == 0,
				   "attack data AV dummy insert failed");
			CHECK_TRUE(attack_ep->rails[0].av_insert(
					   raw_a_name.bytes, raw_a_name.len,
					   &attack_data_src) == 0,
				   "attack data AV raw-A insert failed");
		}
		{
			std::lock_guard<nccl_ofi_spinlock> lock(target_ep->ep_lock);
			fi_addr_t dummy_addr = FI_ADDR_NOTAVAIL;
			CHECK_TRUE(target_ep->control_rails[0].av_insert(
					   raw_dummy_name.bytes, raw_dummy_name.len,
					   &dummy_addr) == 0,
				   "target control AV dummy insert failed");
			dummy_addr = FI_ADDR_NOTAVAIL;
			CHECK_TRUE(target_ep->rails[0].av_insert(
					   raw_dummy_name.bytes, raw_dummy_name.len,
					   &dummy_addr) == 0,
				   "target data AV dummy insert failed");
		}
	} else {
		attack_control_dest = raw_a.insert_peer_with_addr(attack_control_name);
		attack_data_dest = raw_a.insert_peer_with_addr(attack_data_name);
	}

	nccl_net_ofi_rdma_send_comm *target_scomm = nullptr;
	nccl_net_ofi_rdma_recv_comm *target_rcomm = nullptr;
	establish_direct_pair(target_ep, target_listener, &remote_handle,
			      &target_scomm, &target_rcomm);
	MPI_Barrier(MPI_COMM_WORLD);
	CHECK_TRUE(target_scomm != nullptr && target_rcomm != nullptr,
		   "direct pair did not create both communicators");
	CHECK_TRUE(target_scomm->ep.get() == target_ep &&
		   target_rcomm->ep.get() == target_ep,
		   "direct pair used the wrong endpoint");
	CHECK_TRUE(target_scomm->peer_addresses_valid,
		   "target send communicator is not ready");

	uint32_t target_send_id = 0;
	uint32_t target_recv_id = 0;
	if (peer.rank == 0) {
		CHECK_TRUE(attack_ep != target_ep,
			   "cross-endpoint test requires distinct endpoints");
		CHECK_TRUE(attack_control_src != FI_ADDR_NOTAVAIL &&
			   attack_data_src != FI_ADDR_NOTAVAIL,
			   "raw A was not mapped into attack AVs");
		CHECK_TRUE(attack_control_src ==
			   target_scomm->control_rails[0].remote_addr,
			   "control AV collision was not established");
		CHECK_TRUE(attack_data_src ==
			   target_rcomm->data_rails[0].remote_addr,
			   "data AV collision was not established");
		target_send_id = target_scomm->local_comm_id;
		target_recv_id = target_rcomm->local_comm_id;
	}
	MPI_Bcast(&target_send_id, 1, MPI_UINT32_T, 0, MPI_COMM_WORLD);
	MPI_Bcast(&target_recv_id, 1, MPI_UINT32_T, 0, MPI_COMM_WORLD);

	/* CLOSE arriving on attack_ep but naming target_ep's send comm. The
	 * numeric source address matches target_ep's expected address, but it
	 * belongs to a different AV and must not authenticate the packet. */
	CloseState target_state = {};
	uint64_t drops = 0;
	if (peer.rank == 0) {
		target_state = close_state(target_scomm);
		drops = attack_ep->dropped_rx_packets.load(std::memory_order_relaxed);
	}
	MPI_Barrier(MPI_COMM_WORLD);
	if (peer.rank == 1) {
		auto msg = make_close(0, target_send_id);
		int raw_rc = raw_a.send_packet(&msg, sizeof(msg), false, 0,
					       attack_control_dest);
		CHECK_TRUE(raw_rc == 0,
			   "cross-endpoint CLOSE send failed: " + std::to_string(raw_rc));
	} else {
		progress_until_dropped(attack_ep, drops, "cross-endpoint CLOSE");
		CHECK_TRUE(attack_ep->dropped_rx_packets.load(
				   std::memory_order_relaxed) == drops + 1,
			   "cross-endpoint CLOSE drop count mismatch");
		assert_close_state(target_scomm, target_state);
	}
	MPI_Barrier(MPI_COMM_WORLD);

	/* The same collision on the data path must not reach target_ep's
	 * receive communicator. */
	nccl_ofi_dlist_node *eager_prev = nullptr;
	nccl_ofi_dlist_node *eager_next = nullptr;
	if (peer.rank == 0) {
		drops = attack_ep->dropped_rx_packets.load(std::memory_order_relaxed);
		eager_prev = target_rcomm->recv_eager_list.head.prev;
		eager_next = target_rcomm->recv_eager_list.head.next;
	}
	nccl_ofi_eager_msg_header_t hdr = {};
	hdr.eager_offset = 0;
	hdr.prev_batch_count = 0;
	hdr.eager_seq = 0;
	hdr.tag = 66;
	std::array<uint8_t, NCCL_OFI_EAGER_HEADER_SIZE> eager_pkt = {};
	memcpy(eager_pkt.data(), &hdr, sizeof(hdr));
	MPI_Barrier(MPI_COMM_WORLD);
	if (peer.rank == 1) {
		CHECK_TRUE(raw_a.send_packet(eager_pkt.data(), eager_pkt.size(), true,
					    eager_immediate(target_recv_id),
					    attack_data_dest) == 0,
			   "cross-endpoint EAGER send failed");
	} else {
		progress_until_dropped(attack_ep, drops, "cross-endpoint EAGER");
		CHECK_TRUE(attack_ep->dropped_rx_packets.load(
				   std::memory_order_relaxed) == drops + 1,
			   "cross-endpoint EAGER drop count mismatch");
		CHECK_TRUE(target_rcomm->recv_eager_list.head.prev == eager_prev &&
			   target_rcomm->recv_eager_list.head.next == eager_next,
			   "cross-endpoint EAGER reached the wrong communicator");
	}
	MPI_Barrier(MPI_COMM_WORLD);

	/* The target communicators must still complete a legitimate close. */
	fi_addr_t expected_control_addr = FI_ADDR_NOTAVAIL;
	fi_addr_t expected_data_addr = FI_ADDR_NOTAVAIL;
	if (peer.rank == 0) {
		expected_control_addr = target_scomm->control_rails[0].remote_addr;
		expected_data_addr = target_rcomm->data_rails[0].remote_addr;
	}
	MPI_Barrier(MPI_COMM_WORLD);
	CHECK_TRUE(peer.net->closeRecv(target_rcomm) == ncclSuccess,
		   "cross-endpoint closeRecv failed");
	MPI_Barrier(MPI_COMM_WORLD);
	if (peer.rank == 0) {
		CHECK_TRUE(peer.net->closeListen(attack_listener) == ncclSuccess,
			   "cross-endpoint attack closeListen failed");
	}
	CHECK_TRUE(peer.net->closeListen(target_listener) == ncclSuccess,
		   "cross-endpoint target closeListen failed");
	MPI_Barrier(MPI_COMM_WORLD);
	CHECK_TRUE(peer.net->closeSend(target_scomm) == ncclSuccess,
		   "cross-endpoint legitimate closeSend failed");
	MPI_Barrier(MPI_COMM_WORLD);

	if (peer.rank == 0) {
		printf("PASS cross-endpoint: src_ctrl=%llu expected_ctrl=%llu "
		       "src_data=%llu expected_data=%llu, target state unchanged, "
		       "legitimate close 0\n",
		       (unsigned long long)attack_control_src,
		       (unsigned long long)expected_control_addr,
		       (unsigned long long)attack_data_src,
		       (unsigned long long)expected_data_addr);
		second_ep_holder.reset();
	}
	peer.finalize();
}

void run_malformed(Peer &peer)
{
	peer.init();
	peer.connect(1);
	RawEndpoint raw_a;
	RawEndpoint raw_b;
	AttackContext ac;
	exchange_attack_context(peer, raw_a, raw_b, ac);

	auto *s_comm = peer.send_comm();
	fi_addr_t original_ctrl_addr = s_comm->control_rails[0].remote_addr;
	fi_addr_t original_data_addr = peer.recv_comm()->data_rails[0].remote_addr;

	/* Valid raw-A source, but malformed control lengths. The source is
	 * temporarily made the canonical expected control address. */
	s_comm->control_rails[0].remote_addr = ac.raw_a_ctrl_av;
	for (size_t len : {size_t(0), size_t(1), size_t(2), size_t(23),
			   size_t(25), size_t(64), size_t(560)}) {
		send_malformed_case(peer, raw_a, ac.victim_ctrl_raw,
				    ac.victim_send_comm_id, len, NCCL_OFI_RDMA_MSG_CLOSE,
				    false, 0, "malformed CLOSE length");
	}
	/* 24-byte unknown control type. */
	send_malformed_case(peer, raw_a, ac.victim_ctrl_raw,
			    ac.victim_send_comm_id, sizeof(nccl_net_ofi_rdma_close_msg_t),
			    NCCL_OFI_RDMA_MSG_INVALID, false, 0, "unknown control type");

	/* Wrong but valid AV address. */
	s_comm->control_rails[0].remote_addr = original_ctrl_addr;
	send_malformed_case(peer, raw_a, ac.victim_ctrl_raw,
			    ac.victim_send_comm_id, sizeof(nccl_net_ofi_rdma_close_msg_t),
			    NCCL_OFI_RDMA_MSG_CLOSE, false, 0, "wrong valid source");

	/* Raw B is absent from the victim AV, yielding FI_ADDR_NOTAVAIL when
	 * the provider cannot map the source. */
	send_malformed_case(peer, raw_b, ac.victim_ctrl_raw_b,
			    ac.victim_send_comm_id, sizeof(nccl_net_ofi_rdma_close_msg_t),
			    NCCL_OFI_RDMA_MSG_CLOSE, false, 0, "FI_ADDR_NOTAVAIL source");

	/* Comm-ID spray, including out-of-range UINT32_MAX and a recv-comm ID. */
	for (uint32_t id = 0; id <= 15; ++id) {
		send_malformed_case(peer, raw_b, ac.victim_ctrl_raw_b, id,
				    sizeof(nccl_net_ofi_rdma_close_msg_t),
				    NCCL_OFI_RDMA_MSG_CLOSE, false, 0, "comm-ID spray");
	}
	send_malformed_case(peer, raw_b, ac.victim_ctrl_raw_b, UINT32_MAX,
			    sizeof(nccl_net_ofi_rdma_close_msg_t),
			    NCCL_OFI_RDMA_MSG_CLOSE, false, 0, "out-of-range comm ID");
	send_malformed_case(peer, raw_b, ac.victim_ctrl_raw_b,
			    ac.victim_recv_comm_id, sizeof(nccl_net_ofi_rdma_close_msg_t),
			    NCCL_OFI_RDMA_MSG_CLOSE, false, 0, "recv-comm ID as send comm");

	/* Control rail with CQ data is not a CLOSE receive. */
	s_comm->control_rails[0].remote_addr = ac.raw_a_ctrl_av;
	send_malformed_case(peer, raw_a, ac.victim_ctrl_raw,
			    ac.victim_send_comm_id, sizeof(nccl_net_ofi_rdma_close_msg_t),
			    NCCL_OFI_RDMA_MSG_CLOSE, true, 0, "CQ-data on control rail");

	/* Data rail without CQ data is not an EAGER receive. */
	send_malformed_case(peer, raw_a, ac.victim_data_raw,
			    ac.victim_send_comm_id, sizeof(nccl_net_ofi_rdma_close_msg_t),
			    NCCL_OFI_RDMA_MSG_CLOSE, false, 0, "non-CQ-data on data rail");

	/* Data-rail EAGER with a valid but wrong source address. */
	peer.recv_comm()->data_rails[0].remote_addr = original_data_addr;
	send_malformed_case(peer, raw_a, ac.victim_data_raw,
			    ac.victim_recv_comm_id, NCCL_OFI_EAGER_HEADER_SIZE,
			    NCCL_OFI_RDMA_MSG_EAGER, true,
			    eager_immediate(ac.victim_recv_comm_id),
			    "wrong valid EAGER source");

	/* Data-rail EAGER with an unmapped source. */
	send_malformed_case(peer, raw_b, ac.victim_data_raw_b,
			    ac.victim_recv_comm_id, NCCL_OFI_EAGER_HEADER_SIZE,
			    NCCL_OFI_RDMA_MSG_EAGER, true,
			    eager_immediate(ac.victim_recv_comm_id),
			    "unmapped EAGER source");
	/* Expected-source EAGER must be accepted and delivered while
	 * FI_SOURCE authentication is active. */
	run_eager_accept_case(peer, raw_a, ac);
	peer.recv_comm()->data_rails[0].remote_addr = original_data_addr;

	/* Flood more malformed packets than the control RX buffer count. The
	 * receiver progresses/reposts between batches; only the first and every
	 * 1024th drop may be logged. */
	s_comm->control_rails[0].remote_addr = ac.raw_a_ctrl_av;
	peer.endpoint()->dropped_rx_packets.store(0, std::memory_order_relaxed);
	drop_log_count.store(0, std::memory_order_relaxed);
	count_drop_logs.store(true, std::memory_order_relaxed);
	for (int batch = 0; batch < 40; ++batch) {
		MPI_Barrier(MPI_COMM_WORLD);
		if (peer.rank == 1) {
			for (int i = 0; i < 8; ++i) {
				std::array<uint8_t, 32> pkt = {};
				auto msg = make_close(0, ac.victim_send_comm_id);
				memcpy(pkt.data(), &msg, sizeof(msg));
				int rc = raw_a.send_packet(pkt.data(), 25, false, 0,
							  ac.victim_ctrl_raw);
				CHECK_TRUE(rc == 0, "flood raw send failed");
			}
		}
		MPI_Barrier(MPI_COMM_WORLD);
		if (peer.rank == 0) {
			uint64_t target = static_cast<uint64_t>(batch + 1) * 8;
			auto deadline = std::chrono::steady_clock::now() +
					std::chrono::seconds(10);
			while (peer.endpoint()->dropped_rx_packets.load(
				       std::memory_order_relaxed) < target &&
			       std::chrono::steady_clock::now() < deadline) {
				std::lock_guard<nccl_ofi_spinlock> lock(peer.endpoint()->ep_lock);
				int ret = peer.endpoint()->ofi_process_cq();
				CHECK_TRUE(ret >= 0, "CQ progress failed during flood");
			}
			CHECK_TRUE(peer.endpoint()->dropped_rx_packets.load(
					   std::memory_order_relaxed) == target,
				   "flood drops were not reposted");
			assert_close_state(s_comm, {false, 0, 0});
		}
	}
	MPI_Barrier(MPI_COMM_WORLD);
	count_drop_logs.store(false, std::memory_order_relaxed);
	if (peer.rank == 0) {
		CHECK_TRUE(drop_log_count.load(std::memory_order_relaxed) == 1,
			   "drop logging was not throttled to first and 1024th");
		printf("PASS malformed/flood: 320 drops, %llu throttled log lines\n",
		       (unsigned long long)drop_log_count.load());
	}

	/* Duplicate valid-source CLOSE: first accepted, identical and different
	 * replays rejected without changing the accepted state. */
	MPI_Barrier(MPI_COMM_WORLD);
	if (peer.rank == 1) {
		auto msg = make_close(0, ac.victim_send_comm_id);
		CHECK_TRUE(raw_a.send_packet(&msg, sizeof(msg), false, 0,
					    ac.victim_ctrl_raw) == 0,
			   "valid-source close send failed");
	}
	MPI_Barrier(MPI_COMM_WORLD);
	if (peer.rank == 0) {
		auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
		while (!s_comm->received_close_message &&
		       std::chrono::steady_clock::now() < deadline) {
			std::lock_guard<nccl_ofi_spinlock> lock(peer.endpoint()->ep_lock);
			int ret = peer.endpoint()->ofi_process_cq();
			CHECK_TRUE(ret >= 0, "CQ progress failed for valid CLOSE");
		}
		CHECK_TRUE(s_comm->received_close_message, "valid CLOSE was rejected");
		CHECK_TRUE(s_comm->n_ctrl_expected == 0, "valid CLOSE counter mismatch");
	}
	MPI_Barrier(MPI_COMM_WORLD);
	CloseState accepted = close_state(s_comm);
	uint64_t drops = peer.endpoint()->dropped_rx_packets.load(
		std::memory_order_relaxed);
	for (uint64_t counter : {uint64_t(0), uint64_t(1)}) {
		MPI_Barrier(MPI_COMM_WORLD);
		if (peer.rank == 1) {
			auto msg = make_close(counter, ac.victim_send_comm_id);
			CHECK_TRUE(raw_a.send_packet(&msg, sizeof(msg), false, 0,
						    ac.victim_ctrl_raw) == 0,
				   "duplicate CLOSE send failed");
		}
		MPI_Barrier(MPI_COMM_WORLD);
		if (peer.rank == 0) {
			progress_until_dropped(peer.endpoint(), drops, "duplicate CLOSE");
			assert_close_state(s_comm, accepted);
		}
		drops++;
	}

	/* Restore the legitimate peer address before closing. */
	s_comm->control_rails[0].remote_addr = original_ctrl_addr;
	peer.recv_comm()->data_rails[0].remote_addr = original_data_addr;

	int64_t close_ms = 0;
	int close_rc = peer.close_all(false, &close_ms);
	CHECK_TRUE(close_rc == ncclSuccess, "close after malformed drops failed");
	peer.finalize();
	if (peer.rank == 0) {
		printf("PASS malformed: close_rc=%d close_ms=%" PRId64 "\n", close_rc, close_ms);
	}
}

/*
 * Invalid peer address length must not leave a resolvable communicator.
 *
 * Rank 1 sends a raw CM connect request whose transport data has
 * control_ep_names[0].ep_name_len == 0. The receiver allocates a communicator
 * ID, registers its control mailbox, and then rejects the address. After the
 * failed accept every device-table slot must be empty, and a subsequent
 * legitimate connect must still succeed.
 */
void run_bad_connect(Peer &peer)
{
	peer.init();
	std::array<char, NCCL_NET_HANDLE_MAXSIZE> handle = {};
	void *listen_comm = nullptr;
	uint16_t num_rails = 0;
	uint16_t num_control_rails = 0;
	if (peer.rank == 0) {
		CHECK_TRUE(peer.net->listen(peer.ctx, peer.dev_id, handle.data(),
					    &listen_comm) == ncclSuccess,
			   "bad-connect listen failed");
		auto *l_comm = static_cast<nccl_net_ofi_rdma_listen_comm *>(listen_comm);
		auto *ep = static_cast<nccl_net_ofi_rdma_ep_t *>(l_comm->ep.get());
		num_rails = ep->num_rails;
		num_control_rails = ep->num_control_rails;
	}
	MPI_Bcast(handle.data(), NCCL_NET_HANDLE_MAXSIZE, MPI_CHAR, 0,
		  MPI_COMM_WORLD);
	MPI_Bcast(&num_rails, 1, MPI_UINT16_T, 0, MPI_COMM_WORLD);
	MPI_Bcast(&num_control_rails, 1, MPI_UINT16_T, 0, MPI_COMM_WORLD);
	MPI_Barrier(MPI_COMM_WORLD);
	if (peer.rank == 1) {
		RawEndpoint raw;
		raw.init();
		auto *h = reinterpret_cast<nccl_net_ofi_conn_handle_t *>(handle.data());
		EndpointName listener_name = {};
		listener_name.len = sizeof(h->ep_name);
		memcpy(listener_name.bytes, h->ep_name, sizeof(h->ep_name));
		fi_addr_t dest = raw.insert_peer_with_addr(listener_name);
		nccl_ofi_cm_conn_msg cm = {};
		cm.type = nccl_ofi_cm_conn_msg::SEND_CONN_MSG;
		cm.local_id = 0xdeadbeefULL;
		cm.remote_id = h->comm_id;
		cm.conn_ep_name.addr_len = raw.name().len;
		memcpy(cm.conn_ep_name.addr, raw.name().bytes, raw.name().len);
		nccl_ofi_rdma_connection_info_t conn = {};
		conn.num_rails = num_rails;
		conn.num_control_rails = num_control_rails;
		conn.comm_id = 0;
		conn.control_ep_names[0].ep_name_len = 0;
		std::array<uint8_t, sizeof(nccl_ofi_cm_conn_msg) +
				   sizeof(nccl_ofi_rdma_connection_info_t)> pkt = {};
		memcpy(pkt.data(), &cm, sizeof(cm));
		memcpy(pkt.data() + sizeof(cm), &conn, sizeof(conn));
		CHECK_TRUE(raw.send_packet(pkt.data(), pkt.size(), false, 0, dest) == 0,
			   "raw malformed connect send failed");
	}
	/* Rank 0 accepts while rank 1 sends the malformed request. */
	if (peer.rank == 0) {
		auto *l_comm = static_cast<nccl_net_ofi_rdma_listen_comm *>(listen_comm);
		auto *ep = static_cast<nccl_net_ofi_rdma_ep_t *>(l_comm->ep.get());
		auto *device = ep->rdma_endpoint_get_device();
		ncclResult_t rc = ncclSuccess;
		void *rcomm = nullptr;
		test_nccl_device_handle_t *rhandle = nullptr;
		auto deadline = std::chrono::steady_clock::now() +
				std::chrono::seconds(10);
		while (std::chrono::steady_clock::now() < deadline) {
			rc = peer.net->accept(listen_comm, &rcomm, &rhandle);
			if (rc != ncclSuccess || rcomm != nullptr) {
				break;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		}
		CHECK_TRUE(rc != ncclSuccess,
			   "invalid ep_name_len connect unexpectedly succeeded");
		CHECK_TRUE(rcomm == nullptr,
			   "failed connect returned a receive communicator");
		for (uint32_t id = 0; id < device->num_comm_ids; ++id) {
			CHECK_TRUE(device->rdma_device_get_comm(id) == nullptr,
				   "failed connect left a resolvable communicator ID");
		}
		CHECK_TRUE(peer.net->closeListen(listen_comm) == ncclSuccess,
			   "bad-connect closeListen failed");
		listen_comm = nullptr;
	}
	MPI_Barrier(MPI_COMM_WORLD);
	/* The freed communicator ID must be reusable by a legitimate connection. */
	peer.connect(1);
	int64_t close_ms = 0;
	int close_rc = peer.close_all(false, &close_ms);
	CHECK_TRUE(close_rc == ncclSuccess, "close after rejected connect failed");
	peer.finalize();
	if (peer.rank == 0) {
		printf("PASS bad-connect: no stale comm ID, reconnect close_rc=%d "
		       "close_ms=%" PRId64 "\n", close_rc, close_ms);
	}
}

void run_disabled(Peer &peer)
{
	peer.init();
	peer.connect(1);
	RawEndpoint raw_a;
	RawEndpoint raw_b;
	AttackContext ac;
	exchange_attack_context(peer, raw_a, raw_b, ac);

	auto *s_comm = peer.send_comm();
	fi_addr_t original_ctrl_addr = s_comm->control_rails[0].remote_addr;
	s_comm->control_rails[0].remote_addr = ac.raw_a_ctrl_av;
	CloseState state = close_state(s_comm);
	uint64_t drops = peer.endpoint()->dropped_rx_packets.load(
		std::memory_order_relaxed);

	MPI_Barrier(MPI_COMM_WORLD);
	if (peer.rank == 1) {
		auto msg = make_close(UINT64_MAX, ac.victim_send_comm_id);
		CHECK_TRUE(raw_a.send_packet(&msg, sizeof(msg), false, 0,
					    ac.victim_ctrl_raw) == 0,
			   "disabled-mode CLOSE send failed");
	}
	MPI_Barrier(MPI_COMM_WORLD);
	if (peer.rank == 0) {
		progress_until_dropped(peer.endpoint(), drops,
				       "locally-disabled CLOSE");
		assert_close_state(s_comm, state);
	}
	MPI_Barrier(MPI_COMM_WORLD);
	s_comm->control_rails[0].remote_addr = original_ctrl_addr;

	int64_t close_ms = 0;
	int close_rc = peer.close_all(false, &close_ms);
	CHECK_TRUE(close_rc == ncclSuccess,
		   "close with locally-disabled CLOSE failed");
	peer.finalize();
	if (peer.rank == 0) {
		printf("PASS disabled: incoming CLOSE dropped, close_rc=%d close_ms=%" PRId64 "\n",
		       close_rc, close_ms);
	}
}

std::array<uint8_t, 32> make_flood_packet(uint32_t comm_id)
{
	std::array<uint8_t, 32> payload = {};
	auto msg = make_close(0, comm_id);
	memcpy(payload.data(), &msg, sizeof(msg));
	payload[0] = static_cast<uint8_t>(NCCL_OFI_RDMA_MSG_CLOSE & 0x0f);
	return payload;
}

struct MalformedFlood {
	std::atomic<bool> stop{false};
	std::atomic<uint64_t> sent{0};
	std::thread thread;
};

void start_malformed_flood(RawEndpoint &raw, fi_addr_t dest, uint32_t comm_id,
			   MalformedFlood &flood)
{
	auto payload = make_flood_packet(comm_id);
	flood.thread = std::thread([&raw, dest, &flood, payload]() {
		while (!flood.stop.load(std::memory_order_relaxed)) {
			int rc = raw.send_packet(payload.data(), 25, false, 0, dest);
			if (rc != 0) {
				break;
			}
			flood.sent.fetch_add(1, std::memory_order_relaxed);
		}
	});
}

void run_timeout(Peer &peer, bool with_flood)
{
	peer.init();
	peer.connect(1);

	/* Generate a legitimate control message so rank 0 has state that the
	 * close protocol must reconcile. Without this traffic the no-CLOSE path
	 * can destroy the idle send communicator immediately. */
	std::vector<uint8_t> send_buf(EAGER_SIZE, 0x6b);
	std::vector<uint8_t> recv_buf(EAGER_SIZE, 0);
	void *send_mh = nullptr;
	void *recv_mh = nullptr;
	CHECK_TRUE(peer.net->regMr(peer.scomms[0], send_buf.data(), send_buf.size(),
				   NCCL_PTR_HOST, &send_mh) == ncclSuccess,
		   "regMr timeout send failed");
	CHECK_TRUE(peer.net->regMr(peer.rcomms[0], recv_buf.data(), recv_buf.size(),
				   NCCL_PTR_HOST, &recv_mh) == ncclSuccess,
		   "regMr timeout recv failed");

	if (peer.rank == 1) {
		void *req = post_recv_one(peer.net, peer.rcomms[0], recv_buf.data(),
					  recv_buf.size(), 41, recv_mh);
		MPI_Barrier(MPI_COMM_WORLD);
		int done = 0;
		while (!done) {
			CHECK_TRUE(peer.net->test(req, &done, nullptr) == ncclSuccess,
				   "timeout recv test failed");
		}
		CHECK_TRUE(recv_buf == send_buf, "timeout setup data mismatch");
	} else {
		MPI_Barrier(MPI_COMM_WORLD);
	}

	if (peer.rank == 0) {
		void *req = nullptr;
		do {
			CHECK_TRUE(peer.net->isend(peer.scomms[0], send_buf.data(),
						  send_buf.size(), 41, send_mh, nullptr,
						  &req) == ncclSuccess,
				   "timeout setup isend failed");
		} while (req == nullptr);
		int done = 0;
		while (!done) {
			CHECK_TRUE(peer.net->test(req, &done, nullptr) == ncclSuccess,
				   "timeout send test failed");
		}
	}
	MPI_Barrier(MPI_COMM_WORLD);
	CHECK_TRUE(peer.net->deregMr(peer.scomms[0], send_mh) == ncclSuccess,
		   "deregMr timeout send failed");
	CHECK_TRUE(peer.net->deregMr(peer.rcomms[0], recv_mh) == ncclSuccess,
		   "deregMr timeout recv failed");
	if (peer.rank == 0) {
		CHECK_TRUE(peer.send_comm()->n_ctrl_received > 0,
			   "timeout setup did not consume a control message");
	}

	/* Make this a legitimate close-protocol mismatch: rank 0 waits for a
	 * CLOSE that rank 1's locally-disabled configuration never sends. The
	 * flood variant keeps malformed control completions arriving while rank 0
	 * is in its bounded close wait. */
	RawEndpoint raw_a;
	RawEndpoint raw_b;
	AttackContext ac;
	MalformedFlood flood;
	std::function<void()> before_send_close;
	if (with_flood) {
		exchange_attack_context(peer, raw_a, raw_b, ac);
		before_send_close = [&]() {
			if (peer.rank == 1) {
				/* Queue one malformed packet, then start the concurrent
				 * flood before rank 0 enters closeSend. */
				auto payload = make_flood_packet(ac.victim_send_comm_id);
				CHECK_TRUE(raw_a.send_packet(payload.data(), 25, false,
							    0, ac.victim_ctrl_raw) == 0,
					   "initial flood packet send failed");
				flood.sent.store(1, std::memory_order_relaxed);
				start_malformed_flood(raw_a, ac.victim_ctrl_raw,
						      ac.victim_send_comm_id, flood);
				char started = 1;
				MPI_Send(&started, 1, MPI_CHAR, peer.peer_rank,
					 TAG_BASE + 203, MPI_COMM_WORLD);
			} else {
				char started = 0;
				MPI_Recv(&started, 1, MPI_CHAR, peer.peer_rank,
					 TAG_BASE + 203, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
			}
		};
	}

	int64_t close_ms = 0;
	int close_rc = peer.close_all(true, &close_ms, before_send_close);

	uint64_t flood_sent = 0;
	if (with_flood) {
		if (peer.rank == 1) {
			flood.stop.store(true, std::memory_order_relaxed);
			if (flood.thread.joinable()) {
				flood.thread.join();
			}
			flood_sent = flood.sent.load(std::memory_order_relaxed);
			MPI_Send(&flood_sent, 1, MPI_UINT64_T, peer.peer_rank,
				 TAG_BASE + 204, MPI_COMM_WORLD);
		} else {
			MPI_Recv(&flood_sent, 1, MPI_UINT64_T, peer.peer_rank,
				 TAG_BASE + 204, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
			CHECK_TRUE(flood_sent > 1,
				   "malformed flood did not overlap the close wait");
		}
	}

	if (peer.rank == 0) {
		CHECK_TRUE(close_rc != ncclSuccess, "timed-out close returned success");
		int timeout_ms = atoi(getenv("OFI_NCCL_CLOSE_TIMEOUT_MS") ?: "100");
		if (timeout_ms <= 0) {
			CHECK_TRUE(close_ms >= 4000 && close_ms < 15000,
				   "zero timeout did not use bounded 5000 ms fallback");
		} else {
			CHECK_TRUE(close_ms >= 50 && close_ms < 5000,
				   "configured close timeout was not bounded");
		}
		if (with_flood) {
			printf("PASS timeout-flood: close_rc=%d close_ms=%" PRId64
			       " flood_sent=%" PRIu64 "\n", close_rc, close_ms, flood_sent);
		} else {
			printf("PASS timeout: close_rc=%d close_ms=%" PRId64 "\n",
			       close_rc, close_ms);
		}
	} else {
		CHECK_TRUE(close_rc == ncclSuccess, "disabled peer close failed");
	}

	/* The aborted endpoint must be fully cleaned up so finalization and a
	 * fresh plugin initialization both succeed. */
	peer.finalize();
	peer.reinitialize();
	peer.finalize();
	MPI_Barrier(MPI_COMM_WORLD);
}

void run_overshoot(Peer &peer)
{
	peer.init();
	peer.connect(1);

	/* Drive the real acceptance path with the canonical expected source, then
	 * advance the delivered-control count beyond the CLOSE-reported count.
	 * The final close gate must use >= so this prompt close succeeds rather
	 * than waiting for a count that can never be reached. */
	auto *s_comm = peer.send_comm();
	CHECK_TRUE(s_comm->peer_addresses_valid,
		   "overshoot send communicator is not ready");
	nccl_net_ofi_rdma_close_msg_t close_msg =
		make_close(s_comm->n_ctrl_received, s_comm->local_comm_id);
	fi_addr_t expected_src = s_comm->control_rails[0].remote_addr;
	CHECK_TRUE(s_comm->accept_close_message(&close_msg, 0, expected_src,
						true, true) == 0,
		   "overshoot CLOSE was not accepted");
	CHECK_TRUE(s_comm->received_close_message &&
		   s_comm->n_ctrl_expected == s_comm->n_ctrl_received,
		   "overshoot CLOSE did not set accepted state");
	s_comm->n_ctrl_received = s_comm->n_ctrl_expected + 1;

	int64_t close_ms = 0;
	int close_rc = peer.close_all(false, &close_ms);
	CHECK_TRUE(close_rc == ncclSuccess,
		   "overshoot close did not complete");
	CHECK_TRUE(close_ms >= 0 && close_ms < 5000,
		   "overshoot close did not complete promptly");

	peer.finalize();
	MPI_Barrier(MPI_COMM_WORLD);
	if (peer.rank == 0) {
		printf("PASS overshoot: n_ctrl_received=n_ctrl_expected+1, "
		       "close_rc=%d close_ms=%" PRId64 "\n", close_rc, close_ms);
	}
}

} // namespace

int main(int argc, char **argv)
{
	MPI_Init(&argc, &argv);
	int rank = 0;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	verbose = getenv("POC_VERBOSE") != nullptr;
	setvbuf(stdout, nullptr, _IONBF, 0);
	setvbuf(stderr, nullptr, _IONBF, 0);

	int rc = 0;
	try {
		CHECK_TRUE(argc == 2,
			   "usage: close_security <legit|legit-disabled|malformed|disabled|timeout|timeout-flood|bad-connect|cross-endpoint|overshoot>");
		std::string mode = argv[1];
		Peer peer;
		peer.rank = rank;
		peer.peer_rank = 1 - rank;

		/* The RDMA plugin allocates a GPU flush buffer in this build, so
		 * establish a CUDA context just like functional_test.cpp does. */
#if HAVE_CUDA
		CHECK_TRUE(cudaSetDevice(0) == cudaSuccess, "cudaSetDevice failed");
		CHECK_TRUE(cudaFree(nullptr) == cudaSuccess, "CUDA context init failed");
#endif

		if (mode == "timeout" || mode == "timeout-flood") {
			/* Parameter state is process-wide and must be selected before
			 * plugin initialization. Rank 1 never sends CLOSE. */
			setenv("OFI_NCCL_DISABLE_CLOSE_MESSAGE", rank == 0 ? "0" : "1", 1);
		} else if (mode == "disabled" || mode == "legit-disabled") {
			setenv("OFI_NCCL_DISABLE_CLOSE_MESSAGE", "1", 1);
		} else {
			setenv("OFI_NCCL_DISABLE_CLOSE_MESSAGE", "0", 1);
		}

		if (mode == "legit" || mode == "legit-disabled") {
			run_legit(peer);
		} else if (mode == "malformed") {
			run_malformed(peer);
		} else if (mode == "bad-connect") {
			run_bad_connect(peer);
		} else if (mode == "cross-endpoint") {
			run_cross_endpoint(peer);
		} else if (mode == "overshoot") {
			run_overshoot(peer);
		} else if (mode == "disabled") {
			run_disabled(peer);
		} else if (mode == "timeout" || mode == "timeout-flood") {
			run_timeout(peer, mode == "timeout-flood");
		} else {
			throw std::runtime_error("unknown mode");
		}
	} catch (const std::exception &e) {
		fprintf(stderr, "FAIL rank %d: %s\n", rank, e.what());
		rc = 1;
		MPI_Abort(MPI_COMM_WORLD, 1);
	}

	MPI_Finalize();
	return rc;
}