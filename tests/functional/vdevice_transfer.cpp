/*
 * Copyright (c) 2026      Amazon.com, Inc. or its affiliates. All rights reserved.
 */

/*
 * Validates SENDRECV virtual devices (NCCL Net Fusion): makeVDevice ID
 * allocation and rejection, virtual device properties, and data transfer over
 * virtual-virtual (STRIPE) and virtual-physical (SINGLE_RAIL) connections.
 *
 * Skips, with success, unless makeVDevice is offered and devices 0 and 1 can
 * be fused (SENDRECV protocol, at least two STRIPE-capable NICs).
 */

#include "config.h"

#include <string>
#include <vector>

#include "functional_test.h"

typedef ncclNet_v12_t vnet_t;

static const size_t burst_messages = 3 * 64 + 5;
static const size_t burst_depth = 16;

struct connection {
	void *lcomm = nullptr;
	void *scomm = nullptr;
	void *rcomm = nullptr;
};


static vnet_t *get_v12_net()
{
	set_system_page_size();
	void *lib = load_netPlugin();
	if (lib == nullptr) {
		return nullptr;
	}
	return static_cast<vnet_t *>(dlsym(lib, "ncclNetPlugin_v12"));
}


static int make_vdevice(vnet_t *net, const std::vector<int> &devs, int *vdev)
{
	ncclNetVDeviceProps_v12_t props = {};
	props.ndevs = static_cast<int>(devs.size());
	for (size_t i = 0; i < devs.size(); i++) {
		props.devs[i] = devs[i];
	}
	return net->makeVDevice(vdev, &props) == ncclSuccess ? 0 : -1;
}


static void check(bool condition, const char *what)
{
	if (!condition) {
		throw std::runtime_error(std::string("check failed: ") + what);
	}
}


static void connect_pair(vnet_t *net, void *net_ctx, int local_dev, int peer, connection *conn)
{
	char local_handle[NCCL_NET_HANDLE_MAXSIZE] = {};
	char peer_handle[NCCL_NET_HANDLE_MAXSIZE] = {};
	ncclNetDeviceHandle_v12_t *shandle = nullptr;
	ncclNetDeviceHandle_v12_t *rhandle = nullptr;

	OFINCCLTHROW(net->listen(net_ctx, local_dev, local_handle, &conn->lcomm));
	MPITHROW(MPI_Sendrecv(local_handle, NCCL_NET_HANDLE_MAXSIZE, MPI_CHAR, peer, 0,
			      peer_handle, NCCL_NET_HANDLE_MAXSIZE, MPI_CHAR, peer, 0,
			      MPI_COMM_WORLD, MPI_STATUS_IGNORE));

	while (conn->scomm == nullptr || conn->rcomm == nullptr) {
		if (conn->scomm == nullptr) {
			OFINCCLTHROW(net->connect(net_ctx, local_dev, peer_handle, &conn->scomm,
						  &shandle));
		}
		if (conn->rcomm == nullptr) {
			OFINCCLTHROW(net->accept(conn->lcomm, &conn->rcomm, &rhandle));
		}
	}
}


static void close_pair(vnet_t *net, connection *conn)
{
	OFINCCLTHROW(net->closeSend(conn->scomm));
	OFINCCLTHROW(net->closeRecv(conn->rcomm));
	OFINCCLTHROW(net->closeListen(conn->lcomm));
	*conn = connection();
}


/* Exchange one message of each size in both directions and validate it */
static void transfer_sizes(vnet_t *net, connection *conn, int rank)
{
	const std::vector<size_t> sizes = {0, 1, 127, 4096, 128 * 1024, 128 * 1024 + 1,
					   1024 * 1024, 4 * 1024 * 1024 + 3};

	for (size_t size : sizes) {
		const size_t alloc = std::max<size_t>(size, 1);
		void *send_buf = nullptr, *recv_buf = nullptr, *expected = nullptr;
		void *send_mh = nullptr, *recv_mh = nullptr;
		OFINCCLTHROW(allocate_buff(&send_buf, alloc, NCCL_PTR_HOST));
		OFINCCLTHROW(allocate_buff(&recv_buf, alloc, NCCL_PTR_HOST));
		OFINCCLTHROW(allocate_buff(&expected, alloc, NCCL_PTR_HOST));
		OFINCCLTHROW(initialize_buff(send_buf, alloc, NCCL_PTR_HOST, 'a' + rank));
		OFINCCLTHROW(initialize_buff(recv_buf, alloc, NCCL_PTR_HOST, 0));
		OFINCCLTHROW(initialize_buff(expected, alloc, NCCL_PTR_HOST, 'a' + (1 - rank)));
		OFINCCLTHROW(net->regMr(conn->scomm, send_buf, alloc, NCCL_PTR_HOST, &send_mh));
		OFINCCLTHROW(net->regMr(conn->rcomm, recv_buf, alloc, NCCL_PTR_HOST, &recv_mh));

		void *send_req = nullptr, *recv_req = nullptr;
		size_t recv_size = size;
		int tag = 1;
		while (send_req == nullptr || recv_req == nullptr) {
			if (recv_req == nullptr) {
				OFINCCLTHROW(net->irecv(conn->rcomm, 1, &recv_buf, &recv_size, &tag,
							&recv_mh, nullptr, &recv_req));
			}
			if (send_req == nullptr) {
				OFINCCLTHROW(net->isend(conn->scomm, send_buf, size, tag, send_mh,
							nullptr, &send_req));
			}
		}

		bool send_done = false, recv_done = false;
		int received = -1;
		while (!send_done || !recv_done) {
			int done = 0;
			if (!send_done) {
				OFINCCLTHROW(net->test(send_req, &done, nullptr));
				send_done = done != 0;
			}
			if (!recv_done) {
				OFINCCLTHROW(net->test(recv_req, &done, &received));
				recv_done = done != 0;
			}
		}
		check(received == static_cast<int>(size), "received size");
		if (size != 0) {
			OFINCCLTHROW(validate_data(static_cast<char *>(recv_buf),
						   static_cast<char *>(expected), size,
						   NCCL_PTR_HOST));
		}

		OFINCCLTHROW(net->deregMr(conn->scomm, send_mh));
		OFINCCLTHROW(net->deregMr(conn->rcomm, recv_mh));
		OFINCCLTHROW(deallocate_buffer(send_buf, NCCL_PTR_HOST));
		OFINCCLTHROW(deallocate_buffer(recv_buf, NCCL_PTR_HOST));
		OFINCCLTHROW(deallocate_buffer(expected, NCCL_PTR_HOST));
	}
}


/* More zero-byte messages than the SEQ space, with the receive side lagging */
static void transfer_burst(vnet_t *net, connection *conn, int rank)
{
	void *buf = nullptr, *send_mh = nullptr, *recv_mh = nullptr;
	OFINCCLTHROW(allocate_buff(&buf, 1, NCCL_PTR_HOST));
	OFINCCLTHROW(net->regMr(conn->scomm, buf, 1, NCCL_PTR_HOST, &send_mh));
	OFINCCLTHROW(net->regMr(conn->rcomm, buf, 1, NCCL_PTR_HOST, &recv_mh));

	std::vector<void *> send_reqs, recv_reqs;
	size_t sent = 0, received = 0, posted_recvs = 0;
	int tag = 1;
	size_t zero = 0;
	while (sent < burst_messages || received < burst_messages) {
		if (send_reqs.size() < burst_depth && sent + send_reqs.size() < burst_messages) {
			void *req = nullptr;
			OFINCCLTHROW(net->isend(conn->scomm, buf, 0, tag, send_mh, nullptr, &req));
			if (req != nullptr) {
				send_reqs.push_back(req);
			}
		}
		/* Rank 0 starts receiving only after it has sent a full SEQ space */
		bool may_recv = rank != 0 || sent + send_reqs.size() >= 64 ||
				sent == burst_messages;
		if (may_recv && recv_reqs.size() < burst_depth && posted_recvs < burst_messages) {
			void *req = nullptr;
			OFINCCLTHROW(net->irecv(conn->rcomm, 1, &buf, &zero, &tag, &recv_mh, nullptr,
						&req));
			if (req != nullptr) {
				recv_reqs.push_back(req);
				posted_recvs++;
			}
		}

		for (auto it = send_reqs.begin(); it != send_reqs.end();) {
			int done = 0;
			OFINCCLTHROW(net->test(*it, &done, nullptr));
			if (done) {
				it = send_reqs.erase(it);
				sent++;
			} else {
				++it;
			}
		}
		for (auto it = recv_reqs.begin(); it != recv_reqs.end();) {
			int done = 0, size = -1;
			OFINCCLTHROW(net->test(*it, &done, &size));
			if (done) {
				check(size == 0, "zero-byte message size");
				it = recv_reqs.erase(it);
				received++;
			} else {
				++it;
			}
		}
	}

	OFINCCLTHROW(net->deregMr(conn->scomm, send_mh));
	OFINCCLTHROW(net->deregMr(conn->rcomm, recv_mh));
	OFINCCLTHROW(deallocate_buffer(buf, NCCL_PTR_HOST));
}


static void check_vdevice_api(vnet_t *net, int ndev, int vdev)
{
	int count = 0;
	OFINCCLTHROW(net->devices(&count));
	check(count == ndev + 1, "devices() counts the virtual device");
	check(vdev == ndev, "virtual IDs start at the physical count");

	ncclNetProperties_v12_t props = {};
	OFINCCLTHROW(net->getProperties(vdev, &props));
	check(props.vProps.ndevs == 2 && props.vProps.devs[0] == 0 && props.vProps.devs[1] == 1,
	      "vProps match the request");
	check(props.name != nullptr && strchr(props.name, '+') != nullptr, "unique fused name");

	ncclNetProperties_v12_t first = {};
	OFINCCLTHROW(net->getProperties(0, &first));
	check(props.guid == first.guid, "vNIC inherits the first NIC's GUID");
	check(props.speed >= first.speed, "speed is summed");

	int again = -1;
	check(make_vdevice(net, {0, 1}, &again) == 0 && again == vdev,
	      "identical request returns the existing ID");

	int rejected = -1;
	check(make_vdevice(net, {0}, &rejected) != 0, "one NIC is rejected");
	check(make_vdevice(net, {0, 0}, &rejected) != 0, "duplicate NIC is rejected");
	check(make_vdevice(net, {0, ndev}, &rejected) != 0, "virtual backing ID is rejected");
	check(make_vdevice(net, {0, 1, 2, 3, 4}, &rejected) != 0, "five NICs are rejected");
	OFINCCLTHROW(net->devices(&count));
	check(count == ndev + 1, "rejected requests consume no ID");
}


int main(int argc, char *argv[])
{
	int rank = 0, size = 0, local_rank = 0;
	int ret = 0;

	OFINCCLCHECK(mpi_init_ranks(&rank, &size, &local_rank));
	if (size != 2) {
		NCCL_OFI_WARN("Expected two ranks, got %d", size);
		MPI_Finalize();
		return 1;
	}
	CUDACHECK(cudaSetDevice(local_rank));
	CUDACHECK(cudaFree(nullptr));

	vnet_t *net = get_v12_net();
	if (net == nullptr) {
		MPI_Finalize();
		return 1;
	}

	void *net_ctx = nullptr;
	ncclNetCommConfig_v12_t config = {};
	config.trafficClass = -1;
	OFINCCLCHECK(net->init(&net_ctx, 0, &config, functional_test_logger, nullptr));

	try {
		int ndev = 0;
		OFINCCLTHROW(net->devices(&ndev));

		int vdev = -1;
		int local_ok = net->makeVDevice != nullptr && ndev >= 2 &&
			       make_vdevice(net, {0, 1}, &vdev) == 0;
		int all_ok = 0;
		MPITHROW(MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
		if (!all_ok) {
			if (rank == 0) {
				NCCL_OFI_INFO(NCCL_NET, "Skipping: virtual devices unavailable "
					      "(makeVDevice %s, %d devices)",
					      net->makeVDevice != nullptr ? "offered" : "not offered",
					      ndev);
			}
		} else {
			const int peer = 1 - rank;
			connection conn;

			check_vdevice_api(net, ndev, vdev);

			/* Virtual on both sides: STRIPE */
			connect_pair(net, net_ctx, vdev, peer, &conn);
			transfer_sizes(net, &conn, rank);
			transfer_burst(net, &conn, rank);
			close_pair(net, &conn);
			MPITHROW(MPI_Barrier(MPI_COMM_WORLD));

			/* Virtual on rank 0, physical on rank 1: SINGLE_RAIL */
			connect_pair(net, net_ctx, rank == 0 ? vdev : 0, peer, &conn);
			transfer_sizes(net, &conn, rank);
			transfer_burst(net, &conn, rank);
			close_pair(net, &conn);
			MPITHROW(MPI_Barrier(MPI_COMM_WORLD));

			if (rank == 0) {
				NCCL_OFI_INFO(NCCL_NET, "Virtual device tests passed");
			}
		}
	} catch (const std::exception &e) {
		NCCL_OFI_WARN("Virtual device test failed: %s", e.what());
		ret = 1;
	}

	if (net->finalize(net_ctx) != ncclSuccess) {
		ret = 1;
	}
	MPI_Finalize();
	return ret;
}
