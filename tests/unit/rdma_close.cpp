/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

/*
 * Unit tests for the RDMA CLOSE wire invariants and the source-authenticated
 * CLOSE state transition. These tests intentionally exercise the runtime
 * checks used by NDEBUG production builds.
 */

#include "config.h"

#include <stdint.h>
#include <stdlib.h>

#include <cstddef>

#include "unit_test.h"
#include "nccl_ofi_assert.h"
#include "nccl_ofi_param.h"
#include "nccl_ofi_rdma.h"

namespace {

struct close_state_snapshot {
	bool received_close_message;
	uint64_t n_ctrl_received;
	uint64_t n_ctrl_expected;
};

static close_state_snapshot snapshot(const nccl_net_ofi_rdma_send_comm &s_comm)
{
	return {s_comm.received_close_message, s_comm.n_ctrl_received,
		s_comm.n_ctrl_expected};
}

static void assert_state_unchanged(const nccl_net_ofi_rdma_send_comm &s_comm,
				   const close_state_snapshot &before)
{
	close_state_snapshot after = snapshot(s_comm);
	assert_always(after.received_close_message == before.received_close_message);
	assert_always(after.n_ctrl_received == before.n_ctrl_received);
	assert_always(after.n_ctrl_expected == before.n_ctrl_expected);
}

static void prepare_comm(nccl_net_ofi_rdma_send_comm &s_comm, fi_addr_t expected_addr)
{
	s_comm.peer_addresses_valid = true;
	s_comm.num_control_rails = 1;
	s_comm.control_rails[0].remote_addr = expected_addr;
	s_comm.received_close_message = false;
	s_comm.n_ctrl_received = 0;
	s_comm.n_ctrl_expected = 0;
}

static nccl_net_ofi_rdma_close_msg_t make_close(uint64_t ctrl_counter,
						uint32_t send_comm_id = 7)
{
	nccl_net_ofi_rdma_close_msg_t close_msg = {};
	close_msg.type = NCCL_OFI_RDMA_MSG_CLOSE;
	close_msg.ctrl_counter = ctrl_counter;
	close_msg.send_comm_id = send_comm_id;
	return close_msg;
}

static void test_wire_layout()
{
	assert_always(sizeof(nccl_net_ofi_rdma_close_msg_t) == 24);
	assert_always(offsetof(nccl_net_ofi_rdma_close_msg_t, ctrl_counter) == 8);
	assert_always(offsetof(nccl_net_ofi_rdma_close_msg_t, send_comm_id) == 16);
}

static void test_local_disable_and_source_auth_gate()
{
	const fi_addr_t expected = 0x1234;
	nccl_net_ofi_rdma_send_comm s_comm;
	prepare_comm(s_comm, expected);
	s_comm.n_ctrl_received = 9;
	s_comm.n_ctrl_expected = 0;

	auto close_msg = make_close(9);
	auto before = snapshot(s_comm);

	assert_always(s_comm.accept_close_message(&close_msg, 0, expected,
						  false, true) != 0);
	assert_state_unchanged(s_comm, before);

	assert_always(s_comm.accept_close_message(&close_msg, 0, expected,
						  true, false) != 0);
	assert_state_unchanged(s_comm, before);
}

static void test_readiness_and_rail_validation()
{
	const fi_addr_t expected = 0x1234;
	nccl_net_ofi_rdma_send_comm s_comm;
	prepare_comm(s_comm, expected);
	s_comm.n_ctrl_received = 9;
	auto close_msg = make_close(9);
	auto before = snapshot(s_comm);

	s_comm.peer_addresses_valid = false;
	assert_always(s_comm.accept_close_message(&close_msg, 0, expected,
						  true, true) != 0);
	assert_state_unchanged(s_comm, before);

	s_comm.peer_addresses_valid = true;
	assert_always(s_comm.accept_close_message(&close_msg, 1, expected,
						  true, true) != 0);
	assert_state_unchanged(s_comm, before);

	s_comm.num_control_rails = 0;
	assert_always(s_comm.accept_close_message(&close_msg, 0, expected,
						  true, true) != 0);
	assert_state_unchanged(s_comm, before);
}

static void test_source_matching()
{
	const fi_addr_t expected = 0x1234;
	nccl_net_ofi_rdma_send_comm s_comm;
	prepare_comm(s_comm, expected);
	s_comm.n_ctrl_received = 9;
	auto close_msg = make_close(9);
	auto before = snapshot(s_comm);

	assert_always(s_comm.accept_close_message(&close_msg, 0, FI_ADDR_NOTAVAIL,
						  true, true) != 0);
	assert_state_unchanged(s_comm, before);

	assert_always(s_comm.accept_close_message(&close_msg, 0, expected + 1,
						  true, true) != 0);
	assert_state_unchanged(s_comm, before);

	s_comm.control_rails[0].remote_addr = FI_ADDR_NOTAVAIL;
	assert_always(s_comm.accept_close_message(&close_msg, 0, expected,
						  true, true) != 0);
	assert_state_unchanged(s_comm, before);

	s_comm.control_rails[0].remote_addr = expected;
	assert_always(s_comm.accept_close_message(&close_msg, 0, expected,
						  true, true) == 0);
	assert_always(s_comm.received_close_message);
	assert_always(s_comm.n_ctrl_expected == 9);
	assert_always(s_comm.n_ctrl_received == 9);
}

static void test_duplicate_close()
{
	const fi_addr_t expected = 0x1234;
	nccl_net_ofi_rdma_send_comm s_comm;
	prepare_comm(s_comm, expected);
	s_comm.n_ctrl_received = 9;

	auto first = make_close(10);
	assert_always(s_comm.accept_close_message(&first, 0, expected, true, true) == 0);
	auto accepted_state = snapshot(s_comm);
	assert_always(accepted_state.received_close_message);
	assert_always(accepted_state.n_ctrl_expected == 10);

	auto identical = make_close(10);
	assert_always(s_comm.accept_close_message(&identical, 0, expected, true, true) != 0);
	assert_state_unchanged(s_comm, accepted_state);

	auto different = make_close(11);
	assert_always(s_comm.accept_close_message(&different, 0, expected, true, true) != 0);
	assert_state_unchanged(s_comm, accepted_state);
}

static void test_counter_boundaries()
{
	const fi_addr_t expected = 0x1234;
	const uint64_t n = 100;
	nccl_net_ofi_rdma_send_comm s_comm;
	prepare_comm(s_comm, expected);
	s_comm.n_ctrl_received = n;

	struct counter_case {
		uint64_t ctrl_counter;
		bool accepted;
	} cases[] = {
		{n - 1, false},
		{n, true},
		{n + NCCL_OFI_MAX_REQUESTS, true},
		{n + NCCL_OFI_MAX_REQUESTS + 1, false},
		{UINT64_MAX, false},
	};

	for (const auto &tc : cases) {
		s_comm.received_close_message = false;
		s_comm.n_ctrl_expected = 0;
		auto before = snapshot(s_comm);
		auto close_msg = make_close(tc.ctrl_counter);

		int ret = s_comm.accept_close_message(&close_msg, 0, expected,
						      true, true);
		if (tc.accepted) {
			assert_always(ret == 0);
			assert_always(s_comm.received_close_message);
			assert_always(s_comm.n_ctrl_expected == tc.ctrl_counter);
			assert_always(s_comm.n_ctrl_received == n);
		} else {
			assert_always(ret != 0);
			assert_state_unchanged(s_comm, before);
		}
	}
}

static void test_default_timeout()
{
	assert_always(ofi_nccl_close_timeout_ms() == NCCL_OFI_DEFAULT_CLOSE_TIMEOUT_MS);
	assert_always(NCCL_OFI_DEFAULT_CLOSE_TIMEOUT_MS == 5000);
}

} // namespace

int main(int argc, char *argv[])
{
	(void)argc;
	(void)argv;

	/* This process must observe the built-in default, not a caller override. */
	unsetenv("OFI_NCCL_CLOSE_TIMEOUT_MS");
	unit_test_init();

	test_wire_layout();
	test_local_disable_and_source_auth_gate();
	test_readiness_and_rail_validation();
	test_source_matching();
	test_duplicate_close();
	test_counter_boundaries();
	test_default_timeout();

	printf("PASS: rdma_close\n");
	return 0;
}