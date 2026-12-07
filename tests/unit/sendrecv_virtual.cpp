/*
 * Copyright (c) 2026      Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include "unit_test.h"
#include "nccl_ofi.h"
#include "nccl_ofi_assert.h"
#include "nccl_ofi_sendrecv.h"


static const uint64_t min_stripe = 128 * 1024;


static void stripe_schedule_test()
{
	/* A zero-byte message carries one empty stripe */
	sendrecv_stripe_schedule empty = sendrecv_make_stripe_schedule(0, 4, min_stripe);
	assert_always(empty.count == 1);
	assert_always(sendrecv_stripe_offset(empty, 0) == 0);
	assert_always(sendrecv_stripe_length(empty, 0, 0) == 0);

	/* Messages up to the minimum stripe size are sent whole */
	assert_always(sendrecv_make_stripe_schedule(1, 4, min_stripe).count == 1);
	assert_always(sendrecv_make_stripe_schedule(min_stripe, 4, min_stripe).count == 1);

	/* The count grows with size and is capped by the rail count */
	assert_always(sendrecv_make_stripe_schedule(2 * min_stripe, 4, min_stripe).count == 2);
	assert_always(sendrecv_make_stripe_schedule(64 * min_stripe, 4, min_stripe).count == 4);
	assert_always(sendrecv_make_stripe_schedule(64 * min_stripe, 3, min_stripe).count == 3);

	/* Stripes tile the message exactly, aligned, with no empty stripe */
	for (uint16_t rails = 1; rails <= SENDRECV_MAX_NUM_RAILS; rails++) {
		for (size_t size = 1; size < 40000; size += 37) {
			sendrecv_stripe_schedule schedule =
				sendrecv_make_stripe_schedule(size, rails, 256);
			assert_always(schedule.count >= 1 && schedule.count <= rails);
			size_t covered = 0;
			for (uint16_t i = 0; i < schedule.count; i++) {
				size_t offset = sendrecv_stripe_offset(schedule, i);
				size_t length = sendrecv_stripe_length(schedule, size, i);
				assert_always(offset == covered);
				assert_always(length != 0);
				assert_always(offset % SENDRECV_STRIPE_ALIGNMENT == 0);
				covered += length;
			}
			assert_always(covered == size);
		}
	}
}


static void tag_layout_test()
{
	assert_always(SENDRECV_TAG_WIDTH == 43);

	const uint32_t comm_id = 0x7abcdef1u;
	uint64_t head = sendrecv_make_tag(true, false, 5, 0, 0, comm_id);
	uint64_t stripe = sendrecv_make_tag(false, true, 5, 3, 3, comm_id);

	assert_always((head & SENDRECV_TAG_COMM_ID_MASK) == comm_id);
	assert_always(sendrecv_tag_seq(head) == 5 && sendrecv_tag_seq(stripe) == 5);
	assert_always(sendrecv_tag_seq(sendrecv_make_tag(true, false, 69, 0, 0, comm_id)) == 5);
	assert_always(((head | stripe) >> SENDRECV_TAG_WIDTH) == 0);
	assert_always(head != stripe);

	/* STRIPE tags never equal a SINGLE_RAIL raw COMM_ID tag */
	assert_always(head != comm_id && stripe != comm_id);

	/* Four stripes fit because CNT stores the count minus one */
	assert_always(((sendrecv_make_tag(false, true, 0, 3, 3, 0) & SENDRECV_TAG_MASK_CNT) >>
		       SENDRECV_TAG_CNT_SHIFT) == 3);

	/* The primary rail depends only on SEQ, for any rail count */
	for (uint16_t rails = 1; rails <= SENDRECV_MAX_NUM_RAILS; rails++) {
		for (uint64_t index = 0; index < 4 * SENDRECV_SEQ_SPACE; index++) {
			uint64_t seq = index % SENDRECV_SEQ_SPACE;
			assert_always(sendrecv_primary_rail(seq, rails) ==
				      sendrecv_primary_rail((index + SENDRECV_SEQ_SPACE) %
							    SENDRECV_SEQ_SPACE, rails));
		}
	}
}


static void window_test()
{
	sendrecv_window window;

	for (uint64_t index = 0; index < SENDRECV_WINDOW_SIZE; index++) {
		assert_always(window.admit());
		assert_always(window.take() == index);
	}
	assert_always(!window.admit());

	/* A later completion does not free a slot while an earlier one is outstanding */
	window.complete(1);
	assert_always(!window.admit() && window.oldest_unreclaimed() == 0);
	window.complete(0);
	assert_always(window.oldest_unreclaimed() == 2 && window.admit());

	/* Several SEQ wraps with messages completing out of order */
	sendrecv_window sliding;
	std::deque<uint64_t> outstanding;
	for (int round = 0; round < 1000; round++) {
		while (sliding.admit() && outstanding.size() < 9) {
			outstanding.push_back(sliding.take());
		}
		size_t pick = static_cast<size_t>(round * 7) % outstanding.size();
		uint64_t index = outstanding[pick];
		outstanding.erase(outstanding.begin() + static_cast<long>(pick));
		sliding.complete(index);
		for (uint64_t live : outstanding) {
			assert_always(live - sliding.oldest_unreclaimed() < SENDRECV_WINDOW_SIZE);
		}
	}
}


static sendrecv_conn_msg make_request(sendrecv_mode mode, uint16_t num_rails)
{
	sendrecv_conn_msg msg;
	sendrecv_conn_msg_init(&msg, mode, num_rails, 0, min_stripe);
	for (uint16_t rail = 0; rail < num_rails; rail++) {
		memset(msg.ep_names[rail].ep_name, 0x40 + rail, MAX_EP_ADDR);
		msg.ep_names[rail].ep_name_len = MAX_EP_ADDR - rail;
	}
	return msg;
}


static int decode(const sendrecv_conn_msg &msg, bool is_response, sendrecv_conn_info *info)
{
	return sendrecv_conn_msg_decode(&msg, sizeof(msg), is_response, min_stripe, info);
}


static void conn_msg_validation_test()
{
	sendrecv_conn_info info;

	/* Valid extended request */
	sendrecv_conn_msg request = make_request(sendrecv_mode::STRIPE, 3);
	assert_always(decode(request, false, &info) == 0);
	assert_always(!info.legacy && info.mode == sendrecv_mode::STRIPE && info.num_rails == 3);
	assert_always(info.min_stripe_size == min_stripe);
	for (uint16_t rail = 0; rail < 3; rail++) {
		assert_always(info.ep_names[rail].addr_len == static_cast<size_t>(MAX_EP_ADDR - rail));
		assert_always(info.ep_names[rail].addr[0] == 0x40 + rail);
	}

	/* Legacy message, recognized by size before its contents */
	nccl_ofi_connection_info_t legacy = {};
	memset(legacy.ep_name, 0x7f, sizeof(legacy.ep_name));
	legacy.ep_namelen = 20;
	legacy.tag = 0x123456789ULL;
	assert_always(sendrecv_conn_msg_decode(&legacy, sizeof(legacy), true, min_stripe,
					       &info) == 0);
	assert_always(info.legacy && info.mode == sendrecv_mode::SINGLE_RAIL);
	assert_always(info.num_rails == 1 && info.comm_id == 0x123456789ULL);
	assert_always(info.ep_names[0].addr_len == 20);

	/* Wrong magic, version, and length */
	sendrecv_conn_msg bad = request;
	bad.magic ^= 1;
	assert_always(decode(bad, false, &info) == -EPROTO);
	bad = request;
	bad.version = SENDRECV_CONN_MSG_VERSION + 1;
	assert_always(decode(bad, false, &info) == -EPROTO);
	bad = request;
	bad.length = sizeof(bad) - 8;
	assert_always(decode(bad, false, &info) == -EPROTO);
	assert_always(sendrecv_conn_msg_decode(&request, sizeof(request) - 8, false, min_stripe,
					       &info) == -EPROTO);
	assert_always(sendrecv_conn_msg_decode(&request, 4, false, min_stripe, &info) == -EPROTO);

	/* Unknown mode; REJECT only valid in a response */
	bad = request;
	bad.mode = 1;
	assert_always(decode(bad, false, &info) == -EPROTO);
	bad.mode = 77;
	assert_always(decode(bad, true, &info) == -EPROTO);
	bad = request;
	bad.mode = static_cast<uint16_t>(sendrecv_mode::REJECT);
	assert_always(decode(bad, false, &info) == -EPROTO);
	assert_always(decode(bad, true, &info) == 0 && info.mode == sendrecv_mode::REJECT);

	/* Rail counts */
	bad = make_request(sendrecv_mode::STRIPE, 1);
	bad.num_rails = 0;
	assert_always(decode(bad, false, &info) == -EPROTO);
	bad.num_rails = SENDRECV_MAX_NUM_RAILS + 1;
	assert_always(decode(bad, false, &info) == -EPROTO);
	bad = make_request(sendrecv_mode::SINGLE_RAIL, 2);
	assert_always(decode(bad, false, &info) == -EPROTO);
	assert_always(decode(make_request(sendrecv_mode::SINGLE_RAIL, 1), false, &info) == 0);

	/* Endpoint name length */
	bad = request;
	bad.ep_names[2].ep_name_len = MAX_EP_ADDR + 1;
	assert_always(decode(bad, false, &info) == -EPROTO);

	/* Stripe size must match for STRIPE only */
	bad = request;
	bad.min_stripe_size = min_stripe * 2;
	assert_always(decode(bad, false, &info) == -EPROTO);
	bad = make_request(sendrecv_mode::SINGLE_RAIL, 1);
	bad.min_stripe_size = 0;
	assert_always(decode(bad, false, &info) == 0);
}


static void negotiation_test()
{
	sendrecv_conn_info request;
	sendrecv_negotiated result;

	/* Virtual with virtual: STRIPE over the common rails */
	assert_always(decode(make_request(sendrecv_mode::STRIPE, 4), false, &request) == 0);
	result = sendrecv_conn_negotiate(2, request);
	assert_always(result.mode == sendrecv_mode::STRIPE && result.num_rails == 2);
	result = sendrecv_conn_negotiate(4, request);
	assert_always(result.mode == sendrecv_mode::STRIPE && result.num_rails == 4);

	/* Fewer than two common rails downgrades */
	assert_always(decode(make_request(sendrecv_mode::STRIPE, 1), false, &request) == 0);
	result = sendrecv_conn_negotiate(3, request);
	assert_always(result.mode == sendrecv_mode::SINGLE_RAIL && result.num_rails == 1);

	/* SINGLE_RAIL and legacy (physical or older) peers */
	assert_always(decode(make_request(sendrecv_mode::SINGLE_RAIL, 1), false, &request) == 0);
	result = sendrecv_conn_negotiate(3, request);
	assert_always(result.mode == sendrecv_mode::SINGLE_RAIL && result.num_rails == 1);
	request = sendrecv_conn_info();
	request.legacy = true;
	request.num_rails = 1;
	result = sendrecv_conn_negotiate(4, request);
	assert_always(result.mode == sendrecv_mode::SINGLE_RAIL && result.num_rails == 1);
}


static void conn_resp_check_test()
{
	sendrecv_conn_info response;

	/* The sender adopts what the receiver decided */
	assert_always(decode(make_request(sendrecv_mode::STRIPE, 2), true, &response) == 0);
	assert_always(sendrecv_conn_resp_check(false, 3, response) == 0);
	assert_always(decode(make_request(sendrecv_mode::SINGLE_RAIL, 1), true, &response) == 0);
	assert_always(sendrecv_conn_resp_check(false, 3, response) == 0);

	/* More rails than the sender has, or STRIPE on one rail */
	assert_always(decode(make_request(sendrecv_mode::STRIPE, 4), true, &response) == 0);
	assert_always(sendrecv_conn_resp_check(false, 3, response) == -EPROTO);
	assert_always(decode(make_request(sendrecv_mode::STRIPE, 1), true, &response) == 0);
	assert_always(sendrecv_conn_resp_check(false, 3, response) == -EPROTO);

	/* Rejection */
	assert_always(decode(make_request(sendrecv_mode::REJECT, 0), true, &response) == 0);
	assert_always(sendrecv_conn_resp_check(false, 3, response) == -ECONNREFUSED);

	/* The response must use the format of the request */
	nccl_ofi_connection_info_t legacy = {};
	assert_always(sendrecv_conn_msg_decode(&legacy, sizeof(legacy), true, min_stripe,
					       &response) == 0);
	assert_always(sendrecv_conn_resp_check(true, 3, response) == 0);
	assert_always(sendrecv_conn_resp_check(false, 3, response) == -EPROTO);
	assert_always(decode(make_request(sendrecv_mode::SINGLE_RAIL, 1), true, &response) == 0);
	assert_always(sendrecv_conn_resp_check(true, 3, response) == -EPROTO);
}


static void fusion_groups_test()
{
	using groups_t = std::vector<std::vector<int>>;

	/* One NIC per GPU emits nothing */
	assert_always(sendrecv_fusion_split_groups(groups_t{{0}, {1}, {2}}).empty());
	assert_always(sendrecv_fusion_split_groups(groups_t{}).empty());

	/* Two to four NICs per GPU emit one group per GPU */
	groups_t chunks = sendrecv_fusion_split_groups(groups_t{{0, 1}, {2}, {3, 4, 5, 6}});
	assert_always(chunks == (groups_t{{0, 1}, {3, 4, 5, 6}}));

	/* More than four are split into near-equal groups of at most four */
	chunks = sendrecv_fusion_split_groups(groups_t{{0, 1, 2, 3, 4}});
	assert_always(chunks == (groups_t{{0, 1, 2}, {3, 4}}));
	chunks = sendrecv_fusion_split_groups(groups_t{{0, 1, 2, 3, 4, 5, 6, 7}});
	assert_always(chunks == (groups_t{{0, 1, 2, 3}, {4, 5, 6, 7}}));
	chunks = sendrecv_fusion_split_groups(groups_t{{0, 1, 2, 3, 4, 5, 6, 7, 8}});
	assert_always(chunks == (groups_t{{0, 1, 2}, {3, 4, 5}, {6, 7, 8}}));
	for (const auto &chunk : sendrecv_fusion_split_groups(
		     groups_t{{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}})) {
		assert_always(chunk.size() >= 2 && chunk.size() <= SENDRECV_MAX_NUM_RAILS);
	}

	std::vector<std::vector<std::string>> names = {{"rdmap16s27", "rdmap32s27"},
						       {"rdmap48s27", "rdmap64s27"}};
	assert_always(sendrecv_fusion_force_merge_value(names) ==
		      "rdmap16s27,rdmap32s27;rdmap48s27,rdmap64s27");
	assert_always(sendrecv_fusion_force_merge_value({}).empty());
}


static void rail_support_test()
{
	struct fi_info *info = fi_allocinfo();
	assert_always(info != nullptr);
	const char *reason = nullptr;

	info->ep_attr->mem_tag_format = (1ULL << 48) - 1;
	info->domain_attr->cq_data_size = 8;
	info->tx_attr->msg_order = FI_ORDER_SAS;
	info->rx_attr->msg_order = FI_ORDER_SAS;
	assert_always(sendrecv_vdevice_rail_supported(info, &reason));

	info->ep_attr->mem_tag_format = (1ULL << 42) - 1;
	assert_always(!sendrecv_vdevice_rail_supported(info, &reason) && reason != nullptr);
	info->ep_attr->mem_tag_format = (1ULL << 43) - 1;
	assert_always(sendrecv_vdevice_rail_supported(info, &reason));

	info->domain_attr->cq_data_size = 4;
	assert_always(!sendrecv_vdevice_rail_supported(info, &reason));
	info->domain_attr->cq_data_size = 8;

	info->rx_attr->msg_order = 0;
	assert_always(!sendrecv_vdevice_rail_supported(info, &reason));

	fi_freeinfo(info);
}


int main(int argc, char *argv[])
{
	unit_test_init();

	stripe_schedule_test();
	tag_layout_test();
	window_test();
	conn_msg_validation_test();
	negotiation_test();
	conn_resp_check_test();
	fusion_groups_test();
	rail_support_test();

	printf("Test completed successfully\n");
	return 0;
}
