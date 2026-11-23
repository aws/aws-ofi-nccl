/*
 * Copyright (c) 2026, Hewlett Packard Enterprise Development LP.
 */

#include "config.h"

#include "rdma/gin/nccl_ofi_gin_flow_posted_recv.h"
#include "rdma/gin/nccl_ofi_gin.h"

void gin_flow_posted_recv::init_peer(nccl_ofi_gin_peer_rank_info &peer, uint32_t nranks)
{
	(void)nranks;
	peer.current_window_limit = GIN_IMM_SEQ_MASK + 1;
}

int gin_flow_posted_recv::prepare_tx(
	nccl_ofi_gin_peer_rank_info &peer,
	gin_tx_flow_decision &decision,
	gin_flow_context &ctx,
	std::unique_lock<std::mutex> &ep_lock)
{
	uint32_t outstanding = gin_cursor_delta(peer.tx_head, peer.tx_tail);
	/* Wait for a free TX window slot, driving CQ progress and draining
	   GDRCopy completions so received ACKs can advance tx_tail. */
	while (OFI_UNLIKELY(outstanding >= (uint32_t)(GIN_IMM_SEQ_MASK + 1))) {
		int ret = ctx.progress(ep_lock);
		if (OFI_UNLIKELY(ret != 0)) {
			return ret;
		}
		outstanding = gin_cursor_delta(peer.tx_head, peer.tx_tail);
	}

	/* For SIGNAL, PUT-SIGNAL and PUT-only, request ACKs only once the window
	   is half full, spaced by the GIN_ACK_INTERVAL counter. This hysteresis
	   avoids flooding the receiver with ACKs. */
	if (OFI_UNLIKELY(outstanding >= GIN_ACK_REQ_THRESHOLD)) {
		if (OFI_UNLIKELY(peer.consecutive_puts_without_ack++ >= GIN_ACK_INTERVAL)) {
			decision.request_ack = true;
			peer.consecutive_puts_without_ack = 0;
		}
	}

	return 0;
}

void gin_flow_posted_recv::prepare_ack(
	const nccl_ofi_gin_peer_rank_info &peer,
	uint32_t rx_consumed, gin_ack_msg_t &ack)
{
	peer.fill_ack_header(rx_consumed, ack);
}

void gin_flow_posted_recv::process_ack(nccl_ofi_gin_peer_rank_info &peer,
				       const gin_ack_msg_t &ack,
				       bool is_newest_ack)
{
	(void)is_newest_ack;
	if (peer.has_pending_ack_request &&
	    gin_cursor_delta(ack.rx_consumed, peer.last_ack_requested_seq) <=
		    GIN_RX_CONSUMED_HALF) {
		peer.has_pending_ack_request = false;
	}
}
