/*
 * Copyright (c) 2026      Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <new>
#include <vector>

#include <rdma/fabric.h>
#include <rdma/fi_eq.h>
#include <rdma/fi_errno.h>

#include "unit_test.h"
#include "nccl_ofi_assert.h"
#include "nccl_ofi_log.h"
#include "rdma/gin/nccl_ofi_gin_reqs.h"

/*
 * Test of the error-completion path shared by all GIN operation requests:
 * op_req_ctx::handle_error_entry() must call the request's
 * handle_error_completion() once, must not touch the request afterwards, and
 * must return the result of the hook. The default hook reports the error.
 *
 * Also a test of the retry loop of the pending queue: a post that fails with
 * an error other than -FI_EAGAIN goes to handle_post_error(), and a request
 * that released itself leaves the queue.
 */

/* Number of warnings logged, to check that an error is logged once */
static int num_warns = 0;

static void counting_logger(ncclDebugLogLevel level,
			    unsigned long /*flags*/,
			    const char *filefunc,
			    int line,
			    const char *fmt,
			    ...)
{
	va_list vargs;

	if (level != NCCL_LOG_WARN) {
		return;
	}

	num_warns++;
	printf("WARN: Function: %s Line: %d: ", filefunc, line);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat=2"
	va_start(vargs, fmt);
	vprintf(fmt, vargs);
	printf("\n");
	va_end(vargs);
#pragma GCC diagnostic pop
}

static const char *cq_strerror(struct fid_cq * /*cq*/, int /*prov_errno*/,
			       const void * /*err_data*/, char * /*buf*/, size_t /*len*/)
{
	return "unit test error";
}

static struct fi_ops_cq cq_ops;
static struct fid_cq cq;

/* Request without an error hook, as most request types are. post() returns
   the next code of a script, or 0 when the script is empty. */
class plain_req : public nccl_net_ofi_gin_op_req_t {
public:
	plain_req() = default;

	plain_req(std::vector<int> post_rcs_arg, int &num_posts_arg)
	    : post_rcs(std::move(post_rcs_arg)), num_posts(&num_posts_arg)
	{
	}

	int post() override
	{
		int rc = 0;

		if (num_posts != nullptr) {
			(*num_posts)++;
		}
		if (next_post < post_rcs.size()) {
			rc = post_rcs[next_post++];
		}
		return rc;
	}

	int handle_cq_entry(struct fi_cq_entry * /*cq_entry_base*/, fi_addr_t /*src_addr*/,
			    uint16_t /*rail_id*/) override
	{
		num_completions++;
		return 0;
	}

	nccl_net_ofi_gin_context *get_ctx()
	{
		return &ctx;
	}

	int num_completions = 0;

private:
	std::vector<int> post_rcs;
	size_t next_post = 0;
	int *num_posts = nullptr;
};

/* Request that releases itself on any completion and on a failed post, as
   the send requests do. If enotconn_benign is set, a post that fails with
   -FI_ENOTCONN is not an error, as for an ACK send. The counters live outside
   the request because it is gone afterwards. */
class self_release_req : public plain_req {
public:
	self_release_req(int &num_released_arg, int &num_hook_calls_arg)
	    : num_released(num_released_arg), num_hook_calls(num_hook_calls_arg)
	{
	}

	self_release_req(int &num_released_arg,
			 int &num_hook_calls_arg,
			 std::vector<int> post_rcs_arg,
			 int &num_posts_arg,
			 bool enotconn_benign_arg)
	    : plain_req(std::move(post_rcs_arg), num_posts_arg), num_released(num_released_arg),
	      num_hook_calls(num_hook_calls_arg), enotconn_benign(enotconn_benign_arg)
	{
	}

	int handle_cq_entry(struct fi_cq_entry * /*cq_entry_base*/, fi_addr_t /*src_addr*/,
			    uint16_t /*rail_id*/) override
	{
		release();
		return 0;
	}

	int handle_error_completion(struct fid_cq *cq_arg,
				    struct fi_cq_err_entry *err_entry) override
	{
		int ret = nccl_net_ofi_gin_op_req_t::handle_error_completion(cq_arg, err_entry);

		num_hook_calls++;
		release();
		return ret;
	}

	int handle_post_error(int rc, bool *released) override
	{
		if (rc == -FI_ENOTCONN && enotconn_benign) {
			rc = 0;
		}

		num_hook_calls++;
		release();
		*released = true;
		return rc;
	}

private:
	void release()
	{
		num_released++;
		this->~self_release_req();
		/* Make any later use of the request fail loudly */
		memset(static_cast<void *>(this), 0xff, sizeof(*this));
	}

	int &num_released;
	int &num_hook_calls;
	bool enotconn_benign = false;
};

static int deliver_error(nccl_net_ofi_gin_context *ctx, int err)
{
	struct fi_cq_err_entry err_entry = {};
	err_entry.err = err;
	err_entry.prov_errno = 1;

	return ctx->handle_error_entry(&cq, &err_entry, 0);
}

static void test_default_hook()
{
	plain_req req;

	num_warns = 0;
	assert_always(deliver_error(req.get_ctx(), FI_EIO) == -FI_EIO);
	assert_always(num_warns == 1);
	assert_always(deliver_error(req.get_ctx(), FI_ECANCELED) == 0);
	assert_always(num_warns == 1);
	assert_always(req.num_completions == 0);
}

static void test_error_releases_once()
{
	alignas(self_release_req) unsigned char storage[sizeof(self_release_req)];
	int num_released = 0;
	int num_hook_calls = 0;

	auto *req = new (storage) self_release_req(num_released, num_hook_calls);

	/* The error is released by the hook and still reported */
	assert_always(deliver_error(req->get_ctx(), FI_EIO) == -FI_EIO);
	assert_always(num_hook_calls == 1);
	assert_always(num_released == 1);
}

static void test_success_does_not_call_hook()
{
	alignas(self_release_req) unsigned char storage[sizeof(self_release_req)];
	int num_released = 0;
	int num_hook_calls = 0;
	struct fi_cq_data_entry cq_entry = {};

	auto *req = new (storage) self_release_req(num_released, num_hook_calls);

	assert_always(req->get_ctx()->handle_cq_entry(
			      reinterpret_cast<struct fi_cq_entry *>(&cq_entry), FI_ADDR_UNSPEC,
			      0) == 0);
	assert_always(num_hook_calls == 0);
	assert_always(num_released == 1);
}

static void test_canceled_releases()
{
	alignas(self_release_req) unsigned char storage[sizeof(self_release_req)];
	int num_released = 0;
	int num_hook_calls = 0;

	auto *req = new (storage) self_release_req(num_released, num_hook_calls);

	/* FI_ECANCELED is not an error, but the request is still finished */
	num_warns = 0;
	assert_always(deliver_error(req->get_ctx(), FI_ECANCELED) == 0);
	assert_always(num_warns == 0);
	assert_always(num_hook_calls == 1);
	assert_always(num_released == 1);
}

static void test_retry_eagain_then_error_releases()
{
	alignas(self_release_req) unsigned char storage[sizeof(self_release_req)];
	int num_released = 0;
	int num_hook_calls = 0;
	int num_posts = 0;
	std::deque<nccl_net_ofi_gin_op_req_t *> queue;

	queue.push_back(new (storage) self_release_req(
		num_released, num_hook_calls, { -FI_EAGAIN, -FI_EIO }, num_posts, false));

	/* -FI_EAGAIN keeps the request queued */
	assert_always(nccl_ofi_gin_retry_pending_reqs(queue) == 0);
	assert_always(queue.size() == 1);
	assert_always(num_hook_calls == 0);
	assert_always(num_released == 0);

	/* The failed retry releases the request once and reports the error */
	assert_always(nccl_ofi_gin_retry_pending_reqs(queue) == -FI_EIO);
	assert_always(queue.empty());
	assert_always(num_posts == 2);
	assert_always(num_hook_calls == 1);
	assert_always(num_released == 1);
}

static void test_retry_benign_error_continues()
{
	alignas(self_release_req) unsigned char storage[sizeof(self_release_req)];
	int num_released = 0;
	int num_hook_calls = 0;
	int num_posts_a = 0;
	int num_posts_b = 0;
	plain_req req_b({ 0 }, num_posts_b);
	std::deque<nccl_net_ofi_gin_op_req_t *> queue;

	queue.push_back(new (storage) self_release_req(
		num_released, num_hook_calls, { -FI_ENOTCONN }, num_posts_a, true));
	queue.push_back(&req_b);

	/* The benign error releases the request and the loop goes on */
	assert_always(nccl_ofi_gin_retry_pending_reqs(queue) == 0);
	assert_always(queue.empty());
	assert_always(num_posts_a == 1);
	assert_always(num_hook_calls == 1);
	assert_always(num_released == 1);
	assert_always(num_posts_b == 1);
}

static void test_retry_fatal_error_stops()
{
	alignas(self_release_req) unsigned char storage[sizeof(self_release_req)];
	int num_released = 0;
	int num_hook_calls = 0;
	int num_posts_a = 0;
	int num_posts_b = 0;
	plain_req req_b({ 0 }, num_posts_b);
	std::deque<nccl_net_ofi_gin_op_req_t *> queue;

	queue.push_back(new (storage) self_release_req(
		num_released, num_hook_calls, { -FI_ENOTCONN }, num_posts_a, false));
	queue.push_back(&req_b);

	/* The released request leaves the queue, the next one stays */
	assert_always(nccl_ofi_gin_retry_pending_reqs(queue) == -FI_ENOTCONN);
	assert_always(queue.size() == 1);
	assert_always(queue.front() == &req_b);
	assert_always(num_hook_calls == 1);
	assert_always(num_released == 1);
	assert_always(num_posts_b == 0);
}

static void test_retry_default_hook_keeps_req()
{
	int num_posts = 0;
	plain_req req({ -FI_EIO }, num_posts);
	std::deque<nccl_net_ofi_gin_op_req_t *> queue;

	queue.push_back(&req);

	/* A request that did not release itself stays in the queue */
	assert_always(nccl_ofi_gin_retry_pending_reqs(queue) == -FI_EIO);
	assert_always(queue.size() == 1);
	assert_always(queue.front() == &req);
	assert_always(num_posts == 1);
}

static void test_retry_eagain_stops()
{
	int num_posts_a = 0;
	int num_posts_b = 0;
	plain_req req_a({ -FI_EAGAIN }, num_posts_a);
	plain_req req_b({ 0 }, num_posts_b);
	std::deque<nccl_net_ofi_gin_op_req_t *> queue;

	queue.push_back(&req_a);
	queue.push_back(&req_b);

	/* -FI_EAGAIN keeps the order: nothing after it is posted */
	assert_always(nccl_ofi_gin_retry_pending_reqs(queue) == 0);
	assert_always(queue.size() == 2);
	assert_always(num_posts_a == 1);
	assert_always(num_posts_b == 0);
}

int main(int argc, char *argv[])
{
	unit_test_init();
	ofi_log_function = counting_logger;

	cq_ops.size = sizeof(cq_ops);
	cq_ops.strerror = cq_strerror;
	cq.ops = &cq_ops;

	test_default_hook();
	test_error_releases_once();
	test_success_does_not_call_hook();
	test_canceled_releases();
	test_retry_eagain_then_error_releases();
	test_retry_benign_error_continues();
	test_retry_fatal_error_stops();
	test_retry_default_hook_keeps_req();
	test_retry_eagain_stops();

	return 0;
}
