/*
 * Copyright (c) 2024-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <stdio.h>
#include <string.h>

#include "unit_test.h"
#include "nccl_ofi.h"

#include "platform-aws.h"
#include "nccl_ofi_api.h"
#include "nccl_ofi_environ.h"

// Test class to access protected methods
class TestablePlatformAWS : public PlatformAWS {
public:
	TestablePlatformAWS() : PlatformAWS(nullptr) {}
	using PlatformAWS::get_platform_map;
	using PlatformAWS::get_platform_entry;
	using PlatformAWS::ec2_platform_data;
#if HAVE_CUDA
	using PlatformAWS::configure_gdrcopy;
#endif
};

/* check that we get the expected response for all our known platforms */
static int check_value(const TestablePlatformAWS::ec2_platform_data *platform_data_list, const size_t len,
		       const char *platform_type, const char *expected_value)
{
	const TestablePlatformAWS::ec2_platform_data *entry = TestablePlatformAWS::get_platform_entry(platform_type,
												 platform_data_list,
												 len);

	if (NULL == entry && expected_value != NULL) {
		printf("Got NULL reply, expected %s\n", expected_value);
		return 1;
	} else if (NULL != entry && expected_value == NULL) {
		printf("Got reply %s, expected NULL\n", entry->name);
		return 1;
	} else if (NULL == entry && expected_value == NULL) {
		return 0;
	} else if (0 != strcmp(entry->name, expected_value)) {
		printf("Got reply %s, expected %s\n", entry->name, expected_value);
		return 1;
	}

	return 0;
}

/* check that a platform entry advertises the expected efa_hw_comp_cntr
 * (GDAKI) value. Only P5en / P6-B200 / P6-B300 opt in; everything else defaults false. */
static int check_gdaki_flag(const TestablePlatformAWS::ec2_platform_data *platform_data_list,
			    const size_t len, const char *platform_type, bool expected)
{
	const TestablePlatformAWS::ec2_platform_data *entry =
		TestablePlatformAWS::get_platform_entry(platform_type, platform_data_list, len);

	if (NULL == entry) {
		printf("check_gdaki_flag: no entry for %s\n", platform_type);
		return 1;
	}
	if (entry->efa_hw_comp_cntr != expected) {
		printf("efa_hw_comp_cntr for %s: got %d, expected %d\n",
		       platform_type, (int)entry->efa_hw_comp_cntr, (int)expected);
		return 1;
	}
	return 0;
}

static int check_gdaki_flags(void)
{
	const TestablePlatformAWS::ec2_platform_data *platform_data_list;
	size_t len;
	int ret = 0;
	TestablePlatformAWS platform;

	platform_data_list = platform.get_platform_map(&len);

	/* Opted in. */
	ret += check_gdaki_flag(platform_data_list, len, "p5en.48xlarge", true);
	ret += check_gdaki_flag(platform_data_list, len, "p6-b200.48xlarge", true);
	ret += check_gdaki_flag(platform_data_list, len, "p6-b300.48xlarge", true);
	ret += check_gdaki_flag(platform_data_list, len, "p7-verarubin.88xlarge", true);
	ret += check_gdaki_flag(platform_data_list, len, "p7n-verarubin.88xlarge", true);
	/* Not opted in. */
	ret += check_gdaki_flag(platform_data_list, len, "p5.48xlarge", false);
	ret += check_gdaki_flag(platform_data_list, len, "p5e.48xlarge", false);
	ret += check_gdaki_flag(platform_data_list, len, "p4d.24xlarge", false);
	ret += check_gdaki_flag(platform_data_list, len, "trn2.48xlarge", false);
	ret += check_gdaki_flag(platform_data_list, len, "p6e-gb200.36xlarge", false);

	return ret;
}

/* check whether a platform entry sets an environment variable to the
 * expected value (expected == NULL means the variable must not be set). */
static int check_env(const TestablePlatformAWS::ec2_platform_data *platform_data_list,
		     const size_t len, const char *platform_type, const char *name,
		     const char *expected)
{
	const TestablePlatformAWS::ec2_platform_data *entry =
		TestablePlatformAWS::get_platform_entry(platform_type, platform_data_list, len);

	if (NULL == entry) {
		printf("check_env: no entry for %s\n", platform_type);
		return 1;
	}
	auto iter = entry->env.find(name);
	if (expected == NULL) {
		if (iter != entry->env.end()) {
			printf("%s for %s: got %s, expected unset\n", name, platform_type,
			       iter->second.c_str());
			return 1;
		}
		return 0;
	}
	if (iter == entry->env.end()) {
		printf("%s for %s: unset, expected %s\n", name, platform_type, expected);
		return 1;
	}
	if (iter->second != expected) {
		printf("%s for %s: got %s, expected %s\n", name, platform_type,
		       iter->second.c_str(), expected);
		return 1;
	}
	return 0;
}

/* P6-B200 and P6-B300 hide the NVLink management HCAs from NCCL's internal IB */
static int check_ib_hca(void)
{
	const TestablePlatformAWS::ec2_platform_data *platform_data_list;
	size_t len;
	int ret = 0;
	TestablePlatformAWS platform;

	platform_data_list = platform.get_platform_map(&len);

	ret += check_env(platform_data_list, len, "p6-b200.48xlarge", "NCCL_IB_HCA", "invalid");
	ret += check_env(platform_data_list, len, "p6-b300.48xlarge", "NCCL_IB_HCA", "invalid");
	ret += check_env(platform_data_list, len, "p5en.48xlarge", "NCCL_IB_HCA", NULL);
	ret += check_env(platform_data_list, len, "p5.48xlarge", "NCCL_IB_HCA", NULL);
	ret += check_env(platform_data_list, len, "p6e-gb200.36xlarge", "NCCL_IB_HCA", NULL);

	return ret;
}

/* check that a platform entry advertises the expected enable_gdrcopy value */
static int check_gdrcopy_flag(const TestablePlatformAWS::ec2_platform_data *platform_data_list,
			      const size_t len, const char *platform_type, bool expected)
{
	const TestablePlatformAWS::ec2_platform_data *entry =
		TestablePlatformAWS::get_platform_entry(platform_type, platform_data_list, len);

	if (NULL == entry) {
		printf("check_gdrcopy_flag: no entry for %s\n", platform_type);
		return 1;
	}
	if (entry->enable_gdrcopy != expected) {
		printf("enable_gdrcopy for %s: got %d, expected %d\n",
		       platform_type, (int)entry->enable_gdrcopy, (int)expected);
		return 1;
	}
	return 0;
}

static int check_gdrcopy_flags(void)
{
	const TestablePlatformAWS::ec2_platform_data *platform_data_list;
	size_t len;
	int ret = 0;
	TestablePlatformAWS platform;

	platform_data_list = platform.get_platform_map(&len);

	/* Opted in. */
	ret += check_gdrcopy_flag(platform_data_list, len, "p6-b300.48xlarge", true);
	ret += check_gdrcopy_flag(platform_data_list, len, "p7-verarubin.88xlarge", true);
	ret += check_gdrcopy_flag(platform_data_list, len, "p7n-verarubin.88xlarge", true);
	/* Not opted in. */
	ret += check_gdrcopy_flag(platform_data_list, len, "p6-b200.48xlarge", false);
	ret += check_gdrcopy_flag(platform_data_list, len, "p6e-gb200.36xlarge", false);
	ret += check_gdrcopy_flag(platform_data_list, len, "p5en.48xlarge", false);
	ret += check_gdrcopy_flag(platform_data_list, len, "p5.48xlarge", false);
	ret += check_gdrcopy_flag(platform_data_list, len, "p4d.24xlarge", false);
	ret += check_gdrcopy_flag(platform_data_list, len, "trn2.48xlarge", false);

	return ret;
}

#if HAVE_CUDA
/* Run configure_gdrcopy() with the given net API version and report whether
 * it would add NCCL_GDRCOPY_ENABLE=1 to an environment that lacks it. */
static bool gdrcopy_enabled_for(const TestablePlatformAWS::ec2_platform_data *entry,
				int net_api_version)
{
	TestablePlatformAWS platform;
	char **orig_env = (char **)calloc(1, sizeof(char *));
	char **env = orig_env;
	bool found = false;

	env_manager::getInstance().reset();
	nccl_net_ofi_net_api_version = net_api_version;
	platform.configure_gdrcopy(entry);
	env_manager::getInstance().update_environment(&env);

	for (size_t i = 0; env[i] != NULL; i++) {
		if (0 == strcmp(env[i], "NCCL_GDRCOPY_ENABLE=1")) {
			found = true;
		}
		/* orig_env was empty, so every entry was allocated by env_manager */
		free(env[i]);
	}
	if (env != orig_env) {
		free(env);
	}
	free(orig_env);

	env_manager::getInstance().reset();
	nccl_net_ofi_net_api_version = 0;
	return found;
}

/* check that GDRCopy is enabled only for opted-in platforms and only from
 * the minimum net API version */
static int check_gdrcopy_net_version(void)
{
	const TestablePlatformAWS::ec2_platform_data *platform_data_list;
	const TestablePlatformAWS::ec2_platform_data *b300, *b200;
	size_t len;
	int ret = 0;
	TestablePlatformAWS platform;

	platform_data_list = platform.get_platform_map(&len);
	b300 = TestablePlatformAWS::get_platform_entry("p6-b300.48xlarge", platform_data_list, len);
	b200 = TestablePlatformAWS::get_platform_entry("p6-b200.48xlarge", platform_data_list, len);
	if (b300 == NULL || b200 == NULL) {
		printf("check_gdrcopy_net_version: missing platform entry\n");
		return 1;
	}

	if (gdrcopy_enabled_for(b300, 12)) {
		printf("GDRCopy enabled on p6-b300 with net API v12, expected disabled\n");
		ret++;
	}
	if (!gdrcopy_enabled_for(b300, 13)) {
		printf("GDRCopy not enabled on p6-b300 with net API v13, expected enabled\n");
		ret++;
	}
	if (gdrcopy_enabled_for(b200, 13)) {
		printf("GDRCopy enabled on p6-b200 with net API v13, expected disabled\n");
		ret++;
	}
	if (gdrcopy_enabled_for(NULL, 13)) {
		printf("GDRCopy enabled with no platform entry, expected disabled\n");
		ret++;
	}

	return ret;
}
#endif

static int check_known_platforms(void)
{
	const TestablePlatformAWS::ec2_platform_data *platform_data_list;
	size_t len;
	int ret = 0;
	TestablePlatformAWS platform;

	platform_data_list = platform.get_platform_map(&len);

	ret += check_value(platform_data_list, len, "trn1.32xlarge", "Trainium Family");
	ret += check_value(platform_data_list, len, "trn1n.32xlarge", "Trainium Family");
	ret += check_value(platform_data_list, len, "trn1.2xlarge", "Trainium Family");
	ret += check_value(platform_data_list, len, "trn2.48xlarge", "Trainium Family");
	ret += check_value(platform_data_list, len, "trn2u.48xlarge", "Trainium Family");
	ret += check_value(platform_data_list, len, "inf2.48xlarge", "inf");
	ret += check_value(platform_data_list, len, "trn3.48xlarge", "Trainium Family");
	ret += check_value(platform_data_list, len, "p3.2xlarge", NULL);
	ret += check_value(platform_data_list, len, "p3.8xlarge", NULL);
	ret += check_value(platform_data_list, len, "p3.16xlarge", NULL);
	ret += check_value(platform_data_list, len, "p3dn.24xlarge", "p3dn.24xlarge");
	ret += check_value(platform_data_list, len, "p4d.24xlarge", "p4d.24xlarge");
	ret += check_value(platform_data_list, len, "p4de.24xlarge", "p4de.24xlarge");
	ret += check_value(platform_data_list, len, "p5.4xlarge", "p5.4xlarge");
	ret += check_value(platform_data_list, len, "p5.48xlarge", "p5/p5e");
	ret += check_value(platform_data_list, len, "p5e.48xlarge", "p5/p5e");
	ret += check_value(platform_data_list, len, "p5en.48xlarge", "p5en");
	ret += check_value(platform_data_list, len, "p6-b200.48xlarge", "p6-b200");
	ret += check_value(platform_data_list, len, "p6-b300.48xlarge", "p6-b300");
	ret += check_value(platform_data_list, len, "p6e-gb200.36xlarge", "p-series");
	ret += check_value(platform_data_list, len, "p7-verarubin.88xlarge", "p7-verarubin");
	ret += check_value(platform_data_list, len, "p7n-verarubin.88xlarge", "p7-verarubin");
	ret += check_value(platform_data_list, len, "g5.48xlarge", "g5.48xlarge");
	ret += check_value(platform_data_list, len, "g6.16xlarge", NULL);
	ret += check_value(platform_data_list, len, "g7e.8xlarge", "g7e.8xlarge");
	ret += check_value(platform_data_list, len, "g7.8xlarge", NULL);
	ret += check_value(platform_data_list, len, "g7e.12xlarge", "g7e");
	ret += check_value(platform_data_list, len, "g7e.24xlarge", "g7e");
	ret += check_value(platform_data_list, len, "g7e.48xlarge", "g7e");
	ret += check_value(platform_data_list, len, "g7e.xlarge", NULL);
	ret += check_value(platform_data_list, len, "g7e.1xlarge", NULL);
	ret += check_value(platform_data_list, len, "g7e.2xlarge", NULL);
	ret += check_value(platform_data_list, len, "g7e.4xlarge", NULL);
	ret += check_value(platform_data_list, len, "g7.48xlarge", NULL);

	// obviously future platforms
	ret += check_value(platform_data_list, len, "p100.2048xlarge", "p-series");

	return ret;
}

static TestablePlatformAWS::ec2_platform_data test_map_1[] = {
	{
		.name = "first",
		.regex = "^platform-x$",
		.topology = NULL,
		.default_dup_conns = 0,
		.latency = 0.0,
		.gdr_required = false,
		.default_protocol = PROTOCOL::SENDRECV,
		.efa_hw_comp_cntr = false,
		.default_min_stripe_size = 0,
		.enable_gdrcopy = false,
		.env = {},
	},
	{
		.name = "second",
		.regex = "^platform.*",
		.topology = NULL,
		.default_dup_conns = 0,
		.latency = 0.0,
		.gdr_required = false,
		.default_protocol = PROTOCOL::RDMA,
		.efa_hw_comp_cntr = false,
		.default_min_stripe_size = 0,
		.enable_gdrcopy = false,
		.env = {},
	},
};

int main(int argc, char *argv[]) {
	int ret = 0;

	/* Force the GDAKI hw-counter override ON before any param read so
	 * config_gdaki_domain() authorizes regardless of the (unknown)
	 * unit-test host platform. */
	setenv("OFI_NCCL_GDAKI_EFA_HW_COUNTER", "on", 1);

	unit_test_init();

	/* verify we get the answer we want on real platforms */
	ret += check_known_platforms();

	/* verify the per-platform GDAKI hw-counter opt-in flags */
	ret += check_gdaki_flags();

	/* verify the per-platform NCCL_IB_HCA override */
	ret += check_ib_hca();

	/* verify the per-platform GDRCopy default and its net API version gate */
	ret += check_gdrcopy_flags();
#if HAVE_CUDA
	ret += check_gdrcopy_net_version();
#endif

	/* rows that are not opted in carry efa_hw_comp_cntr = false */
	if (test_map_1[0].efa_hw_comp_cntr != false || test_map_1[1].efa_hw_comp_cntr != false) {
		printf("test_map_1 efa_hw_comp_cntr should be false\n");
		ret += 1;
	}

	/* OFI_NCCL_GDAKI_EFA_HW_COUNTER=on -> config_gdaki_domain authorizes (returns 0).
	 * AWS's impl decides from the platform/param, so domain/info can be null. */
	{
		TestablePlatformAWS platform;
		if (platform.config_gdaki_domain(nullptr, nullptr) != 0) {
			printf("config_gdaki_domain() with override=on: expected 0\n");
			ret += 1;
		}
	}

	/* make sure we maintain ordering */
	ret += check_value(test_map_1, 2, "platform-x", "first");
	ret += check_value(test_map_1, 2, "platform-xy", "second");

	return ret;
}
