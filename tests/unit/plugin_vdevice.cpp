/*
 * Copyright (c) 2026      Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <set>
#include <thread>
#include <vector>

#include "unit_test.h"
#include "nccl_ofi.h"
#include "nccl_ofi_assert.h"


class mock_device : public nccl_net_ofi_device_t {
public:
	mock_device(const nccl_net_ofi_plugin_t *plugin_arg, int dev_id_arg, struct fi_info *info)
		: nccl_net_ofi_device_t(plugin_arg, dev_id_arg, info)
	{}

	int get_properties(nccl_ofi_properties_t *props) const override
	{
		return -ENOTSUP;
	}

	struct fi_info *get_ofi_info_for_cm() const override
	{
		return nullptr;
	}

	struct fi_info *get_ofi_info(uint16_t rail_id) const override
	{
		return nullptr;
	}

protected:
	nccl_net_ofi_domain_t *create_domain(unsigned int domain_key) override
	{
		return nullptr;
	}
};


class mock_plugin : public nccl_net_ofi_plugin_t {
public:
	mock_plugin(size_t num_devices, struct fi_info *info_arg)
		: nccl_net_ofi_plugin_t(num_devices, nullptr),
		  info(info_arg)
	{
		for (size_t i = 0 ; i < num_devices ; i++) {
			int ret = assign_device(i, new mock_device(this, static_cast<int>(i), info));
			assert_always(ret == 0);
		}
	}

	int complete_init() override
	{
		return 0;
	}

	nccl_net_ofi_device_t *make(int dev_id)
	{
		return new mock_device(this, dev_id, info);
	}

	struct fi_info *const info;
};


static struct fi_info *mock_info_create()
{
	struct fi_info *info = fi_allocinfo();
	assert_always(info != nullptr);
	info->fabric_attr->prov_name = strdup("mock");
	info->domain_attr->mr_mode = FI_MR_PROV_KEY;
	return info;
}


static void physical_only_test(struct fi_info *info)
{
	mock_plugin plugin(4, info);

	assert_always(plugin.get_num_physical_devices() == 4);
	assert_always(plugin.get_num_virtual_devices() == 0);
	assert_always(plugin.get_num_total_devices() == 4);
	for (size_t i = 0 ; i < 4 ; i++) {
		nccl_net_ofi_device_t *dev = plugin.get_device(i);
		assert_always(dev != nullptr && dev->dev_id == static_cast<int>(i));
	}
	assert_always(plugin.get_device(4) == nullptr);

	/* Transports opt in to makeVDevice */
	int id = -1;
	assert_always(!plugin.supports_vdevices());
	assert_always(plugin.make_vdevice({0, 1}, &id) == -ENOTSUP);
	assert_always(id == -1 && plugin.get_num_total_devices() == 4);
}


static void add_vdevice_test(struct fi_info *info)
{
	mock_plugin plugin(4, info);
	auto construct = [&plugin](int id) { return plugin.make(id); };
	int calls = 0;
	auto counting_construct = [&plugin, &calls](int id) {
		calls++;
		return plugin.make(id);
	};
	int id = -1;

	/* IDs start at the physical count */
	assert_always(plugin.add_vdevice({0, 1}, construct, &id) == 0);
	assert_always(id == 4);
	assert_always(plugin.get_num_physical_devices() == 4);
	assert_always(plugin.get_num_total_devices() == 5);
	nccl_net_ofi_device_t *vdev = plugin.get_device(4);
	assert_always(vdev != nullptr && vdev->dev_id == 4);
	assert_always(plugin.get_device(5) == nullptr);

	/* Identical ordered list returns the existing ID without constructing */
	id = -1;
	assert_always(plugin.add_vdevice({0, 1}, counting_construct, &id) == 0);
	assert_always(id == 4);
	assert_always(calls == 0);
	assert_always(plugin.get_num_total_devices() == 5);

	/* A different order is a different virtual device */
	assert_always(plugin.add_vdevice({1, 0}, counting_construct, &id) == 0);
	assert_always(id == 5);
	assert_always(calls == 1);

	/* A failed construction consumes no ID */
	id = -1;
	auto failing_construct = [](int) -> nccl_net_ofi_device_t * { return nullptr; };
	assert_always(plugin.add_vdevice({2, 3}, failing_construct, &id) == -EINVAL);
	assert_always(id == -1);
	assert_always(plugin.get_num_total_devices() == 6);
	assert_always(plugin.get_device(6) == nullptr);

	assert_always(plugin.add_vdevice({2, 3}, construct, &id) == 0);
	assert_always(id == 6);

	/* The table is capped at the physical count */
	assert_always(plugin.add_vdevice({0, 2}, construct, &id) == 0);
	assert_always(id == 7);
	id = -1;
	assert_always(plugin.add_vdevice({1, 3}, construct, &id) == -ENOSPC);
	assert_always(id == -1);
	assert_always(plugin.get_num_virtual_devices() == 4);
	assert_always(plugin.get_num_total_devices() == 8);

	/* Existing lists still resolve when the table is full */
	assert_always(plugin.add_vdevice({2, 3}, construct, &id) == 0);
	assert_always(id == 6);
}


static void concurrent_add_vdevice_test(struct fi_info *info)
{
	const size_t num_devices = 16;
	mock_plugin plugin(num_devices, info);
	auto construct = [&plugin](int id) { return plugin.make(id); };
	std::vector<int> ids(num_devices, -1);
	std::vector<std::thread> threads;

	for (size_t i = 0 ; i < num_devices ; i++) {
		threads.emplace_back([&, i]() {
			int backing = static_cast<int>(i);
			int next = static_cast<int>((i + 1) % num_devices);
			int ret = plugin.add_vdevice({backing, next}, construct, &ids[i]);
			assert_always(ret == 0);
			nccl_net_ofi_device_t *dev = plugin.get_device(ids[i]);
			assert_always(dev != nullptr && dev->dev_id == ids[i]);
		});
	}
	for (auto &t : threads) {
		t.join();
	}

	std::set<int> unique_ids(ids.begin(), ids.end());
	assert_always(unique_ids.size() == num_devices);
	assert_always(*unique_ids.begin() == static_cast<int>(num_devices));
	assert_always(*unique_ids.rbegin() == static_cast<int>(2 * num_devices - 1));
	assert_always(plugin.get_num_total_devices() == 2 * num_devices);
}


int main(int argc, char *argv[])
{
	unit_test_init();

	struct fi_info *info = mock_info_create();

	physical_only_test(info);
	add_vdevice_test(info);
	concurrent_add_vdevice_test(info);

	fi_freeinfo(info);

	printf("Test completed successfully\n");
	return 0;
}
