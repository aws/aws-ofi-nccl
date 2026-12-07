/*
 * Copyright (c) 2018-2024 Amazon.com, Inc. or its affiliates. All rights reserved.
 * Copyright (c) 2015-2018, NVIDIA CORPORATION. All rights reserved.
 */

#include "config.h"

#include <algorithm>
#include <limits.h>
#include <mutex>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <inttypes.h>
#include <sys/mman.h>
#include <ctype.h>

#ifdef HAVE_RDMA_FI_EXT_EFA_H
#ifdef HAVE_RDMA_FI_EXT_EFA_H
#include <rdma/fi_ext_efa.h>
#endif
#endif
#include "nccl_ofi.h"
#include "nccl_ofi_assert.h"
#include "nccl_ofi_environ.h"
#include "nccl_ofi_param.h"
#include "nccl_ofi_tracepoint.h"
#if HAVE_CUDA
#include "nccl_ofi_cuda.h"
#elif HAVE_ROCM
#include "nccl_ofi_rocm.h"
#endif
#include "nccl_ofi_sendrecv.h"
#include "nccl_ofi_rdma.h"
#include "nccl_ofi_topo.h"
#include "nccl_ofi_math.h"
#include "nccl_ofi_idpool.h"
#include "nccl_ofi_dmabuf.h"
#include "nccl_ofi_platform.h"
#include "nccl_ofi_ofiutils.h"
#include "nccl_ofi_system.h"


extern char **environ;

namespace {

/*
 * Purge expired weak_ptr entries from an unordered_map.
 * Called on cache miss to prevent unbounded table growth.
 */
template <typename K, typename V>
void purge_expired_weak_ptrs(std::unordered_map<K, std::weak_ptr<V>> &table)
{
	for (auto it = table.begin(); it != table.end();) {
		if (it->second.expired()) {
			it = table.erase(it);
		} else {
			++it;
		}
	}
}

} /* anonymous namespace */

/* Indicates if GPUDirect is supported by libfabric provider */
enum gdr_support_level_t support_gdr = GDR_UNKNOWN;

/* Indicates if the cudaDeviceFlushGPUDirectRDMAWrites function should be used
 * to flush data to the GPU. Note, CUDA flush support is not supported on all
 * platforms and should be disabled by default */
bool nccl_ofi_use_cuda_flush = false;

/* number of cq entries to read in a single call to fi_cq_read.
   This variable will be updated during init (hence, can not be
   const), but will not change during execution.  Therefore, it may be
   read in the polling loop without protection of a lock. */
size_t cq_read_count = 1;

/* Indicates if endpoint memory registration is required */
bool endpoint_mr = false;

/* Indicates if remote virtual addressing is used */
bool virt_addr_mr = false;

/* Indicates if provider's data progress model is FI_PROGRESS_AUTO */
bool data_progress_auto = false;

/* Size of a memory page */
size_t system_page_size = 0;

/* Alignment used for MR cache and key creation */
size_t mr_cache_alignment = 0;

/*
 * @brief	Allocate memory region for memory registration
 *
 * This function allocates memory that covers full page aligned.
 *
 * Internally allocated memory that is registered is required to cover
 * full memory pages. For more information, see functions
 * `register_internal_mr_buffers()` and `reg_internal_mr_ep()`.
 *
 * To free deallocate the memory region, function
 * nccl_net_ofi_dealloc_mr_buffer() must be used.
 *
 * @param	size
 *		Size of the memory region. Must be a multiple of system memory page size.
 * @return	Pointer to memory region. Memory region is aligned to system memory page size.
 * @return	0, on success
 *		error, on others
 */
int nccl_net_ofi_alloc_mr_buffer(size_t size, void **ptr)
{
	assert(system_page_size > 0);
	assert(NCCL_OFI_IS_ALIGNED(size, system_page_size));

	*ptr = mmap(NULL, size, PROT_READ | PROT_WRITE,
		    MAP_PRIVATE | MAP_ANON, -1, 0);
	if (OFI_UNLIKELY(*ptr == MAP_FAILED)) {
		NCCL_OFI_WARN("Unable to map MR buffer (%d %s)",
			      errno, strerror(errno));
		*ptr = NULL;
		return -errno;
	}
	assert(NCCL_OFI_IS_PTR_ALIGNED(*ptr, system_page_size));
	return 0;
}

/*
 * @brief	Deallocate memory region allocated by function nccl_net_ofi_alloc_mr_buffer()
 *
 * @return	Pointer to memory region
 * @param	size
 *		Size of the memory region
 * @return	0, on success
 *		error, on others
 */
int nccl_net_ofi_dealloc_mr_buffer(void *ptr, size_t size)
{
	int ret = 0;

	assert(NCCL_OFI_IS_PTR_ALIGNED(ptr, system_page_size));
	assert(NCCL_OFI_IS_ALIGNED(size, system_page_size));

	ret = munmap(ptr, size);
	if (OFI_UNLIKELY(ret != 0)) {
		NCCL_OFI_WARN("Unable to unmap MR buffer (%d %s)",
			      errno, strerror(errno));
		ret = -errno;
	}
	return ret;
}

/*
 * Module-level hardware topology.
 *
 * Lifecycle:
 *   - Created in nccl_net_ofi_create_plugin() via nccl_ofi_topo_create().
 *   - Used during plugin construction (RDMA calls topo_populate/topo_group)
 *     and after construction (complete_init, get_properties) via the
 *     non-owning plugin->topo pointer.
 *   - Freed automatically by the unique_ptr custom deleter, either on
 *     initialization failure (unique_ptr goes out of scope or is reset)
 *     or at process exit.
 *
 * Ownership:
 *   This unique_ptr is the sole owner.  Plugin constructors receive a
 *   raw pointer (via topo.get()) and must not free it.  The winning
 *   plugin stores a non-owning copy in its base-class topo member for
 *   later use by complete_init() and get_properties().
 */
struct topo_deleter {
	void operator()(nccl_ofi_topo_t *t) { nccl_ofi_topo_free(t); }
};
static std::unique_ptr<nccl_ofi_topo_t, topo_deleter> topo;

int nccl_net_ofi_create_plugin(nccl_net_ofi_plugin_t **plugin_p)
{
	int ret = 0;
	const char *provider_filter = NULL;
	nccl_net_ofi_plugin_t *plugin;
	std::shared_ptr<nccl_net_ofi_ep_t> ep;
	nccl_net_ofi_device_t *device = NULL;
	nccl_ofi_properties_t properties;

	NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "Initializing " PACKAGE_STRING);

	env_manager::getInstance().reset();

	/* Print Libfabric version */
	uint32_t fab_version = fi_version();
	NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "Using Libfabric version %u.%u", FI_MAJOR(fab_version),
			FI_MINOR(fab_version));

	long int system_page_size_sysconf = sysconf(_SC_PAGESIZE);
	if (OFI_UNLIKELY(system_page_size_sysconf == -1)) {
		NCCL_OFI_WARN("Failed to get system page size (%d %s)", errno, strerror(errno));
		ret = -ENOTSUP;
		goto exit;
	}
	system_page_size = (size_t)system_page_size_sysconf;
	assert(NCCL_OFI_IS_POWER_OF_TWO(system_page_size));
	assert(system_page_size > 0);
	/*
	 * System page size isn't reflective of the GDR mappings. We're not trying to map a
	 * whole page, but just to find an interval that makes an array-based cache manageable.
	 */
	mr_cache_alignment = std::min(system_page_size, NCCL_OFI_CACHE_PAGE_SIZE);

#if HAVE_GPU
	ret = nccl_net_ofi_gpu_init();
	if (ret != 0) {
		NCCL_OFI_WARN("CUDA initialization failed.");
		goto exit;
	}
#endif

	/* configuration parameters */
	cq_read_count = ofi_nccl_cq_read_count();

	topo.reset(nccl_ofi_topo_create());
	if (!topo) {
		NCCL_OFI_WARN("Failed to create NCCL OFI topology");
		ret = -ENODEV;
		goto exit;
	}

	PlatformManager::register_all_platforms(topo.get());

	NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "Plugin selected platform: %s",
	       PlatformManager::get_global().get_platform().get_name());

	ret = PlatformManager::get_global().get_platform().init(&provider_filter);
	if (ret != 0)
		goto exit;

	if (ofi_nccl_progress_model.get_source() != ParamSource::DEFAULT) {
		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "Requesting progress model %s",
			      ofi_nccl_progress_model.get_string());
	}

	/* This is ugly, but here's the basic protocol selection
	 * logic:
	 *   1. if the user set OFI_NCCL_PROTOCOL, use that.
	 *   2. if the platform init set nccl_ofi_selected_protocol,
	 *      use that.
	 *   3. If the rdma protocol reports multiple nics per device
	 *      and initialized successfully, use that.
	 *   4. If the sendrecv protocol initialized successfully, use
	 *      that
	 *   5. If the rdma protocol initialized successfully, use
	 *      that.
	 */
	if (ofi_nccl_protocol.get_source() == ParamSource::ENVIRONMENT) {
		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "Using transport protocol %s (user set)",
			      ofi_nccl_protocol.get_string());
	} else if (ofi_nccl_protocol.get_source() == ParamSource::API) {
		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "Using transport protocol %s (platform set)",
			      ofi_nccl_protocol.get_string());
	}

	if (ofi_nccl_protocol.get_source() != ParamSource::DEFAULT) {
		bool dummy;

		switch (ofi_nccl_protocol.get()) {
		case PROTOCOL::SENDRECV:
			ret = nccl_net_ofi_sendrecv_init(provider_filter, &plugin, topo.get());
			if (ret != 0) {
				NCCL_OFI_WARN("Failed to initialize sendrecv protocol");
				goto exit;
			}
			break;
		case PROTOCOL::RDMA:
			ret = nccl_net_ofi_rdma_init(provider_filter, &plugin, &dummy, topo.get());
			if (ret != 0) {
				NCCL_OFI_WARN("Failed to initialize rdma protocol");
				goto exit;
			}
			break;
		}
	} else {
		bool have_multiple_rails = false;
		nccl_net_ofi_plugin_t *rdma_plugin = NULL, *sendrecv_plugin = NULL;

		try {
			ret = nccl_net_ofi_rdma_init(provider_filter, &rdma_plugin,
						     &have_multiple_rails, topo.get());
		}
		catch (const std::exception &e) {
			NCCL_OFI_WARN("Caught exception in rdma_init: %s", e.what());
			ret = -EINVAL;
		}
		if (ret != 0) {
			NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET,
				       "Failed to initialize rdma protocol: %s", fi_strerror(-ret));
			have_multiple_rails = false;
			rdma_plugin = NULL;
		}

		if (!have_multiple_rails || rdma_plugin == NULL) {
			try {
				ret = nccl_net_ofi_sendrecv_init(provider_filter,
								 &sendrecv_plugin,
								 topo.get());
			}
			catch (const std::exception &e) {
				NCCL_OFI_WARN("Caught exception in sendrecv_init: %s", e.what());
				ret = -EINVAL;
			}
			if (ret != 0) {
				NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET,
					       "Failed to initialized sendrecv protocol: %s", fi_strerror(-ret));
				sendrecv_plugin = NULL;
			}
		}

		if (have_multiple_rails && rdma_plugin != NULL) {
			ofi_nccl_protocol.set(PROTOCOL::RDMA);
			plugin = rdma_plugin;
			if (sendrecv_plugin != NULL) {
				delete sendrecv_plugin;
			}
		} else {
			ofi_nccl_protocol.set(PROTOCOL::SENDRECV);
			plugin = sendrecv_plugin;
			if (rdma_plugin != NULL) {
				delete rdma_plugin;
			}
		}

		if (plugin == NULL) {
			NCCL_OFI_WARN("Unable to find a protocol that worked.  Failing initialization.");
			ret = -EINVAL;
			goto exit;
		}

		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "Using transport protocol %s",
			      ofi_nccl_protocol.get_string());
	}

	ret = plugin->complete_init();
	if (ret != 0) {
		NCCL_OFI_WARN("Failed to initialize %s protocol", ofi_nccl_protocol.get_string());
		goto exit;
	}

	/* In order to set endpoint options and potentially NCCL configuration
	 * options (such as NCCL_PROTO) during the plugin initialization
	 * process, we need to create an endpoint and call the platform hook
	 * "platform_config_endpoint" using "get_ep". This initialization
	 * happens once per process, and thus it does not matter which device is
	 * used to create the endpoint.
	 *
	 * To avoid every process creating an endpoint on device 0, which may
	 * exhaust that device's resources during init, we use the PID to spread
	 * out the devices used by each process. This is a temporary workaround.
	 *
	 * The long-term solution is to avoid creating an endpoint or UAR during
	 * initialization. That will require changes to the Libfabric API to
	 * provide an alternate way to query the needed properties.
	 */
	device = plugin->get_device(getpid() % plugin->get_num_physical_devices());

	/* get the endpoint from the default domain, domain_key = 0 */
	ep = device->get_ep(0, nccl_net_ofi_gettid());
	if (ep == nullptr) {
		goto exit;
	}
	ret = device->get_properties(&properties);
	if (ret != 0) {
		goto exit;
	}
	NCCL_OFI_INFO(NCCL_NET | NCCL_INIT, "Support for global registrations: %s",
		      (properties.regIsGlobal == 0) ? "false" : "true");
	NCCL_OFI_INFO(NCCL_NET | NCCL_INIT, "Support for DMA-BUF registrations: %s",
		      (properties.dmabuf_support == 0) ? "false" : "true");
	/* Drop the endpoint. shared_ptr handles cleanup */
	ep.reset();

	assert(support_gdr != GDR_UNKNOWN);

	/* we don't actually know if GDR is supported until we've
	 * created the first endpoint, so this check needs to be way
	 * down here
	 */
	if (ofi_nccl_nic_dup_conns.get() > 0 && support_gdr != GDR_UNSUPPORTED) {
		NCCL_OFI_WARN("NCCL_OFI_NIC_DUP_CONNS set on platform that supports GPUDirect RDMA.  This configuration is not supported.");
		ret = -ENOTSUP;
		goto exit;
	}
	/* Force SIMPLE protocol when using a provider that does not support
	 * GDR. NCCL disables the LL128 protocol in this case, but leaves the
	 * LL protocol enabled. Without GDR, the LL protocol polls on host
	 * memory for completion flags. In addition to being slow, this assumes
	 * that host memory is updated in 8 byte segments. However, most
	 * providers that do not support HMEM (like the tcp or sockets
	 * providers) do not make any guarantees about data delivery ordering.
	 * There is not a good way to ask Libfabric providers about their data
	 * delivery support in the general case, so take a conservative
	 * approach and force the simple protocol whenever using a provider
	 * that does not support HMEM.
	 */
	if (support_gdr != GDR_SUPPORTED) {
		ret = nccl_net_ofi_configure_nccl_proto_simple("GDR");
		if (ret != 0) {
			goto exit;
		}
	}

	env_manager::getInstance().update_environment(&environ);

	*plugin_p = plugin;

 exit:
	if (ret != 0) {
		NCCL_OFI_WARN(PACKAGE_NAME " initialization failed");
	}
	return ret;
}

static int get_device_pci_path(struct fid_nic *nic_info, char** path)
{
	int ret = 0;
	struct fi_pci_attr *pci = NULL;
	char *device_path = NULL;

	if (nic_info->bus_attr->bus_type != FI_BUS_PCI) {
		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET,
			      "Invalid type of PCI bus returned %d",
			      nic_info->bus_attr->bus_type);
		ret = -EINVAL;;
		goto exit;
	}

	pci = &nic_info->bus_attr->attr.pci;
	ret = asprintf(&device_path,
		       "/sys/class/pci_bus/%04x:%02x/../../%04x:%02x:%02x.%01x",
		       pci->domain_id, pci->bus_id,
		       pci->domain_id, pci->bus_id, pci->device_id, pci->function_id);
	if (ret < 0) {
		NCCL_OFI_WARN("pciPath: Allocation failure");
		ret = -ENOMEM;
		goto exit;
	} else {
		ret = 0;
	}

	*path = realpath(device_path, NULL);
	if (*path == NULL) {
		NCCL_OFI_WARN("pciPath: Could not find real path of %s",
			      device_path);
		ret = -errno;
		goto exit;
	}

 exit:
	if (device_path)
		free(device_path);

	return ret;
}

/*
 * @brief	Set default properties for libfabric NIC info.
 */
static int set_nic_props_default(int dev_id, struct fi_info *nic_prov,
				 nccl_ofi_properties_t *props)
{
	props->name = strdup(nic_prov->domain_attr->name);

	/*
	 * Currently, libfabric providers provide multiple `fi_info`
	 * objects for devices with multiple ports. So, safely assume port number
	 * to be always 1.
	 */
	props->port_number = 1;
	props->max_communicators = 0;

	props->latency = ofi_nccl_net_latency.get();

	props->max_group_receives = NCCL_OFI_MAX_RECVS;

	if (support_gdr == GDR_SUPPORTED) {
		props->hmem_support = true;
	} else {
		props->hmem_support = false;
	}

	props->dmabuf_support = false;

	props->max_p2p_bytes = nic_prov->ep_attr->max_msg_size;
	props->max_coll_bytes = nic_prov->ep_attr->max_msg_size;

	/* Should be successful for ptrSupport invocation */
	return 0;
}


int nccl_net_ofi_plugin_t::nccl_net_ofi_info_properties(struct fi_info *nic_prov,
							int dev_id,
							int num_devices,
							nccl_ofi_properties_t *props) const
{
	int ret = 0;
	struct fid_nic *nic_info = nullptr;
	const char *platform_type = nullptr;
	nccl_net_ofi_device_t *device = nullptr;

	memset(props, 0, sizeof(*props));

	device = this->get_device(dev_id);
	if (OFI_UNLIKELY(device == nullptr)) {
		NCCL_OFI_WARN("Error accessing device %i.", dev_id);
		ret = -ENOTSUP;
		goto error;
	}
	props->guid = device->guid;
	props->vdev_ndevs = 1;
	props->vdev_devs[0] = dev_id;

	ret = set_nic_props_default(dev_id, nic_prov, props);
	if (ret != 0) {
		goto error;
	}

	/*
	 * Determine the scope of MRs for providers to report global registration
	 * support to NCCL.
	 * NCCL uses regIsGlobal to determine support for User Registrations via
	 * the NCCL API. If providers tie MRs to endpoints, the plugin can not
	 * support this model (since NCCL maintains a per-domain registration
	 * cache which requires (domain-)global registrations.
	 */
	if (nic_prov->domain_attr->mr_mode & FI_MR_ENDPOINT) {
		props->regIsGlobal = 0;
		NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET, "Global registrations are not supported");
	} else {
		props->regIsGlobal = 1;
		NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET, "Global registrations supported");
	}

	props->max_mr_key_size = nic_prov->domain_attr->mr_key_size;

	/* We only claim DMA-BUF is supported when GDR is supported. In NCCL's logic, when plugin
	 * claims support for `NCCL_PTR_DMABUF`, NCCL thinks that it should be able to use GDR.
	 * So, on platform that doesn't support GDR, we should not advertise support for DMA-BUF
	 * to prevent NCCL from using GDR.
	 */
	props->dmabuf_support = nccl_ofi_dmabuf_viable_and_supported(nic_prov) & (support_gdr == GDR_SUPPORTED);
	if (props->dmabuf_support) {
		NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET, "DMA-BUF support is advertised in properties.");
	}

	/*
	 * the rest of the checks require NIC attributes to be filled in by libfabric
	 */
	nic_info = nic_prov->nic;
	if (nic_info == nullptr) {
		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET,
			      "No NIC info for dev %d. Supplying default values for NIC properties.",
			      dev_id);
		ret = 0;
		goto exit;
	}

	/* name is NULL if device is a part of multirail config */
	/* overriding default name only if value is available from provider */
	if (nic_info->device_attr->name) {
		if (props->name) {
			free(props->name);
		}
		props->name = strdup(nic_info->device_attr->name);
		assert(props->name != nullptr);
	}

	/* Speed reported in Mbps */
	props->port_speed = nic_info->link_attr->speed / (1e6);

	/*
	 * When running on AWS, newer platforms might return incorrect link
	 * speeds when running a version of the driver that does not contain
	 * this change to query the device:
	 * https://github.com/amzn/amzn-drivers/commit/c4c7926561741c97f78e27836f5687bf16c54b23
	 * AND running a version of libfabric that does not contain this change:
	 * https://github.com/ofiwg/libfabric/pull/10496/commits/fd0c5f0b0abe91fc062ad57834a93f35278d2392
	 *
	 * Until these updates are more widely deployed, the following override
	 * fixes port_speed for impacted platforms.
	 */
	platform_type = nccl_net_ofi_get_product_name();
	if (platform_type != NULL && strcmp(platform_type, "p5en.48xlarge") == 0) {
		NCCL_OFI_TRACE(NCCL_INIT, "Overriding OFI link_attr speed to 200Gbps/link for P5en platform");
		props->port_speed = 200 * (1e3);
	}

	ret = get_device_pci_path(nic_info, &props->pci_path);
	if (ret != 0) {
		ret = 0;
		props->pci_path = NULL;
	}

	goto exit;
error:
	if (props->pci_path) {
		free(props->pci_path);
	}
	if (props->name) {
		free(props->name);
	}

exit:
	return ret;
}

int nccl_net_ofi_query_provider_capabilities(const struct fi_info *selected_provider,
					     unsigned int num_providers)
{
	NCCL_OFI_INFO(NCCL_INIT | NCCL_NET, "Selected provider is %s, fabric is %s (found %d nics)",
		      selected_provider->fabric_attr->prov_name,
		      selected_provider->fabric_attr->name,
		      num_providers);

	if (strncmp("efa", selected_provider->fabric_attr->prov_name, strlen("efa")) == 0) {
		if (FI_VERSION_LT(fi_version(), FI_VERSION(1, 22))) {
			NCCL_OFI_WARN("EFA provider requires at least libfabric version 1.22.0.");
			return -ENOTSUP;
		}
	}

	/* Check if provider uses remote virtual addressing */
	if (selected_provider->domain_attr->mr_mode & FI_MR_VIRT_ADDR) {
		NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET, "Provider %s uses remote virtual addressing",
			       selected_provider->fabric_attr->prov_name);
		virt_addr_mr = true;
	} else {
		NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET, "Provider %s does not use remote virtual addressing",
			       selected_provider->fabric_attr->prov_name);
		virt_addr_mr = false;
	}

	/* Check if provider uses endpoint memory registration */
	if (selected_provider->domain_attr->mr_mode & FI_MR_ENDPOINT) {
		NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET, "Provider %s requires endpoint memory registration",
			       selected_provider->fabric_attr->prov_name);
		endpoint_mr = true;
	} else {
		NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET, "Provider %s does not require endpoint memory registration",
			       selected_provider->fabric_attr->prov_name);
		endpoint_mr = false;
	}

	/* Check provider's data progress model */
	if (selected_provider->domain_attr->data_progress == FI_PROGRESS_AUTO) {
		NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET, "Provider %s uses FI_PROGRESS_AUTO data progress model",
					selected_provider->fabric_attr->prov_name);
		data_progress_auto = true;
	} else if (selected_provider->domain_attr->data_progress == FI_PROGRESS_MANUAL) {
		NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET, "Provider %s uses FI_PROGRESS_MANUAL data progress model",
					selected_provider->fabric_attr->prov_name);
		data_progress_auto = false;
	} else {
		NCCL_OFI_TRACE(NCCL_INIT | NCCL_NET, "Provider %s uses data progress model: %d",
					selected_provider->fabric_attr->prov_name,
					selected_provider->domain_attr->data_progress);
		data_progress_auto = false;
	}

	return 0;
}


nccl_net_ofi_plugin_t::~nccl_net_ofi_plugin_t()
{
	for (size_t i = 0 ; i < this->get_num_virtual_devices() ; i++) {
		delete this->v_devs[i];
	}
	for (size_t i = 0 ; i < this->get_num_physical_devices() ; i++) {
		delete this->p_devs[i];
	}
}


int nccl_net_ofi_plugin_t::add_vdevice(const std::vector<int> &backing_devs,
				       const std::function<nccl_net_ofi_device_t *(int)> &construct,
				       int *dev_id)
{
	std::lock_guard scoped_lock(this->v_devs_lock);

	size_t num_virtual = this->num_v_devs.load(std::memory_order_relaxed);
	size_t num_physical = this->get_num_physical_devices();

	for (size_t i = 0 ; i < num_virtual ; i++) {
		if (this->v_dev_backing[i] == backing_devs) {
			*dev_id = static_cast<int>(num_physical + i);
			return 0;
		}
	}

	if (num_virtual >= this->v_devs.size()) {
		NCCL_OFI_WARN("Virtual device table full (%zu devices)", num_virtual);
		return -ENOSPC;
	}

	int new_id = static_cast<int>(num_physical + num_virtual);
	nccl_net_ofi_device_t *device = construct(new_id);
	if (device == nullptr) {
		NCCL_OFI_WARN("Failed to construct virtual device %d", new_id);
		return -EINVAL;
	}

	this->v_devs[num_virtual] = device;
	this->v_dev_backing[num_virtual] = backing_devs;
	this->num_v_devs.store(num_virtual + 1, std::memory_order_release);

	*dev_id = new_id;
	return 0;
}


void nccl_net_ofi_device_t::remove_domain_from_map(nccl_net_ofi_domain_t *domain)
{
	for (auto it = this->domain_table.begin(); it != this->domain_table.end();) {
		auto domain_ptr = it->second.lock();
		/* Erase if this is the target domain, or if the
		 * weak_ptr has expired (opportunistic cleanup). */
		if (domain_ptr.get() == domain || domain_ptr == nullptr) {
			it = this->domain_table.erase(it);
		} else {
			++it;
		}
	}
}


std::shared_ptr<nccl_net_ofi_domain_t> nccl_net_ofi_device_t::get_domain(unsigned int domain_key)
{
	std::lock_guard scoped_device_lock(this->device_lock);

	assert(this->plugin != nullptr);

	auto domain_iter = this->domain_table.find(domain_key);

	if (domain_iter != this->domain_table.end()) {
		/* Try to promote weak_ptr to shared_ptr */
		auto domain_ptr = domain_iter->second.lock();
		if (domain_ptr) {
			return domain_ptr;
		}
		/* Expired entry, erase stale entry and fall through to create */
		this->domain_table.erase(domain_iter);
	}

	/* Cache miss. Purge expired weak_ptr entries before creating
	 * a new domain to prevent unbounded table growth. */
	purge_expired_weak_ptrs(this->domain_table);

	/* Create new domain and insert weak_ptr into table */
	auto *raw_domain = this->create_domain();
	if (raw_domain == nullptr) {
		NCCL_OFI_WARN("Initializing a new domain for device %s failed",
			      this->name.c_str());
		return nullptr;
	}

	std::shared_ptr<nccl_net_ofi_domain_t> domain_ptr(raw_domain);
	this->domain_table.insert(std::make_pair(domain_key, domain_ptr));

	NCCL_OFI_TRACE(NCCL_NET, "Domain %p for device #%d (%s) is created",
		       raw_domain, this->dev_id, this->name.c_str());

	return domain_ptr;
}


std::shared_ptr<nccl_net_ofi_ep_t> nccl_net_ofi_device_t::get_ep(unsigned int domain_key, long endpoint_key)
{
	/* get_domain() acquires and releases device_lock internally.
	 * By the time we call domain->get_ep() (which takes
	 * domain_lock), device_lock is already released. The
	 * shared_ptr keeps the domain alive without the lock. */
	auto domain = this->get_domain(domain_key);
	if (domain == nullptr) {
		return nullptr;
	}

	return domain->get_ep(endpoint_key);
}


bool nccl_net_ofi_device_t::compute_need_mr_rkey_pool(struct fi_info *info)
{
	bool result = true;
	int ret = nccl_ofi_mr_keys_need_own_key(info, &result);
	if (ret != 0) {
		NCCL_OFI_WARN("MR key config parsing failed: %s", strerror(-ret));
		throw std::runtime_error("Base device constructor: MR key config parse failed");
	}
	return result;
}

nccl_net_ofi_device_t::nccl_net_ofi_device_t(const nccl_net_ofi_plugin_t *plugin_arg,
					     int device_index,
					     struct fi_info *info)
	: plugin(plugin_arg),
	  dev_id(device_index),
	  guid(PlatformManager::get_global().get_platform().device_get_guid(info, device_index)),
	  name(info->fabric_attr->prov_name),
	  need_mr_rkey_pool(compute_need_mr_rkey_pool(info))
{
	assert(this->plugin != nullptr);
}


int nccl_net_ofi_device_t::release_all_domain_and_ep()
{
	std::lock_guard scoped_device_lock(this->device_lock);

	/* Clear the tables. The weak_ptrs expire. If any comms still
	 * hold shared_ptrs to endpoints/domains, those objects stay
	 * alive until the comms are destroyed. */
	this->domain_table.clear();

	return 0;
}


void nccl_net_ofi_domain_t::remove_ep_from_map(nccl_net_ofi_ep_t *ep)
{
	for (auto it = this->ep_table.begin(); it != this->ep_table.end();) {
		auto ep_ptr = it->second.lock();
		/* Erase if this is the target ep, or if the
		 * weak_ptr has expired (opportunistic cleanup). */
		if (ep_ptr.get() == ep || ep_ptr == nullptr) {
			it = this->ep_table.erase(it);
		} else {
			++it;
		}
	}
}


std::shared_ptr<nccl_net_ofi_ep_t> nccl_net_ofi_domain_t::get_ep(long endpoint_key)
{
	std::lock_guard scoped_domain_lock(this->domain_lock);

	auto ep_iter = this->ep_table.find(endpoint_key);

	if (ep_iter != this->ep_table.end()) {
		/* Try to promote weak_ptr to shared_ptr */
		auto ep_ptr = ep_iter->second.lock();
		if (ep_ptr) {
			return ep_ptr;
		}
		/* Expired entry, erase stale entry and fall through to create */
		this->ep_table.erase(ep_iter);
	}

	/* Cache miss. Purge expired weak_ptr entries before creating
	 * a new endpoint to prevent unbounded table growth. The
	 * normal NCCL path keys by thread ID (fixed set), but the
	 * GIN path keys by comm_id which can grow if communicators
	 * are repeatedly created and destroyed. */
	purge_expired_weak_ptrs(this->ep_table);

	/* Create new endpoint and insert weak_ptr into table */
	auto ep_ptr = this->create_endpoint();
	if (ep_ptr == nullptr) {
		NCCL_OFI_WARN("Creating new endpoint for domain %p failed", this);
		return nullptr;
	}

	this->ep_table.insert(std::make_pair(endpoint_key, ep_ptr));

	NCCL_OFI_TRACE(NCCL_NET, "Endpoint %p for domain %p is created with endpoint_key=%ld",
		       ep_ptr.get(), this, endpoint_key);

	return ep_ptr;
}


ofi_mr_result nccl_net_ofi_domain_t::mr_regattr(ofi_domain_ptr &ofi_domain,
						struct fi_mr_attr *mr_attr, uint64_t flags,
						nccl_ofi_mr_reg_log_level log_level)
{
	const uint64_t ro = OFI_NCCL_EFA_MR_RELAXED_ORDERING;

	/* Another rail or thread may have dropped the flag since the caller filtered its flags */
	if ((flags & ro) != 0 && (mr_flag_mask.load(std::memory_order_relaxed) & ro) == 0) {
		flags &= ~ro;
	}
	if ((flags & ro) == 0) {
		return nccl_ofi_ofiutils_mr_regattr(ofi_domain, mr_attr, flags, log_level);
	}

	/* nccl_ofi_ofiutils_mr_regattr() only traces -FI_EBADFLAGS when the flag is requested;
	 * every other failure is logged at the caller's level and returned as is. */
	ofi_mr_result result = nccl_ofi_ofiutils_mr_regattr(ofi_domain, mr_attr, flags, log_level);
	if (result.is_success() || result.error_code != -FI_EBADFLAGS) {
		return result;
	}
	result = nccl_ofi_ofiutils_mr_regattr(ofi_domain, mr_attr, flags & ~ro, log_level);

	/* Drop the flag only if the registration works without it, so that -FI_EBADFLAGS caused
	 * by another flag does not turn it off. Only the thread that clears it logs. */
	if (result.is_success() && (mr_flag_mask.fetch_and(~ro) & ro) != 0) {
		NCCL_OFI_INFO(NCCL_INIT | NCCL_NET,
			      "Libfabric rejected FI_EFA_MR_RELAXED_ORDERING (0x%" PRIx64 "); "
			      "registering memory without it. "
			      "Set OFI_NCCL_PCI_RELAXED_ORDERING=0 to skip this check.",
			      ro);
	}
	return result;
}


nccl_net_ofi_domain_t::nccl_net_ofi_domain_t(nccl_net_ofi_device_t *device_arg,
					     unsigned int domain_key_arg)
	: mr_cache(ofi_nccl_mr_cache_disable() ? 0 : NCCL_OFI_MR_CACHE_INIT_SIZE,
		   system_page_size),
	  mr_cache_enabled(!ofi_nccl_mr_cache_disable()),
	  device(device_arg),
	  domain_key(domain_key_arg),
	  mr_flag_mask(nccl_ofi_ofiutils_mr_flag_mask(device_arg->get_ofi_info(0)->fabric_attr->prov_name))
{
	assert(this->device != nullptr);

	if (this->device->need_mr_rkey_pool) {
		/* The provider may return support for a larger key size. Use
		 * the size requested by the user to allow them to limit the
		 * size of the mr_keys table. */
		const size_t shift = (ofi_nccl_mr_key_size() * 8);
		const size_t size_t_bits = (sizeof(size_t) * CHAR_BIT);
		if (shift > (size_t_bits - 1)) {
			NCCL_OFI_WARN(
				"Provided mr keypool size of %lu must be less than %zu",
				ofi_nccl_mr_key_size(),
				size_t_bits);
			throw std::runtime_error("base domain constructor: invalid size for mr keypool");
		}
		this->mr_rkey_pool = new nccl_ofi_idpool_t(1 << shift);
	} else {
		/* Mark key pool as not in use */
		this->mr_rkey_pool = new nccl_ofi_idpool_t(0);
	}
}


int nccl_net_ofi_domain_t::release_all_ep()
{
	std::lock_guard scoped_domain_lock(this->domain_lock);

	/* Clear the table. The weak_ptrs expire. If any comms still
	 * hold shared_ptrs to endpoints, those objects stay alive
	 * until the comms are destroyed. */
	this->ep_table.clear();

	return 0;
}


nccl_net_ofi_domain_t::~nccl_net_ofi_domain_t()
{
	if (mr_rkey_pool != nullptr) {
		delete mr_rkey_pool;
		mr_rkey_pool = nullptr;
	}
}


void nccl_net_ofi_ep_t::invalidate()
{
	if (this->ep_active == true) {
		this->ep_active = false;

		std::lock_guard lock(this->domain->domain_lock);

		/* Remove this endpoint from the thread->domain table so that it
		   is not used for future communicators */
		this->domain->remove_ep_from_map(this);
	}
}


nccl_net_ofi_ep_t::nccl_net_ofi_ep_t(std::shared_ptr<nccl_net_ofi_domain_t> domain_arg)
	: ep_active(true),
	  domain(std::move(domain_arg))
{
	assert(domain != nullptr);
}


int get_inject_rma_size_opt(struct fid_ep *ofi_ep,
			    size_t *max_write_inline_size)
{
#if HAVE_DECL_FI_OPT_INJECT_RMA_SIZE
	int ret;
	size_t optlen = sizeof(size_t);
	ret = fi_getopt(&ofi_ep->fid, FI_OPT_ENDPOINT, FI_OPT_INJECT_RMA_SIZE,
			max_write_inline_size, &optlen);
	if (ret != 0 && ret != -FI_ENOPROTOOPT) {
		NCCL_OFI_WARN("Retrieving option endpoint FI_OPT_INJECT_RMA_SIZE failed. RC: %d. Error: %s",
			      ret, fi_strerror(-ret));
	}
	return ret;
#else
	return -FI_ENOPROTOOPT;
#endif
}


int nccl_net_ofi_configure_nccl_proto_simple(const char *log_reason)
{
	NCCL_OFI_INFO(NCCL_INIT, "Need to force simple protocol: %s not supported", log_reason);
	env_manager::getInstance().insert_envvar("NCCL_PROTO", "simple", false);

	return 0;
}
