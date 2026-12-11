/*
 * Copyright (c) 2018-2024 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef NCCL_OFI_OFIUTILS_H
#define NCCL_OFI_OFIUTILS_H

#include "config.h"

#include <rdma/fabric.h>
#ifdef HAVE_RDMA_FI_EXT_EFA_H
#include <rdma/fi_ext_efa.h>
#endif

#include "nccl_ofi_param.h"
#include "ofi/resource_wrapper.h"

/*
 * Single compile-time constant for the EFA PCIe relaxed-ordering MR flag.
 * Equals FI_EFA_MR_RELAXED_ORDERING when the libfabric headers used to build
 * the plugin define it, else 0, so call sites can OR it into the fi_mr_regattr()
 * flags argument unconditionally. This is a build-time check only.
 */
#if HAVE_DECL_FI_EFA_MR_RELAXED_ORDERING
#define OFI_NCCL_EFA_MR_RELAXED_ORDERING FI_EFA_MR_RELAXED_ORDERING
#else
#define OFI_NCCL_EFA_MR_RELAXED_ORDERING 0
#endif

/**
 * @brief	Libfabric MR registration flags a provider may be given.
 *
 * Today the mask holds one bit, PCIe relaxed ordering (EFA-specific; invalid
 * elsewhere), set only when:
 *   - compiled in (OFI_NCCL_EFA_MR_RELAXED_ORDERING != 0),
 *   - enabled via the OFI_NCCL_PCI_RELAXED_ORDERING parameter,
 *   - the selected provider is EFA.
 *
 * Evaluated once, when a domain is constructed, and stored in the domain.
 * Add further provider-dependent flags here.
 *
 * @param prov_name:	Selected provider name (fabric_attr->prov_name).
 * @return		Mask of libfabric MR flags that may be requested.
 */
uint64_t nccl_ofi_ofiutils_mr_flag_mask(const char *prov_name) __attribute__((nonnull));

/*
 * Memeory util functions to ensure that the compiler does not optimize
 * these memory accesses.
 */
#define ACCESS_ONCE(x) (*(volatile __typeof__(x) *)&(x))

#define READ_ONCE(x) \
({ __typeof__(x) ___x = ACCESS_ONCE(x); ___x; })

#define WRITE_ONCE(x, val) \
do { ACCESS_ONCE(x) = (val); } while (0)

int nccl_ofi_ofiutils_get_providers(const char *prov_include,
				    uint32_t required_version,
				    struct fi_info *hints,
				    struct fi_info **prov_info_list,
				    unsigned int *num_prov_infos);

/**
 * @brief Return the number of entries in a libfabric info list.
 *
 * @param info_list: Head of a linear libfabric info list, or NULL.
 * @return Number of entries in the list.
 */
size_t nccl_ofi_ofiutils_info_list_length(const struct fi_info *info_list);


/**
 * @brief	Release libfabric endpoint and address vector
 */
void nccl_ofi_ofiutils_ep_release(ofi_ep_ptr& ep, ofi_av_ptr& av, int dev_id);

/**
 * @brief	Create and initialize libfabric fabric
 *
 * @param info:		Fabric info for fabric creation
 * @return		Result containing error code and fabric pointer
 */
ofi_fabric_result nccl_ofi_ofiutils_fabric_create(struct fi_info *info);

/**
 * @brief	Create and initialize libfabric domain
 *
 * @param fabric:	Fabric handle
 * @param info:		Fabric info for domain creation
 * @return		Result containing error code and domain pointer
 */
ofi_domain_result nccl_ofi_ofiutils_domain_create(ofi_fabric_ptr& fabric, struct fi_info *info);

/**
 * @brief	Create and initialize libfabric endpoint
 *
 * @param info:		Fabric info for endpoint creation
 * @param domain:	Fabric domain
 * @param av:		Address vector to which the new endpoint will be bound
 * @param cq:		Completion queue to which the new endpoint will be bound
 * @return		Result containing error code and endpoint pointer
 */
ofi_ep_result nccl_ofi_ofiutils_ep_create(struct fi_info *info, ofi_domain_ptr &domain,
					  ofi_av_ptr &av, ofi_cq_ptr &cq);

/**
 * @brief	Create and initialize libfabric address vector
 *
 * @param domain:	Domain handle
 * @return		Result containing error code and address vector pointer
 */
ofi_av_result nccl_ofi_ofiutils_av_create(ofi_domain_ptr &domain);

/**
 * @brief	Create and initialize libfabric completion queue
 *
 * @param domain:	Domain handle
 * @param cq_attr:	CQ attributes
 * @return		Result containing error code and completion queue pointer
 */
ofi_cq_result nccl_ofi_ofiutils_cq_create(ofi_domain_ptr &domain, struct fi_cq_attr *cq_attr);

/**
 * @brief	Log level for a failed nccl_ofi_ofiutils_mr_regattr() call
 *
 * nccl_ofi_ofiutils_mr_regattr() is the only layer that logs a registration
 * failure; callers propagate the error code without logging it again. The
 * caller picks the level because only it knows whether the failure is fatal
 * (WARN) or an expected probe that NCCL will retry with a different mapping
 * (INFO).
 */
enum class nccl_ofi_mr_reg_log_level { WARN, INFO };

/**
 * @brief	Register memory region with libfabric using fi_mr_regattr
 *
 * A -FI_EBADFLAGS failure of a registration that requests
 * OFI_NCCL_EFA_MR_RELAXED_ORDERING is only traced, whatever log_level is: a
 * libfabric older than the headers the plugin was built against rejects the
 * flag, and nccl_net_ofi_domain_t::mr_regattr() retries without it and
 * reports it.
 *
 * @param domain:	Domain handle
 * @param mr_attr:	Memory region attributes structure
 * @param flags:	Registration flags
 * @param log_level:	Level at which to log a registration failure
 * @return		Result containing error code and memory region pointer
 */
ofi_mr_result nccl_ofi_ofiutils_mr_regattr(ofi_domain_ptr &domain,
					   struct fi_mr_attr *mr_attr,
					   uint64_t flags,
					   nccl_ofi_mr_reg_log_level log_level);

/**
 * @brief	Bind and enable a memory region on an endpoint
 *
 * Calls fi_mr_bind followed by fi_mr_enable on the given MR and endpoint.
 *
 * @param	mr
 *		The memory region to bind and enable
 * @param	ofi_ep
 *		The endpoint to bind the MR to
 * @param	rail_id
 *		Rail index, used only for diagnostic messages
 * @param	rail_type
 *		Human-readable rail type string (e.g. "data" or "ctrl"),
 *		used only for diagnostic messages
 *
 * @return	0 on success
 *		non-zero on error
 */
int nccl_ofi_ofiutils_mr_bind_and_enable(struct fid_mr *mr,
					 struct fid_ep *ofi_ep,
					 uint16_t rail_id,
					 const char *rail_type);

/*
 * @brief	Free libfabric NIC info list.
 *
 * Frees each node of the list. No operation if list is NULL.
 *
 * @param	info_list
 *		List or circular list of libfabric NIC infos
 */
void nccl_ofi_ofiutils_free_info_list(struct fi_info *info_list);

int nccl_ofi_mr_keys_need_own_key(struct fi_info* provider, bool *provide_own_mr_key);

inline enum fi_progress nccl_ofi_translate_progress_enum(PROGRESS_MODEL model_type)
{
	enum fi_progress ret = FI_PROGRESS_UNSPEC;

	switch (model_type) {
	case PROGRESS_MODEL::UNSPEC:
		ret = FI_PROGRESS_UNSPEC;
		break;
	case PROGRESS_MODEL::AUTO:
		ret = FI_PROGRESS_AUTO;
		break;
	case PROGRESS_MODEL::MANUAL:
		ret = FI_PROGRESS_MANUAL;
		break;
	}

	return ret;
}

#endif
