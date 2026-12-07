/*
 * Copyright (c) 2018-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef NCCL_OFI_H_
#define NCCL_OFI_H_

#include <unordered_map>
#include <memory>
#include <atomic>
#include <functional>
#include <mutex>
#include <vector>
#include <rdma/fabric.h>
#include <rdma/fi_errno.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_tagged.h>
#include <rdma/fi_rma.h>
#include <string>
#include <nccl/net.h>

#include "nccl_ofi_log.h"
#include "nccl_ofi_topo.h"
#include "nccl_ofi_idpool.h"
#include "nccl_ofi_mr.h"
#include "nccl_ofi_ofiutils.h"
#include "nccl_ofi_spinlock.h"
#include "ofi/resource_wrapper.h"

/*
 * NCCL_NET_HANDLE_MAXSIZE is a limited resource (and defined in NCCL).
 * An endpoint address buffer of 56 bytes *should* be large enough to hold
 * all libfabric providers. In case the requirement changes, NCCL v2.12
 * provides enough room to increase this size but we would need to maintain
 * backwards compatibility with all NCCL versions.
 *
 * We also store tags and communicator stage information in remaining
 * part of the handle.
 */
#define MAX_EP_ADDR		(56)

/*
 * For each tag, we use MSB as control bit and remaining
 * for identifying different rings. We look at mem_tag_format for
 * an endpoint to determine if provider is reserving any MSBs.
 */
#define OFI_HIGHEST_TAG_BIT		(0x1UL << 63)

/*
 * We are supporting minimum 2^32 rings per endpoint and reserving 1 bit
 * for marking control sends/recvs.
 */
#define MIN_TAG_BITS_FOR_RING_ID	(32 + 1)

/* Maximum number of grouped receives */
#define NCCL_OFI_MAX_RECVS	8

/*
 * This defines a higher value than maximum inflight requests supported by NCCL
 * while not putting a lot of memory pressure. This higher number ensures that
 * we are able to support more number of outstanding requests with dynamic buffer
 * depth changes in NCCL and Neuron.
 */
#define NCCL_OFI_MAX_REQUESTS	(128)

/*
 * Number of send requests that can be active at any given time.  In
 * the case of supporting NCCL_OFI_MAX_RECVS grouped receives for each
 * receive request, which means the number of send requests that must
 * be supported is actually larger than the number of receive
 * requests.
 */
#define NCCL_OFI_MAX_SEND_REQUESTS (NCCL_OFI_MAX_REQUESTS * NCCL_OFI_MAX_RECVS)

/* Flush read size (bytes) */
#define NCCL_OFI_FLUSH_SIZE             (4ULL)

/* CPU cache line size (bytes) */
#define NCCL_OFI_DEFAULT_CPU_CACHE_LINE_SIZE	(64ULL)

/* Initial number of entries in the MR cache of a device */
#define NCCL_OFI_MR_CACHE_INIT_SIZE     128

/* Maximum number of physical devices NCCL may fuse into one virtual device */
#define NCCL_OFI_MAX_VDEV_DEVS	8

/* Indicates if GPUDirect is supported by libfabric provider */
enum gdr_support_level_t {GDR_UNKNOWN, GDR_SUPPORTED, GDR_UNSUPPORTED};
extern enum gdr_support_level_t support_gdr;


/* Indicates if the cudaDeviceFlushGPUDirectRDMAWrites function should be used
 * to flush data to the GPU. Note, CUDA flush support is not supported on all
 * platforms and should be disabled by default */
extern bool nccl_ofi_use_cuda_flush;

/* number of cq entries to read in a single call to fi_cq_read.
   This variable will be updated during init (hence, can not be
   const), but will not change during execution.  Therefore, it may be
   read in the polling loop without protection of a lock. */
extern size_t cq_read_count;

/* Indicates if endpoint memory registration is required */
extern bool endpoint_mr;

/* Indicates if remote virtual addressing is used */
extern bool virt_addr_mr;

/* Indicates if provider's data progress model is FI_PROGRESS_AUTO */
extern bool data_progress_auto;

/* Size of system memory pages */
extern size_t system_page_size;

class nccl_net_ofi_device_t;
class nccl_net_ofi_domain_t;
class nccl_net_ofi_ep_t;
class nccl_net_ofi_plugin_t;

class nccl_net_ofi_comm;
class nccl_net_ofi_listen_comm;
class nccl_net_ofi_send_comm;
class nccl_net_ofi_recv_comm;

/**
 * Request - handle for an outstanding non-blocking communication
 *
 * A request will be allocated and returned for every call to send,
 * recv, or flush.  Memory is allocated by the callee to send, recv,
 * or flush, and will be freed by the callee of test when the request
 * is complete.
 */
class nccl_net_ofi_req {
public:
	virtual int test(int *done, int *size_p) = 0;
};

class nccl_net_ofi_mr_handle_t {
public:
	/**
	 * @brief	Default constructor
	 */
	nccl_net_ofi_mr_handle_t(uint64_t mr_key_arg)
		: mr_key(mr_key_arg)
	{}

	virtual ~nccl_net_ofi_mr_handle_t() = default;

	/**
	 * @brief	Get MR key from an MR handle
	 * 
	 * 		Pure virtual function for getting an MR key from an MR handle,
	 * 		must be implemented by derived MR handle structs.
	 * 
	 * @param	mr_key_ptr, set to the mr_key
	 * @return	0 on success, non-0 on failure
	 */
	virtual int get_mr_key(uint64_t *mr_key_ptr) = 0;
	
	uint64_t mr_key;
};

/* Various stages of connection establishment */
typedef enum nccl_ofi_comm_stage {
	COMM_CREATE_START = 0,
	COMM_CONN_REQ_PENDING,
	COMM_CONN_RESP_REQ_PENDING,
	COMM_CONNECTED,
} nccl_ofi_comm_stage_t;

typedef struct save_comm_state {
	nccl_net_ofi_comm *comm;
	nccl_ofi_comm_stage_t stage;
} save_comm_state_t;

typedef struct nccl_ofi_connection_info {
	char ep_name[MAX_EP_ADDR];
	uint64_t ep_namelen;
	uint64_t tag;
} nccl_ofi_connection_info_t;
/* Since this is a message on the wire, check that it has the expected size */
static_assert(sizeof(nccl_ofi_connection_info_t) == 72, "Wrong size for SENDRECV connect message");

typedef struct nccl_net_ofi_conn_handle {
	char ep_name[MAX_EP_ADDR];
	uint64_t comm_id;
	/* Save temporary communicator state when creating send communicator */
	save_comm_state_t state;
} nccl_net_ofi_conn_handle_t;


/**
 * A pair of a Libfabric address (buffer of size MAX_EP_ADDR) and actual
 * address size. This is used in various parts of the code.
 */
struct nccl_ofi_addr {
	char addr[MAX_EP_ADDR];
	size_t addr_len;
};

/**
 * Properties structure
 */
typedef struct nccl_ofi_properties {
	char *name;
	/** Path to the device in /sys */
	char *pci_path;
	/** globally unique identifier for NIC */
	uint64_t guid;
	/** support device memory */
	bool hmem_support;
	/** support dmabuf interface */
	bool dmabuf_support;
	/** Port number */
	int port_number;
	/** Port speed in Mbps */
	int port_speed;
	/** Port latency */
	float latency;
	/** Maximum number of comms supported */
	unsigned int max_communicators;
	/** Maximum number of grouped receives */
	unsigned int max_group_receives;
	/** regMr is global if is not tied to a particular comm **/
	int regIsGlobal;
	/** Maximum size of buffer supported to be transferred via
	 * RMA write inline operation **/
	size_t max_write_inline_size;
	/** Maximum size of the memory region remote access key in bytes **/
	size_t max_mr_key_size;
	/** Indicator whether RMA operations of NCCL Net API are supported **/
	int rma_supported;
	/** Max transfer size for point-to-point operations **/
	size_t max_p2p_bytes;
	/** Max transfer size for collective operations **/
	size_t max_coll_bytes;
	/** Number of physical devices backing this device (1 for a physical device) **/
	int vdev_ndevs;
	/** Physical device IDs backing this device **/
	int vdev_devs[NCCL_OFI_MAX_VDEV_DEVS];
} nccl_ofi_properties_t;

/**
 * Device Data
 *
 * A device is roughly a NIC (or a port on a NIC) or a multi-rail
 * group.  The device is the unit of bandwidth sharing and general NIC
 * propoeries, and accessing domains (ie, groups of NIC resources).
 */
class nccl_net_ofi_device_t {
public:
	/**
	 * @brief	Default constructor.
	 * 
	 * Initialize resources associated with the device base class.
	 * Expectation is that this will be called by a transport's device
	 * constructor 
	 */
	nccl_net_ofi_device_t(const nccl_net_ofi_plugin_t *plugin_arg,
			      int device_index,
			      struct fi_info *info);

	virtual int get_properties(nccl_ofi_properties_t *props) const = 0;

	/**
	 * Retrieve an fi_info object associated with this device to be used for connection
	 * management. There may be more than one info per device, depending on the 
	 * transport; in that case, this will be the info object associated with the 
	 * "leader NIC"
	 */
	virtual struct fi_info *get_ofi_info_for_cm() const = 0;

	/**
	 * Retrieve fi_info object associated with this device with rail index.
	 * There may be more than one info per device, depending on the transport.
	 *
	 * Note: this is particularly needed for the GIN plugin. While we should
	 * be able to just pass the fabric/domain objects and call fi_getinfo()
	 * instead, currently this doesn't work with EFA provider. Once that
	 * works, that is the preferred approach.
	 */
	virtual struct fi_info *get_ofi_info(uint16_t rail_id = 0) const = 0;

	/* Retrieve a domain associated with this device.  There may
	 * be more than one domain per device, depending on a number
	 * of performance tradeoffs (be sure to read the domain
	 * description below).
	 */
	std::shared_ptr<nccl_net_ofi_domain_t> get_domain(unsigned int domain_key = 0);

	/* Retrieve an endpoint associated with this device under the requested
	 * domain scope.
	 *
	 * @param domain_key Key for domain selection
	 * @param endpoint_key Key for endpoint caching within the domain.
	 *                     Caller must provide an explicit key (e.g., TID or comm_id).
	 */
	std::shared_ptr<nccl_net_ofi_ep_t> get_ep(unsigned int domain_key, long endpoint_key);

	/**
	 * @brief	Erase all domain_table elements matching the provided domain
	 */
	void remove_domain_from_map(nccl_net_ofi_domain_t *domain);

	const nccl_net_ofi_plugin_t *const plugin = nullptr;

	/* this device's index in the plugin's devices array */
	const int dev_id;

	/*
	 * Globally unique identifier for the device. An opaque identifier
	 * returned to NCCL without assumptions about individual platforms.
	 */
	const uint64_t guid;

	/*
	 * name of the device - should include the provider name, but may be
	 * augmented (in the case of mrail).  Set during the transport's
	 * initialization, and should be read-only from that point.
	 */
	const std::string name;

	/* do we need to use an mr rkey pool?  This is a
	 * provider-specific behavior determined when providers are
	 * selected.
	 */
	const bool need_mr_rkey_pool;

	/* Lock for concurrency since domains can be shared by
	 * multiple entities. */
	std::mutex device_lock;

	/**
	 * @brief	Base device destructor
	 * 
	 * Releases resources associated with base device.
	 */
	virtual ~nccl_net_ofi_device_t() = default;

protected:

	static bool compute_need_mr_rkey_pool(struct fi_info *info);

	/*
	 * create a new domain.  This funcion is a private pure
	 * virtual function, which is called from the base
	 * implementation of get_domain() and should not be called
	 * from the more general case.
	 */
	virtual nccl_net_ofi_domain_t *create_domain(unsigned int domain_key = 0) = 0;

	/**
	 * release all domains and endpoints. This function is a private
	 * function, which is called only during cleanup_resources() to free allocated
	 * domains and endpoints.
	 */
	int release_all_domain_and_ep();

	/**
	 * Non-owning cache of domains, indexed by domain key.
	 * Uses weak_ptr so the table does not keep domains alive.
	 * Comms own endpoints (shared_ptr), endpoints own domains
	 * (shared_ptr). When the last comm releases its endpoint,
	 * the domain is destroyed and the weak_ptr expires. Stale
	 * entries are purged lazily on the next get_domain() miss.
	 */
	std::unordered_map<unsigned int, std::weak_ptr<nccl_net_ofi_domain_t>> domain_table;

};


/**
 * Domain Object - Represents a protection and thread safety domain
 *
 * A domain is a weird combination of a Libfabric domain (and related
 * resources like an AV and CQ) as well as a general thread boundary.
 * Transports are free to implement fine grained threads, but
 * generally it is expected that calls into resources that share the
 * same domain will share the same lock.
 */
class nccl_net_ofi_domain_t : public std::enable_shared_from_this<nccl_net_ofi_domain_t> {
public:
	/**
	 * @brief	Default constructor.
	 *
	 * Initialize resources associated with the domain base class.
	 * Expectation is that this will be called by a transport's domain
	 * constructor
	 */
	nccl_net_ofi_domain_t(nccl_net_ofi_device_t *device_arg, unsigned int domain_key);

	/**
	 * Retrieve an fid_domain object associated with this domain to be used for 
	 * connection management. There may be more than one fid_domain per domain,
	 * depending on the transport; in that case, this will be the domain object
	 * associated with the "leader NIC".
	 */
	virtual ofi_domain_ptr *get_ofi_domain_for_cm() = 0;

	/**
	 * Retrieve the fid_domain object associated with this plugin domain
	 * with rail index. There may be more than one fid_domain per domain,
	 * depending on the transport.
	 *
	 * Note: this is particularly needed for the GIN plugin currently. We will
	 * have the transport implement the GIN API which will be addressed in
	 * follow-up PRs.
	 */
	virtual ofi_domain_ptr &get_ofi_domain(uint16_t rail_id) = 0;

	/**
	 * @brief       Returns number of rails.
	 */
	virtual uint16_t get_ofi_num_rails() const = 0;

	/* Create a new endpoint
	 *
	 * Pure virtual function to allocate a new endpoint structure
	 */
	virtual std::shared_ptr<nccl_net_ofi_ep_t> create_endpoint() = 0;

	/**
	 * @brief	Returns the base domain's device back-pointer.
	 */
	inline nccl_net_ofi_device_t *get_device() const
	{
		return device;
	}

	/*
	 * Retrieve an endpoint for this domain.  If a suitable
	 * endpoint does not exist, call create_endpoint() to create
	 * one and return that endpoint.
	 *
	 * @param endpoint_key Key for endpoint caching.
	 * Caller must provide an explicit key (e.g., TID or comm_id).
	 */
	std::shared_ptr<nccl_net_ofi_ep_t> get_ep(long endpoint_key);

	/*
	 * Protocol-agnostic MR cache for this device.
	 */
	nccl_ofi_mr_cache mr_cache;

	/* Whether the MR cache is enabled for this domain */
	const bool mr_cache_enabled;

	/* Lock protecting mr_cache operations */
	std::mutex mr_cache_lock;

	/* Memory registration key pool */
	nccl_ofi_idpool_t *mr_rkey_pool = nullptr;

	std::mutex domain_lock;

	/**
	 * @brief	Limit requested libfabric MR flags to those this domain may use.
	 *
	 * Callers pass the optional flags they would like (e.g. the EFA
	 * relaxed-ordering flag) without knowing whether they apply on this
	 * domain's provider and configuration; the flags that do not are dropped.
	 *
	 * @param opt_mr_flags:	Optional libfabric MR flags requested (0 = none)
	 * @return		The subset of opt_mr_flags allowed for this domain
	 */
	inline uint64_t filter_mr_flags(uint64_t opt_mr_flags) const
	{
		return opt_mr_flags & mr_flag_mask.load(std::memory_order_relaxed);
	}

	/**
	 * @brief	Register memory on one of this domain's libfabric domains.
	 *
	 * Same as nccl_ofi_ofiutils_mr_regattr(), except for the EFA PCIe relaxed
	 * ordering flag: a libfabric older than the headers the plugin was built
	 * against rejects it with -FI_EBADFLAGS. Such a registration is retried
	 * once without the flag, and if that succeeds, the flag is dropped from
	 * this domain's mask, so later registrations do not request it. Any other
	 * failure is returned unchanged.
	 *
	 * @param ofi_domain:	Libfabric domain (one rail) to register on
	 * @param mr_attr:	Memory region attributes
	 * @param flags:	Registration flags, usually including filter_mr_flags()
	 * @param log_level:	Level at which a failed registration is logged
	 * @return		Result containing error code and memory region pointer
	 */
	ofi_mr_result mr_regattr(ofi_domain_ptr &ofi_domain, struct fi_mr_attr *mr_attr,
				 uint64_t flags, nccl_ofi_mr_reg_log_level log_level);

	/**
	 * @brief       Erase all ep_table elements matching the provided ep
	 */
	void remove_ep_from_map(nccl_net_ofi_ep_t *ep);

	/**
	 * @brief	Destructor.
	 * 
	 * Cleans up base domain resources.
	 */
	virtual ~nccl_net_ofi_domain_t();

protected:

	/* Backpointer to the device associated with this domain. */
	nccl_net_ofi_device_t *const device = nullptr;

	/* The Domain index or a key in the device domain table */
	const unsigned int domain_key;

	/* Libfabric MR registration flags this domain may use (e.g. the EFA
	 * relaxed-ordering bit). Set at construction from the build, the
	 * parameters and the provider (0 for providers that accept none).
	 * mr_regattr() drops a flag the loaded libfabric rejects, hence atomic.
	 * Applied through filter_mr_flags(). */
	std::atomic<uint64_t> mr_flag_mask;

	/**
	 * Release all endpoints by clearing the ep_table.
	 */
	int release_all_ep();

	/**
	 * Non-owning cache of endpoints, indexed by endpoint key
	 * (thread ID or comm_id for GIN). Uses weak_ptr so the
	 * table does not keep endpoints alive. Comms own endpoints
	 * via shared_ptr (ep). When the last comm releases
	 * its endpoint, the ep is destroyed and the weak_ptr
	 * expires. Stale entries are purged lazily on the next
	 * get_ep() miss.
	 */
	std::unordered_map<long, std::weak_ptr<nccl_net_ofi_ep_t>> ep_table;
};


/**
 * Endpoint - A per-Proxy Thread device abstraction
 *
 * The device structure is shared across potentially multiple proxy
 * threads (depending on NCCL configuration).  The Endpoint abstracts
 * a unique address (assuming an RDM provider), allowing for the
 * possibility that the underlying transport uses an endpoint per
 * thread (or per thread calling listen/connect) to drive traffic
 * across multiple Libfabric endpoints and completion queues.
 *
 * Endpoints are implicitly created as part of the get_ep() call
 * in the device interface.  Whether they are created during the first
 * call to get_ep() or during initialization is left to the
 * implementation.
 */
class nccl_net_ofi_ep_t : public std::enable_shared_from_this<nccl_net_ofi_ep_t> {
public:
	/**
	 * @brief	Default constructor.
	 * 
	 * Initialize resources associated with the endpoint base class.
	 * Expectation is that this will be called by a transport's endpoint
	 * constructor 
	 */
	nccl_net_ofi_ep_t(std::shared_ptr<nccl_net_ofi_domain_t> domain);

	/* Create a receiving object and provide a handle to it.
	 *
	 * The callee can expect that the handle provides
	 * NCCL_NET_HANDLE_MAXSIZE bytes and will be exchanged across
	 * the wire through an out of band mechanism. The callee must
	 * allocate memory for listen_comm.
	 *
	 * The callee has to guarantee that the state stage of the
	 * handle is set to COMM_CREATE_START.
	 */
	virtual int listen(nccl_net_ofi_conn_handle_t *handle,
			   nccl_net_ofi_listen_comm **listen_comm) = 0;

	/* Create a connection to a process that has called
	 * listen().
	 *
	 * The callee has to guarantee the following invariants when
	 * this function returns 0 and no send
	 * communicator has been returned
	 * 1) The state stage of the handle is set to a value
	 * different from COMM_CREATE_START.
	 * 2) The communicator state of the handle stores a pointer to
	 * a communicator. Also, the endpoint pointer member variable
	 * of that communicator points to the endpoint passed to
	 * this connect() function.
	 *
	 * The callee must allocate memory for send_comm.
	 */
	virtual int connect(nccl_net_ofi_conn_handle_t *handle,
			    nccl_net_ofi_send_comm **send_comm,
			    int trafficClass) = 0;

	/**
	 * Retrieve an fid_cq object associated with this endpoint to be used for
	 * connection management. There may be more than one fid_cq, depending
	 * on the transport; in that case, this will be the cq object associated with the
	 * "leader NIC".
	 */
	virtual ofi_cq_ptr &get_ofi_cq_for_cm() = 0;

	nccl_ofi_spinlock ep_lock;

	/*
	 * Boolean flag indicating whether the endpoint is still valid and usable
	 *
	 * When a communicator is closed with inflight requests, the endpoint is
	 * marked inactive, preventing further use of communicators on the
	 * endpoint. Transports should check the ep_active flag before using
	 * OFI resources associated with the endpoint (CQs, endpoints, AVs)
	 *
	 * This flag is protected by ep_lock
	 */
	bool ep_active;

	/**
	 * Invalidate endpoint. Marks the endpoint as inactive and removes it from the
	 * thread->ep map, so future communicators do not use this endpoint.
	 *
	 * Caller is assumed to hold ep_lock
	 */
	virtual void invalidate();

	/**
	 * Get reference to the back-pointed net domain object associated with
	 * this endpoint
	 */
	inline nccl_net_ofi_domain_t &get_domain() const
	{
		return *domain;
	}

	/**
	 * @brief	Virtual destructor.
	 */
	virtual ~nccl_net_ofi_ep_t() = default;

protected:
	/* Backpointer to the domain associated with this ep.
	 * Holds a shared_ptr to keep the domain alive as long as
	 * this endpoint exists. */
	std::shared_ptr<nccl_net_ofi_domain_t> domain;
};

/**
 * Base class enclosing the context parameter we pass to every Libfabric
 * operation. Derived classes implement the completion callbacks for each
 * protocol (RDMA, SendRecv, CM).
 */
class nccl_net_ofi_context {
public:
	virtual ~nccl_net_ofi_context() = default;

	/**
	 * Callback to be invoked upon completion of the request
	 *
	 * @param ep: the endpoint whose CQ is being polled. The caller
	 * 	      holds its ep_lock.
	 * @param cq_entry: cq entry from Libfabric
	 * @param rail_id: the rail on which the cq entry arrived.
	 * 		   Ignored in SENDRECV protocol
	 */
	virtual int handle_cq_entry(nccl_net_ofi_ep_t &ep, struct fi_cq_entry *cq_entry,
				    uint16_t rail_id) REQUIRES(ep.ep_lock) = 0;

	/**
	 * Callback to be invoked upon completion-with-error of the request
	 *
	 * @param ep: the endpoint whose CQ is being polled. The caller
	 * 	      holds its ep_lock.
	 * @param cq: Libfabric completion queue
	 * @param err_entry: err entry from Libfabric
	 * @param rail_id: the rail on which the cq err entry arrived.
	 * 		   Ignored in SENDRECV protocol
	 */
	virtual int handle_error_entry(nccl_net_ofi_ep_t &ep, struct fid_cq *cq,
				       struct fi_cq_err_entry *err_entry,
				       uint16_t rail_id) REQUIRES(ep.ep_lock) = 0;

	/**
	 * Libfabric context object. A pointer to this context is passed to all
	 * Libfabric operations
	 */
	struct fi_context2 ofi_ctx;
};

enum nccl_net_ofi_comm_type_t {
	NCCL_NET_OFI_BASE_COMM,
	NCCL_NET_OFI_LISTEN_COMM,
	NCCL_NET_OFI_SEND_COMM,
	NCCL_NET_OFI_RECV_COMM,
};

/**
 * Communicator - base class for communicator structures
 *
 * This is the base class for the listen, send, and recv
 * communicators.  It should not be directly extended by transports,
 * but instead underlying transports should extend the listen, send,
 * and recv communicators.
 */
class nccl_net_ofi_comm {
public:
	virtual ~nccl_net_ofi_comm() = default;

	enum nccl_net_ofi_comm_type_t type;
	/* Shared ownership of the endpoint. Keeps ep alive as long
	 * as this comm exists. */
	std::shared_ptr<nccl_net_ofi_ep_t> ep;
	int dev_id;
};

/**
 * Listen Communicator - Communicator for a listen/accept pairing
 */
class nccl_net_ofi_listen_comm : public nccl_net_ofi_comm {
public:
	virtual ~nccl_net_ofi_listen_comm() = default;

	virtual int accept(nccl_net_ofi_recv_comm **recv_comm) = 0;
	virtual int close() = 0;
};

class nccl_net_ofi_send_comm : public nccl_net_ofi_comm {
public:
	// TODO: Potentially store this here: int trafficClass;

	/*
	 * @brief	Register memory region on send communicator (both Host and CUDA)
	 *
	 * @return	Memory handle for data send operations
	 * @return	0 on success
	 *		non-zero on error
	 */
	virtual int regMr(nccl_ofi_mr_ckey_ref ckey, int type, void **mhandle) = 0;

	/*
	 * @brief	Deregister memory region on send communicator (both Host and CUDA)
	 *
	 * @return	Memory handle for data send operations
	 * @return	0 on success
	 *		non-zero on error
	 */
	virtual int deregMr(nccl_net_ofi_mr_handle_t *mhandle) = 0;

	virtual int send(void *data, size_t size, int tag, nccl_net_ofi_mr_handle_t *mhandle, nccl_net_ofi_req **req) = 0;
	virtual int close() = 0;
	virtual int write(void* src, size_t size, void* src_mhandle, uint64_t dest, uint64_t mr_key, nccl_net_ofi_req **req) = 0;
	virtual int write_inline( void* src, size_t size, uint64_t dest, uint64_t mr_key, nccl_net_ofi_req **request) = 0;
};

class nccl_net_ofi_recv_comm : public nccl_net_ofi_comm {
public:
	/*
	 * @brief	Register memory region on recv communicator (both Host and CUDA)
	 *
	 * @return	Memory handle for data recv operations
	 * @return	0 on success
	 *		non-zero on error
	 */
	virtual int regMr(nccl_ofi_mr_ckey_ref ckey, int type, void **mhandle) = 0;

	/*
	 * @brief	Deregister memory region on recv communicator (both Host and CUDA)
	 *
	 * @return	Memory handle for data recv operations
	 * @return	0 on success
	 *		non-zero on error
	 */
	virtual int deregMr(nccl_net_ofi_mr_handle_t *mhandle) = 0;

	virtual int recv(int n, void **data, size_t *sizes, int *tags,
			     nccl_net_ofi_mr_handle_t **mhandles, nccl_net_ofi_req **req) = 0;

	virtual int flush(int n, void **data, int *sizes,
			      nccl_net_ofi_mr_handle_t **mhandles, nccl_net_ofi_req **req) = 0;

	virtual int close() = 0;

	virtual int read(void* dest, size_t size, void* dest_mhandle,
		    uint64_t src, uint64_t mr_key, nccl_net_ofi_req **req) = 0;
};

/**
 * Top-level plugin data
 *
 * Data associated with an instance of the plugin (which may involve
 * multiple proxy threads and multiple devices).  There will be a
 * single instance of this structure, exposed as a global variable
 * named nccl_net_ofi_plugin, which is valid after NCCL calls init()
 * on the plugin.
 */
class nccl_net_ofi_plugin_t {
public:
	/**
	 * @brief	Default constructor for the nccl_net_ofi_plugin class
	 *
	 * Construct a nccl_net_ofi_plugin object with an empty p_devs device vector.  This is
	 * expected to be called from the transport-specific RDMA plugin creation function, which
	 * is called from nccl_net_ofi_create_plugin() and should call
	 * set_num_physical_devices() with the number of devices derived from the created
	 * topology.
	 */
	nccl_net_ofi_plugin_t(const nccl_ofi_topo_t *topo_arg)
		: topo(topo_arg)
	{}

	/**
	 * @brief	Size constructor for the nccl_net_ofi_plugin class
	 *
	 * Construct a nccl_net_ofi_plugin object with a p_devs vector with size num_devices.
	 * This is expected to be called from the transport-specific SENDRECV plugin creation
	 * function, which is called from nccl_net_ofi_create_plugin().
	 */
	nccl_net_ofi_plugin_t(size_t num_devices, const nccl_ofi_topo_t *topo_arg)
		: p_devs(num_devices, nullptr),
		  v_devs(num_devices, nullptr),
		  v_dev_backing(num_devices),
		  topo(topo_arg)
	{
		/* Validate that at least one Libfabric NIC was found */
		assert(!p_devs.empty());
	}

	/**
	 * @brief	Destructor for the nccl_net_ofi_plugin class
	 *
	 * Destruct a nccl_net_ofi_plugin object.  This is expected to be
	 * called from the transport-specific plugin destructor.
	 */
	virtual ~nccl_net_ofi_plugin_t();

	/**
	 * Complete initialization of plugin
	 *
	 * When a plugin is first created, it should not create any
	 * network resources -- create is called to understand the
	 * configuration of the network and see which transports can
	 * run.  The base code will pick one and call complete_init,
	 * at which point devices and network resources can be
	 * created.
	 */
	virtual int complete_init() = 0;

	inline int assign_device(size_t device_index, nccl_net_ofi_device_t *device)
	{
		if (device_index >= get_num_physical_devices()) {
			return -ENOSPC;
		}
		p_devs[device_index] = device;
		return 0;
	}

	/**
	 * @brief	Look up a physical or virtual device by NCCL device ID
	 *
	 * IDs below the physical count are physical devices; the next
	 * get_num_virtual_devices() IDs are virtual devices.
	 */
	inline nccl_net_ofi_device_t *get_device(size_t device_index) const
	{
		size_t num_physical = get_num_physical_devices();
		if (device_index < num_physical) {
			return p_devs[device_index];
		}
		if (device_index - num_physical < get_num_virtual_devices()) {
			return v_devs[device_index - num_physical];
		}
		NCCL_OFI_WARN("Invalid device index %zu", device_index);
		return nullptr;
	}

	inline size_t get_num_physical_devices() const
	{
		return p_devs.size();
	}

	inline size_t get_num_virtual_devices() const
	{
		return num_v_devs.load(std::memory_order_acquire);
	}

	/**
	 * @brief	Number of physical plus virtual devices, as reported to NCCL
	 */
	inline size_t get_num_total_devices() const
	{
		return get_num_physical_devices() + get_num_virtual_devices();
	}

	/**
	 * @brief	Allocate a virtual device ID, construct the device, and publish it
	 *
	 * If a virtual device with the same ordered backing list exists, its ID is
	 * returned without calling construct.  A failed construction consumes no ID.
	 *
	 * @param	backing_devs	Ordered physical device IDs of the virtual device
	 * @param	construct	Creates the device for the given virtual ID;
	 *				returns nullptr on failure
	 * @param	dev_id		Output virtual device ID
	 * @return	0 on success, -ENOSPC if the virtual device table is full,
	 *		-EINVAL if construction fails
	 */
	int add_vdevice(const std::vector<int> &backing_devs,
			const std::function<nccl_net_ofi_device_t *(int)> &construct,
			int *dev_id);

	/**
	 * @brief	Whether NCCL may create virtual devices through make_vdevice()
	 */
	virtual bool supports_vdevices() const
	{
		return false;
	}

	/**
	 * @brief	Create a virtual device from an ordered list of physical device IDs
	 *
	 * @return	0 with dev_id set, or a negative errno if the request is rejected
	 */
	virtual int make_vdevice(const std::vector<int> &backing_devs, int *dev_id)
	{
		return -ENOTSUP;
	}

	inline const nccl_ofi_topo_t *get_topo() const
	{
		return topo;
	}

	/**
	 * @brief	Set properties obtained from libfabric NIC Info.
	 *
	 * @return	Populated props structure
	 */
	int nccl_net_ofi_info_properties(struct fi_info *nic_prov,
					 int dev_id,
					 int num_devices,
					 nccl_ofi_properties_t *props) const;
protected:
	/**
	 * @brief	Size the physical and virtual device tables
	 *
	 * Must be called once, before devices are assigned, by plugins
	 * that use the default constructor.
	 */
	inline void set_num_physical_devices(size_t num_devices)
	{
		p_devs.resize(num_devices, nullptr);
		v_devs.resize(num_devices, nullptr);
		v_dev_backing.resize(num_devices);
	}

	/* Array of physical devices */
	std::vector<nccl_net_ofi_device_t *> p_devs;

	/*
	 * Virtual devices, capped at the physical count since NCCL places each
	 * physical NIC in at most one vNIC.  Never resized after creation, so
	 * slots below num_v_devs can be read without v_devs_lock.
	 */
	std::vector<nccl_net_ofi_device_t *> v_devs;

	/* Ordered backing physical device IDs of each virtual device */
	std::vector<std::vector<int>> v_dev_backing;

	/* Published virtual device count; stored with release after the slot is filled */
	std::atomic<size_t> num_v_devs{0};

	/* Serializes add_vdevice() */
	std::mutex v_devs_lock;

	/*
	 * Hardware topology (non-owning pointer).
	 *
	 * The topology object is created and owned by a file-scope
	 * static unique_ptr in nccl_ofi_net.cpp (see global comment
	 * above nccl_net_ofi_create_plugin).  After protocol selection,
	 * the winning plugin receives a non-owning raw pointer here so
	 * that complete_init() and get_properties() can read topology
	 * data.  Plugins must not free this pointer; the static
	 * unique_ptr handles cleanup automatically.
	 */
	const nccl_ofi_topo_t *const topo = nullptr;
};


/*
 * Create a plugin object
 *
 * Create a plugin object and initialize all the resources,
 * including devices, required for operation.  This function will pick
 * the correct transport and call its create function to actually
 * create the plugin (which is a little hacky, but it works).
 */
int nccl_net_ofi_create_plugin(nccl_net_ofi_plugin_t **plugin_p);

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
int nccl_net_ofi_alloc_mr_buffer(size_t size, void **ptr);

/*
 * @brief	Deallocate memory region allocated by function nccl_net_ofi_alloc_mr_buffer()
 *
 * @return	Pointer to memory region
 * @param	size
 *		Size of the memory region
 * @return	0, on success
 *		error, on others
 */
int nccl_net_ofi_dealloc_mr_buffer(void *ptr, size_t size);


/*
 * @brief       Parse selected provider for required behavior flags
 * @return      0 (Success)
 *
 * Set required behavior flags (and print debugging information) for
 * virt_addr_mr, endpoint_mr and data_progress_auto.
 */
int nccl_net_ofi_query_provider_capabilities(const struct fi_info *selected_provider,
					     unsigned int num_providers);

/*
 * @brief       Retrieve maximum size of inject RMA operations of ofi endpoint
 *
 * @return      0, on success
 *              -FI_ENOPROTOOPT, in case option to retrieve size is not available
 *              error, on others
 */
int get_inject_rma_size_opt(struct fid_ep *ofi_ep,
			    size_t *max_write_inline_size);

/*
 * @brief       gettid() wrapper
 * return       thread id of the current thread (always succeeds)
 */
long nccl_net_ofi_gettid(void);

 /*
 * @brief   Configures NCCL_PROTO environment variable to "simple".
 *
 * @details If NCCL_PROTO is not set, configures it to "simple" protocol.
 *          If NCCL_PROTO is already set, skip the configuration.
 *
 * @input   log reason string
 *
 * @return  0 on success or when warning is issued
 *          -errno in case of any failure
 */
int nccl_net_ofi_configure_nccl_proto_simple(const char *log_reason);

/*
 * generate host hash for topology file
 */
uint64_t getHostHash(void);

#endif // End NCCL_OFI_H_
