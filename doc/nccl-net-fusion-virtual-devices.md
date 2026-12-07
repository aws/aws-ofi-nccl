# NCCL Net Fusion and SENDRECV Virtual Devices

## Status

This document records the design discussed for adding NCCL Net Fusion support to
the SENDRECV transport. It is an implementation plan, not a statement that the
code has been implemented.

The design targets the latest NCCL release and its Net v12 plugin API. NCCL
behavior described here is taken from NCCL's `src/graph/topo.cc` and
`src/plugin/net/net_v12.cc`.

It replaces the plugin-side NIC grouping proposed in
[aws-ofi-nccl#1432](https://github.com/aws/aws-ofi-nccl/pull/1432) and
incorporates the review feedback on that PR. See
[Review Feedback from PR #1432](#review-feedback-from-pr-1432).

## Why Plugin Multi-Rail With Net Fusion

Review question: with NCCL Net Fusion now usable, is multi-rail at the plugin
level worth the effort?

Net Fusion moves the *grouping decision* to NCCL, but it does not move the data
path. After `makeVDevice`, NCCL issues `isend()`/`irecv()` on the vNIC ID and
never splits a transfer across its members; the plugin must still carry the
fused device's traffic, as NCCL's own IB plugin does for merged devices.

Alternatives:

| Option | Plugin work | Behavior |
|--------|-------------|----------|
| A. No plugin multi-rail | None | One NCCL device per NIC. NCCL maps channels across all NICs local to a GPU (`ncclTopoGetLocalNetType()`, tunable with `NCCL_NETDEVS_POLICY`). Each channel is pinned to one NIC. |
| B. Net Fusion with STRIPE | This design | NCCL sees one vNIC with aggregate bandwidth; the plugin splits large messages across member NICs. |
| C. Plugin topology grouping (PR #1432) | Rejected | Changes the default device count and breaks existing configurations. |

Option A covers a GPU with one NIC, and a GPU with several NICs when NCCL can
afford at least one channel per NIC per peer. It does not cover:

- SM-limited jobs, where fewer channels than NICs are available
  (`NCCL_MAX_CTAS`, `NCCL_MAX_NCHANNELS`, or framework limits);
- large all-to-all, where `ncclTopoComputeP2pChannels()` reduces channels per
  peer below the NIC count, so each peer's traffic uses one NIC.

The plugin is required to serve both one-NIC and multi-NIC GPUs, so option B is
implemented. Physical devices keep option A's behavior; virtual devices are
created only for GPUs with several local NICs.

Per-message round-robin (the former RR mode) is not pursued: it has the same
granularity as NCCL's channel-to-NIC mapping in option A, and STRIPE already
sends messages no larger than `OFI_NCCL_MIN_STRIPE_SIZE` whole on a rotating
primary rail.

The cost is one extra operation per message: STRIPE always sends a zero-byte
head carrying the length, followed by at least one data operation, while RR
sends one operation. The head cannot be skipped for small messages, because
the receiver knows only the `irecv()` size bound, not the actual length, until
the head arrives. If validation shows a small-message regression, a
single-operation path for small messages may be added later as a separate
negotiated mode.

Validation, comparing option A (master, then `NCCL_NETDEVS_POLICY=ALL`) with
option B on the same nodes:

1. `all_reduce_perf` and `alltoall_perf` with `NCCL_MAX_NCHANNELS` below twice
   the NIC count.
2. `alltoall_perf` at the largest available node count.
3. `sendrecv_perf` between two ranks on different nodes.
4. Small-message `sendrecv_perf` (up to `OFI_NCCL_MIN_STRIPE_SIZE`) for latency
   and message rate, to measure the head overhead.
5. Default-channel runs of the above, where option B must not regress.

Results set `OFI_NCCL_MIN_STRIPE_SIZE` and the per-platform default of
`OFI_NCCL_SENDRECV_AUTO_FUSION`.

## Supported Topologies

| Topology | NCCL devices | Data path |
|----------|--------------|-----------|
| One GPU, one NIC | Physical device per NIC | `SINGLE_RAIL`, identical to master |
| One GPU, 2-4 local NICs | One vNIC per GPU | STRIPE across the NICs |
| One GPU, more than 4 local NICs | vNICs of at most 4 NICs | STRIPE within each vNIC; NCCL spreads channels across the vNICs |
| Several GPUs sharing one NIC | Physical device per NIC | `SINGLE_RAIL`, identical to master |
| Several GPUs sharing several NICs | NICs split evenly per GPU, as in `nccl_ofi_topo_group()` | STRIPE where a GPU's share has 2 or more NICs |
| Mixed nodes | Per node, as above | Virtual/physical connections fall back to `SINGLE_RAIL` |
| NICs without PCI information (`NIC_DUP_CONNS`, virtual NICs) | Physical device per provider entry | `SINGLE_RAIL`, identical to master |

## Automatic Fusion

NCCL's default merge level (`PORT`) does not fuse separate EFA or Slingshot PCI
devices, and a manually chosen level (`PIX`, `PXB`, `PHB`) can merge NICs that
belong to different GPUs. To serve multi-NIC GPUs without user configuration,
the plugin supplies the groups itself:

1. When `OFI_NCCL_SENDRECV_AUTO_FUSION` is enabled and neither
   `NCCL_NET_FORCE_MERGE` nor `NCCL_NET_MERGE_LEVEL` is set,
   `sendrecv_init()` builds a scratch
   topology from copies of the provider list and runs `nccl_ofi_topo_group()`,
   which assigns each GPU its closest NICs. The scratch topology is freed
   immediately; the physical device list is unchanged.
2. Each group of two or more NICs becomes one `NCCL_NET_FORCE_MERGE` entry,
   for example `NCCL_NET_FORCE_MERGE="rdmap16s27,rdmap32s27;rdmap48s27,rdmap64s27"`,
   using the exact physical device names reported by `getProperties()`. Groups
   larger than four are split into chunks of at most four. Groups of one are
   omitted.
3. Every emitted group is validated with the same checks as `makeVDevice`
   (provider capabilities, same NUMA node, rail count). A force-merge failure is
   fatal in NCCL, so a group that would be rejected is not emitted.
4. The variable is set through `env_manager` without overwriting user values,
   before NCCL reads it in `ncclTopoGetSystem()`.
5. If the scratch topology cannot be built (for example, no PCI information),
   no variable is set and an INFO message is logged; initialization never
   fails because of fusion.

GPU detection in `nccl_ofi_topo` already covers NVIDIA and AMD GPUs; Neuron has
no grouping, so Neuron builds never fuse.

## Configuration

The draft PR #1432 introduced `OFI_NCCL_SENDRECV_MULTIRAIL` and
`OFI_NCCL_SENDRECV_STRIPING`. Neither exists on master, and this design does
not introduce them: the transfer mode follows the device type, and the wire
format follows the device type (see
[Wire format and compatibility](#wire-format-and-compatibility)).

| Setting | Status | Purpose |
|---------|--------|---------|
| `NCCL_NET_FORCE_MERGE`, `NCCL_NET_MERGE_LEVEL` | NCCL | User control of fusion; `NCCL_NET_MERGE_LEVEL=LOC` disables it |
| `OFI_NCCL_SENDRECV_AUTO_FUSION` | New, default off | Plugin-generated `NCCL_NET_FORCE_MERGE` (see [Automatic Fusion](#automatic-fusion)); the platform table may change the default once validated |
| `OFI_NCCL_SENDRECV_DRAIN_STALL_MS`, `OFI_NCCL_SENDRECV_DRAIN_TIMEOUT_MS` | New | Teardown limits for STRIPE communicators |
| `OFI_NCCL_MIN_STRIPE_SIZE` | Existing (RDMA) | Reused as the STRIPE threshold; shared with RDMA |
| `OFI_NCCL_FORCE_NUM_RAILS` | Existing (RDMA) | Unchanged; not used by SENDRECV |

With all defaults, SENDRECV behaves as on master unless the user asks NCCL to
fuse NICs.

## Goal

Add support for virtual NCCL network devices while preserving physical
SENDRECV devices and avoiding duplicate plugin-level topology grouping.

The desired model is:

- Physical NCCL device: exactly one backing Libfabric NIC and one SENDRECV
  single-rail communicator.
- Virtual NCCL device: two or more backing physical NICs, created through
  `makeVDevice`, with SENDRECV STRIPE scheduling.
- Mixed nodes: a virtual/physical connection falls back to a single rail.
- Default configuration: identical to master, including device count, data
  path, and wire format.

The virtual and physical IDs share NCCL's network-device ID namespace. Virtual
IDs are allocated contiguously starting at the physical device count, are never
reused, and `devices()` returns the physical plus virtual count. NCCL depends on
this: after creating vNICs it calls `devices()` again, computes
`nVirtual = nDevs - nPhysical`, and enumerates IDs `[nPhysical, nDevs)`.

## Relationship to Existing Multirail Work

The plugin currently has a grouped-topology design that presents one NCCL device
containing multiple NICs (PR #1432). That approach should not be used together
with `makeVDevice` virtual-device composition.

Grouping one physical NCCL device with several rails in `sendrecv_init()` and
using it as the default changes the device count and makes `SINGLE_RAIL`
behavior less compatible. The grouping logic, `OFI_NCCL_FORCE_NUM_RAILS` for
SENDRECV, and the SENDRECV-owned topology are removed.

Virtual-device composition is preferable because NCCL creates the virtual
device and supplies the backing physical device IDs through
`ncclNetVDeviceProps_v12_t::ndevs` and `devs[]`.

## Device and Communicator Model

### Physical device

A physical device represents one Libfabric NIC/provider entry:

```text
NCCL device ID 0 -> backing physical NIC 0
NCCL device ID 1 -> backing physical NIC 1
```

Operations called with a communicator created from a physical device use
`SINGLE_RAIL` mode and never post STRIPE operations. A physical device creates
exactly one domain, AV, CQ, and endpoint, and only that CQ is polled.

### Virtual device

A virtual device represents a plugin-defined composition of physical devices:

```text
NCCL virtual device ID 4 -> backing NICs {0, 1, 2}
```

The plugin should retain:

- The virtual ID.
- The ordered list of backing physical device IDs.
- The configured mode: STRIPE.
- The effective mode after connection negotiation.

The virtual ID should be carried by the communicator rather than inferred later
from the numeric device ID in `isend()` or `irecv()`.

## makeVDevice

The Net API callback creates a virtual device from its backing physical device
list:

```cpp
ncclResult_t makeVDevice(int *d, ncclNetVDeviceProps_v12_t *props);
```

The implementation should:

1. Validate `ndevs`: `2 <= ndevs <= SENDRECV_MAX_NUM_RAILS`.
2. Validate every backing physical device ID.
3. Reject duplicate or unsupported backing devices.
4. Under the virtual-device lock, compute the next ID as
   `physical_count + virtual_count`.
5. Duplicate the relevant Libfabric provider information for backing NICs.
6. Create a virtual SENDRECV device with the backing IDs and effective mode.
7. Publish the device and increment the virtual count only after construction
   succeeds, so a failure leaves no gap and consumes no ID.
8. Return the virtual ID to NCCL.

## NCCL vNIC Usage and Decisions

### How NCCL uses makeVDevice

- NCCL loads `ncclNetPlugin_v12` by `dlsym()` and uses the plugin's struct
  directly. It reads `makeVDevice` in `ncclTopoGetSystem()`, after plugin
  `init()`.
- vNICs are created once per process per plugin; NCCL caches the virtual count.
- Auto-merge groups physical NICs whose PCI distance is at most
  `NCCL_NET_MERGE_LEVEL`, up to `NCCL_NET_MAX_DEVS_PER_NIC` (8 for Net v12).
  `NCCL_NET_FORCE_MERGE` defines groups explicitly.
- NCCL never calls `makeVDevice` with `ndevs == 1`. Unmerged NICs stay
  physical and are used directly.
- Physical NICs fused into a vNIC are marked `net=0 keep=0` and are not used
  for data. The vNIC inherits the GUID of its first physical NIC.
- The default merge level is `PORT` (Vera Rubin: `PHB` with the `RAIL` merge
  policy). Separate EFA PCI devices are therefore not fused by default; the
  plugin supplies `NCCL_NET_FORCE_MERGE` (see
  [Automatic Fusion](#automatic-fusion)), and users can override it with
  `NCCL_NET_FORCE_MERGE` or `NCCL_NET_MERGE_LEVEL`.
- An auto-merge `makeVDevice` failure is not fatal: NCCL marks the group's
  members as disconnected from the root and restarts placement, so those NICs
  end up in smaller groups or stay physical. A force-merge failure is fatal
  (`ncclInvalidUsage`).
- After `makeVDevice` succeeds, NCCL locates the physical members by
  `props.name` and computes the vNIC's PCI parent. Fusing NICs from different
  NUMA domains fails init.

### Export rule

The plugin sets `ncclNetPlugin_v12.makeVDevice` during `init()` when:

- the selected protocol is SENDRECV, and
- `OFI_NCCL_NIC_DUP_CONNS <= 1`. Duplicated provider entries share a NIC name
  and have no PCI information, so NCCL cannot place a vNIC built from them
  (this covers p3dn.24xlarge, which defaults to `dup_conns = 4`).

Otherwise the pointer stays NULL, so the RDMA protocol keeps today's
physical-only device model. The v9-v11 tables keep `makeVDevice = NULL`; the
latest NCCL uses v12.

Offering `makeVDevice` does not by itself create virtual devices. At NCCL's
default merge level only ports of the same NIC are fused; separate EFA or
Slingshot PCI devices are not. A multi-port NIC reached through SENDRECV is
fused only if it passes the STRIPE requirements; otherwise `makeVDevice`
rejects it and its ports stay physical.

On a node where every GPU has one NIC, no virtual devices are created, so the
same settings can be used across a mixed cluster.

### Rejected requests

`makeVDevice` returns an error, with a warning, when:

- `ndevs < 2` or a backing ID is invalid, virtual, or duplicated.
- `ndevs > SENDRECV_MAX_NUM_RAILS` (4). NCCL v12 may request up to 8; on
  rejection auto-merge falls back to smaller groups or physical NICs. Users who
  want specific groups of up to four NICs use `NCCL_NET_FORCE_MERGE`. Widening
  the tag IDX/CNT fields to support 8 rails is future work.
- The effective mode is `SINGLE_RAIL` because a backing NIC cannot support
  STRIPE (fewer than 43 tag bits, or CQ data smaller than 8 bytes). Creating
  the device would make NCCL schedule aggregate bandwidth onto one rail.

Because auto-merge failures are non-fatal, rejection leaves the affected NICs
usable as physical devices. Force-merge failures are fatal, which is why the
plugin validates the groups it emits for automatic fusion.

### Resources

A virtual device opens its own fabric, domain, CQ, AV, and endpoint per
backing NIC. The physical devices it fuses are not used by NCCL, so there is
no contention with them.

### Mixed virtual/physical connections

On one node, fused NICs are reached only through their vNIC and unfused NICs
remain physical. A virtual/physical connection occurs when peers fuse
differently (different NIC topology or merge level), or when the peer runs an
older plugin. The negotiation in [Connection Protocol](#connection-protocol)
handles it by falling back to `SINGLE_RAIL`.

## Plugin Base Storage

The transport-neutral plugin base should distinguish physical and virtual devices:

```text
p_devs[] : physical NCCL devices
v_devs[] : virtual NCCL devices
```

The virtual ID should be resolved by:

```text
if ID < physical_count:                  physical p_devs[ID]
else if ID < physical_count + v_count:   virtual v_devs[ID - physical_count]
else:                                    invalid
```

`v_devs[]` is sized once at plugin creation (capped at `physical_count`, since
NCCL places each physical NIC in at most one vNIC) and never resized. The
published virtual count is atomic: writers store with release after the slot is
filled, and readers load with acquire, so `get_device()` and `devices()` do not
take the lock. `make_vdevice()` fails once the cap is reached.

If `makeVDevice` is called again with an identical ordered backing list, the
existing virtual ID is returned instead of allocating a new one.

The base plugin should provide:

- `add_vdevice()`: allocate the ID, construct, and publish in one step.
- `get_device()` supporting both namespaces.
- `get_num_physical_devices()`: for internal callers (init endpoint selection,
  RDMA, GIN, properties).
- `get_num_total_devices()`: for `nccl_net_ofi_devices()` and bounds checks.
- `make_vdevice()` as a transport-overridable virtual-device hook.

The existing `get_num_devices()` should be replaced by the two explicit
accessors so every caller chooses physical or total.

The base plugin destructor must clean up both physical and virtual devices.

## SENDRECV Routing

Modes:

- `SINGLE_RAIL`: physical devices, and virtual communicators whose
  negotiation falls back to one rail.
- `STRIPE`: virtual communicators with two or more negotiated rails.

Virtual devices exist only when NCCL fuses NICs, through the user's NCCL
settings or automatic fusion. The RR mode is not carried over from PR #1432.

The virtual communicator must know its backing device list; `isend()` and
`irecv()` must not infer backing NICs only from an NCCL numeric ID later.

## Stripe Protocol

### Message layout

- Each message takes the next message index from the communicator window
  (32 outstanding messages); `SEQ = index mod 64` is carried in the tag.
- The head is a zero-payload send carrying the message length in remote CQ
  data, posted on the primary rail `SEQ mod num_rails`.
- Both peers compute the stripe layout from the length, the negotiated rail
  count, and the negotiated minimum stripe size. Stripe `i` goes on rail
  `(primary + i) mod num_rails`.
- Messages no larger than the minimum stripe size use one stripe on the
  primary rail; this gives round-robin distribution of small messages.
- A zero-byte message carries one empty stripe, so every message has at least
  one data operation.

Deriving the primary rail from `SEQ` (not from the unbounded index) means two
messages with the same `SEQ` always use the same rails. With
`FI_ORDER_SAS`, their heads and stripes are matched in send order on each rail,
for any rail count, including counts that do not divide 64.

### Receiver-side flow control

Head receives are posted with an exact `SEQ` (no `SEQ` bits in the ignore
mask), one per free slot:

- At connection time the receiver posts head receives for `SEQ` 0..63 on their
  primary rails.
- When a head is dispatched to its `irecv()` and its slot is freed, the receiver
  reposts the head receive for that `SEQ`, which will match the message 64
  indices later.
- A head that arrives early waits in the provider's unexpected queue until its
  slot is free. It cannot overwrite an undispatched slot.

This is a credit scheme that does not depend on provider completion semantics.
STRIPE no longer relies on `FI_MATCH_COMPLETE`; stripes are sent without it.
The number of in-flight messages per communicator is bounded by the sender
window and by NCCL's own outstanding-request limit per connection.

### Provider requirements

STRIPE requires, on every backing NIC:

- at least 43 tag bits (`SENDRECV_TAG_WIDTH`),
- `cq_data_size >= 8`, read from each NIC's reported
  `domain_attr->cq_data_size`. It is not requested in the hints, so providers
  without CQ data still load as physical devices,
- `FI_ORDER_SAS` (already requested).

A virtual device whose backing NICs do not meet these is rejected by
`makeVDevice`.

### Errors

Any network error on a STRIPE communicator fails the whole communicator:
queued work is dropped and posted receives are cancelled. A per-request failure
would leave a stale posted receive or unexpected message under a reused tag.

## Connection Protocol

### Wire format and compatibility

The connect-message format follows the device type, so peers running older
plugins always interoperate:

- Physical devices always use master's legacy `nccl_ofi_connection_info_t`
  message (72 bytes).
- Virtual devices use the extended message only toward a listener that
  advertises it, and the legacy message otherwise.

The SENDRECV data follows the CM header (`nccl_ofi_cm_conn_msg`, 88 bytes),
which is unchanged. The extended layout is:

```text
offset  0  magic            uint32
offset  4  version          uint16   1
offset  6  length           uint16   280, size of the SENDRECV data
offset  8  mode             uint16
offset 10  num_rails        uint16
offset 12  comm_id          uint32
offset 16  min_stripe_size  uint64
offset 24  ep_names[4]      {ep_name[56], ep_name_len uint64} x 4
```

CM changes:

- A virtual listener sets a format flag in a high bit of the handle's
  `comm_id`. Old plugins assign `comm_id` from a counter and never set it. The
  receiving CM masks the bit before looking up the listener.
- Receive buffers are sized for the largest format. The received length is
  taken from the completion and passed to the transport with the data; sends
  use each message's own size.
- The response is sent in the format of the request, so an old peer never
  receives more than its 72-byte buffer.

The receiver identifies the format by received length first (72 bytes is
legacy), because a legacy message begins with a raw endpoint address. An
extended message must then carry the expected magic, a supported version, and
a `length` equal to the received size, or it is rejected with a warning naming
both versions.

| Local | Peer | Message | Mode |
|-------|------|---------|------|
| Physical | Any | Legacy | `SINGLE_RAIL` |
| Virtual connects | Old or physical listener (no flag) | Legacy | `SINGLE_RAIL` on rail 0 |
| Virtual listener | Old or physical sender | Legacy, response legacy | `SINGLE_RAIL` on rail 0 |
| Virtual | Virtual (new plugin) | Extended | STRIPE |

RDMA keeps its single fixed message size; the CM changes do not alter its
behavior but require regression testing.

### Validation

Validation of a connect or connect-response message is a free function shared
by `recv_comm::create()` and `process_conn_resp()`, and unit-tested. It
checks, before any resource is allocated or any address is inserted:

- header magic, version, and length (extended messages only),
- `mode` is a known value,
- `1 <= num_rails <= SENDRECV_MAX_NUM_RAILS`, and `num_rails == 1` for
  `SINGLE_RAIL`,
- `ep_name_len <= MAX_EP_ADDR` for each advertised rail,
- matching minimum stripe size for STRIPE.

### Negotiation

| Local | Remote | Effective |
|-------|--------|-----------|
| Virtual, STRIPE, N rails | Virtual, STRIPE, M rails | STRIPE with `min(N, M)` rails if that is at least 2, else `SINGLE_RAIL` |
| Virtual | Physical | `SINGLE_RAIL` |
| Physical | Physical | `SINGLE_RAIL` |
| Any | Invalid message | Reject |

The receiver computes the effective mode and rail count and returns them, with
the endpoint names for the effective rail set, in the response. The sender
adopts the response values instead of recomputing them. Both communicators
store the effective values, and no STRIPE operation is posted after a
downgrade to `SINGLE_RAIL`.

### Reject path

A rejected connection must not do data-path work:

- No `fi_av_insert()` of peer-supplied addresses, no request freelist, and no
  flush buffer. The receiver keeps only what is needed to deliver the reject
  response.
- Teardown after the response uses a dedicated helper that does not call
  `close()` and does not take `ep_lock`, so it is safe while the lock is held.

### Communicator ownership

Send and receive communicators get destructors that own the request freelist,
the CM receiver or connector, and the flush buffer MR, so every error path
releases them.

`max_tag` is clamped to `UINT32_MAX` in every mode, because the COMM_ID is
carried as 32 bits in the connect response.

## Teardown

- `close()` and `deregMr()` on a STRIPE communicator wait for outstanding
  operations, bounded by `OFI_NCCL_SENDRECV_DRAIN_STALL_MS` (no progress) and
  `OFI_NCCL_SENDRECV_DRAIN_TIMEOUT_MS` (total). The limits apply per call, so
  deregistering N MRs on a dead peer can take up to N times the stall limit;
  this is documented.
- Defaults are reduced to 500 ms stall and 5 s total, to be validated against
  NCCL's tolerance for blocking in `close()`.
- `fi_cancel()` failures are logged with the rail and context.
- When a limit expires, the endpoint is invalidated, which fails every
  communicator sharing it; this is documented.

## Properties and NCCL API

Physical properties should expose:

```text
vProps.ndevs = 1
vProps.devs[0] = physical_dev_id
railId = -1 (NCCL derives the rail from the GUID)
planeId = -1 (NCCL derives the plane from the index within the PCI device)
```

Virtual properties should expose:

```text
name       = unique, distinct from every physical name (e.g. "nic0+nic1");
             NCCL looks up NICs by name
guid       = GUID of the first backing NIC (NCCL expects the vNIC to inherit it)
pciPath    = pciPath of the first backing NIC
speed      = sum of backing NIC speeds
latency    = maximum across backing NICs
maxComms  = minimum across backing NICs (after multi-rail tag capping)
maxP2pBytes / maxCollBytes = minimum across backing NICs
ptrSupport = intersection across backing NICs
vProps     = ndevs and devs[] as passed to makeVDevice
railId / planeId = -1
```

`railId` and `planeId` are metadata. They do not, by themselves, select a
rail for a later `isend()` call. With the `RAIL` merge policy (the Vera Rubin
default) NCCL only merges NICs that report the same defined `railId`, so
reporting `-1` disables auto-merge under that policy; `NCCL_NET_FORCE_MERGE` or
`NCCL_NET_MERGE_POLICY=ALL` still works.

The plugin should provide `makeVDevice` in the Net v12 table, subject to the
export rule above. It should implement
`setNetAttr` only if future work requires using aggregate send/receive flow
attributes.

## Topology Changes

Do not build SENDRECV devices from `nccl_ofi_topo_group()` in this design. The
grouping is only used to generate `NCCL_NET_FORCE_MERGE` for automatic fusion.

Instead:

1. Keep one physical provider entry per NCCL physical device. The provider
   list stays owned and freed by the plugin as on master.
2. Leave rail and plane assignment to NCCL (`railId = planeId = -1`).
3. Keep each physical SENDRECV endpoint single-rail.
4. Let virtual devices construct backing rail sets with `makeVDevice`.

This avoids:

- Default device-count changes.
- Creating unused grouped rails in `SINGLE_RAIL` mode.
- Polling unrelated grouped CQs.
- A plugin-specific four-NIC topology group limit at init.
- Topology population failures for provider entries without PCI information
  (`NIC_DUP_CONNS`, virtual NICs).
- Duplicate grouping with NCCL virtual devices.

## Porting From PR #1432

Implementation starts from `upstream/master`, not from the PR branch. Code from
the PR commit `2908bd4` (branch `sendrecv-multirail`, based on an older master)
is ported selectively. Physical and virtual devices share the PR's multi-rail
device, domain, endpoint, and communicator classes: a physical device has one
rail and keeps master's behavior (one CQ, one operation per message, the legacy
connect message); a virtual device has one rail per backing NIC.

### Port as-is (`include/nccl_ofi_sendrecv.h`)

- `SENDRECV_MAX_NUM_RAILS`, `SENDRECV_STRIPE_ALIGNMENT`.
- Tag layout constants, `sendrecv_make_tag()`, `sendrecv_tag_seq()`.
- `sendrecv_stripe_schedule`, `sendrecv_make_stripe_schedule()`,
  `sendrecv_stripe_offset()`, `sendrecv_stripe_length()`.
- `sendrecv_window`, `SENDRECV_SEQ_SPACE`, `SENDRECV_WINDOW_SIZE`.
- Per-rail resources: `nccl_net_ofi_sendrecv_device_rail_t`,
  `nccl_net_ofi_sendrecv_domain_rail_t`, `nccl_net_ofi_sendrecv_ep_rail_t`.
- `sendrecv_post_op`, `sendrecv_comm_state` (window, `rail_map`, per-rail
  retry queues, `active_reqs`, `fatal`, `closing`).
- Request fields for multi-op requests: per-op `ctx[]`,
  `SENDRECV_MAX_REQ_OPS`, `num_ops`, `completed_ops`, `posting_complete`,
  `msg_idx`, `windowed`, stripe plan fields.
- MR handle `mr_rails[]` and `num_rails`.

### Port as-is (`src/nccl_ofi_sendrecv.cpp`)

- Posting and retry: `sendrecv_post()`, `sendrecv_submit()`,
  `sendrecv_post_result()`, `sendrecv_drain_retry()`.
- Completion accounting: `sendrecv_op_done()`, `sendrecv_req_all_ops_done()`,
  `sendrecv_req_finished()`, `sendrecv_untrack()`.
- Failure handling: `sendrecv_comm_abandon()`, `sendrecv_comm_fail()`,
  `sendrecv_comm_outstanding()`.
- Per-rail CQ polling (`sendrecv_cq_process_ep()`) and per-rail MR
  registration in `sendrecv_mr_buffers_register()`; a physical endpoint has
  one rail.
- Per-rail fabric, domain, AV, CQ, and endpoint creation from the device,
  domain, and endpoint constructors.

### Port with rework

| PR code | Rework |
|---------|--------|
| `multirail_ops::send()` / `recv()` | STRIPE only; primary rail `SEQ mod num_rails`; empty stripe for zero-byte messages; no `FI_MATCH_COMPLETE` |
| `sendrecv_post_head_recv()`, `sendrecv_dispatch_heads()`, `sendrecv_head_recv_context::handle_cq_entry()` | Exact-`SEQ` head receives, reposted only after dispatch |
| `sendrecv_release_stripes()` | Rail from `SEQ`, no `FI_MATCH_COMPLETE` flag |
| `single_rail_ops` | Master's single-rail send, recv, and flush on rail 0; used by physical devices and by virtual communicators that fall back to `SINGLE_RAIL` |
| `multirail_ops::flush()` | Unchanged logic, on STRIPE communicators only |
| `sendrecv_comm_quiesce()`, `sendrecv_mr_quiesce()`, `sendrecv_drain_watch` | Defaults 500 ms / 5 s; log `fi_cancel()` failures in `sendrecv_cancel_ctx()` |
| `nccl_net_ofi_sendrecv_mr_connection_info_t` | Add magic/version/length header; virtual devices only |
| `recv_comm::create()`, `process_conn_resp()`, `sendrecv_prepare_conn_resp_msg()` | Shared validation function first; receiver decides mode; minimal reject path; no `close()` under `ep_lock` |
| `sendrecv_device_prepare_for_connection()` rail checks (tag bits, CQ data) | Move into `makeVDevice` validation and automatic-fusion group validation |
| Drain parameters in `nccl_ofi_param.h` | Keep `SENDRECV_DRAIN_STALL_MS` and `SENDRECV_DRAIN_TIMEOUT_MS` with the new defaults |
| `tests/unit/sendrecv_connect_msg.cpp` | Keep stripe-schedule, tag-layout, and window tests; replace the handshake and round-trip tests with tests of the validation and negotiation functions |

### Do not port

- SENDRECV topology grouping in `nccl_net_ofi_sendrecv_init()` and
  `complete_init()`, `sendrecv_topo`, and the plugin destructor that frees it.
- `OFI_NCCL_FORCE_NUM_RAILS` handling in the SENDRECV device constructor.
- `sendrecv_local_mode()`, `configured_mode`, `OFI_NCCL_SENDRECV_MULTIRAIL`,
  `OFI_NCCL_SENDRECV_STRIPING`, and the RR mode.
- The common connect message for physical devices; physical devices keep the
  legacy message.
- `doc/sendrecv-multirail.md` and the README link; replaced by user
  documentation for fusion.
- The PR description claim about `FI_TC_LOW_LATENCY`.

To inspect PR code from the new checkout:

```bash
git -C ~/my-fork-aws-ofi-ncl show 2908bd4:src/nccl_ofi_sendrecv.cpp
git -C ~/my-fork-aws-ofi-ncl show 2908bd4:include/nccl_ofi_sendrecv.h
```

## Implementation Sequence

0. Run the validation workloads on master to record option A baselines.
1. Add virtual storage and ID resolution to `nccl_net_ofi_plugin_t`.
2. Add core `nccl_net_ofi_make_vdevice()` API routing.
3. Add the NCCL Net v12 wrapper and set `ncclNetPlugin_v12.makeVDevice` at
   `init()` under the export rule.
4. Port the pieces listed in [Porting From PR #1432](#porting-from-pr-1432);
   physical devices become one-rail devices with master's behavior.
5. Complete SENDRECV `make_vdevice()` and the rejection rules.
6. Add automatic fusion: scratch topology, group validation, and
   `NCCL_NET_FORCE_MERGE` generation.
7. Construct virtual backing devices and endpoint resources.
8. Add virtual device properties.
9. Add the CM changes (handle format flag, variable-length messages, response
   in the request's format), the versioned connect message, the shared
   validation function, and the minimal reject path.
10. Add receiver-side negotiation and apply effective mode and rail count to
    both communicators.
11. Rework STRIPE: `SEQ`-derived primary rail, exact-`SEQ` head credits,
    empty stripe for zero-byte messages, no `FI_MATCH_COMPLETE`.
12. Add communicator destructors, `max_tag` clamping, drain defaults, and
    `fi_cancel()` logging.
13. Add unit and functional tests, and run the validation workloads with
    option B.

## Important Invariants

- Physical calls use exactly one backing device.
- Virtual calls use the virtual communicator's backing list.
- Mixed virtual/physical connections use one effective rail.
- Sender and receiver agree on effective mode and rail count, as decided by
  the receiver.
- No STRIPE operation remains active after negotiation downgrades to
  `SINGLE_RAIL`.
- At most one undispatched head exists per `SEQ`.
- The default configuration is identical to master on the wire and in device
  count.
- `makeVDevice` does not promise per-operation rail selection; the plugin or
  existing wire protocol must establish the backing rail mapping.

## Tests

Add tests for:

- Physical device count remains provider/NIC count.
- Virtual IDs are contiguous from the physical count and `devices()` returns
  physical plus virtual count.
- A failed `makeVDevice` does not consume an ID or change `devices()`.
- Repeating `makeVDevice` with the same backing list returns the same ID.
- `makeVDevice` rejects invalid and duplicate backing IDs.
- `makeVDevice` rejects `ndevs < 2` and `ndevs > 4`.
- `ndevs > 1` is rejected when the effective mode is `SINGLE_RAIL`.
- `makeVDevice` is NULL unless the protocol is SENDRECV and
  `NIC_DUP_CONNS <= 1`.
- Automatic fusion runs only with `OFI_NCCL_SENDRECV_AUTO_FUSION` enabled: one NIC per GPU emits no `NCCL_NET_FORCE_MERGE`; two to
  four NICs per GPU emit one group per GPU; more than four are split into
  groups of at most four; user-set `NCCL_NET_FORCE_MERGE` or
  `NCCL_NET_MERGE_LEVEL` is left untouched; a topology failure emits nothing
  and does not fail init; every emitted group is accepted by `makeVDevice`.
- Functional runs on one-NIC-per-GPU and multi-NIC-per-GPU nodes, and between
  the two.
- Virtual properties: unique name, first NIC's GUID, summed speed, and
  `vProps` matching the request.
- Connect-message validation (free function): wrong magic, wrong version,
  wrong length, unknown mode, `num_rails` of 0 or above 4, `SINGLE_RAIL` with
  `num_rails != 1`, `ep_name_len > MAX_EP_ADDR`, stripe-size mismatch.
- Negotiation table: every row, including the response values the sender
  adopts.
- Reject path allocates no data-path resources and does not take `ep_lock`.
- Interoperation with master in both directions, for physical and virtual
  devices: the connection succeeds in `SINGLE_RAIL` and no message exceeds the
  peer's 72-byte buffer.
- CM: flag bit masked on lookup; legacy and extended messages received on the
  same endpoint; RDMA connection setup unchanged.
- STRIPE flow control: 64+ zero-byte messages while the receiver lags; a slow
  receiver with 3 rails; a provider without `FI_MATCH_COMPLETE`.
- Any error on a STRIPE communicator fails the communicator.
- Default configuration: device count, CQ polling, and connect message match
  master.
- Format strings use `PRIu64` for `uint64_t`.

## Review Feedback from PR #1432

| # | Comment | Resolution |
|---|---------|------------|
| 1 | Is plugin-level multi-rail worth it given Net Fusion? | Option A cannot use all NICs with few channels per peer (SM-limited jobs, large all-to-all); option B is implemented for multi-NIC GPUs and physical devices keep option A's behavior; RR dropped; validation workloads compare both. |
| 2 | Topology populate fails on p3dn / `NIC_DUP_CONNS > 1` (NULL `nic`). | Devices are no longer built from a topology; the scratch topology for automatic fusion is only built with `NIC_DUP_CONNS <= 1`, and its failure is non-fatal. |
| 3 | Grouping is unconditional: device count changes, about 1/N bandwidth in SINGLE_RAIL, idle rails, init fails with more than 4 NICs. | Grouping removed; default is one device per NIC as on master; NCCL retries smaller groups on rejection. |
| 4 | `provider_list` leaked after `nccl_ofi_topo_populate()`. | Populate call removed; provider list owned and freed by the plugin as on master. |
| 5 | SINGLE_RAIL polls every grouped CQ. | Physical devices have one CQ. Virtual endpoints poll only their member rails. |
| 6 | STRIPE has no receiver-side flow control; zero-byte flood and non-dividing rail counts corrupt head slots. | Exact-`SEQ` head credits, `SEQ`-derived primary rail, empty stripe for zero-byte messages. |
| 7 | `FI_MATCH_COMPLETE` not checked; `cq_data_size` not requested in hints. | STRIPE no longer depends on `FI_MATCH_COMPLETE`; each NIC's reported `cq_data_size` is checked before fusion, without restricting provider selection. |
| 8 | RR failures fail only the request, leaving stale tags. | RR removed; any STRIPE error fails the communicator. |
| 9 | Connect message breaks wire compatibility in every mode; old/new mismatches hang. | Physical devices keep the legacy message; virtual devices send the versioned extended message only to listeners that advertise it; old peers always connect in `SINGLE_RAIL`. |
| 10 | `FI_TC_LOW_LATENCY` statement and "10x drop" do not describe a change in the PR. | Claim dropped from the PR description and docs. |
| 11 | Rejected connections do real work; `ep_name_len` unchecked; freelist leak. | Validation before any allocation or AV insert; minimal reject path; `ep_name_len` checked; communicator destructors. |
| 12 | `max_tag` only clamped in multi-rail modes. | Clamped to `UINT32_MAX` in every mode. |
| 13 | Reject path calls `close()` with `ep_lock` held. | Dedicated lock-free reject teardown helper. |
| 14 | `fi_cancel()` return ignored; per-call drain blocking up to 5 s / 30 s. | `fi_cancel()` failures logged; defaults reduced; per-call behavior documented. |
| 15 | Unit tests do not exercise production logic; `%lu` for `uint64_t`. | Validation and negotiation in a shared free function with unit tests; `PRIu64`. |

Open items from the review that need confirmation outside this document:

- That older plugin versions treat the handle's `comm_id` only as an opaque
  listener ID, for the oldest version to be supported.
- NCCL's tolerance for `close()` blocking, which sets the drain defaults.
