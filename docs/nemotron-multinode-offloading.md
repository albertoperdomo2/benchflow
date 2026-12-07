# Nemotron native filesystem offload across H100 nodes

`experiments/rhoai/offloading/nemotron253-native-fs-multinode.yaml` runs eight
sequential cells: all four local-NVMe cells, then all four shared-CephFS cells.

| Storage | Replicas | TP per replica | Total GPUs | Concurrency |
|---|---:|---:|---:|---|
| Local NVMe | 1 | 8 | 8 | 32, 64 |
| Local NVMe | 2 | 8 | 16 | 32, 64 |
| Shared CephFS | 1 | 8 | 8 | 32, 64 |
| Shared CephFS | 2 | 8 | 16 | 32, 64 |

Two replicas means two independent TP8 model instances, one per node. A single
TP group does not span nodes. Only `gjfjh` and `mt46x` are eligible; `lljhv` is
excluded while Ariel is using it. The study deployment action waits for enough free permitted nodes
before creating GPU pods, and does not stop existing workloads.

The serving controls match the native Nemotron comparison: the pinned vLLM
0.32.0 image, RHOAI 3.6 RC2, GMU 0.8, context 131072, max sequences 256, PP1,
one 256 GiB CPU KV tier per replica, 300 GiB shared memory, blocks per chunk 1,
and 16 filesystem read/write threads. CPU capacity therefore doubles with two
replicas. Each cell starts a new serving release and runs the existing WEKA
060826 AIPerf 0.12 workload for 1800 profiling seconds, seed 42.

NVMe uses the dedicated directory
`/var/mnt/benchflow-nvme/benchflow-kv-cache/nemotron-multinode` on each node.
It must be on the existing local XFS/NVMe mount. Cleanup removes only that
study directory's contents. CephFS gets a new release-scoped 6 TiB RWX PVC,
shared by the replicas and deleted during cleanup. These are different storage
topologies and are not equal hard disk quotas. Filesystem sharing is possible;
its actual benefit must be demonstrated by successful reads and prompt-token
source metrics.

The `nemotron-fs-multinode` metrics profile preserves raw 15-second engine,
CPU/memory, node/GPU, NVMe and Ceph observations. Ceph pool, OSD and MDS
measurements include other cluster activity. Client latency records, request
errors, serving logs and manifests are uploaded by the regular BenchFlow tasks.
Preflight found pool I/O, health, and OSD apply/commit latency metrics. MDS
request counters and OSD client-operation latency counters are not currently
exported; empty query results mean unavailable telemetry, not zero activity.
Compare replica scaling against the same backend's single-replica cell; this
matrix adds no new HBM-only control or repetitions.

## Launch on Diadochos

The released control image does not have general DRA deployment support. This
study uses a scoped Python adapter with the existing eight-GPU
`qwen3-tp8-gpus` claim template. It delegates to the ordinary BenchFlow toolbox;
it also excludes `lljhv` from generated helper Jobs and router scheduling.
Other BenchFlow pipelines are unchanged. The adapter and captured manifests
are part of this experiment's provenance.

The external Gateway path requires the cluster LB timeout controller to be
healthy and to have applied its configured 2000-second listener idle timeout.
Verify this before launching; the default 50-second timeout can interrupt
long-prefill requests during warmup. The study keeps the normal external
Gateway and EPP routing path.

In the management-cluster context, install the study pipeline once:

```bash
python3 scripts/nemotron_multinode_runtime.py --install-pipeline
```

Then launch through the normal CLI:

```bash
bflow experiment run \
  experiments/rhoai/offloading/nemotron253-native-fs-multinode.yaml \
  --cluster-name psap-h100-diadochos \
  --benchflow-image ghcr.io/albertoperdomo2/benchflow:v0.12.1 \
  --pipeline-name benchflow-e2e-nemotron-multinode \
  --follow
```

Profiling alone totals four hours. Loading, warmup and collection add time;
waiting for the second node can extend it further. A successful PipelineRun
does not establish request-clean results: inspect the client error records,
positive CPU/filesystem readback, per-replica traffic balance, restarts and
storage pressure before accepting a cell.

## Matched two-replica HBM and Mooncake controls

`experiments/rhoai/offloading/nemotron253-hbm-mooncake-multinode.yaml` adds the
three missing configurations, each at concurrency 32 and 64:

| Configuration | Model replicas | GPU layout | Secondary storage |
|---|---:|---|---|
| HBM-only | 2 | TP8 on each node | None |
| Mooncake NVMe | 2 | TP8 on each node | Local dedicated NVMe directory per node |
| Mooncake CephFS | 2 | TP8 on each node | One fresh 6 TiB RWX CephFS PVC |

The serving image digest, main-container resources, GMU, context, seed, prefix
caching, EPP/Gateway routing and benchmark profile match the native study.
`mt46x` and `gjfjh` are eligible; `lljhv` is excluded from serving, EPP and helper
placement. Each run creates a fresh deployment and performs normal collection,
MLflow upload and cleanup. The HBM profile has no KV-transfer connector.

Each Mooncake model pod has its own standalone store sidecar with 256 GiB of
CPU KV capacity, a 64 GiB restore buffer, and eight vLLM ranks with 4 GiB transfer
buffers each. The two stores contribute 512 GiB of CPU KV capacity in total.
Store-side memory and CPU are additional resources: 336/368 GiB memory
request/limit and eight requested CPUs per sidecar. A single release-scoped
Mooncake master coordinates both stores. Model resources remain 64 requested
CPUs and 328/776 GiB memory request/limit, as in the native configurations.

Use `options.mooncake_store.volume_name` to select a writable entry from
`runtime.host_paths` or `runtime.pvc_mounts`. Existing local-NVMe profiles using
`host_path_name` remain compatible. The offload path must match that volume's
mount path. Each store owns a separate release-and-pod directory, including on
the shared CephFS mount. This tests Mooncake's filesystem backend on CephFS;
it does not turn the backend into a shared file namespace that another store
can read independently of Mooncake's metadata and owner RPCs.

The configured disk limit also sets the default bucket backend's own quota.
NVMe uses 4 TiB per store; CephFS uses 3 TiB per store on the shared 6 TiB PVC.
These are configured logical/backend bounds, not a claim that physical capacity
and metadata overhead match native filesystem-free-space limits exactly.
The store RPC and transfer endpoints advertise pod IPs for cross-node access;
each model connects to its own pod's store. The three TCP admission settings
and `MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS` from `runtime.env` also reach the
store sidecar. Both Mooncake profiles use a 60-second lease and owner restore
buffer lifetime. These settings are identical between NVMe and CephFS.

A **new BenchFlow control release containing the PVC, address and quota
changes is required**. The scoped DRA adapter uses that released implementation;
it does not carry replacement serving or toolbox modules. After publishing it:

```bash
python3 scripts/nemotron_multinode_runtime.py --install-pipeline
bflow experiment run \
  experiments/rhoai/offloading/nemotron253-hbm-mooncake-multinode.yaml \
  --cluster-name psap-h100-diadochos \
  --benchflow-image ghcr.io/albertoperdomo2/benchflow:<new-release> \
  --pipeline-name benchflow-e2e-nemotron-multinode \
  --follow
```

This batch has six sequential cells and three hours of profiling alone. Inspect
request errors, positive cache readback, both replicas' traffic, backend quotas,
CephFS I/O and memory pressure before accepting a comparative result.
