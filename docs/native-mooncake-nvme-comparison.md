# Native vLLM versus Mooncake CPU + NVMe offloading

Two per-model matrices compare native `OffloadingConnector` with a filesystem
secondary tier against `MooncakeStoreConnector` with a standalone memory/store
sidecar and NVMe spill. Each matrix runs native then Mooncake sequentially.
This is CPU-primary plus NVMe spilling, not a disk-only configuration.

| Experiment under `experiments/rhoai/offloading/` | Model | GPUs / TP / replicas | GMU | CPU KV, either arm | Model RAM request / limit | Model shm |
|---|---|---|---:|---:|---|---|
| `qwen36-native-mooncake-nvme.yaml` | Qwen/Qwen3.6-35B-A3B | 2 H100 / TP2 / 1 | 0.55 | 64 GiB | 104 / 200 GiB | 200 GiB |
| `nemotron253-native-mooncake-nvme.yaml` | nvidia/Llama-3_1-Nemotron-Ultra-253B-v1-FP8 | 8 H100 / TP8 / 1 | 0.80 | 256 GiB | 328 / 776 GiB | 300 GiB |

Both use RHOAI 3.6 RC2 on Diadochos and the same configured model settings as
[the CPU comparison](native-mooncake-cpu-comparison.md): context 131072,
max sequences 256, one replica, PP1, engine seed 0, prefix caching, KV dtype
`auto`, and Qwen Mamba alignment. The profiles pin the already-built serving
image `quay.io/rh-ee-aperdomo/vllm@sha256:7f88d7e7311ca75c443bf02e8583b09a9b303309704c4efe22090ad20ad56734`
(vLLM 0.32.0 / Mooncake 0.3.14). No serving image build is required.

The original WEKA `060826` workload is unchanged: AIPerf 0.12.0 AgentX MVP,
concurrency 32, seed 42, streaming, first-turn prefix busting, ignore EOS,
trajectory starts 25–75%, 10-second system idle cap, and 1800-second profiling.
The two matrices add four measurements / two hours of profiling, plus startup,
warmup, drain, and collection. They do not automatically repeat HBM/CPU-only arms.

## Disk placement and capacity

On December 4, `lljhv` had an existing XFS NVMe mount on `/dev/nvme7n1` at
`/var/mnt/benchflow-nvme`: 7 TiB total, roughly 754 GiB used and 6.3 TiB available.
The prepared directory `/var/mnt/benchflow-nvme/benchflow-kv-cache` was empty,
mode 1777, and labeled `container_file_t`. The hostPath service account and its
SCC use permission exist. No disks were formatted, remounted, or cleaned during
preparation. Other NVMe devices belong to Ceph and are not this experiment's disk.

Both arms mount that prepared cache directory at `/mnt/nvme-kv-cache` and pin
model/store/master placement to `diadochos-hqxzk-gpu-h100-lljhv`. No extra manual
subdirectories are required. The shared model weights remain on `models-storage`.

**Run these NVMe matrices one at a time.** The mounted KV directory is dedicated
scratch: native cleanup empties its contents before deleting the serving pod.
Mooncake uses a release/pod-specific child directory and removes its own files.
Do not share this scratch directory with another active offloading run. A normal
finished arm cleans its cache; a failed cleanup needs recovery before reusing it.

Native uses a 16-read/16-write-thread filesystem secondary tier and retains
`blocks_per_chunk=1`. Its CPU bytes are the total engine budget, not per rank.
The vLLM 0.32 filesystem tier has **no engine-enforced disk byte quota**; its
ceiling is the available filesystem. Mooncake has a **4 TiB configured disk
limit** (4398046511104 bytes), leaving headroom on the observed filesystem.
These are not equal hard NVMe quotas. Interpret results as a comparison below
both capacity ceilings: if disk capacity, eviction thresholds, or disk-full
backpressure become active, do not claim a controlled capacity comparison.
Do not infer identical effective token capacity from equal CPU byte budgets.

## Mooncake topology and host budgets

The standalone sidecar owns the entire 64 or 256 GiB CPU pool; vLLM ranks
contribute zero global segments. Each rank retains a 4 GiB transfer buffer
(8 / 32 GiB total), with disk/DirectIO staging additional to usable KV capacity.
All three roles enable disk offload: master, client sidecar, and vLLM JSON config.
TCP is used; there is no RDMA device or extra RDMA setup requirement.

| Sidecar budget | Qwen | Nemotron |
|---|---:|---:|
| CPU request | 8 cores | 8 cores |
| Disk-restore staging | 16 GiB | 64 GiB |
| Memory request | 96 GiB | 336 GiB |
| Memory limit | 128 GiB | 368 GiB |

The NVMe profiles explicitly set
`options.mooncake_store.offload_local_buffer_size_bytes` to 17179869184 / 68719476736.
BenchFlow passes this as `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` **only to the
store sidecar**, where disk reads are staged. This replaces Mooncake 0.3.14's
1.25 GiB default, which exhausted its allocator with `BUFFER_OVERFLOW` in Qwen
run `qwen36-native-mooncake-nvme-4fd64d`. It is separate from
`local_buffer_size: 4GB` (each vLLM rank's transfer buffer) and the usable CPU KV
pool. The new staging capacities are twice the aggregate rank transfer buffers;
this provides headroom for overlapping restores but is not a proven upper bound
for all workloads. Sidecar requests cover the CPU KV pool, restore staging and
16 GiB of overhead, with another 32 GiB allowed by the memory limit.

Use a **new BenchFlow control image with restore-buffer support**; v0.11.6 ignores
this option. The existing serving image already supports the environment variable
and does not need rebuilding. After startup, verify that the store's
`AlignedClientBufferAllocator: allocated ... bytes` log reports the configured
size, then require successful disk readback and zero unexpected request errors
before accepting the rerun. A complete benchmark rerun is still needed to
validate this sizing. This change addresses buffer capacity; it does not fix the
separate Kubernetes API monitoring/cleanup failure observed in that run.

The model CPU requests remain 32 / 64 cores, without CPU quota limits. The
sidecar has no CPU quota limit either. Its profile-owned resources are **extra**
to the unchanged model container resources. The master adds 1 CPU/512 MiB request
and 4 CPU/4 GiB limit. Include model + sidecar + master when comparing host cost;
equal model resource settings alone do not mean equal total reservations.

The role resources are set by `options.mooncake_store.resources`. This requires
**a BenchFlow control image containing this change**; v0.11.4 predates this field
and must not be used to qualify the NVMe sidecar's configured memory budget.
The Qwen and Nemotron Mooncake NVMe profiles also explicitly set
`options.mooncake_store.kv_lease_ttl_ms: 60000` (60 seconds). This is a diagnostic
change following CPU-run lease expirations; its runtime effectiveness is not yet
verified. Use a control image with both sidecar resource and
[KV lease override support](mooncake.md#configure-the-kv-read-lease). Existing
experiment snapshots retain their submitted settings.

NVMe model pods use the `nvidia-legacy` RuntimeClass, and the standalone store
receives driver libraries with GPU visibility disabled. This fixes the
`libcuda.so.1` startup dependency without adding a store GPU reservation. The
cluster must provide this RuntimeClass and the control image must contain the
[store runtime fix](mooncake.md#nvidia-runtime-for-the-nvme-store).

## Launch after publishing the control change

Use a permanent released BenchFlow image containing the sidecar resource, KV
lease and restore-buffer support, not an automatically pruned `main-*` image. The serving
digest is already pinned in each profile. Run after the Nemotron CPU retry has
released the node:

```bash
export BFLOW_CONTROL_IMAGE=ghcr.io/albertoperdomo2/benchflow:<release-with-nvme-restore-buffer-support>

for experiment in \
  experiments/rhoai/offloading/qwen36-native-mooncake-nvme.yaml \
  experiments/rhoai/offloading/nemotron253-native-mooncake-nvme.yaml
do
  bflow experiment run "$experiment" \
    --cluster-name psap-h100-diadochos \
    --benchflow-image "$BFLOW_CONTROL_IMAGE" \
    --follow || break
done
```

MLflow experiment: `native-mooncake-nvme-comparison`. These NVMe matrices were
prepared and rendered locally; neither was launched during preparation.

## Telemetry and acceptance

`kv-offload-nvme-comparison` retains the CPU comparison's raw vLLM/offload counters,
histograms, Mooncake master metrics, pod CPU/RAM/restarts and host-memory queries.
It adds raw 15-second NVMe device bytes/operations/times/queue signals, filesystem
bytes/inodes, and container filesystem counters. Device queries target only
`nvme7n1` on `lljhv`; filesystem queries target its verified XFS mount. These
counters allow bandwidth, IOPS, latency, weighted queue depth and busy-time
analysis without an imposed five-minute rate window. The device is shared, so
node-wide I/O alone does not attribute every byte to the experiment.

A separate node-scoped DCGM query is included because the old pod-label GPU
query returned no series in the CPU study. It preserves all node GPU samples
when available; it is not per-model attribution and still needs coverage checks.
Missing telemetry remains unavailable, not zero utilization.

Before accepting a run, require zero unexpected request errors, no serving/store
OOMs or restarts, sufficient free filesystem space, and collection/upload/cleanup
completion. Require **actual secondary filesystem read bytes** for native and
**successful disk-tier readback** for Mooncake, corroborated by external prompt
sourcing. Disk writes, a mounted volume, or successful memory-tier GETs alone do
not establish NVMe cache reuse. Mooncake tier logs are enabled for that diagnosis.
If the workload stays in GPU/CPU memory and produces no disk reads, report the
run as inconclusive for NVMe benefit; calibrate a fresh matched pressure pair
rather than changing one arm independently.

Upstream configuration references: [vLLM 0.32 filesystem tier](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/kv_offload/tiering/fs/manager.py)
and [Mooncake Store disk topology](https://github.com/vllm-project/vllm/blob/v0.32.0/docs/features/mooncake_store_connector_usage.md#disk-offloading).
The restore-buffer environment variable is read by
[Mooncake 0.3.14's FileStorage configuration](https://github.com/kvcache-ai/Mooncake/blob/e1ea5d31bb5e46ff2df9f90e7c2fbaf52fcdee8c/mooncake-store/src/config/file_storage_config.cpp).
