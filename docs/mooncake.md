# Mooncake serving image

Build and publish a vLLM + Mooncake image locally with the same command used for
LMCache:

```bash
bflow image build config/images/mooncake-image.yaml --dry-run
bflow image build config/images/mooncake-image.yaml
```

First edit the Quay destination in
[`config/images/mooncake-image.yaml`](../config/images/mooncake-image.yaml):

```yaml
base_image: docker.io/vllm/vllm-openai:v0.32.0
mooncake_version: "0.3.14"
destination: quay.io/your-org/vllm-mooncake:vllm-0.32.0-mooncake-0.3.14
```

Use a pinned vLLM version tag or digest. The checked-in versions are a starting
point for cluster qualification; they are not a claim of tested GPU offloading.
The recipe requires an Ubuntu vLLM base with CUDA PyTorch, `uv`, and a registered
`MooncakeStoreConnector`. Unsupported image/version combinations fail validation.

A running Linux Podman server is required. Builds and checks target
`linux/amd64`. On Apple Silicon or another ARM host, the server must already
support amd64 execution through Rosetta/QEMU; BenchFlow checks base-image Python
and PyTorch execution before building. It does not configure the Podman machine.
No GPU is needed for the build-time checks.

Authenticate with `podman login quay.io`, or set both `QUAY_USERNAME` and
`QUAY_PASSWORD`. Passwords are sent through stdin and stay outside the YAML and
image record. Private base images also need Podman pull credentials.

## What the builder does

1. Installs the NUMA/RDMA runtime libraries and matching CUDA driver development
   package in the derived image. The base must have NVIDIA's CUDA apt repository.
2. Selects the official PyPI wheel from the base's `torch.version.cuda`:
   `mooncake-transfer-engine` for CUDA 12, or
   `mooncake-transfer-engine-cuda13` for CUDA 13. Other CUDA majors are rejected.
   Both package families use the same Python namespace, so an existing Mooncake
   variant is removed before installing the requested version.
3. Installs only the pinned Mooncake binary wheel, with dependency resolution
   disabled. Existing Python package versions, including vLLM, PyTorch, Triton,
   and NVIDIA packages, must remain unchanged. Missing or incompatible Mooncake
   dependencies fail the build rather than replacing the base stack. There is
   no source-build fallback if a matching wheel is unavailable.
4. Checks native transfer/store imports, resolves `MooncakeStoreConnector`
   through vLLM's connector registry, and executes the master/client help checks
   without GPU access. Required flags cover both embedded CPU offloading and the
   existing NVMe store sidecar. A copied master binary is checked with explicit
   library paths, matching the RHOAI launch path; the client console entry point
   is also checked. Any failure prevents push.
   Because Mooncake links `libcuda.so.1`, validation uses the toolkit's driver
   stub in a temporary subprocess library path. That path is never registered
   globally or added to the serving environment; deployed GPU pods use the host
   driver supplied by the NVIDIA container runtime.
5. Publishes the exact checked image ID and writes
   `config/images/mooncake-image.image.json`. The record includes the immutable
   registry digest, vLLM/Mooncake/PyTorch/CUDA versions, selected wheel family,
   wheel metadata, and native master/client binary hashes. A failed operation
   leaves an existing record untouched.

The recipe and helpers ship with the CLI under
`src/benchflow/assets/images/vllm-mooncake/`. Serving-image builds are explicit
local operations; CI and benchmark execution do not build these images.

The CUDA package split follows the
[upstream installation guidance](https://github.com/vllm-project/vllm/blob/main/docs/features/mooncake_connector_usage.md).
The [Mooncake Store guide](https://docs.vllm.ai/en/stable/features/mooncake_store_connector_usage/)
describes the connector and its embedded and standalone store modes.

## Use the image in an experiment

For fresh native-vLLM versus Mooncake runs on Qwen and Nemotron, use the
[matched CPU comparison matrices](native-mooncake-cpu-comparison.md).
For native-versus-Mooncake CPU + NVMe spill, use the
[NVMe comparison matrices](native-mooncake-nvme-comparison.md).
The [two-node Nemotron guide](site/guides/nemotron-multinode.rst) covers native
and Mooncake NVMe and CephFS storage, HBM-only controls and the GPU claim template.

Use the record's `image` digest as `--set overrides.images.runtime=IMAGE` or in a deployment profile:

```bash
bflow experiment run experiments/rhoai/offloading/mooncake-offloading.yaml \
  --set overrides.images.runtime=quay.io/your-org/vllm-mooncake@sha256:<published-digest>
```

For a remote target managed by another cluster, also pass `--cluster`.
The existing experiment uses Gemma 4 31B, TP2, detailed metrics, and the
`mooncake-embedded-cpu` deployment profile; it is not a minimal smoke test.
Review its node affinity and the profile's RHOAI version, host-memory sizing,
and RDMA configuration before launching it on another cluster. The image
override replaces the profile's older vLLM image for all serving roles.

BenchFlow's RHOAI integration deploys the master, Service, configuration,
vLLM connector, and the store sidecar when using `mooncake-nvme`. Cleanup removes
the release resources, including the master's metrics PodMonitor. The master
inherits model node selectors/affinity/tolerations. RHOAI discovers the installed package and CUDA library
paths at runtime instead of assuming a Python version. Prepared NVMe mounts and
working RDMA remain infrastructure prerequisites for the corresponding profiles.
There is no managed Mooncake deployment path for `vllm` or llm-d yet.

For a standalone store, set `options.mooncake_store.volume_name` to one writable
volume from `runtime.host_paths` or `runtime.pvc_mounts` and set `offload_path`
to its mount path. Existing hostPath profiles can use `host_path_name`. Each
sidecar advertises its pod IP, applies the configured disk quota to the bucket
backend and writes to its own release-and-pod directory on the selected volume.

## NVIDIA runtime for the standalone store

Standalone NVMe deployments reuse the CUDA-enabled serving image for the
`mooncake-store` sidecar. Even in TCP mode its native client links to
`libcuda.so.1`. BenchFlow selects the `nvidia-legacy` RuntimeClass for these model
pods and sets `NVIDIA_VISIBLE_DEVICES=none` and
`NVIDIA_DRIVER_CAPABILITIES=compute,utility` on the store sidecar. This injects
the node's real driver libraries without exposing GPU devices to the store or
requesting additional GPUs. Model GPU requests and limits stay unchanged.

The GPU Operator/toolkit must provide the `nvidia-legacy` RuntimeClass. The
generic `nvidia` class can select CDI mode, where `none` is interpreted as an
unresolved CDI device; it is not interchangeable for this driver-only path.
See [NVIDIA's runtime environment-variable documentation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html).

Embedded CPU offloading runs Mooncake inside the GPU-enabled vLLM container and
does not add this sidecar or change its RuntimeClass. The separate Mooncake
master's runtime is unchanged. An updated BenchFlow control image is required
for the NVMe deployment fix; the existing vLLM + Mooncake serving image can be
reused. Qualify store startup and a write/read cycle before a full matrix; these
checks alone do not demonstrate physical NVMe cache reuse.

## Configure the KV read lease

RHOAI Mooncake deployment profiles can set an optional master lease duration for
both `embedded` CPU stores and `standalone-store` NVMe deployments:

```yaml
spec:
  options:
    mooncake_store:
      # Add to the profile's existing Mooncake settings; milliseconds.
      kv_lease_ttl_ms: 60000
```

The value must be a positive integer within the unsigned 64-bit range. BenchFlow
passes it to the Mooncake master as `--default_kv_lease_ttl=60000`. Omit the field
to retain the image's upstream default (10000 ms in Mooncake 0.3.14). This is a
master setting; it does not change vLLM arguments, HTTP timeouts, or benchmark
duration. It stays in the saved RunPlan and rendered master manifest.

Use this field when investigating `LEASE_EXPIRED` or
`lease_expired_before_data_transfer_completed` during KV reads. A 60000 ms trial
can test whether a longer lease prevents those failures; it is not a verified
fix for every empty-response error. Longer leases also keep cache objects
protected from eviction for longer. Compare errors and transfer latency after
the change.

This requires a BenchFlow control image containing the field support and a new
deployment of the master. An existing vLLM + Mooncake 0.3.14 serving image can be
reused. The Qwen and Nemotron CPU/NVMe comparison profiles explicitly use 60000 ms
for the lease diagnostic. Other profiles retain the image default. Running
experiment snapshots retain their submitted values; submit a fresh experiment
to use an updated profile.

The flag and its units are defined in the
[Mooncake 0.3.14 master](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-store/src/master.cpp).

## Configure the CPU cache eviction watermark

RHOAI Mooncake profiles can set the master's CPU-memory eviction watermark:

```yaml
spec:
  options:
    mooncake_store:
      # Add to the profile's existing Mooncake settings.
      eviction_high_watermark_ratio: 0.90
```

The value must be a finite number between 0 and 1, inclusive. BenchFlow renders
it as `--eviction_high_watermark_ratio` on the Mooncake master, for either embedded
or standalone-store mode. Omission preserves existing behavior: standalone NVMe
uses `0.99`, while embedded CPU mode retains the image's upstream default.
The NVMe eviction ratio remains `0.05`.

The Qwen NVMe comparison profile selects `0.90` as a trial for earlier spilling.
Allocator rounding can exhaust physical CPU cache space before reported logical
usage reaches the old watermark. This setting changes when eviction starts;
it does not increase usable cache capacity or resize transfer/restore buffers.
The trial still needs a benchmark rerun to verify zero allocation failures and
successful disk readback.

Use a new BenchFlow control image containing this field support and submit a
fresh experiment to redeploy the master. The serving image can stay unchanged.
The option is retained in the RunPlan; adding it to a profile does not modify
an already submitted experiment.

CPU-only image checks do not prove GPU transfers, RDMA connectivity, cache reuse,
or disk offloading. Those require a successful cluster run and readback evidence.
