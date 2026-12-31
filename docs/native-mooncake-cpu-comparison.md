# Native vLLM versus Mooncake CPU KV offloading

Six fresh runs compare HBM-only/no offloading, native
`OffloadingConnector`/`TieringOffloadingSpec`, and `MooncakeStoreConnector`.
Two small per-model matrices preserve the different CPU budgets and
shared-memory sizes. Each executes HBM-only first, native CPU second, then
Mooncake CPU. Run the two matrices sequentially on Diadochos.

The earlier two-arm matrices did not include HBM-only. To add just those two
missing controls to the existing CPU-offload runs, use the baseline-only CLI
below; it selects one deployment profile and does not repeat either offloader.

| Experiment file under `experiments/rhoai/offloading/` | Model | TP / PP / DP | Replicas | GMU | CPU KV in offload arms | `/dev/shm` | Model CPU request | Model memory request / limit |
|---|---|---|---:|---:|---:|---:|---:|---|
| `qwen36-native-mooncake-cpu.yaml` | Qwen/Qwen3.6-35B-A3B | 2 / 1 / 1 | 1 | 0.55 | 64 GiB | 200 GiB | 32 cores | 104 / 200 GiB |
| `nemotron253-native-mooncake-cpu.yaml` | nvidia/Llama-3_1-Nemotron-Ultra-253B-v1-FP8 | 8 / 1 / 1 | 1 | 0.80 | 256 GiB | 300 GiB | 64 cores | 328 / 776 GiB |

## Evidence behind the sizing

The Arche KV Cache Offloading index and its Qwen/Nemotron model indices record
the July 29 and July 31 pressure studies. Qwen's CPU64 case reached 1.172 req/s
against 0.578 req/s without offload; Nemotron's CPU256 case reached 0.437 req/s
against 0.132 req/s. These older results establish useful starting configurations,
not expected results for the current software.

The November 16 matched-software report corroborates TP2/CPU64/U0.55 for Qwen
and TP8/CPU256/U0.80 for Nemotron, both with one replica and concurrency 32.
Read-only MLflow lookups confirmed TP, replicas, concurrency and 1,800-second
duration in the corresponding retained native runs:

- [Qwen native reference: 37a693811a0748a5a2ea378c02c2172c](https://mlflow.apps.psap-automation.ibm.rhperfscale.org/#/experiments/519/runs/37a693811a0748a5a2ea378c02c2172c?workspace=benchflow).
- [Nemotron native reference: 6e27b3db87e7456cba3e843bf7f922a1](https://mlflow.apps.psap-automation.ibm.rhperfscale.org/#/experiments/521/runs/6e27b3db87e7456cba3e843bf7f922a1?workspace=benchflow).

The model memory envelopes retain that report's native budgets, which include
the CPU cache. The HBM-only profiles keep the same resource reservations and
limits to isolate the serving mechanism; they allocate **zero CPU KV capacity**
and configure no KV connector or Mooncake master. Prefix caching remains
GPU-local. The `offload_arm_cpu_kv_gib` tag describes the configured CPU arms,
not an allocation in the HBM-only arm. Mooncake contributes **32 GiB per TP rank**: 2 × 32 = 64 GiB or
8 × 32 = 256 GiB. Its **4 GiB local buffer per rank is additional staging**,
not extra cache capacity: 8 GiB for Qwen and 32 GiB for Nemotron. The native
`cpu_bytes_to_use` value is already the total engine budget; multiplying it
by TP again would overallocate memory. Limits cover both offload mechanisms; model
CPU requests are identical across all three arms and have no CPU quota limit.
Mooncake also has a coordinator request of 1 CPU/512 MiB and limit of 4 CPU/4 GiB.
Include that coordinator in total host-cost comparisons.

## Locked controls

- The same prepared **vLLM 0.32.0 + Mooncake 0.3.14 image** is used by all
  three arms. HBM-only selects no connector; native selects its CPU connector.
  Neither deploys a Mooncake master.
  Pass the same immutable image digest to both matrix commands.
- **RHOAI 3.6 RC2**, as identified by the cluster owner. Its OLM subscription
  uses CSV `rhods-operator.3.6.0`, channel `stable-3.6`, and catalog
  `rhods-fragment-catalog`. The CSV version alone does not distinguish RC2 from
  GA; the profiles retain `platform_version: RHOAI-3.6.0` because that is the
  actual OLM version. Both experiments tag the build as `3.6.0-RC2` and record
  the observed immutable operator image:
  `registry.redhat.io/rhoai/odh-rhel9-operator@sha256:1256ab2e82f24b784fc67a186c78bccc13bf51e9f563e9289964659f3233dd43`.
  The catalog currently references `quay.io/rhoai/rhoai-fbc-fragment:rhoai-3.6`.
  These definitions target the existing Diadochos RC2 installation; they do not
  install or verify a particular RC bundle from the CSV version alone. Preserve
  the installed operator/catalog fingerprints when validating each run. These
  are fresh comparisons, not reproductions of the older RHOAI 3.5 runs.
- Model pods and the Mooncake master are pinned to
  `diadochos-hqxzk-gpu-h100-lljhv` (eight H100 80 GB GPUs, about 1.7 TiB
  allocatable host memory). They cannot land on the protected `mt46x` node.
  Shared platform components and download/benchmark helper placement are
  unchanged. Internal endpoints bypass Gateway/EPP routing in measured traffic.
- Context **131,072**, max sequences **256**, engine seed **0**,
  `PYTHONHASHSEED=0`, KV dtype **auto**, prefix caching enabled. FP8 in the
  Nemotron checkpoint name describes weights; record the actual KV dtype from
  startup. Qwen keeps the hybrid cache manager and `--mamba-cache-mode=align`.
- CPU-only offloading: native has no secondary tiers; Mooncake uses embedded
  memory with disk offload disabled. Mooncake uses **TCP**, so no RDMA device
  allocation, host-device mount or extra RDMA setup is required. This measures
  the TCP store path, not RDMA performance.
- Mooncake profiles explicitly set `options.mooncake_store.kv_lease_ttl_ms: 60000`
  (60 seconds) after lease-expiry failures in the Nemotron CPU retry. This is a
  diagnostic change, not a verified fix. Earlier runs omitted this field; retain
  their submitted RunPlans when comparing cohorts. See the
  [lease configuration](mooncake.md#configure-the-kv-read-lease).
- Existing benchmark profile **`lmcache-agentx-060826`** is reused unchanged;
  its behavior is backend-independent despite its historical name. It runs
  AIPerf 0.12 AgentX MVP, WEKA `060826`, concurrency **32**, seed **42**,
  streaming, first-turn prefix busting, ignore EOS, trajectory starts 25–75%,
  a 10-second system idle cap and a **1,800-second** profiling window.
  This is the historical comparison workload, not the official one-hour
  AgentX CLI submission preset.
- Every arm gets fresh serving pods, native shm state and Mooncake master/store
  state. The shared model-weight PVC is reused. Standard warmup populates each
  cache before profiling. No previous arm's KV pool survives cleanup.

One seed and one run per arm are a first comparison, not repetition statistics.
The full six-cell matrix has **three hours** of profiling, plus deployment,
warmup, drain and upload. Running only the two missing HBM controls adds
**one hour** of profiling.
The per-child execution timeout is four hours; it is not the profiling duration.

## Launch

Build/publish the [Mooncake serving image](mooncake.md) first. Use its image
record's `image` digest, and a BenchFlow control image containing this matrix's
Mooncake placement/PodMonitor and KV lease override support. No controller update
is required when the new control image is supplied on the command line.

The checked-in serving tag is the destination from `config/images/mooncake-image.yaml`.
An anonymous registry lookup returned 404 during preparation; publication or
private-image access was not established. Private images need pull credentials.
The recipe and the commands below use the digest from the successful build.

```bash
export VLLM_MOONCAKE_IMAGE="$(python3 -c 'import json; print(json.load(open("config/images/mooncake-image.image.json"))["image"])')"
export BFLOW_CONTROL_IMAGE=ghcr.io/albertoperdomo2/benchflow:<release-containing-this-change>

for experiment in \
  experiments/rhoai/offloading/qwen36-native-mooncake-cpu.yaml \
  experiments/rhoai/offloading/nemotron253-native-mooncake-cpu.yaml
do
  bflow experiment run "$experiment" \
    --cluster psap-h100-diadochos \
    --set overrides.images.runtime="$VLLM_MOONCAKE_IMAGE" \
    --benchflow-image "$BFLOW_CONTROL_IMAGE" \
    --follow || break
done
```

## Add only the missing HBM baselines

The user-reported completed parent matrices were
`qwen36-native-mooncake-cpu-matrix-a5d7da` and
`nemotron253-native-mooncake-cpu-matrix-974165`. They contained only the two
CPU-offload arms per model. Their child-run validity and artifact acceptance
have not been audited by this configuration change.

Use the **same serving-image digest and control image** as those runs. With
`VLLM_MOONCAKE_IMAGE` still set to that digest, run:

```bash
for model_case in qwen36 nemotron253
do
  bflow experiment run \
    "experiments/rhoai/offloading/${model_case}-native-mooncake-cpu.yaml" \
    --deployment-profile "rhoai-hbm-${model_case}-comparison" \
    --name "${model_case}-hbm-baseline" \
    --cluster psap-h100-diadochos \
    --set overrides.images.runtime="${VLLM_MOONCAKE_IMAGE:?Set the same serving-image digest used for the CPU runs}" \
    --benchflow-image ghcr.io/albertoperdomo2/benchflow:main-c3ee318 \
    --set mlflow.tags.comparison_arm=hbm-only \
    --set mlflow.tags.cpu_kv_gib=0 \
    --follow || break
done
```

This selects one HBM-only run per model. These profile-only additions need no
new control-image build or controller update. The original matrix commands
now run all three arms per model, so use those only when a full rerun is wanted.
Keep the retrospective HBM controls labeled as a later batch; a separate-date
baseline does not remove temporal drift from the existing CPU-arm comparison.

## Metrics and acceptance

`kv-offload-comparison` collects **15-second query** samples without a
five-minute rate window: all vLLM counters/histograms, prompt tokens by source,
local/external prefix hits and queries, running/waiting requests, native
load/store bytes/times and allocation failures, plus Mooncake operation
counts/bytes/latencies/failed keys. The master has a release-scoped PodMonitor;
its complete metric families are collected too. Resource queries cover model
and release CPU/RAM, CPU throttling, restarts, available GPU/DCGM samples and
the pinned node's memory. Missing series mean unavailable telemetry, not zero.
Record the actual scrape cadence as well; a finer query step does not create
finer source observations. Standard artifacts retain benchmark request/session
exports, logs and manifests.

Before ranking results, require:

1. All three arms complete benchmark, collection/upload and serving cleanup, with
   no unexpected request errors, OOMs or serving restarts. Report stage-end
   cancellations and incomplete sessions separately from errors.
2. Verify identical model/image/tokenizer/corpus fingerprints, effective flags,
   node and actual GPU KV token capacity across the three arms. A GMU match alone
   does not establish equal GPU KV capacity. Model/corpus revisions are not
   pinned by these legacy profiles; archive their resolved identities.
3. Confirm HBM-only has no external KV connector, Mooncake resources or
   offload readback; retain any absent offload metrics as unavailable rather
   than inventing zero-valued samples. Demonstrate native stores **and nonzero native load bytes**, and Mooncake
   `operation="save_put"`/`"load_get"` bytes with status `ok`. Corroborate this
   with nonzero externally supplied prompt tokens and queried-token hit ratios.
   PUT traffic or memory allocation alone is not readback evidence.
4. Examine KV occupancy, waiting requests, evictions, allocation failures,
   host memory and transfer failures. The November native Nemotron run supplied
   only 3.19% of prompt tokens externally despite its older strong result;
   these settings do not guarantee a high-pressure offload regime on new software.
   If readback is absent or the shelf stays underfilled, report that limitation
   and calibrate a fresh, matched pair before making performance claims.
5. Compare throughput, output tokens/s, TTFT/ITL/E2E distributions, completed
   sessions, cancellations and prompt sources together. Use HBM-only as the
   baseline for offload benefit, and native CPU as the reference for comparing
   the two offload implementations. Retain operation/rank labels and deduplicate metric
   aliases before counting bytes. Inspect backend cache geometry rather than
   assuming a token-equivalent cache solely from equal byte budgets.

Preparation and configuration validation do not establish GPU compatibility,
successful cache readback, or performance results. Nothing was launched while
creating these assets.

Sizing semantics and Qwen's hybrid support were checked against the pinned
[native CPU spec](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/kv_offload/cpu/spec.py),
[Mooncake configuration parser](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/distributed/mooncake_store.py),
and [Mooncake store connector](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/connector.py).
