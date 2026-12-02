# Nsight Systems profiling

Enable Nsight in an experiment using a normal deployment, benchmark, and metrics
profile:

```yaml
spec:
  execution:
    profiling:
      enabled: true
      backend: nsys
      duration_seconds: 30
```

`duration_seconds` defaults to 30 and accepts 1–300 seconds. Run the experiment
through the usual `bflow experiment run <experiment.yaml>` command with a
BenchFlow control image containing this feature. Profiling is off by default.
Existing `profiling.enabled: true` configurations without a backend retain the
RHOAI Torch profiler.

## Supported scope

The serving integration covers rhaiis raw-vLLM (single node or ranked multi-node),
llm-d (Helm values and recipe overlays), and RHOAI (InferenceService and
LLMInferenceService). Each serving container is instrumented separately;
routers and EPPs are excluded. This is NVIDIA CUDA profiling.

The benchmark currently must be **GuideLLM**. Capture starts after BenchFlow's
explicit pre-warmup completes, immediately before the first measured load
generator is launched. The window includes any measured-client initialization;
it is not a request-aligned or per-concurrency capture. The measured workload
must run for the full selected window, and every expected GPU worker must
produce kernel events. A short run or slow client initialization can therefore
fail capture validation. One capture is taken per run, even for a load sweep.

AgentX, AIPerf, and Inference Perf are rejected before deployment: their native
warmup/measurement phase synchronization is not implemented. Ray/MPI external
workers and inference-sim are also rejected. Additional P/D workers outside the
configured replica topology are not qualified; a replica mismatch fails capture
rather than accepting incomplete coverage.

Local rendering and mocked lifecycle tests cover these platform paths. **Live
GPU collection and operator reconciliation still require qualification**; no
cluster experiment was launched to validate this implementation.

## What BenchFlow does

An init container copies the official NVIDIA Nsight Systems CLI 2026.2.1 into a
pod-local volume. Its multi-architecture image is pinned by digest. Serving
images and the BenchFlow image do not need Nsight installed, and no CI build of
a serving image is required. The cluster must be able to pull the NVIDIA image.

The original serving command runs under an interactive `nsys launch` session.
The benchmark task uses pod exec to start/stop collection concurrently on every
serving replica, then copies the reports before normal deployment cleanup.
Stopping collection does **not** stop the serving application. The session wraps
the entire process tree; vLLM multiprocessing uses `spawn` so GPU workers execute
under instrumentation. An explicitly configured `fork` is rejected. Original
application arguments and HOME/TMPDIR values are preserved.

Tracing includes CUDA API/kernel/memory-copy activity, CUDA graph nodes,
NVTX annotations, NCCL tracing, and OS runtime calls. CPU stack sampling,
context-switch tracing, GPU performance counters, and privileged/node-wide
profiling are disabled. Existing metrics collection remains useful alongside
the trace. NVTX/NCCL availability depends on the runtime and emitted events.
Memcpy data describes all captured transfers; it does not identify KV-cache
transfers on its own.

Bootstrap's namespaced runner permissions provide pod list/exec access. No
additional privileged SCC, host mounts, or cluster-wide profiling controller is
installed. CUPTI, CUDA, or container-policy incompatibilities surface as capture
failures, not silent fallback. The shared CLI volume is capped at 8 GiB and
capture storage at 20 GiB; profiling also adds ephemeral-storage requests and
limits when none are configured. Existing resource settings are retained.

## Results

The benchmark output directory contains:

```text
profiling/nsys/
  summary.json
  index.html
  <pod>/<container>/
    capture.nsys-rep
    capture.sqlite
    worker-coverage.csv
    kernels.csv
    cuda-api.csv
    driver-api.csv
    copies.csv
    os-runtime.csv
    nvtx-events.csv
    strings.csv
    gpus.csv
    version.log
    preflight.log
    start.log
    stop.log
    copy.log
```

Files for event families absent from the capture are omitted and listed as
missing in `summary.json`. The SQLite export retains native events and Nsight's
additional tables; the CSV summaries do not replace the raw timeline.
Copy kinds use CUPTI's numeric identifiers: 1 is host-to-device, 2 is
device-to-host, and 8 is device-to-device. Summed event durations can overlap
across streams and GPUs and must not be interpreted as wall-clock utilization.

The normal upload stage keeps the entire tree together under
`benchmark/profiling/nsys` in MLflow. Runs are tagged
`profiling_backend=nsys` and `profiling_diagnostic=true`. Download the tree and
open `index.html` for a capture inventory, or open each `.nsys-rep` in a matching
or newer Nsight Systems GUI to examine timelines. Report generation uses
SQLite in Python and does not require Nsight on the BenchFlow client.

Metadata records the pod UID, container, node, image digest, replica index when
available, restart count, requested capture duration, timestamps, observed GPU
and worker-process coverage, and missing telemetry. A missing replica/session,
container replacement/restart, early benchmark completion, export/copy failure,
or missing GPU worker activity fails the capture requirement. Available partial
files and failure metadata are retained. The HTML inventory marks completeness;
it is not evidence that a workload or a performance comparison is valid.

Profiling changes timing and adds instrumentation and export overhead. Use these
runs for diagnosis, with separate unprofiled runs for performance comparisons.

Sources: [NVIDIA interactive CLI and exports](https://docs.nvidia.com/nsight-systems/UserGuide/index.html),
[standalone CLI installation](https://docs.nvidia.com/nsight-systems/InstallationGuide/index.html),
[official CLI image](https://catalog.ngc.nvidia.com/orgs/nvidia/devtools/containers/nsight-systems-cli/2026.2.1-ubuntu22.04).
