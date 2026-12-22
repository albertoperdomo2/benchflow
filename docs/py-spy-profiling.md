# Python process profiling

Enable one delayed diagnostic window on a BenchFlow-managed RHAIIS raw-vLLM
deployment. GuideLLM, AIPerf and AgentX use the same capture backend:

```yaml
execution:
  profiling:
    enabled: true
    backend: py-spy
    start_delay_seconds: 600
    duration_seconds: 120
    rate: 10
```

The delay starts when the main load-generator subprocess launches, after any
separate GuideLLM prewarm command. It includes the harness's own dataset setup
and warmup; it is not an offset from the first inference request or the start
of the measured phase. The sampling window must finish before that subprocess
exits; exporting the completed capture can finish afterward.
With separate GuideLLM commands per concurrency, the window belongs to the
first command; choose a single concurrency for this diagnostic.

BenchFlow owns `duration_seconds` as a wall-clock budget from launching py-spy.
It records without py-spy's `--duration`, which [counts sampling
intervals](https://github.com/benfred/py-spy/blob/v0.4.4/src/main.rs#L174-L188)
rather than measuring elapsed seconds. At the deadline BenchFlow sends
SIGINT to its profiler child and allows up to 30 seconds for a successful exit
and file export. Early profiler exit, a nonzero exit after SIGINT, missing or
empty samples, and changed serving processes fail the capture.

The BenchFlow image includes pinned py-spy 0.4.4 for amd64 and arm64. An init
container using the selected BenchFlow image copies its binary and a small
standard-library Python helper to an emptyDir. Serving images are unchanged
and need no network access to PyPI. Use a newly built BenchFlow image for both
deployment and benchmarking.

`bflow bootstrap` installs a dedicated `benchflow-py-spy-runtime` service
account and OpenShift SCC. Only profiled model containers request
`SYS_PTRACE`; they keep the namespace UID, RuntimeDefault seccomp, and disabled
privilege escalation. They do not use host PID namespaces or privileged pods.
Upgrade the target's bootstrap resources before the first profiling run.

One `py-spy record --subprocesses --nonblocking` window per model pod samples
the API server, engine core and tensor-parallel worker processes. The capture
also includes idle threads so Python waits remain visible. Missing engine or
worker processes, unreadable processes, benchmark cancellation during sampling,
restarts or missing process samples fail the capture and the experiment.
Profiling never signals the serving processes; cancellation stops only the profiler.

MLflow receives `profiling/py-spy/<pod>/` with:

- `capture.speedscope.json`: full sampled stacks, viewable in Speedscope.
- `index.html`: per-process top-function tables.
- `functions.csv` and `summary.json`: all functions and capture validity.
- Process snapshots, Python version, executable paths and capture logs.

`capture.json` records `requested_duration_seconds`, the actual sampling-window
`elapsed_seconds`, `interrupt_sent_at`, `export_elapsed_seconds`, the profiler's
`returncode`, and `sample_count` (nonempty thread-stack records in the output).
The export wait is separate from the sampling window. `stopped_at` includes
export and validation; sample count is not a request count and can vary between
equal wall-clock windows because sampling remains randomized.

`profiling/py-spy/summary.json` records the delay, duration, rate, actual
load-generator/capture timestamps and per-pod disposition. Runs are tagged
`profiling_backend=py-spy` and `profiling_diagnostic=true`. Comparison reports
reject them, including when normal compatibility checking is forced.

Interpret samples as Python stack residency, including waits. Thread sample
weights can add up to more than the capture's wall time. They are not CPU
seconds or milliseconds per request. Nonblocking sampling can miss or produce
partial stacks; native C++/CUDA internals are not collected. A Python frame
around a native call identifies the calling site, not which native operation
spent the time.

Start with 10 Hz for a full process tree. Before BenchFlow controlled the window,
the H200 TP2 smoke at 100 Hz fell behind and stretched a requested 15-second
capture to 32 seconds; 10 Hz completed in about 16 seconds without sampler-lag
warnings. With the controlled window, lag reduces the samples collected within
the budget instead of extending it. Check `record.log` for
`behind in sampling` warnings and the per-pod `summary.json` for sampling errors.
Sampling errors describe failed stack reads, separately from benchmark request
errors; nonblocking captures can contain them even when every required process
has samples.

Initial support covers single-node raw-vLLM replicas with DP1, including TP
workers and multiple replicas. RHOAI, llm-d, hostPath volumes, Ray, external
launchers and multi-node raw vLLM are explicitly unsupported.

The one smoke experiment is
`experiments/smoke/qwen3-06b-rhaiis-py-spy-smoke.yaml`. It uses Qwen3-0.6B,
TP2 to exercise worker coverage, and the Inkling study's pinned H200 runtime
on `psap-fire-athena-bnfx9-worker-2-gpu-h200-k6qsd`. It deploys, benchmarks,
uploads the profile, and tears down through the usual experiment workflow.
