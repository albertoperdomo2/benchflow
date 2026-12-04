# BenchFlow

[![Image build status](https://github.com/albertoperdomo2/benchflow/actions/workflows/build-images.yaml/badge.svg)](https://github.com/albertoperdomo2/benchflow/actions/workflows/build-images.yaml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

*Repeatable LLM inference benchmarks for OpenShift.*

> [!NOTE]
> This project is experimental and for learning purposes mainly, but the implemented execution paths today are `llm-d`, `RHOAI`, and RHAIIS `raw-vllm`. Expect some parts to still be highly coupled.

BenchFlow is a packaged control plane for running benchmark scenarios, not a loose collection of scripts. It resolves an experiment into one immutable `RunPlan`, executes it through Tekton `PipelineRun`s, captures metrics and artifacts, and pushes the result to MLflow. The current benchmark backends are [vllm-project/guidellm](https://github.com/vllm-project/guidellm), a narrow [AIPerf](https://github.com/ai-dynamo/aiperf) trace replay path, native [Inference Perf](https://github.com/kubernetes-sigs/inference-perf) profiles, and [official AgentX replay](docs/agentx.md).

> [!WARNING]
> BenchFlow now locks shared `llm-d` and `RHOAI` platform mutations per target cluster by setup key. Same-key runs can share a wave and use spare GPUs in parallel; different-key runs wait until the current admitted wave finishes. Shared platform prerequisites stay installed until a different setup key is requested or you explicitly tear them down.

Each submitted execution scopes its target-cluster release and any BenchFlow-created runtime PVCs to the concrete execution name, so concurrent runs of the same experiment do not deploy, share, or clean up each other's managed resources. Pre-provisioned PVCs remain shared.

An initial [LMCache CPU-offload integration](docs/lmcache.md) manages node-local
MP servers through platform setup/teardown for RHOAI and llm-d. It includes
an opt-in local image builder configured by
[config/images/lmcache-image.yaml](config/images/lmcache-image.yaml) and one
[RHOAI smoke experiment](experiments/smoke/qwen3-06b-rhoai-lmcache-smoke.yaml)
that verifies KV readback, collects metrics, and removes LMCache during final
cleanup. GPU validation and image qualification are pending.

[Mooncake image preparation](docs/mooncake.md) uses the same local build command
with [config/images/mooncake-image.yaml](config/images/mooncake-image.yaml).
The RHOAI deployment path manages the Mooncake master and store configuration.

[Nsight Systems profiling](docs/nsys-profiling.md) can instrument CUDA vLLM
deployments on all three platforms for GuideLLM diagnostics. BenchFlow supplies
the CLI and collects raw traces, SQLite exports, summaries, and worker coverage.
Live GPU qualification is pending.

## Quickstart

Install the CLI from the repository root:

```bash
pip install -e .
```

For local development, install the dev extra and enable the pre-commit hooks:

```bash
pip install -e '.[dev]'
pre-commit install
```

Install BenchFlow's portable agent skill for both Codex and Claude Code:

```bash
bflow skill install
```

The command installs the same versioned skill under `CODEX_HOME` (or
`~/.codex`) and `~/.claude`. Existing skills not managed by BenchFlow are
preserved unless `--force` is explicitly supplied.

Before bootstrapping, create the real secret manifests next to the examples under `config/cluster/secrets/`. BenchFlow applies every `*.yaml` file there except `*.example.yaml`, so `cp` the examples secrets and remove the `.example` suffix, and populate them with your credentials.

BenchFlow supports two cluster topologies.

### Single cluster

```bash
bflow bootstrap --single-cluster
bflow experiment run experiments/smoke/qwen3-06b-llm-d-smoke.yaml
```

BenchFlow installs Tekton, Kueue, the BenchFlow remote-capacity controller, Grafana, RBAC, GPU prerequisites, and the required PVCs in the same cluster. Kueue admits runs locally against the discovered GPU capacity, and Tekton runs the full workflow there.
GPU prerequisites include DCGM exporter metrics and the ServiceMonitor used by BenchFlow system metrics.

### Management cluster + remote target cluster(s)

Management cluster:

```bash
bflow bootstrap
```

Target cluster(s):

```bash
bflow bootstrap --target-kubeconfig ~/.kube/target-cluster --cluster-name target-cluster
```

Run from the management cluster:

```bash
bflow experiment run experiments/smoke/qwen3-06b-llm-d-smoke.yaml --cluster-name target-cluster
```

In this mode, the management cluster runs Tekton, Kueue, and the BenchFlow remote-capacity controller. Kueue queues executions by target cluster and admits them only when the target has enough GPU capacity. The target cluster does not need Tekton; BenchFlow launches the runtime work there through plain Kubernetes `Job`s using the stored kubeconfig Secret.
Target bootstrap also reconciles DCGM exporter metrics unless accelerator prerequisites are explicitly disabled.

The narrow path is the shipped smoke experiment:

```bash
bflow experiment run experiments/smoke/qwen3-06b-llm-d-smoke.yaml
```

Then follow the execution:

```bash
bflow watch <execution-name> --namespace benchflow
```

BenchFlow also supports matrix experiments by turning one or more profile fields into lists; the cluster then runs the cartesian product through child executions. `rhoai` and `llm-d` child executions can be admitted in parallel when target-cluster GPU capacity allows it. After all child executions finish, the parent prints a compact MLflow run summary. Once the parent has submitted child executions, canceling the parent is only best-effort; already queued or running children may need individual cancellation.

For the full command surface, RunPlan PipelineRun flow, matrix execution, and lower-level runtime commands, see [docs/ADVANCED.md](docs/ADVANCED.md).

The llm-d precise-prefix vLLM recipe renders prompts on ready model-server endpoints when the guide has no root-level `render/` overlay. Older guides retain their dedicated render service. Profile-owned EPP configurations keep their explicit rendering settings.

## Work with local results

Turn a saved GuideLLM run into a portable directory and plot it on your laptop. These commands work without a cluster or MLflow configuration.

```bash
bflow bundle init ./benchmarks.json --tool guidellm -o ./my-run
bflow report run ./my-run
```

Open `my-run/reports/run.html`. To share the run or recover it on another machine, point MLflow at your tracking store. The example uses a local SQLite database.

```bash
export MLFLOW_TRACKING_URI="sqlite:///$(pwd)/tracking.db"
run_id=$(bflow mlflow publish ./my-run --experiment local-benchmarks)
bflow mlflow download "$run_id" -o ./recovered
bflow report run ./recovered -o ./recovered.html
```

The same commands work with existing BenchFlow result directories. For AIPerf and AgentX imports, comparisons and archived Prometheus plots, see the [standalone results guide](docs/ADVANCED.md#standalone-results).

## Known Limitations

- The current AIPerf support is intentionally narrow: the explicit `aiperf-mooncake-trace`, `aiperf-mooncake-toolagent-trace`, and `aiperf-weka-trace` benchmark profiles for existing chat-style endpoints. It is not generic AIPerf support.
- Comparison reports do not mix benchmark tools. `bflow benchmark plot comparison` can compare runs from GuideLLM, AIPerf, or AgentX; each report uses a single tool. Inference Perf comparison reports are not supported yet; its rendered configuration, lifecycle reports, and logs are uploaded to MLflow.
- Legacy target clusters without BenchFlow platform state are adopted heuristically; the first mutating run after upgrading BenchFlow may reset and reinstall shared `llm-d` or `RHOAI` prerequisites.
- BenchFlow coordinates only the shared platform state it manages itself. Manual or out-of-band cluster mutations are not version-reconciled.
- `llm-d` matrix children depend on release-scoped chart values; use the current BenchFlow image when testing parallel llm-d runs.
- Matrix parent cancellation is best-effort after child executions have already been submitted; queued or running children may need to be cancelled individually.
- BenchFlow manages GuideLLM benchmark output paths itself. `GUIDELLM_OUTPUT_DIR` is set automatically during benchmark execution, and `GUIDELLM_OUTPUT_PATH` is not supported in benchmark environment overrides.
