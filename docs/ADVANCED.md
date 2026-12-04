# BenchFlow Advanced Guide

This document is the full operational guide for BenchFlow as it exists today.
The implemented execution paths are `llm-d`, `rhoai`, and RHAIIS `raw-vllm`.

## Table of Contents

- [Mental Model](#mental-model)
- [Bootstrap](#bootstrap)
- [Cluster Topologies](#cluster-topologies)
- [Profiles](#profiles)
- [Experiments](#experiments)
- [Direct CLI Experiments](#direct-cli-experiments)
- [RunPlan Workflow](#runplan-workflow)
- [Matrix Experiments](#matrix-experiments)
- [Dynamic MLflow Defaults](#dynamic-mlflow-defaults)
- [Runtime Commands](#runtime-commands)
- [Maintainer Image Releases](#maintainer-image-releases)
- [Monitoring and Results](#monitoring-and-results)
- [Standalone Results](#standalone-results)
- [Local Metrics Viewer](#local-metrics-viewer)
- [Comparison Reports](#comparison-reports)
- [RHOAI Profiling](#rhoai-profiling)
- [Current Assumptions](#current-assumptions)
- [Troubleshooting](#troubleshooting)

## Mental Model

BenchFlow has two public configuration layers.

`Experiment`
- user-facing input
- references packaged profiles by name
- can be written as a single scenario or as a cartesian product of profiles

`RunPlan`
- fully resolved, immutable execution document
- contains the exact deployment, benchmark, metrics, and stage configuration
- is what the execution backend and the internal `bflow task ...` entrypoints actually run

Internally, BenchFlow is split into two implementation layers:

`contracts`
- shared `RunPlan`, execution context, and execution summary types
- the explicit boundary between orchestration and toolbox

`orchestration`
- PipelineRun rendering, submission, watch, and cancellation
- Tekton-specific sequencing and cluster execution behavior

`toolbox`
- reusable operational actions driven by a `RunPlan`
- setup, deploy, benchmark, artifact collection, metrics collection, and MLflow upload
- callable from the CLI and from orchestration without duplicating business logic

The normal path is:

```bash
bflow experiment validate my-experiment.yaml
bflow experiment run my-experiment.yaml
```

For `llm-d` and `rhoai`, the normal path now includes a reversible platform
setup step before deployment. BenchFlow records what it changed and tears
those changes down during cleanup.

The advanced path is:

```bash
bflow experiment resolve my-experiment.yaml --format json > runplan.json
# edit runplan.json
bflow run-plan run runplan.json
```

## Bootstrap

Install BenchFlow locally from the repository root:

```bash
pip install -e .
```

Before bootstrapping the cluster, create real secret manifests next to the
examples under `config/cluster/secrets/`. BenchFlow applies every `*.yaml` file
there except `*.example.yaml`.

Typical flow:

```bash
cp config/cluster/secrets/huggingface-token.example.yaml config/cluster/secrets/huggingface-token.yaml
cp config/cluster/secrets/mlflow-auth.example.yaml config/cluster/secrets/mlflow-auth.yaml
```

Optional legacy path if your setup still needs direct client-side S3
credentials:

```bash
cp config/cluster/secrets/mlflow-s3-creds.example.yaml config/cluster/secrets/mlflow-s3-creds.yaml
```

Then bootstrap the cluster:

```bash
bflow bootstrap --single-cluster
```

`bflow bootstrap` supports three modes.

### Management cluster only

```bash
bflow bootstrap
```

This prepares the control plane only:

- OpenShift Pipelines
- Kueue
- BenchFlow remote-capacity controller
- Grafana
- BenchFlow RBAC
- `benchmark-results` PVC
- repo-root Tekton tasks and pipelines

This mode does not install:

- NFD
- NVIDIA GPU Operator
- DCGM exporter metrics configuration
- `models-storage` PVC

### Single cluster

```bash
bflow bootstrap --single-cluster
```

This installs everything in one cluster so BenchFlow can both orchestrate and
run workloads there:

- NFD operator and `NodeFeatureDiscovery` instance
- NVIDIA GPU Operator and `ClusterPolicy`
- DCGM exporter metrics and the ServiceMonitor used by BenchFlow GPU metrics
- OpenShift Pipelines
- Kueue
- BenchFlow remote-capacity controller
- Grafana
- BenchFlow RBAC
- `models-storage` and `benchmark-results` PVCs
- repo-root Tekton tasks and pipelines
- a `local` Kueue queue sized from the cluster's discovered GPU capacity

### Remote target cluster

To bootstrap a target cluster from the management cluster:

```bash
bflow bootstrap \
  --target-kubeconfig ~/.kube/target-cluster \
  --cluster-name target-cluster
```

When `--target-kubeconfig` is set, BenchFlow defaults to a runtime-only target
bootstrap:

- NFD and the GPU Operator are installed
- DCGM exporter metrics and the ServiceMonitor used by BenchFlow GPU metrics are enabled
- `models-storage` and `benchmark-results` PVCs are installed
- Tekton is not installed unless `--install-tekton` is passed
- Grafana is not installed unless `--install-grafana` is passed
- accelerator prerequisites are installed unless `--no-install-accelerator-prerequisites` is passed
- when `--cluster-name` is also set, BenchFlow creates a management-cluster
  kubeconfig Secret with the same name
- when `--cluster-name` is also set, BenchFlow also registers a Kueue queue for
  that target cluster in the management cluster, sized from the target
  cluster's discovered GPU capacity
- if the target cluster API needs a static host entry, pass one or more
  `--host-alias hostname=ip-address` values; BenchFlow stores them on the named
  target-cluster Secret and injects them into management-cluster controller and
  Tekton pods automatically

If your cluster has an RWX-capable `StorageClass` such as NFS, you can make the
bootstrap PVCs shared by setting both access modes explicitly:

```bash
bflow bootstrap \
  --target-kubeconfig ~/.kube/target-cluster \
  --cluster-name target-cluster \
  --models-storage-class nfs \
  --models-access-mode ReadWriteMany \
  --results-storage-class nfs \
  --results-access-mode ReadWriteMany
```

If you are developing BenchFlow itself, pass `--benchflow-image ghcr.io/...`
to `bflow bootstrap` so the management-cluster remote-capacity controller uses
the same image tag as your Tekton runs.

If the target cluster is already provisioned and you do not want BenchFlow to
touch operator versions there, bootstrap it like this:

```bash
bflow bootstrap \
  --target-kubeconfig ~/.kube/target-cluster \
  --cluster-name target-cluster \
  --no-install-accelerator-prerequisites
```

That mode still enables user workload monitoring and applies BenchFlow RBAC, but
it does not reconcile the NVIDIA GPU Operator `ClusterPolicy`. If DCGM exporter
metrics are disabled on that cluster, GPU metrics queries such as
`DCGM_FI_DEV_GPU_UTIL` and `DCGM_FI_DEV_FB_USED` will remain empty until the
cluster's GPU Operator configuration is fixed out of band.

## Cluster Topologies

BenchFlow supports two operating modes.

### Same-cluster

Tekton, BenchFlow, and the actual benchmarked workloads all live in the same
cluster.

```bash
bflow bootstrap --single-cluster
bflow experiment run my-experiment.yaml
```

This is the default and simplest path.

### Management cluster targeting a remote cluster

Tekton runs in the management cluster, but setup, deploy, benchmark, metrics,
and cleanup affect a different target cluster. The target cluster does not need
Tekton.

1. Bootstrap the management cluster normally:

```bash
bflow bootstrap
```

2. Bootstrap the target cluster:

```bash
bflow bootstrap \
  --target-kubeconfig ~/.kube/target-cluster \
  --cluster-name target-cluster
```

If the target cluster API hostname is not resolvable from management-cluster
pods, register a static host entry once during bootstrap:

```bash
bflow bootstrap \
  --target-kubeconfig ~/.kube/target-cluster \
  --cluster-name target-cluster \
  --host-alias api.target.example.com=192.0.2.10
```

3. Launch the experiment from the management cluster:

```bash
bflow experiment run my-experiment.yaml \
  --cluster-name target-cluster
```

This is equivalent to resolving `--target-kubeconfig-secret target-cluster`.
The explicit Secret command is still available if you want to manage the Secret
yourself:

```bash
bflow target kubeconfig-secret create \
  --name target-cluster \
  --kubeconfig ~/.kube/target-cluster \
  --host-alias api.target.example.com=192.0.2.10 \
  --namespace benchflow
```

Or embed the Secret reference in the Experiment itself:

```yaml
spec:
  target_cluster:
    kubeconfig_secret: target-cluster
```

Use `--target-kubeconfig` only for direct local BenchFlow commands such as
target-cluster bootstrap. Tekton `PipelineRun`s cannot mount your local
filesystem, so in-cluster executions must use `kubeconfig_secret`.

BenchFlow uses Kueue only in the management cluster. When you submit an
execution, BenchFlow creates a Kueue reservation `Workload` plus a stored
pending `PipelineRun` manifest in the management cluster and then exits. The
BenchFlow remote-capacity controller watches that `Workload`; once the
AdmissionCheck admits it, the controller creates the Tekton `PipelineRun`
itself. For remote target clusters, the queue name is the `--cluster-name`
value; for same-cluster runs, the queue name is `local`.

This means `bflow experiment run ...` is set-and-forget again: your laptop does
not need to stay alive while the execution waits in queue.

Executions default to Kueue priority `0`. Set `spec.execution.priority` or pass
`--priority` with a higher non-negative integer to place an execution ahead of
lower-priority pending work in the same cluster queue. Priority does not evict
an execution that Kueue has already admitted; the higher-priority run starts
when enough queue capacity becomes available.

```bash
bflow experiment run experiments/rhoai/offloading/cpu-offloading.yaml --priority 100
```

Important behavior:
- for `llm-d` and `RHOAI`, BenchFlow adds a setup key to each queued execution
- once a target cluster has an admitted setup key, BenchFlow admits only matching-key workloads until that admitted wave finishes
- same-key workloads can keep using spare GPUs in parallel; different-key workloads wait in queue
- shared platform switching happens only in `prepare`, and the installed platform stays in place until another setup key is requested or you run explicit teardown
- matrix parent cancellation is best-effort once child executions have already been submitted; queued or running children may need to be cancelled individually

Remaining limitations:
- legacy target clusters without BenchFlow platform state are adopted heuristically; the first mutating run after upgrading BenchFlow may reset and reinstall shared platform prerequisites
- BenchFlow does not reconcile manual or out-of-band platform changes made outside its own setup state

## Profiles

Profiles are packaged with the tool and are resolved by name.

List them:

```bash
bflow profiles list
bflow profiles list --kind deployment
bflow profiles list --kind benchmark
bflow profiles list --kind metrics
```

Inspect one:

```bash
bflow profiles show llm-d-inference-scheduling --kind deployment
bflow profiles show guidellm-smoke --kind benchmark
bflow profiles show detailed --kind metrics
```

## Experiments

An `Experiment` is the normal user-facing document:

```yaml
apiVersion: benchflow.io/v1alpha1
kind: Experiment
metadata:
  name: qwen3-06b
spec:
  model:
    name: Qwen/Qwen3-0.6B
  deployment_profile: llm-d-inference-scheduling
  benchmark_profile: guidellm-smoke
  metrics_profile: detailed
  namespace: benchflow
```

Full schema:

```yaml
apiVersion: benchflow.io/v1alpha1
kind: Experiment
metadata:
  name: qwen3-06b # --name
  labels: # --label KEY=VALUE
    team: perf
spec:
  model:
    name: Qwen/Qwen3-0.6B # --model, string or list for matrix
  deployment_profile: llm-d-inference-scheduling # --deployment-profile
  benchmark_profile: guidellm-smoke # --benchmark-profile
  metrics_profile: detailed # --metrics-profile
  namespace: benchflow # --namespace
  service_account: benchflow-runner # --service-account
  target_cluster:
    kubeconfig_secret: target-cluster-kubeconfig # --target-kubeconfig-secret
    kubeconfig: /absolute/path/to/kubeconfig # --target-kubeconfig, local CLI only
  target:
    base_url: https://my-existing-endpoint.example.com # --target-url
    path: /v1/models # --target-path; defaults to /v1/models
    metrics_release_name: my-existing-release # --target-metrics-release-name; enables metrics collection for an existing endpoint
    endpoint_scope: external # --target-endpoint-scope; applies only to discovered targets
  ttl_seconds_after_finished: 3600 # --ttl-seconds-after-finished
  stages:
    download: true # --download / --no-download
    deploy: true # --deploy / --no-deploy
    benchmark: true # --benchmark / --no-benchmark
    collect: true # --collect / --no-collect
    cleanup: true # --cleanup / --no-cleanup
  mlflow:
    experiment: qwen-qwen3-06b-smoke # --mlflow-experiment
    tags:
      owner: perf # --mlflow-tag owner=perf
  execution:
    timeout: 3h # --timeout
    priority: 0 # --priority; higher values run before lower-priority pending work in the same cluster queue
    verify_completions: true # --verify-completions / --no-verify-completions
  overrides:
    images:
      runtime: ghcr.io/acme/vllm:dev # --runtime-image, string or list for matrix
      scheduler: ghcr.io/acme/router:dev # --scheduler-image, string or list for matrix
    scale:
      replicas: 2 # --replicas, integer or list for matrix
      tensor_parallelism: 4 # --tp, integer or list for matrix
    runtime:
      vllm_args:
        - --max-num-seqs=256
      env: # --env KEY=VALUE, repeat to set multiple variables
        LOG_LEVEL: DEBUG
      resources:
        requests:
          cpu: "16" # --runtime-cpu-request
        limits:
          cpu: "32" # --runtime-cpu-limit
        remove_limits:
          - memory # remove an inherited guide/runtime memory limit
      node_selector:
        kubernetes.io/hostname: worker-0
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
              - matchExpressions:
                  - key: kubernetes.io/hostname
                    operator: In
                    values: [worker-0]
      tolerations:
        - key: nvidia.com/gpu
          operator: Exists
          effect: NoSchedule
    llm_d:
      repo_ref: v0.4.1 # --llmd-repo-ref, string or list for matrix
    rhoai:
      enable_auth: false # --rhoai-auth / --no-rhoai-auth
    benchmark:
      concurrency: [4, 8, 16] # --concurrency, AIPerf-only integer or list for matrix
      env:
        GUIDELLM__LOGGING__CONSOLE_LOG_LEVEL: DEBUG # profile-owned benchmark env can be overridden per experiment
  model_overrides:
    deepseek-ai/DeepSeek-V4-Flash:
      scale:
        tensor_parallelism: 8
      runtime:
        vllm_args:
          - --max-model-len=8192
          - --gpu-memory-utilization=0.7
          - --trust-remote-code
        vllm_extra_args:
          - --enable-chunked-prefill
```

Override semantics:

- profile values remain the base
- `images.runtime`, `images.scheduler`, `scale.replicas`, `scale.tensor_parallelism`, and `llm_d.repo_ref` replace the profile value
- `runtime.vllm_args` replaces the deployment profile's vLLM args without replacing BenchFlow template-owned command arguments
- `runtime.vllm_extra_args` appends to the selected vLLM args; BenchFlow does not deduplicate duplicate flags
- `runtime.host_paths` replaces the deployment profile's hostPath mounts when set; it is currently rendered for `llm-d`, `rhoai`, and `rhaiis` runtime pods
- `runtime.env` merges by key and override values win on collisions
- `runtime.resources.requests` and `runtime.resources.limits` merge by resource name and override values win; CPU request and limit can also be set with `--runtime-cpu-request` and `--runtime-cpu-limit`
- `runtime.resources.remove_requests` and `runtime.resources.remove_limits` remove named resource keys from the rendered runtime container; use this when a guide or deployment profile has a default resource that should not apply, for example `remove_limits: [memory]`
- `runtime.node_selector`, `runtime.affinity`, and `runtime.tolerations` replace the profile value when set in `spec.overrides.runtime`; topology spreading is profile-owned through `runtime.placement`, not a separate raw override
- `runtime.image_pull_secrets` is profile-owned and currently rendered for RHOAI runtime pods
- `benchmark.env` merges by key and override values win on collisions
- `benchmark.concurrency` overrides AIPerf's scalar concurrency; a list creates a matrix axis, while GuideLLM and Inference Perf reject this field
- benchmark `requirements` can raise the effective deployment runtime settings for a given child `RunPlan`
- today `requirements.min_max_model_len` raises the effective `--max-model-len` for that resolved run when the benchmark needs a larger context window than the deployment default
- `model_overrides` is keyed by model name and is applied only after a matrix child resolves to a single model; listing models under `spec.model.name` does not change deployment configuration by itself, and model overrides cannot define new matrix axes
- `model_overrides.<model>.runtime.vllm_args` has the same replacement behavior as `spec.overrides.runtime.vllm_args`, but only for that model
- `model_overrides.<model>.runtime.vllm_extra_args` appends after global `spec.overrides.runtime.vllm_extra_args`, but only for that model
- `model_overrides.<model>.runtime.host_paths` has the same replacement behavior as `spec.overrides.runtime.host_paths`, but only for that model
- list-valued `model.name`, profile refs, and override axes produce a cartesian-product matrix
- matrix children are submitted as independent child executions
- `rhoai` and `llm-d` child executions can be admitted in parallel when target-cluster GPU capacity allows it
- `execution.mode: sequential` makes the matrix supervisor wait for each child execution before submitting the next; it is independent of `runtime.placement`, so a sequential matrix can still use `node-exclusive`, `same-node`, or `topology-spread`; separate matrices can still run concurrently
- `runtime.placement.mode: node-exclusive` makes Kueue reserve enough complete target nodes before admitting each child, then writes required hostname affinity into that child's `RunPlan`; set `runtime.placement.spread_pool` to a pool label value and label eligible target nodes with `benchflow.io/placement-pool=<value>`
- node-exclusive reservations are released when the child deployment is cleaned up or its Kueue Workload is canceled; use a dedicated or otherwise protected placement pool if non-BenchFlow workloads must also be excluded from those nodes
- `runtime.placement.mode: topology-spread` restricts model-server replicas to nodes labeled `benchflow.io/placement-pool=<spread_pool>` and strictly balances them across hostnames with `maxSkew: 1`, `minDomains: 2`, and `DoNotSchedule`; BenchFlow scopes the generated selector to the current llm-d, RHOAI, or RHAIIS workload so unrelated runs do not affect its skew
- topology-spread does not reserve nodes or exclude unrelated workloads. For an exact 2+2 placement, label exactly two nodes in the pool and ensure each can fit two replicas; if fewer than two eligible domains are available, Kubernetes cannot satisfy the intended balanced placement and replicas may remain pending
- a failed or rejected child does not stop later matrix children; after every child has been attempted, the parent reports an aggregate failure if any child did not submit or complete successfully
- use `runtime.affinity`, `runtime.node_selector`, and `runtime.tolerations` when a matrix child needs a particular node or hardware class

Define topology spreading in the deployment profile:

```yaml
spec:
  runtime:
    replicas: 4
    placement:
      mode: topology-spread
      spread_pool: my-two-node-pool
```

Keep a matrix sequential without changing that placement policy in the
experiment:

```yaml
spec:
  execution:
    mode: sequential
```

Then label the intended target nodes before running the experiment:

```bash
oc label node <node-a> <node-b> \
  benchflow.io/placement-pool=my-two-node-pool --overwrite
```

### llm-d inference simulator deployments

Use the `llm-d-optimized-baseline-inference-sim` deployment profile when the
router, Gateway, benchmark, and metrics workflow should run against
[`llm-d-inference-sim`](https://github.com/llm-d/llm-d-inference-sim) instead of
vLLM:

```bash
bflow experiment run experiments/smoke/llm-d-inference-sim-smoke.yaml \
  --cluster-name <cluster-name> \
  --benchflow-image <benchflow-image>
```

BenchFlow recognizes this runtime from the repository basename in
`runtime.image`: it must be `llm-d-inference-sim`, with any registry, tag, or
digest. This deliberately reuses the existing image field and does not add a
second runtime selector. The simulator follows the normal llm-d
inference-scheduling path, including the EPP, Gateway, endpoint discovery,
benchmark, metrics collection, and MLflow publication. Its model-server pods
request no GPUs, model weights are not downloaded, and the model name is only
the OpenAI-compatible model identifier advertised by the simulator.

`runtime.vllm_args` has an intentional profile-specific meaning here:

- with a vLLM image, each entry is a vLLM server argument
- with `llm-d-inference-sim`, each entry is passed directly to the simulator
  entrypoint and may therefore use simulator-only flags such as
  `--latency-calculator`, `--time-to-first-token`, `--inter-token-latency`,
  `--failure-injection-rate`, and `--seed`
- do not copy arbitrary vLLM arguments into the simulator profile; the
  simulator accepts only its documented flags plus a small compatibility
  subset, and rejects unknown arguments
- BenchFlow owns `--model`, `--served-model-name`, `--port`, and
  `--render-url`; profiles must not set them. Omitting `--render-url` selects
  the simulator's built-in tokenizer. `--max-model-len` and `--max-num-seqs`
  retain their familiar capacity meanings, and benchmark requirements may
  still raise the resolved `--max-model-len`

The initial supported slice is intentionally narrow: llm-d
`inference-scheduling`, the recipe model-server layout, TP=1, PP=1, and no
hostPath/PVC mounts, shared memory, storage offloading, node-exclusive
placement, or P/D topology. Use ordinary CPU scheduling or affinity if
placement needs to be constrained. Simulator metrics and benchmark results
validate orchestration and routing behavior; they are synthetic and must not
be interpreted as accelerator performance measurements. The resolved run is
tagged with `runtime_kind=inference-sim` and `accelerator=SIMULATED` to make
that distinction explicit in MLflow and reports.

Tracing-enabled metrics profiles are supported for simulator deployments, but
their scope is deliberately **EPP-only**. BenchFlow installs the shared OTel
Collector and Jaeger plane and configures the EPP exporter and sampler exactly
as it does for a vLLM deployment. The simulator currently has no request-span
instrumentation or OTLP exporter, so it does not receive vLLM's
`--otlp-traces-endpoint` or `--collect-detailed-traces` flags and contributes no
engine/model-phase spans. Consequently, trace artifacts and the tracing report
contain routing-layer spans and metrics only; they cannot be used for vLLM
queue, prefill, decode, or model-phase latency analysis. Such runs are tagged
with `tracing_scope=epp-only`.

Target-cluster semantics:

- omit `spec.target_cluster` for the normal same-cluster path
- use `spec.target_cluster.kubeconfig_secret` for Tekton executions that must act on a remote target cluster
- use `--target-kubeconfig` only for direct local BenchFlow commands; Tekton `PipelineRun`s cannot see your local filesystem
- create the management-cluster Secret with `bflow target kubeconfig-secret create`
- the control cluster runs Tekton, but target clusters do not need Tekton

Endpoint scope:

- `external` is the default and uses the deployed resource's external status URL. For RHOAI, this is the path that exercises the Gateway/EPP routing layer.
- `internal` resolves a discovered endpoint to a cluster-local workload Service. For RHOAI `LLMInferenceService`, it uses `https://<release>-kserve-workload-svc.<namespace>.svc.cluster.local:8000`; for an RHOAI `InferenceService`, it uses `http://<release>-predictor.<namespace>.svc.cluster.local:8080`.
- Therefore, RHOAI `internal` **bypasses Gateway/EPP routing**. Use it only when intentionally measuring the model-serving workload without EPP; use `external` for routing, prefix-cache, or end-to-end measurements.
- `endpoint_scope` does not rewrite an explicitly supplied `spec.target.base_url` or `--target-url`.

Existing endpoint path:

- set `spec.target.base_url` to benchmark an already deployed endpoint
- BenchFlow automatically disables `download`, `deploy`, and `cleanup`
- BenchFlow automatically disables `collect` unless `spec.target.metrics_release_name` is set
- when `spec.target.metrics_release_name` is set, BenchFlow treats the collect phase as metrics-focused for the existing endpoint path
- in that mode, BenchFlow still preserves benchmark outputs and execution logs, but it does not try to sweep workload logs or manifests from an arbitrary existing deployment
- BenchFlow resolves the target as a static URL and skips deployment discovery entirely

Example:

```yaml
apiVersion: benchflow.io/v1alpha1
kind: Experiment
metadata:
  name: existing-endpoint-benchmark
spec:
  model:
    name: Qwen/Qwen3-0.6B
  deployment_profile: rhoai-distributed-default
  benchmark_profile: guidellm-smoke
  metrics_profile: detailed
  target:
    base_url: https://my-existing-endpoint.example.com
    metrics_release_name: qwen-existing-release
```
- setup, deploy, teardown, and cleanup run from the control cluster against the target kubeconfig
- download, wait-for-endpoint, benchmark, artifact collection, and metrics collection run as plain Kubernetes `Job`s in the target cluster and copy results back when needed

Full `DeploymentProfile` schema:

```yaml
apiVersion: benchflow.io/v1alpha1
kind: DeploymentProfile
metadata:
  name: llm-d-inference-scheduling # no direct CLI override
spec:
  platform: llm-d # llm-d | rhoai | rhaiis
  mode: inference-scheduling # platform-specific mode, no direct CLI override
  runtime:
    image: ghcr.io/llm-d/llm-d-cuda:v0.4.0 # overridden by spec.overrides.images.runtime or --runtime-image
    replicas: 1 # overridden by spec.overrides.scale.replicas or --replicas
    tensor_parallelism: 1 # overridden by spec.overrides.scale.tensor_parallelism or --tp
    pipeline_parallelism: 1 # rhaiis raw-vllm only; total GPUs per replica are TP x PP
    vllm_args:
      - --max-model-len=8192 # base guide args for the deployment profile
    env:
      VLLM_LOGGING_LEVEL: INFO # merged with spec.overrides.runtime.env or --env
    shared_memory_size: 200Gi # optional /dev/shm memory-backed emptyDir size for llm-d/rhoai/rhaiis
    service_account_name: custom-runtime-sa # optional runtime pod service account for rhoai/rhaiis or llm-d without hostPaths
    host_paths: # llm-d/rhoai/rhaiis only
      - name: nvme-kv-cache # Kubernetes volume name; must not conflict with BenchFlow-owned volumes
        host_path: /mnt/local-nvme/kv-cache # node-local path
        mount_path: /mnt/nvme/kv-cache # path visible to the vLLM container
        type: DirectoryOrCreate # optional Kubernetes hostPath type
        read_only: false # optional, defaults to false
    artifact_directories: # optional directories copied from every model runtime pod
      - name: oracle-trace # destination below runtime-artifacts/ in the artifact bundle
        path: /tmp/vllm-kv-oracle-traces # absolute path inside the runtime container
    resources:
      requests:
        cpu: "16" # overridden by spec.overrides.runtime.resources.requests.cpu or --runtime-cpu-request
      limits:
        cpu: "32" # overridden by spec.overrides.runtime.resources.limits.cpu or --runtime-cpu-limit
      remove_limits:
        - memory # remove an inherited guide/runtime memory limit
    node_selector:
      nvidia.com/gpu.product: NVIDIA-H200 # profile-owned node selector for runtime pods
    affinity:
      nodeAffinity:
        requiredDuringSchedulingIgnoredDuringExecution:
          nodeSelectorTerms:
            - matchExpressions:
                - key: kubernetes.io/hostname
                  operator: In
                  values: [worker-0.example]
    tolerations:
      - key: nvidia.com/gpu
        operator: Exists
        effect: NoSchedule
    image_pull_secrets:
      - name: rh-ee-aperdomo-pull-secret # rhoai only, rendered as runtime pod imagePullSecrets
  model_storage:
    pvc_name: models-storage # no CLI override
    cache_dir: /models # no CLI override
    mount_path: /model-cache # no CLI override
    model_subpath: "" # optional relative model directory; defaults to the normalized model name
  namespace: benchflow # overridden by Experiment spec.namespace or --namespace
  repo_url: https://github.com/llm-d/llm-d.git # no CLI override
  repo_ref: v0.4.0 # overridden by spec.overrides.llm_d.repo_ref or --llmd-repo-ref
  platform_version: RHOAI-3.4.0-ea.2 # rhoai only, used for setup key and requested operator CSV
  platform_channel: beta # rhoai only, defaults to fast-3.x when omitted
  gateway: istio # llm-d only, no CLI override
  endpoint_path: /v1/models # no CLI override
  scheduler_profile: "" # no CLI override
  scheduler_image: "" # overridden by spec.overrides.images.scheduler or --scheduler-image
  options:
    enable_auth: false # rhoai only, overridden by spec.overrides.rhoai.enable_auth or --rhoai-auth
    epp_config: "" # rhoai/llm-d only, optional EndpointPickerConfig rendered with Jinja
    epp_verbosity: 4 # rhoai/llm-d only, optional EPP scheduler verbosity
    startup_probe: {} # rhoai LLMInferenceService only, optional Kubernetes startupProbe override
    model_path: /models # rhaiis raw-vllm only; uses a runtime hostPath instead of model_storage PVC
    distributed: # rhaiis raw-vllm only
      enabled: true # render one ranked multi-node StatefulSet instead of independent Deployment replicas
      master_port: 29500
      host_network: true
      host_ipc: true
```

RHOAI deployment profiles can provide a custom EPP configuration with
`spec.options.epp_config`. BenchFlow renders this YAML with the same Jinja context
used for the `LLMInferenceService` manifest, validates that it renders an
`EndpointPickerConfig`, enables the custom scheduler path, and places it directly
in the scheduler `--config-text`.

Upstream `llm-d` deployment profiles can use the same `spec.options.epp_config`
field. BenchFlow renders and validates the `EndpointPickerConfig`, then patches
the guide scheduler values by setting `inferenceExtension.pluginsConfigFile` to
`benchflow-epp-config.yaml` and placing the rendered YAML in
`inferenceExtension.pluginsCustomConfig`. The upstream guide still creates the
EPP ConfigMap through Helm.

Deployment profiles can also set `spec.options.epp_verbosity` to control EPP
scheduler log verbosity. For upstream `llm-d`, BenchFlow writes the value to
`inferenceExtension.flags.v`, which the guide renders as the EPP `--v` flag. For
RHOAI, BenchFlow adds `--v=<value>` to the rendered scheduler container args.
When RHOAI verbosity is set without a custom EPP config, BenchFlow renders the
scheduler template with the default scheduler configuration and only adds the
verbosity flag.

RHOAI `LLMInferenceService` profiles render an explicit model-server
`startupProbe` so KServe does not inject platform defaults. The default matches
the model-server HTTPS health endpoint on port `8000` with
`failureThreshold: 120`, `periodSeconds: 10`, and `timeoutSeconds: 1`. Profiles
can override those fields with `spec.options.startup_probe`; setting it to
`false` disables BenchFlow's explicit startup probe.

Deployment profiles can collect runtime-generated files with
`spec.runtime.artifact_directories`. For each declared source, BenchFlow copies
the complete directory from every matching model pod into
`runtime-artifacts/<name>/<pod>/` before cleanup. Missing or empty directories
are ignored. The normal artifact upload then publishes those files to MLflow;
the runtime artifact collector has no separate MLflow path. This setting is
profile-owned and cannot be overridden by an experiment. Names and source paths
must be unique, paths must be absolute, and root or runtime secret directories
are rejected.

llm-d, RHOAI, and RHAIIS raw vLLM profiles can mount node-local storage with
`spec.runtime.host_paths`. BenchFlow renders those entries as Kubernetes
`hostPath` volumes and `volumeMounts`; it does not interpolate or derive vLLM
arguments. If a vLLM flag needs the mount, put the exact `mount_path` in
`runtime.vllm_args` or `runtime.vllm_extra_args`. Experiment and model overrides
use the same shape under `spec.overrides.runtime.host_paths` and
`spec.model_overrides.<model>.runtime.host_paths`.

llm-d, RHOAI, and RHAIIS raw vLLM profiles can set `spec.runtime.shared_memory_size` to
render a memory-backed `/dev/shm` `emptyDir` for the runtime pod. Use this when
vLLM features create large shared-memory mappings, such as tiered KV offload.
The value is a Kubernetes quantity such as `200Gi`; it does not reserve that
memory upfront, but actual use consumes node RAM.

OpenShift hostPath volumes require a service account that can use a
hostPath-capable SCC. For RHOAI and RHAIIS raw vLLM profiles, set
`spec.runtime.service_account_name` to that dedicated runtime service account.
For RHOAI `LLMInferenceService`, the controller may inject `RuntimeDefault`
seccomp, so the SCC must allow both `hostPath` volumes and `runtime/default`
seccomp. On Poseidon, `openshift-ai-llminferenceservice-multi-node-scc` matches
that requirement.
Do not grant hostPath SCC access to the namespace `default` service account
unless the whole namespace is intentionally trusted for host filesystem access.

For llm-d writable hostPaths on OpenShift, rerun `bflow bootstrap` to create the
dedicated runtime ServiceAccount and SCC. The node configuration owns the complete
host path: it must mount the filesystem, create the directory with mode `1777`, and
label it `container_file_t:s0` before deployment. BenchFlow mounts that directory
once in the non-root vLLM container and does not relabel it per pod; relabeling a
shared path races between replicas and triggers `MultipleSELinuxLabels` warnings.
The service account is used only for SCC admission and its API token is not mounted.
Do not set `service_account_name`, `fs_group`, or `supplemental_groups` for this path.

Upstream recipe-layout `llm-d` profiles can opt into BenchFlow-managed shared
storage offloading with `spec.options.storage_offloading`. When present,
BenchFlow mounts writable storage in the modelserver, exposes the configured
storage event port on the modelserver container, and adds a storage-event
Service to the modelserver overlay. The storage source can be either a managed
PVC or a hostPath:

- `type: pvc` creates or reuses a static PVC and deletes that PVC during
  cleanup.
- `type: hostPath` mounts a node-local path and deletes the mounted directory
  contents during cleanup, before the model pods are removed.

BenchFlow uses `mount_path` for the volume mount and `directory_path` for the
actual offload data directory to inspect and clean. If `directory_path` is not
set, it defaults to `<mount_path>/kv-cache`.

When artifact collection runs, BenchFlow also captures per-pod storage
offloading directory size logs under `logs/storage-offloading/` so you can
confirm the offload directory is actually being populated.

For a runtime PVC using a `*cephfs*` storage class, BenchFlow additionally
captures benchmark-window diagnostics under `logs/cephfs/`: Rook MDS and OSD
logs, CephFS CSI node-plugin logs on model-server nodes, plus CephCluster,
CephFilesystem, and event snapshots under `platform-state/cephfs/`. This path
requires `bflow bootstrap` to apply its read-only `rook-ceph` diagnostics RBAC.
Host kernel and kubelet logs are intentionally not collected because they
require privileged node access.

`hostPath` is only appropriate for single-node experiments or deployments such
as distributed Kimi-K3 where the same assets are deliberately replicated at the
same path on every selected node. Each node still has isolated hostPath contents;
BenchFlow does not synchronize them.

RHAIIS raw-vLLM profiles can use `spec.options.distributed.enabled` for one
multi-node vLLM process group. BenchFlow renders a parallel-start `StatefulSet`,
a headless rendezvous Service, and a stable API Service that resolves only to
ordinal zero. The pod ordinal becomes `--node-rank`; ordinal zero serves the
OpenAI API and every other ordinal receives `--headless`. BenchFlow owns
`--nnodes`, `--node-rank`, `--master-addr`, and `--master-port`; the profile owns
the parallel strategy, such as `--data-parallel-size` and
`--enable-expert-parallel`.

Distributed raw-vLLM requires an absolute `spec.options.model_path` inside one
of `spec.runtime.host_paths`, and at least two runtime replicas. BenchFlow adds
required pod anti-affinity so each rank lands on a different Kubernetes node.
When `host_network` is enabled it also sets `ClusterFirstWithHostNet` so the
rank-zero rendezvous name remains resolvable. On OpenShift, profiles using these
host features must select the bootstrap-managed `benchflow-hostpath-runtime`
service account. Its SCC allows hostPath, host networking, and host IPC.

The characterized Kimi-K3 TP8 x DP4 x EP32 deployment is available as:

```bash
bflow experiment run experiments/rhaiis/kimi-k3-tp8-dp4-ep32.yaml
```

That profile expects the model and DSpark cache to already exist under
`/mnt/local/kimi-k3/models` on each of its four named H200 nodes.

This is intended for deployment-profile variants such as
`llm-d-storage-offloading`, not for ad hoc experiment overrides.

This is intended for deployment-profile variants, not experiment overrides:

```yaml
apiVersion: benchflow.io/v1alpha1
kind: DeploymentProfile
metadata:
  name: rhoai-approximate-prefix-cache-queue-heavy
spec:
  platform: rhoai
  mode: approximate-prefix-cache
  platform_version: RHOAI-3.3
  runtime:
    replicas: 4
    tensor_parallelism: 2
    vllm_args:
      - --max-model-len=8192
      - --gpu-memory-utilization=0.92
      - --trust-remote-code
      - --disable-log-requests
      - --enable-prefix-caching
  options:
    enable_auth: false
    epp_config: |
      apiVersion: inference.networking.x-k8s.io/v1alpha1
      kind: EndpointPickerConfig
      plugins:
      - type: queue-scorer
      - type: kv-cache-utilization-scorer
      - type: prefix-cache-scorer
      schedulingProfiles:
      - name: default
        plugins:
        - pluginRef: queue-scorer
          weight: 5.0
        - pluginRef: kv-cache-utilization-scorer
          weight: 2.0
        - pluginRef: prefix-cache-scorer
          weight: 3.0
```

For precise prefix-cache variants, the custom config can reference the derived
tokenizer path:

```yaml
modelTokenizerMap:
  base: "{{ precise_prefix_cache_tokenizer_model_path }}"
```

BenchFlow also supports a narrow `rhoai-isvc` deployment profile that
renders a basic KServe `InferenceService` instead of an `LLMInferenceService`.
That path is intended for plain vLLM-on-KServe deployments on RHOAI 3.3 and
supports the shared runtime knobs such as `runtime.image`, `runtime.vllm_args`,
`runtime.env`, placement settings, and profiling. It does not support the
RHOAI scheduler-specific features: `scheduler_image`, `options.epp_config`,
`options.epp_verbosity`, or weighted/intelligent scheduling behavior. The
shipped smoke example is:

```bash
bflow experiment run experiments/smoke/qwen3-06b-rhoai-isvc-smoke.yaml
```

Full `BenchmarkProfile` schema:

Only the section that matches `spec.tool` is required for a profile. The other
tool section is shown here to document the supported contract.

```yaml
apiVersion: benchflow.io/v1alpha1
kind: BenchmarkProfile
metadata:
  name: smoke # no direct CLI override
spec:
  tool: guidellm # supported values: guidellm, aiperf, inference-perf
  guidellm:
    backend:
      kind: openai_http
      request_format: /v1/chat/completions
    profile:
      kind: concurrent
    override:
      profile.streams: [1] # GuideLLM 0.7 sweep values
    data:
      kind: synthetic_text
      prompt_tokens: 1000
      output_tokens: 1000
    data_loader:
      kind: pytorch
      samples: 750
    tokenizer:
      kind: huggingface_auto
      load_kwargs:
        trust_remote_code: true
    constraint:
      - kind: max_duration
        seconds: 600
    pre_warmup: # BenchFlow-owned execution phase, not a direct GuideLLM flag
      rate: 15 # required when pre_warmup is present; rates: [15] also normalizes
      constraint:
        - kind: max_duration
          seconds: 30
  aiperf:
    public_dataset: ""
    dataset_url: "" # BenchFlow-owned downloaded JSONL source
    dataset_name: "" # optional local/cache filename; defaults to the URL basename
    dataset_type: mooncake_trace # required with dataset_url; rendered as --custom-dataset-type
    endpoint_type: chat # required when tool: aiperf
    endpoint_path: /v1/chat/completions
    tokenizer: "" # defaults to spec.model.name when empty
    streaming: true
    fixed_schedule: true
    fixed_schedule_auto_offset: true
    synthesis_max_isl: 131072
    fixed_schedule_end_offset: null
    dataset_cap: null # optional; trim JSONL input to the first N non-empty records
    export_level: "" # optional; for example records
    export_http_trace: false
    max_seconds: 7200 # remote benchmark job timeout hint
  inference_perf:
    # Native inference-perf configuration. BenchFlow injects server.model_name,
    # server.base_url, a default tokenizer, and storage.local_storage.path.
    # server.type defaults to vllm when omitted.
    config:
      api:
        type: chat
        streaming: true
      load:
        type: constant
        stages:
          - rate: 5
            duration: 60
      data:
        type: shared_prefix
        shared_prefix:
          num_groups: 10
          num_prompts_per_group: 2
          system_prompt_len: 100
          question_len: 1000
          output_len: 300
      report:
        request_lifecycle:
          summary: true
          per_stage: true
          per_request: true
  requirements:
    min_max_model_len: 8192 # no CLI override; raises the resolved deployment max-model-len when needed
  env:
    LOG_LEVEL: INFO # no CLI override today
```

For GuideLLM benchmark profiles, the `guidellm` section is intentionally close
to the GuideLLM 0.7 `run` CLI. BenchFlow renders keys directly as
`--kebab-case` flags, JSON-encodes mapping/list values, and repeats list-valued
`constraint`, `output`, and `override` entries as needed. For load sweeps, use
GuideLLM `override` entries such as `profile.streams` for `concurrent` profiles
or `profile.rate` for `poisson` profiles.

BenchFlow injects only the runtime-specific values it owns: backend `target`,
backend `model`, default JSON output path, and safe defaults when the profile
omits `backend`, `data`, `profile`, or `tokenizer`. The remaining special
GuideLLM behavior is:

- `guidellm.pre_warmup` is BenchFlow-owned and runs before the measured sweep
- `*concurrency` expressions in structured values are expanded by BenchFlow for
  per-concurrency runs

For AIPerf benchmark profiles, most keys are still rendered as direct CLI flags.
The current AIPerf special cases are:

- `aiperf.dataset_url`, `aiperf.dataset_name`, and `aiperf.dataset_cap` are
  BenchFlow-owned downloaded-dataset settings
- `aiperf.dataset_type` renders as `--custom-dataset-type`
- `aiperf.endpoint_path` renders as `--endpoint`
- `aiperf.max_seconds` is a BenchFlow timeout hint, not a direct AIPerf flag

For Inference Perf profiles, `inference_perf.config` is the native Inference Perf
configuration, not an llm-d benchmark wrapper. BenchFlow preserves its workload,
load, API, metrics, report, and storage settings, then injects the resolved model,
target URL, tokenizer default, and an artifact-local `storage.local_storage.path`.
Use profile-specific `load.stages` rather than the generic `rates` or
`max_seconds` experiment overrides. Every generated lifecycle report, rendered
configuration, and process log is uploaded to MLflow.

Safe GuideLLM benchmark overrides can be applied from the `Experiment` without
changing the benchmark profile identity:

```yaml
spec:
  benchmark_profile: guidellm-multi-turn
  overrides:
    benchmark:
      rates: [128] # updates the active GuideLLM profile override
      max_seconds: 180 # updates the max_duration constraint
      max_requests: 500 # updates the max_requests constraint
      request_type: /v1/completions # updates backend.request_format
```

`data` is intentionally not overrideable. It is treated as part of what defines
the benchmark profile itself.

For AIPerf profiles, use exactly one dataset source:

- `public_dataset` for a supported AIPerf public dataset loader such as the
  blessed `aiperf-weka-trace` profile
- `dataset_url` plus `dataset_type` for the existing downloaded JSONL path

AIPerf concurrency can be promoted to an experiment matrix dimension without
duplicating benchmark profiles:

```yaml
spec:
  benchmark_profile: aiperf-agentx-inference
  overrides:
    scale:
      replicas: [4, 8]
    benchmark:
      concurrency: [4, 8, 16, 32, 64, 128, 256, 512, 1024]
```

Each concurrency becomes a separate child execution with one ordinary AIPerf
invocation. The benchmark profile continues to own the scenario, dataset,
request behavior, and default concurrency.

The CLI equivalent repeats `--concurrency`:

```bash
bflow experiment run experiments/rhoai/offloading/cpu-offloading.yaml \
  --concurrency 4 \
  --concurrency 8 \
  --concurrency 16
```

For downloaded JSONL datasets, `dataset_name` is optional. When omitted,
BenchFlow derives the cached file name from `dataset_url`, for example
`toolagent_trace.jsonl`. Use `dataset_name` only when the URL does not have a
useful basename or when a stable local/report label is needed.

Use `aiperf.dataset_cap` only with downloaded JSONL datasets. BenchFlow
downloads the full dataset once, writes a cached `-cap<N>` JSONL containing the
first `N` non-empty records, and passes that trimmed file to `aiperf profile`.
`dataset_cap` is not supported with `public_dataset`.

Full `MetricsProfile` schema:

```yaml
apiVersion: benchflow.io/v1alpha1
kind: MetricsProfile
metadata:
  name: detailed # no direct CLI override
spec:
  prometheus_url: https://thanos-querier.openshift-monitoring.svc:9091 # no CLI override
  query_step: 15s # no CLI override
  query_timeout: 30s # no CLI override
  verify_tls: false # no CLI override
  tracing:
    scope: deployment # deployment (default) or epp for managed llm-d EPP-only studies
    mode: off # off, standard, or detailed; llm-d only; no CLI override
    sample_ratio: 0.1 # 0.0 through 1.0; no CLI override
  epp_pprof: # optional; llm-d EPP only; presence enables required capture
    start_delay_seconds: 60 # after load-generator launch, not detected steady state
    cpu_duration_seconds: 30
    collect_heap: true
  queries:
    request_success_total: sum(rate(vllm:request_success_total[5m])) # no CLI override
```

`spec.execution.timeout` defaults to `3h`. BenchFlow uses Tekton implicitly.

Validate it:

```bash
bflow experiment validate experiments/smoke/qwen3-06b-llm-d-smoke.yaml
```

Resolve it into a concrete `RunPlan`:

```bash
bflow experiment resolve experiments/smoke/qwen3-06b-llm-d-smoke.yaml --format json
```

Render the execution manifest without submitting it:

```bash
bflow experiment render-pipelinerun experiments/smoke/qwen3-06b-llm-d-smoke.yaml
```

Submit it:

```bash
bflow experiment run experiments/smoke/qwen3-06b-llm-d-smoke.yaml
```

Follow it later:

```bash
bflow watch <execution-name> --namespace benchflow
```

Inspect logs:

```bash
bflow logs <execution-name>
bflow logs <execution-name> --step benchmark
bflow logs <execution-name> --step benchmark --all-containers
bflow logs <execution-name> --all
```

List running and finished experiments:

```bash
bflow experiment list
```

Cancel one:

```bash
bflow experiment cancel <execution-name>
```

Submit a cleanup-only run:

```bash
bflow experiment cleanup experiments/smoke/qwen3-06b-llm-d-smoke.yaml
```

## Direct CLI Experiments

Every single-scenario experiment has a CLI equivalent:

```bash
bflow experiment run \
  --name qwen3-06b \
  --model Qwen/Qwen3-0.6B \
  --deployment-profile llm-d-inference-scheduling \
  --benchmark-profile guidellm-smoke \
  --metrics-profile detailed \
  --namespace benchflow
```

With overrides:

```bash
bflow experiment run \
  --name qwen3-06b \
  --model Qwen/Qwen3-0.6B \
  --deployment-profile llm-d-inference-scheduling \
  --benchmark-profile guidellm-smoke \
  --metrics-profile detailed \
  --namespace benchflow \
  --runtime-image ghcr.io/acme/vllm:dev \
  --scheduler-image ghcr.io/acme/router:dev \
  --replicas 2 \
  --tp 4 \
  --env LOG_LEVEL=DEBUG \
  --runtime-cpu-request 16 \
  --runtime-cpu-limit 32 \
  --llmd-repo-ref v0.4.1
```

Model matrix:

```bash
bflow experiment run \
  --name model-matrix \
  --model Qwen/Qwen3-0.6B \
  --model meta-llama/Llama-3.1-8B \
  --deployment-profile llm-d-inference-scheduling \
  --benchmark-profile guidellm-smoke \
  --metrics-profile detailed
```

Direct CLI flags are best for one-off runs. Files are better for repeatability.

## RunPlan Workflow

`RunPlan` is the advanced interface when you want to inspect or edit the fully
resolved configuration before submitting it.

Generate one:

```bash
bflow experiment resolve experiments/smoke/qwen3-06b-llm-d-smoke.yaml --format json > runplan.json
```

Validate it:

```bash
bflow run-plan validate runplan.json
```

Render the execution manifest from it:

```bash
bflow run-plan render-pipelinerun runplan.json
```

Submit it:

```bash
bflow run-plan run runplan.json
```

Submit a cleanup-only run from it:

```bash
bflow run-plan cleanup runplan.json
```

This is the closest BenchFlow has to a `helm template` style workflow:

1. resolve an experiment
2. save the `RunPlan`
3. edit the JSON
4. run the edited plan

`run-plan` commands expect exactly one resolved `RunPlan`. If you resolve a
matrix experiment, the output is a JSON array of `RunPlan` objects, not a
single file suitable for `bflow run-plan run`.

## Matrix Experiments

An experiment can specify one or more values for each profile axis:

```yaml
apiVersion: benchflow.io/v1alpha1
kind: Experiment
metadata:
  name: qwen3-06b
spec:
  model:
    name: Qwen/Qwen3-0.6B
  deployment_profile:
    - llm-d-inference-scheduling
    - llm-d-precise-prefix-cache
  benchmark_profile:
    - guidellm-smoke
    - guidellm-concurrent-1k-1k
  metrics_profile: detailed
```

BenchFlow expands the cartesian product of those profile lists.

Current behavior:

- each combination becomes one normal child `RunPlan`
- list-valued `overrides.benchmark.concurrency` adds an AIPerf-only matrix axis
- each child `RunPlan` becomes one normal child execution
- `bflow experiment run` submits one supervisor execution
- `rhoai` and `llm-d` child executions are submitted together and Kueue can admit them in parallel
- each child benchmark still creates its own MLflow run
- if every child combination uses `llm-d` and keeps cleanup enabled, the
  supervisor sets up llm-d once and tears it down once at the end

Name-length note for `llm-d` with Istio:

- the llm-d guide derives the Gateway name as `infra-<release>-inference-gateway`
- Istio appends `-istio` when creating backing resources and uses that value as a Kubernetes label
- Kubernetes label values are limited to 63 characters
- keep llm-d experiment names short enough that `infra-<release>-inference-gateway-istio` is no more than 63 characters
- if the Gateway is present but the backing Istio Deployment or Service is missing, check for label-length validation errors in the Istio controller events

So this is safe to submit and walk away from:

```bash
bflow experiment run experiments/smoke/qwen3-06b-matrix-smoke.yaml
```

The shipped matrix smoke example intentionally produces two child runs.

### Rerunning failed or successful executions

BenchFlow can rerun a previous execution directly from its recorded `RunPlan`
without going back to the original experiment YAML.

Single execution:

```bash
bflow experiment run <execution-name> --status failed
```

Supported status selectors:

- `failed`
- `succeeded`
- `all`

Examples:

```bash
bflow experiment run qwen3-06b-abc123 --status failed
bflow experiment run qwen3-06b-abc123 --status all
```

For matrix executions, BenchFlow uses the matrix supervisor execution name and
reruns only the child executions that match the requested status:

```bash
bflow experiment run qwen3-06b-matrix-abc123 --status failed
```

Current limitation:

- matrix rerun-by-status only works for matrix runs created after BenchFlow
  started labeling child executions with their parent matrix execution
  identity
- older matrix runs do not have that linkage, so BenchFlow will fail
  explicitly instead of guessing which child executions belonged to the
  matrix
- `--status` only applies when the positional argument is an execution name;
  it must not be combined with an experiment file path

## Dynamic MLflow Defaults

If you do not set `spec.mlflow.experiment`, BenchFlow derives one automatically:

```text
{sanitized-model-name}-{benchmark-profile}
```

Example:

```text
qwen-qwen3-06b-guidellm-smoke
```

BenchFlow also sets default MLflow tags from the resolved run:

- `deployment_type`
- `deployment_profile`
- `benchmark_profile`
- `metrics_profile`
- if `MLFLOW_WORKSPACE` is set, BenchFlow scopes MLflow client calls to that workspace

If you do not set `spec.mlflow.version`, BenchFlow also derives a default
version label:

- `llm-d` uses `llm-d-<repo_ref>`
- `rhoai` tries the live `rhods-operator` subscription version and normalizes it
  to labels like `RHOAI-3.3` or `RHOAI-3.4-EA1`
- if that live RHOAI lookup fails, BenchFlow falls back to its pinned RHOAI
  series label
- `rhaiis` uses `RHAIIS-<runtime image tag>` when the deployment runtime image
  has an explicit tag

The benchmark runtime adds:

- `vllm_version`
- `guidellm_version`

If `accelerator` is not already present in MLflow tags, BenchFlow also tries to
derive it from the cluster by inspecting the nodes backing the serving pods and
normalizing labels like `nvidia.com/gpu.product` to values such as `H200`.

User-provided tags still override the defaults if you need to force a value.

## Runtime Commands

BenchFlow also exposes the lower-level runtime commands that the execution backends use inside
the control image. These are useful for debugging or local step-by-step work.

Download the model:

```bash
bflow model download --run-plan-file runplan.json --models-storage-path /path/to/models
```

Deploy:

```bash
bflow deploy llm-d --run-plan-file runplan.json
```

Set up llm-d explicitly:

```bash
bflow setup llm-d --run-plan-file runplan.json --state-path setup-state.json
```

Wait for readiness:

```bash
bflow wait endpoint --run-plan-file runplan.json
```

Run the benchmark:

```bash
bflow benchmark run --run-plan-file runplan.json --output-dir ./results
```

Collect artifacts:

```bash
bflow artifacts collect --run-plan-file runplan.json --execution-name <name> --artifacts-dir ./artifacts
```

Collect metrics:

```bash
bflow metrics collect \
  --run-plan-file runplan.json \
  --benchmark-start-time <iso8601> \
  --benchmark-end-time <iso8601> \
  --artifacts-dir ./artifacts
```

Upload to MLflow:

```bash
bflow mlflow upload \
  --run-plan-file runplan.json \
  --mlflow-run-id <run-id> \
  --benchmark-start-time <iso8601> \
  --benchmark-end-time <iso8601> \
  --artifacts-dir ./artifacts
```

Cleanup:

```bash
bflow undeploy llm-d --run-plan-file runplan.json
```

Tear down llm-d setup explicitly:

```bash
bflow teardown llm-d --run-plan-file runplan.json --state-path setup-state.json
```

## Maintainer Image Releases

Normal pushes to `main` keep producing temporary `latest` and `main-<sha>`
images. The image cleanup job prunes old automatic tags and should stay that
way.

Cut a full release from your laptop with:

```bash
scripts/release-image.sh          # bump minor (default)
scripts/release-image.sh patch
scripts/release-image.sh major
```

The script requires `git` and an authenticated `gh`. It reads the existing
release tags and the release commit straight from the remote, then:

1. creates the next annotated `vMAJOR.MINOR.PATCH` tag on `origin/main`
2. creates the matching GitHub release with auto-generated notes
3. makes sure the `build-images` workflow publishes the image and waits for it

Everything is created on the remote from the current tip of `origin/main`, so
the local branch, the worktree, and any staged or unstaged changes do not
matter and are never part of the release. The script warns when local `HEAD`
differs from `origin/main` or when there are uncommitted changes, so it is
clear what is being released. Push first if local commits belong in the
release.

The very first release is always `v0.1.0`, whatever bump is requested. Useful
options: `--yes` to skip the confirmation prompt, `--dry-run` to preview the
next tag, `--no-wait` to return before the image build finishes, and `--draft`
for a draft release.

The permanent image is published as:

```text
ghcr.io/<repository-owner>/benchflow:vMAJOR.MINOR.PATCH
```

Release images are never pruned: both cleanup jobs skip any package version
tagged `vMAJOR.MINOR.PATCH`, including when that version also carries an
automatic tag such as `main-<sha>` because the release commit produced an
identical image.

## Monitoring and Results

BenchFlow installs Grafana for live dashboards and uploads results to MLflow.

Today the live path is:

- benchmark outputs and reports go to MLflow
- collected metrics go to MLflow
- collected logs and manifests go to MLflow
- MLflow runs get a `grafana_url` tag for the live dashboard window

### Distributed tracing

Select the packaged `detailed-tracing` metrics profile to capture distributed
traces. For llm-d, pair it with a supported managed llm-d deployment profile:

```yaml
spec:
  deployment_profile: llm-d-optimized-baseline-scalability
  benchmark_profile: aiperf-smoke
  metrics_profile: detailed-tracing
```

RHOAI tracing deliberately has one supported path today: RHOAI 3.5,
`distributed-default`, and the packaged
`rhoai-distributed-default-tracing` deployment profile. That profile carries
the OpenShift AI 3.5 default `EndpointPickerConfig` explicitly so BenchFlow can
instrument both the EPP and model server:

```yaml
spec:
  deployment_profile: rhoai-distributed-default-tracing
  benchmark_profile: aiperf-smoke
  metrics_profile: detailed-tracing
```

See
`experiments/smoke/qwen3-06b-rhoai-distributed-default-tracing-smoke.yaml` for
the one-GPU smoke experiment. BenchFlow rejects tracing with every other RHOAI
deployment profile; ordinary RHOAI profiles remain tracing-off.

Tracing is profile-owned; there are no experiment or CLI overrides for OTLP
endpoints, exporters, sampler names, or service names. `standard` captures the
EPP and vLLM request spans, plus P/D routing-proxy spans when the selected
supported guide contains that sidecar. This instrumentation does not add a new
P/D deployment mode. `detailed` additionally passes
`--collect-detailed-traces=all` to vLLM. The supported components accept only the
`parentbased_traceidratio` sampler, so the public tuning surface is limited to
`sample_ratio`. Its schema default is `0.1`; the packaged smoke-oriented
`detailed-tracing` profile uses `1.0` to retain every trace.

When a resolved llm-d or supported RHOAI RunPlan enables tracing, platform setup idempotently
ensures one namespaced OpenTelemetry Collector and Jaeger instance on the
target cluster. Matrix children share that telemetry plane. Deployment
generates release-scoped service names so concurrently running children remain
distinguishable. Normal child cleanup leaves the shared plane in place; full
platform teardown removes it.

Artifact collection queries Jaeger for the benchmark window before deployment
cleanup and uploads these files through the normal MLflow artifact path:

```text
traces/traces.jsonl.gz
traces/trace-summary.json
traces/services.json
```

`traces.jsonl.gz` contains one normalized span per line. The summary records
the trace/span counts, services, sampling configuration, and whether collection
was successful. The packaged Jaeger instance is intentionally an ephemeral
run-time buffer; MLflow artifacts are the durable output.

The archive dashboard and Infinity datasource were intentionally removed. The
current supported Grafana path is the live Prometheus-backed dashboard only.

### EPP CPU and heap profiles

An llm-d metrics profile can opt into Go pprof capture from every EPP replica:

```yaml
spec:
  tracing:
    mode: standard
    sample_ratio: 1.0
  epp_pprof:
    start_delay_seconds: 60
    cpu_duration_seconds: 30
    collect_heap: true
```

The packaged `epp-tracing-full-pprof` profile provides this 100%-sampling
diagnostic shape together with 10-second EPP CPU, working-set, and throttling
queries. EPP CPU is derived from the process counter exposed by the EPP metrics
endpoint, which follows the EPP scrape cadence. CPU throttling remains a
container-runtime measurement and is reported as the ratio of throttled CFS
periods to total CFS periods over a five-minute rate window.

The presence of `epp_pprof` enables the EPP pprof handlers and makes a complete
capture a run requirement. Without it, BenchFlow explicitly disables pprof on
current llm-d router-chart deployments. BenchFlow keeps the endpoint internal
and grants the benchmark service account GET access only to
`/debug/pprof` and `/debug/pprof/*`.

Use this feature with a single fixed-load benchmark when the profile needs to
represent one known load point. BenchFlow deliberately does not inspect or
restrict the benchmark shape. In a multi-step sweep, the configured window may
land in the first load step or cross multiple steps. The delay is measured from
the load-generator invocation; it does not mean seconds of detected
steady-state traffic because BenchFlow has no traffic-start or steady-state
signal. Selecting an appropriate benchmark and delay remains the profile
author's responsibility.

After the delay, BenchFlow discovers the EPP Deployment's expected replica
count and captures all ready replicas concurrently so their CPU profiles cover
the same benchmark window. It records exact capture timestamps, pod identity,
container image identity, byte counts, tracing mode, and sampling ratio. Missing
pods, unready pods, empty responses, or any incomplete replica capture fail the
profiling requirement. Successfully captured files remain available even when
the requirement fails.

The normal artifact upload preserves the complete subtree in MLflow:

```text
benchmark/pprof/epp/capture-summary.json
benchmark/pprof/epp/<pod>/cpu.pprof
benchmark/pprof/epp/<pod>/heap.pprof
benchmark/pprof/epp/<pod>/capture.json
```

CPU profiling introduces overhead. Keep pprof disabled in the primary
performance comparison and use an additional, equivalently configured
diagnostic run for attribution. A heap profile measures the Go heap, not total
RSS or working-set memory. Metrics profiles used for performance analysis must
still query EPP CPU usage and working-set/RSS memory and should also query CPU
throttling. Those Prometheus series are independent of pprof capture.

## Standalone Results

A bundle is a directory of saved evidence. `bundle.json` records the tool, paths to the files and any known run metadata. A collected BenchFlow directory with a recognizable benchmark or metrics archive can be used directly. To inspect what BenchFlow recognizes, run `bflow bundle validate ./run`.

Use `bundle init` for raw output produced outside BenchFlow. Give it a new or empty destination. For a GuideLLM load sweep with separate files, give it the directory containing the files. AIPerf and AgentX accept a summary file or a directory containing `profile_export_aiperf.json`. Passing the directory also keeps request records, logs and other tool output.

```bash
bflow bundle init ./saved-guidellm --tool guidellm --version-label baseline -o ./baseline
bflow bundle init ./saved-aiperf --tool aiperf --model Qwen/Qwen3-0.6B -o ./replay
bflow report run ./baseline -o ./baseline.html
bflow report run ./replay
```

The single-run report plots the available measurements. Hardware metadata is optional. Supply `--gpu-count`, or both `--tp` and `--replicas`, at import time for per-GPU plots. A failed or cancelled bundle can carry partial measurements, its outcome and an error summary. The default HTML destination is `reports/run.html` inside the bundle.

Compare runs from the same benchmark tool and workload. GuideLLM, AIPerf and AgentX comparisons use the measured metric values at their recorded steps. Forge reads local artifact trees and accepts `--forge-workload` when you need to select a workload. Inference Perf results can be transferred and their collected Prometheus metrics plotted. Dedicated benchmark plots for Inference Perf are still pending.

```bash
bflow report compare ./baseline ./candidate -o ./comparison.html
bflow report metrics ./baseline ./candidate -o ./prometheus.html
```

`report metrics` reads the saved `metrics/metrics_summary.json` and `metrics/raw/` from each directory. It can also be used with a single directory. It uses the recorded measurement window to align comparisons when each run has a start time.

Set `MLFLOW_TRACKING_URI` or pass `--tracking-uri` to transfer a bundle. Publishing prints the run ID. It creates a local `publish.json` receipt before contacting MLflow. If a transfer is interrupted, rerun the same command against the same directory and experiment. The receipt allows publication to resume in the original MLflow run. The source files stay in the directory.

```bash
run_id=$(bflow mlflow publish ./baseline --experiment inference-benchmarks)
bflow mlflow download "$run_id" -o ./recovered
bflow bundle validate ./recovered
bflow report run ./recovered
```

Download also accepts historical BenchFlow MLflow run IDs. It restores the available artifacts and writes the tracked metric values, steps and timestamps to `metadata/mlflow-metrics.json` when present. The destination must be new or empty.

## Local Metrics Viewer

Use `bflow metrics serve` to inspect the stored Prometheus metrics for one
MLflow run locally in a Plotly-based dashboard that mirrors the live Grafana
layout closely enough for interactive analysis. Add `--output-file` when you
want a static HTML file instead of a local HTTP server.

BenchFlow:

- downloads the run's `metrics/` artifact tree from MLflow
- caches downloaded run metrics under `/tmp/benchflow-metrics-viewer`
- reuses the stored Prometheus query results instead of querying Prometheus again
- renders a local single-run dashboard with interactive legends and zoom
- serves it on `http://127.0.0.1:8765/`

Minimal usage:

```bash
export MLFLOW_TRACKING_URI=https://mlflow.example.com
export MLFLOW_TRACKING_USERNAME=my-user
export MLFLOW_TRACKING_PASSWORD=my-password
export MLFLOW_TRACKING_INSECURE_TLS=true

bflow metrics serve --mlflow-run-id 3f0c1f...
```

Write a static HTML report instead of serving it:

```bash
bflow metrics serve \
  --mlflow-run-id 3f0c1f... \
  --output-file ./reports/metrics.html
```

Compare multiple runs:

```bash
bflow metrics serve \
  --mlflow-run-id 3f0c1f... \
  --mlflow-run-id 91ab22... \
  --mlflow-run-id c72de9...
```

In compare mode, BenchFlow aligns the traces on relative benchmark time instead
of wall-clock time so separate executions can be overlaid meaningfully.

Notes:

- the port is intentionally fixed to `8765`
- `--output-file` writes the same self-contained dashboard HTML and exits
- press `Ctrl-C` to stop the local server
- repeat `--mlflow-run-id` to compare multiple runs in one viewer
- cached runs are reused from `/tmp/benchflow-metrics-viewer`
- the run must already contain BenchFlow `metrics/` artifacts in MLflow

## Benchmark Reports

For local bundles, start with the [standalone results commands](#standalone-results). The existing plotting interfaces also accept inputs used by older workflows and MLflow-backed comparisons.

- `bflow benchmark plot run`
- `bflow benchmark plot comparison`

`bflow benchmark report` still exists as a compatibility alias for
`bflow benchmark plot comparison`.

### Post-Run Reports

Use `bflow benchmark plot run` when you already have a collected BenchFlow
artifact directory and want the richer single-run HTML report.

```bash
bflow benchmark plot run \
  --artifacts-dir ./artifacts
```

Write the report under a specific directory:

```bash
bflow benchmark plot run \
  --artifacts-dir ./artifacts \
  --output-dir ./reports
```

Write the report to an exact file path:

```bash
bflow benchmark plot run \
  --artifacts-dir ./artifacts \
  --output-file ./reports/full-run.html
```

Control the diagnostics grid density:

```bash
bflow benchmark plot run \
  --artifacts-dir ./artifacts \
  --columns 2
```

This command expects a collected artifact tree with benchmark outputs and
metrics. The report derives total accelerator count from `tp * replicas` in the
collected `metadata.json`. In the normal BenchFlow workflow the same post-run
report is generated automatically after collection, before artifacts are
uploaded to MLflow.

### Comparison Reports

Use `bflow benchmark plot comparison` to generate the comparison report from
existing MLflow runs, local Forge artifact trees, or benchmark JSON inputs.

You can either pass `--mlflow-tracking-uri` explicitly or let BenchFlow and the
MLflow client read the standard environment variables:

```bash
export MLFLOW_TRACKING_URI=https://mlflow.example.com
export MLFLOW_TRACKING_USERNAME=my-user
export MLFLOW_TRACKING_PASSWORD=my-password
export MLFLOW_TRACKING_INSECURE_TLS=true
export MLFLOW_WORKSPACE=team-a
```

Use `MLFLOW_WORKSPACE` only when the target MLflow server has workspaces enabled.
Older servers such as MLflow 2.18 still work with BenchFlow as long as you do
not set `MLFLOW_WORKSPACE`. If you do set `MLFLOW_WORKSPACE`, BenchFlow checks
`/api/3.0/mlflow/server-info` first and fails explicitly when the server does
not advertise workspace support.

For cluster-run BenchFlow executions, you can also provide `MLFLOW_WORKSPACE`
through the `mlflow-ui-auth` secret via the `workspace` key instead of setting
it ad hoc in the task environment.

With those environment variables set, you can omit `--mlflow-tracking-uri`:

```bash
bflow benchmark plot comparison \
  --mlflow-run-ids 3f0c1f...,91ab22...,c72de9...
```

Minimal MLflow comparison:

```bash
bflow benchmark plot comparison \
  --mlflow-run-ids 3f0c1f...,91ab22...,c72de9... \
  --mlflow-tracking-uri https://mlflow.example.com
```

For MLflow-backed Forge runs, the composed version is the run's base version
plus the captured Forge deployment profile. If the MLflow run has a non-empty
`benchflow_tag`, BenchFlow appends it as a final suffix. For example, base
version `v0.5.0`, deployment profile `precise-prefix-cache`, and
`benchflow_tag=rc2` produce `v0.5.0-precise-prefix-cache-rc2`. Use this optional
tag to distinguish runs whose ordinary version parameters are otherwise
identical. Local Forge artifact trees do not have MLflow tags and are unchanged.

Forge artifacts can also be read locally when an MLflow artifact download is
unavailable or unreliable. Pass a directory containing one or more downloaded
Forge run artifact directories. Each run directory name becomes the base version
in the report, so name them accordingly before generating the report:

```text
./forge-runs/
  llm-d-main-e09c88e/
    01__test/...
  llm-d-main-6afd09c/
    01__test/...
```

```bash
bflow benchmark plot comparison \
  --local-runs-dir ./forge-runs \
  --forge-workload concurrent-1k-1k \
  --versions RHOAI-3.4,llm-d-main-e09c88e,llm-d-main-6afd09c \
  --output-file forge-report.html
```

`--local-runs-dir` can be repeated and can be combined with
`--mlflow-run-ids`. Local Forge artifacts provide the workload, deployment,
accelerator, and GuideLLM results; MLflow run parameters are not copied into the
artifact tree, which is why the directory name supplies the base version. If the
directory is named after an MLflow run ID instead, select that prefix with
`--versions` and use `--version-override` to give the resulting composed version
its desired report label.

This path:

- fetches the referenced MLflow runs
- downloads their benchmark artifacts
- validates that the runs can be compared together
- generates one HTML comparison report
- prints the final report path to stdout

Filter to a subset of versions:

```bash
bflow benchmark plot comparison \
  --mlflow-run-ids 3f0c1f...,91ab22...,c72de9... \
  --mlflow-tracking-uri https://mlflow.example.com \
  --versions llm-d-v0.4.0,RHOAI-3.3
```

`--versions` filters the compared runs by base version labels. This is useful
when the same MLflow experiment contains multiple product versions and you only
want a specific subset in the final report.

AIPerf comparison headers read model and dataset identity from either the legacy
or current AIPerf summary schema, then fall back to MLflow metadata. BenchFlow
logs tensor parallelism as `tp` and pipeline parallelism as `pp`; reports also
accept `tp`, `tensor_parallelism`, `pp`, and `pipeline_parallelism` tags for
older runs that do not contain those parameters.

Rename versions in the report:

```bash
bflow benchmark plot comparison \
  --mlflow-run-ids 3f0c1f...,91ab22...,c72de9... \
  --mlflow-tracking-uri https://mlflow.example.com \
  --version-override llm-d-v0.4.0=llm-d-0.4 \
  --version-override RHOAI-3.3=rhoai-33
```

`--version-override` is applied after the runs are fetched and filtered. Repeat
it to rename multiple version labels in the generated charts.

Include extra CSV data in the same report:

```bash
bflow benchmark plot comparison \
  --mlflow-run-ids 3f0c1f...,91ab22... \
  --mlflow-tracking-uri https://mlflow.example.com \
  --additional-csv ./local-baseline.csv \
  --additional-csv ./historical.csv
```

BenchFlow merges the MLflow runs with the additional CSV inputs and generates a
single combined comparison report.

Insert archived Prometheus metrics into the comparison figure:

```bash
bflow benchmark plot comparison \
  --mlflow-run-ids 3f0c1f...,91ab22... \
  --mlflow-tracking-uri https://mlflow.example.com \
  --metrics-yaml profiles/report-metrics/cpu-kv-offload.yaml
```

`--metrics-yaml` is report-only. Each YAML metric provides a PromQL `query`
that must match one query already collected by the run's metrics profile and
stored in `metrics/resolved_queries.json`. BenchFlow then plots the archived
series from `metrics/raw/*.json` as full-width rows in the main comparison
figure. It does not query Prometheus live, so new queries cannot be invented
after the run.

If a metric is useful but not emitted by every runtime image, a report entry may
define `fallback_metric` and `fallback_series`. BenchFlow uses the fallback only
when the primary archived metric is missing or empty.

Report metric entries may define optional `reference_lines` to draw static
horizontal guide lines in the metric's displayed units. This is intended for
known external limits such as PCIe link bandwidth; no packaged profile enables
reference lines by default.

```yaml
metrics:
  - title: GPU PCIe receive throughput
    metric: gpu_pcie_rx_bytes_per_second_by_pod
    yaxis: GB/s
    reference_lines:
      - y: 63.0
        label: PCIe Gen5 x16 theoretical
        dash: dash
```

Write the report under a specific directory:

```bash
bflow benchmark plot comparison \
  --mlflow-run-ids 3f0c1f...,91ab22... \
  --mlflow-tracking-uri https://mlflow.example.com \
  --output-dir ./reports
```

Write the report to an exact file path:

```bash
bflow benchmark plot comparison \
  --mlflow-run-ids 3f0c1f...,91ab22... \
  --mlflow-tracking-uri https://mlflow.example.com \
  --output-file ./reports/rhoai-vs-llmd.html
```

Useful notes:

- `--mlflow-run-ids` is the key input for MLflow-backed comparison reports; Forge comparisons can instead use `--local-runs-dir`
- `--mlflow-tracking-uri` should point to the MLflow server that owns those run IDs
- if `--mlflow-tracking-uri` is omitted, BenchFlow falls back to `MLFLOW_TRACKING_URI`
- MLflow authentication can come from `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`
- set `MLFLOW_TRACKING_INSECURE_TLS=true` when you need MLflow access without TLS verification
- `--versions` narrows the compared version set
- `--version-override` renames version labels in the final report
- `--additional-csv` lets you mix MLflow runs with local CSV inputs
- `--metrics-yaml` inserts archived Prometheus metric rows when the runs include metrics artifacts
- `--output-file` overrides `--output-dir` when both are set
- the command prints the resulting HTML report path when it succeeds

Typical workflow:

```bash
bflow benchmark plot comparison \
  --mlflow-run-ids RUN_ID_1,RUN_ID_2,RUN_ID_3 \
  --mlflow-tracking-uri https://mlflow.example.com \
  --versions llm-d-v0.4.0,RHOAI-3.3 \
  --version-override llm-d-v0.4.0=llm-d-0.4 \
  --output-dir ./reports
```

## RHOAI Profiling

BenchFlow includes a narrow RHOAI-only worker profiling path inspired by:

- `mnmehta/vllm-profiler`: https://github.com/mnmehta/vllm-profiler

BenchFlow does not install that repository directly. Instead, it injects a
small BenchFlow-owned `sitecustomize.py` payload into the RHOAI runtime worker
pod and hooks `vllm.v1.worker.gpu_worker.Worker.execute_model`.

Enable it in the `Experiment`:

```yaml
spec:
  execution:
    profiling:
      enabled: true
      call_ranges: "100-150"
```

`call_ranges` are per-process `Worker.execute_model` invocation windows, not
wall-clock windows and not GuideLLM concurrency phases. BenchFlow starts
profiling when a worker process reaches the beginning of a configured range and
exports results after that process completes the final call in the range.

For profiling repeated traffic bursts without restarting the runtime pods, keep
the same `call_ranges` field but set it to a single capture length and provide
`idle_seconds`:

```yaml
spec:
  execution:
    profiling:
      enabled: true
      call_ranges: "100"
      idle_seconds: 20
```

With `idle_seconds` set, BenchFlow starts a capture on the first
`Worker.execute_model` call after an idle gap of at least that many seconds,
exports after the configured number of calls, then waits for the next idle gap.
The existing `start-end` range behavior is unchanged when `idle_seconds` is not
set.

BenchFlow fixes the rest of the profiler contract intentionally:

- activities are always `CPU,CUDA`
- Chrome trace export is always enabled
- a text summary table is also exported for each captured range
- artifacts are written under `/tmp/benchflow-profiler` inside the worker pod
- collected profiler artifacts are uploaded with the rest of the execution
  artifacts under `profiling/`
- every RHOAI worker pod receives the same profiler injection when profiling is
  enabled

This path works best when you run a benchmark with a single intended
concurrency. If you want to inspect a specific concurrency, create or reuse a
benchmark profile that runs only that concurrency and then use `call_ranges` to
capture a steady-state window within that run.

Current limitations:

- RHOAI only
- runtime worker profiling only; scheduler/EPP pods are not profiled
- all worker pods are profiled with the same call windows; BenchFlow does not
  currently let you target only one replica
- call windows apply independently in each worker process, including multi-rank
  worker pods
- range selection is based on local `execute_model` call counts, not time,
  benchmark stage, or global request ordering
- no compare or merge workflow for multiple trace captures yet

If profiling is enabled on a non-RHOAI deployment, BenchFlow fails fast during
RunPlan resolution.

## Current Assumptions

BenchFlow currently assumes:

- OpenShift
- cluster monitoring is available
- MLflow is reachable
- MLflow artifacts are backed by S3
- a suitable storage class exists for the BenchFlow PVCs
- `llm-d`, `rhoai`, and RHAIIS `raw-vllm` are the implemented execution paths

It does not currently implement:

- public cluster-stored custom profiles
- public RunPlan matrix submission from a JSON array

## Troubleshooting

Check the resolved plan first:

```bash
bflow experiment resolve my-experiment.yaml --format json
```

Render the execution manifest before submitting:

```bash
bflow experiment render-pipelinerun my-experiment.yaml
```

Or, for a resolved plan:

```bash
bflow run-plan render-pipelinerun runplan.json
```

If a run is already in the cluster:

```bash
bflow experiment list
bflow watch <execution-name> --namespace benchflow
```

If you need to stop it:

```bash
bflow experiment cancel <execution-name>
```
