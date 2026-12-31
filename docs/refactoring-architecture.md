# BenchFlow Refactoring Architecture

> Implemented on `refactor/modular-pipeline`. The [delivery record](#implemented-on-the-refactor-branch) summarizes local qualification and identifies the checks that need a real cluster.
> **Where:** all refactoring work happens on a dedicated branch in its own git worktree. Breaking CLI changes are allowed.

This version replaces the earlier draft and its appended architecture review. Where the two disagreed, the review's position was kept; its evidence and acceptance checks are carried into [the delivery plan](#13-delivery-plan) and [Appendix A](#appendix-a-compatibility-baseline).

**Revision notes, 2026-12-04**

- **MLflow publication** uses a recoverable identity and the evidence in the bundle. The finalizer owns publication for pipeline runs.
- **Reservations** keep platform teardown exclusive across a CLI disconnect and pass to deployments that keep serving, including after cancellation.
- **Deployments:** a deployment reference works from a fresh shell and survives a failed apply.
- **Executor selection** accounts for the caller's network access and the target volumes mounted for each step.
- **Bundles and profiles:** failed benchmarks record their outcome; `extends:` can remove inherited keys.
- **llm-d:** the v0.9.0 cutoff is justified and its impact counted.
- **Delivery:** the working-tree cleanup is off the critical path.

---

## 1. Goals

1. **Every operational step should be callable through `bflow` with its smallest real inputs.** An operator with an inference URL can check what it serves. An operator with saved results can plot them locally or publish them to a chosen MLflow store. Someone managing a platform or release supplies the target and the configuration that action uses.
2. **Keep the core model.** Profiles compose into an Experiment, which resolves into an immutable RunPlan, which runs as a Tekton PipelineRun. Kueue admission, setup-key wave locking, release-scoped resources, whole-node placement and remote target clusters all stay.
3. **Separate concerns, with abstractions only where implementations actually vary.**
4. **A thinner CLI**, with unused and duplicate commands removed.
5. **One cluster model.** Single-cluster and management-plus-target setups become combinations of the same bootstrap roles. Namespaces are configurable, and several workload namespaces can share one control plane.

**Not in scope:** replacing Tekton; rewriting the report and plot code (only its inputs change); new experiment features; plugin entry points.

---

## 2. Decisions

| Topic | Decision |
|---|---|
| Core model | Profiles → Experiment → RunPlan → Tekton stays the blessed path. |
| MLflow | Written once, at the end, by the pipeline's finalizer. Benchmark runners write files only. `bflow mlflow publish` saves a publication ID before its first request and tags the run with it, so a retry finds the same run even after a lost response. No live metrics during a benchmark. |
| Standalone deploy and platform commands | On a target that Kueue manages, they take a Kueue reservation. `deploy apply` holds it until `deploy delete`. `platform setup` holds it until it finishes. `platform teardown` is exclusive: it waits for every user of the target to finish and blocks new admissions until it's done. A pipeline run that leaves its model serving (`stages.cleanup: false`) hands its reservation to the deployment. Targets not registered with Kueue run unmanaged. |
| llm-d support | Only the router-chart recipe layout, minimum version v0.9.0. This is a deliberate cutoff: v0.8.0 also ships the router recipe, but its precise-prefix guide needs a dedicated render deployment, while v0.9.0 renders on the vLLM model pods by default. |
| Tekton steps | Tasks call the same public `bflow` commands a user runs. Only orchestration glue lives in a hidden `bflow internal` group. |
| Standalone inputs | The RunPlan composes operations for Tekton. Design each operation to accept the model, profile, endpoint, deployment reference or local files it actually consumes. Its caller supplies service access for the services the operation contacts. |
| Run results | Today's local results layout becomes run bundle layout v1. No directory reshuffle. |
| Abstractions | A base class only where two or more implementations exist. |
| Overrides | The `spec.overrides` schema stays as it is. `--set` replaces the bespoke override flags and edits exactly the documented Experiment fields. |
| Profiles | Remain the unit of reuse. Add single-parent `extends:`. Ship built-in profiles inside the package. |
| Branching | One dedicated worktree, created from a commit that reproduces the compatibility baseline. Merge `main` into it regularly. |

---

## 3. Couplings identified before implementation

These observations describe BenchFlow before the refactor. The source links in this section point to that revision.

1. **Remote targets work by having the CLI re-run itself.** A Tekton step runs `bflow benchmark run`. On a remote target, that command starts a Job on the target which runs `bflow benchmark run` again with the target removed. The same pattern repeats for artifacts, metrics and model download: 8 `target_cluster.enabled()` branches across 6 files. [Example](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/toolbox/benchmark.py#L149)
2. **Results are fetched lazily.** On remote targets, collected files stay on the target's results volume. `upload_to_mlflow` fetches them, generates reports, publishes and then empties the local directory. [Upload lifecycle](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/mlflow_upload.py#L708)
3. **MLflow is built into the benchmark runners.** There are separate `run_benchmark_with_mlflow` and `run_benchmark_without_mlflow` paths, with about 130 MLflow references across `runtime.py` and `aiperf.py`. [Runner](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/benchmark/runtime.py#L1385)
4. **The MLflow artifact tree differs from the local layout.** Upload re-roots benchmark files by type into `results/`, `logs/`, `reports/` and `benchmark/`. [Re-rooting](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/mlflow_upload.py#L441)
5. **State is passed implicitly:**
   - environment variables: `EXECUTION_NAME`, `BENCHFLOW_TARGET_KUBECONFIG_WORKSPACE`, `BENCHFLOW_REMOTE_IMAGE`
   - marker files: `.benchflow-artifacts-ready`, `remote-target-artifacts.json`, `.mlflow-run-id`
   - `use_kubeconfig`, which changes `KUBECONFIG` for the whole process ([source](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/cluster.py#L128))
6. **One namespace field decides six locations.** `plan.deployment.namespace` is used for:
   - the PipelineRun
   - the Kueue LocalQueue and Workload
   - the submission ConfigMap
   - the platform-state record and setup lock ([lock](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/platform_state.py#L220))
   - the whole-node leases ([leases](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/node_exclusive.py#L165))
   - the workload on the target

   PVC, ServiceAccount and Secret names are also hardcoded ([PVC](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/orchestration/tekton.py#L140)). The controller watches a single namespace.
7. **Reservations follow PipelineRuns only.** The controller releases a reservation when its PipelineRun finishes, or when both the PipelineRun and its submission ConfigMap are gone. It derives the active setup key only from admitted reservations. A deployment without a reservation is invisible to setup-key ordering. [Release](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/kueue.py#L1301) · [Active key](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/kueue.py#L1356)
8. **The matrix supervisor bypasses admission.** It runs platform setup before its children are admitted. [Supervisor](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/orchestration/service.py#L474)
9. **llm-d deploys can't be previewed.** `deploy_llmd` clones the guide, edits files in place and runs `helm install` in one function. RHOAI and vLLM already have renderers. [deploy_llmd](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/deploy/llmd.py#L2865)
10. **Deployment `options` is an untyped dict.** About 16 keys, including `lmcache`, `storage_offloading`, `distributed`, `mooncake_store`, `epp_config` and `startup_probe`. [DeploymentProfileSpec](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/models.py)
11. **Platform branching is scattered.** There are 31 `platform ==` / `platform in` branches across 10 files.
12. **The installed package can't find its profiles.** `profiles/` and `tekton/` live at the repo root and are found by searching upward for `pyproject.toml`. [Discovery](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/cluster.py#L86)
13. **The CLI has two layers and 21 top-level groups.** Click commands are converted to `argparse.Namespace` ([adapter](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/commands/shared.py#L57)). Each experiment command carries 34 options ([options](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/commands/shared.py#L538)). The Tekton tasks mix `bflow task …`, public commands, and inline shell that coordinates through marker files.
14. **A pipeline binding is broken.** `benchflow-e2e` passes `ENABLED` to `wait-for-endpoint` but not to `verify-completions-endpoint`, so `execution.verify_completions: false` is ignored. [Binding](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/tekton/pipelines/e2e.yaml#L141) · [Task](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/tekton/tasks/common/verify-completions-endpoint.yaml#L19)
15. **The run report needs more than benchmark output.** It requires a `metrics/` directory and integer `replicas` and `tp` in `metadata.json` before it draws any benchmark plot. [Inputs](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/benchmark/run_report.py#L124) · [Metadata](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/benchmark/run_report.py#L545)
16. **Profiles are duplicated.** There are 241 profiles. Many differ by one value: `rhoai-cpu-kv-offload-{32,64,96,160,256,512}g`, and 38 seed variants (`-s42`, `-s123`, `-s456`).
17. **Scripts drive the CLI as an API.** Repo-root launchers run matrices serially by polling `bflow experiment list --format json`.

---

## 4. Package layout

| Location under `src/benchflow/` | Responsibility |
|---|---|
| `contracts/` | Portable Experiments, profiles, RunPlans, bundle manifests and deployment references |
| `config/`, `loaders.py`, `plans.py`, `matrix.py` | Catalogs, inheritance, selection, overrides and resolution |
| `kube/`, `remote_jobs.py` | Kubernetes contexts, namespace configuration, executors, target Jobs and evidence recovery |
| `platforms/`, `renderers/`, `deployment_lifecycle.py` | Serving platforms, manifests, deployment ownership, readiness and reservation handoff |
| `features/`, `captures/` | Shared services, pod configuration, benchmark-window capture and artifact collection |
| `benchmarks/`, `benchmark/` | Runner and reader interfaces, tool adapters and benchmark runtime |
| `bundle/`, `mlflow/`, `reporting/` | File bundles, tracking-store transfers, metrics, comparisons and HTML reports |
| `toolbox/` | Operational actions shared by standalone and pipeline callers |
| `bootstrap_roles.py`, `kueue.py`, `platform_state.py`, `node_exclusive.py` | Installation roles, admission and shared target state |
| `orchestration/` | PipelineRun rendering, submission, cancellation, matrix supervision and finalization |
| `cli.py`, `commands/` | Click entry point and thin command adapters |
| `assets/` | Installed profiles, Tekton definitions, bootstrap resources, images and skill |

**Import rules**, enforced by a test:

- `contracts/` imports nothing else from BenchFlow.
- `reporting/`, `bundle/` and benchmark readers import neither `kube/` nor `mlflow/`.
- `mlflow/` depends on `bundle/` and the MLflow client. Collection supplies any cluster metadata used during publication.
- `platforms/`, `features/`, `benchmarks/` and `captures/` never import `orchestration/` or `cli/`.
- Nothing imports `cli/`.

---

## 5. Interfaces

The interface sketches below describe responsibilities. The [extension guide](site/guides/extending.rst) points to the implemented interfaces. MLflow and Tekton each have one implementation.

### 5.1 `Platform`

Implementations: `llm-d`, `rhoai`, `vllm`. Replaces the platform branches in `toolbox/platform.py`, `renderers/deployment.py`, `artifacts.py`, `gpu_resources.py` and others.

```python
class Platform(ABC):
    name: str
    def setup_key(self, plan) -> str: ...
    def setup(self, plan, kube, state) -> SetupState: ...       # idempotent
    def teardown(self, plan, kube, state) -> None: ...
    def render(self, plan, patches: list[PodPatch], out: Path) -> RenderedDeployment: ...  # no cluster changes
    def apply(self, plan, kube, rendered) -> DeploymentRef: ...  # Kubernetes API only
    def wait_ready(self, plan, kube, ref) -> None: ...          # Kubernetes API only: pods, CRD status, gateway
    def endpoint(self, plan, kube, ref) -> Endpoint: ...        # resolves the URL; does not connect to it
    def delete(self, plan, kube, ref) -> None: ...
    def collect(self, plan, kube, ref, bundle) -> None: ...      # platform-specific logs and state
```

**API work and network probes are kept apart:**

- `apply` and `wait_ready` talk only to the Kubernetes API.
- Probing the endpoint (`/v1/models`, then a test completion) needs the cluster network, especially with `endpoint_scope: internal`. So `deploy wait` runs the probe through the executor ([5.4](#54-executor)).
- Nothing in `apply` assumes the caller can reach a Service on the target.

`render` produces everything `apply` needs and writes it to the bundle. For llm-d, render uses the selected guide, patches its values and overlays, and runs Helm and Kustomize. Apply verifies the preview digest and submits the recorded manifests.

### 5.2 Features

LMCache, tracing, storage offloading, Mooncake, host paths, Nsight and EPP pprof don't share one lifecycle. Instead of one base class with mostly empty methods, each feature owns a typed config section and implements only the small protocols it needs:

| Protocol | Purpose | Examples |
|---|---|---|
| `SharedService` | contributes to the setup key; `ensure`/`remove` a target-wide service during platform setup and teardown | tracing plane, LMCache |
| `PodPatch` | platform-neutral runtime pod changes (volumes, mounts, env, args, ports, resources), translated by each platform's `render` | host paths, shared memory, storage offloading, Nsight, LMCache client |
| `CaptureSession` | `start()`/`finish()` around the benchmark window | Nsight, EPP pprof, serving diagnostics, LMCache readback |
| `ArtifactCollector` | adds files to the bundle during collection | traces, storage-offload directory sizes, CephFS diagnostics, runtime artifact directories |

The pipeline iterates over the features enabled for a plan, phase by phase. Each `spec.options` key becomes a typed field owned by a feature or platform, and unknown keys are rejected.

### 5.3 `BenchmarkRunner` and `ResultReader`

Execution and reading have separate interfaces. Forge imports existing results, and Inference Perf reads lifecycle measurements from its native summary.

`bflow benchmark check --target-url URL` lists the advertised model IDs with a single endpoint as input. Adding `--model MODEL` checks that the server can generate a small text completion for that ID. A measured workload adds a benchmark profile and a writable bundle directory. Endpoint-only execution and a pipeline RunPlan feed the same tool runner. The load generator and any processor or tokenizer it uses are runtime dependencies of measurement. A report reads recorded files. Publication starts when the operator chooses a tracking store or the pipeline finalizes its run.

```python
class BenchmarkRunner(ABC):
    tool: str
    def validate(self, plan) -> None: ...
    def run(self, plan, endpoint, bundle, on_load_start: Callable) -> BenchmarkOutcome: ...  # files only, no MLflow

class ResultReader(ABC):
    tool: str
    def detect(self, bundle) -> bool: ...
    def read(self, bundle) -> BenchmarkResults: ...
```

Runners: GuideLLM, AIPerf (AgentX shares it), Inference Perf. Readers: GuideLLM, AIPerf/AgentX, Inference Perf, Forge.

### 5.4 `Executor`

Decides where a command that must run next to the model actually runs. This removes the `target_cluster.enabled()` branches and the self-re-running pattern.

- `LocalExecutor` runs in the caller's process, on a laptop or in a pod.
- `TargetJobExecutor` runs the same `bflow` command as a Kubernetes Job in the deployment namespace and copies the resulting evidence into the bundle. Downloaded model weights stay on the target's models PVC.

BenchFlow selects an executor for each step from the resolved target, the caller's network access and the volumes the step needs.

- Run locally when the caller has the network access the step needs and each required volume is already mounted. A laptop can benchmark an external `target.base_url` and write to a local bundle.
- Otherwise run a target Job. This covers a laptop probing an internal Service and a Tekton pod downloading weights to a models PVC in another namespace on the same cluster. Kubernetes resolves the claim in the namespace of the pod that mounts it. [Kubernetes volume claims](https://kubernetes.io/docs/concepts/storage/persistent-volumes/#claims-as-volumes)

Kubeconfig and namespace travel in an explicit `KubeContext`; nothing changes process-wide environment variables.

**Results volume:** target Jobs write to a results PVC in the deployment namespace on the target. The claim outlives the Job pod. The executor records the Job identity before submission so finalization can recover partial evidence. [Target executor](../src/benchflow/kube/executors.py)

### 5.5 Bootstrap components

Each role from [section 9](#9-namespaces-and-cluster-roles) is a list of components with `ensure(ctx)` and `status(ctx)`. This replaces the `Installer` object and the `bootstrap_*.py` helpers that take `installer: Any`.

---

## 6. Run bundle

The run bundle is the on-disk contract between producers (pipeline steps, standalone commands, external tools) and consumers (reports, MLflow publish).

**Layout v1 is today's local layout**, written down as it is. Slice 1 captures the exact tree from the current collectors and the benchmark runtime.

```text
<bundle>/
  bundle.json            new: manifest (see below)
  metadata.json          current run metadata; superseded by bundle.json, still read for old runs
  metadata/run-plan.json resolved RunPlan, when BenchFlow produced the run
  deployment-ref.json    new: written by deploy apply
  publish.json           new: publication ID, MLflow run ID, published status, per-file upload state
  benchmark/             tool output, replay/, pprof/, diagnostics/, profiling/
  metrics/               metrics_summary.json, resolved_queries.json, archive_index.json, raw/, prometheus/, lmcache/
  traces/
  logs/                  pipeline/, model/, gaie/, infra/, pod-describes/, storage-offloading/, cephfs/
  manifests/  rendered-manifests/  platform-state/  profiling/  runtime-artifacts/
  reports/               generated HTML reports
```

`bundle.json` requires `schema_version`, `producer`, `tool` and paths to the evidence present. Optional fields are model, version label, accelerator, GPU count, replicas, tensor parallelism, measurement window, Grafana dashboard metadata, outcome, tags and params.

**Outcome:** every step that produces results records its result in `bundle.json` before it exits. A failed `benchmark run` writes `outcome: failed`, an error summary and the start and end timestamps it reached, then exits non-zero. Publish can then set the right MLflow status from the bundle alone.

**Readers accept partial bundles:**

- raw GuideLLM output alone yields the benchmark plots
- per-GPU plots appear only when the GPU count is known
- metrics plots appear only when `metrics/` exists
- failed runs with partial evidence still produce a report

**External tools:** `bflow bundle init <raw-output> --tool guidellm -o <dir>` wraps output from a tool run outside BenchFlow into a valid bundle. Optional metadata comes from flags.

**MLflow mapping:** `mlflow publish` keeps writing today's MLflow artifact tree, so historical runs and new runs share one format. `mlflow download` maps that tree back into layout v1. Both directions are tested.

---

## 7. MLflow publish and download

**`bflow mlflow publish <bundle>`:**

1. **Before any MLflow request,** it writes a new publication ID (a UUID) and the target MLflow experiment to `publish.json`.
2. **It finds or creates the run:**
   - if `publish.json` already has a run ID, it resumes that run;
   - otherwise it searches the experiment for a run tagged `benchflow.publication_id=<id>` and adopts it;
   - only if neither exists does it create the run, with that tag and with start and end times from the bundle, and then record the run ID.

   This closes the window where MLflow creates the run but the client crashes or loses the response before saving the ID.
3. **It uploads only missing files.** The current resilient multipart upload and size checks are kept.
4. It writes params, tags (including `deployment_type`, `vllm_version` and `guidellm_version` when present), metric steps and the final status from the bundle. When collection has recorded the Grafana base URL, workload namespace, scoped release and measurement window, the publisher uses them and the MLflow run ID to build the dashboard link. External bundles can omit that metadata.
5. **It records the published status in `publish.json`.** Running publish again with the same outcome is a no-op.
6. **It never deletes the bundle.** Whoever owns the temporary storage (the Tekton workspace, or the user) reclaims it.

**One owner in the pipeline.** Only the finalizer publishes ([section 10](#10-pipeline)). It runs once the benchmark and collection outcomes are known, so no run is published twice with different statuses.

**`bflow mlflow download <run-id> -o <dir>`** recovers the parameters, tags, metric steps and artifacts into a bundle.

On a laptop, `bundle init` and `report run` use local files. Publishing and downloading need only the MLflow tracking URI and credentials. Collection records Grafana metadata while cluster access is available. [Artifact collection](../src/benchflow/toolbox/artifacts.py)

**What goes away:**

- the `init-mlflow-run` and `finalize-mlflow-run` tasks
- passing the run ID through Tekton results and `.mlflow-run-id` files
- all MLflow logging inside benchmark runners

A run appears in MLflow only once it's published. Queued and running executions are visible through `bflow experiment list` and `bflow experiment watch`.

---

## 8. Deployment reference and Kueue reservations

### 8.1 `DeploymentRef`

`deploy apply` returns a durable reference, written to `deployment-ref.json` and mirrored by an owner object (a ConfigMap) in the execution namespace. It records:

- target cluster, coordination namespace and deployment namespace
- platform, scoped release name and setup key
- resources BenchFlow created, including BenchFlow-created PVCs (pre-provisioned PVCs are never recorded or deleted)
- the reservation (namespace and name), or none on unmanaged targets
- whole-node leases held
- the digest of the owner's sealed inputs, which are a RunPlan for an experiment or a DeploymentRequest for an independent release

`deploy wait`, `benchmark run`, `collect` and `deploy delete` take the reference, so they work across separate invocations. Two users deploying the same experiment get two independent references. A cleanup that runs in a new execution still targets the original release.

**Usable from a fresh shell.** A second operator needs only the release name, or the reference file. `bflow deploy list` shows the owner objects in the onboarded namespaces. Commands that take a reference load the sealed inputs from the owner object and verify the digest. The original profiles can be on a different machine.

**Written ahead of every change.** `deploy apply` creates the reference and its owner object before its first cluster change. Each reservation, lease and resource is recorded before it's created and confirmed afterwards. If apply fails partway, for example after creating a runtime PVC or taking a reservation but before the workload is ready, the partial reference lets `deploy delete` and the finalizer remove exactly what exists and release the reservation and leases. Delete tolerates entries that were recorded but never created.

### 8.2 Reservations for standalone commands

On a target registered with Kueue:

- **`deploy apply`:**
  1. Creates a reservation with the plan's GPU count, setup key and placement, owned by the deployment's owner object.
  2. Waits for admission, showing the queue message.
  3. Takes node leases when placement is node-exclusive.
  4. Runs platform setup if the installed setup key differs. Setup is idempotent and runs under the reservation, so no other setup key can be admitted between setup and deploy.
  5. Applies.
- **`deploy delete`:** deletes the resources, releases the node leases, then deletes the owner object, which releases the reservation.
- **`platform setup`** creates a zero-GPU reservation carrying the setup key. It's admitted only when no wave with a different key is active, and released when setup finishes on the target. The platform stays installed afterwards, as today.
- **`platform teardown`:** creates an exclusive reservation. It's admitted only when no other reservation of any key is admitted on the target, including same-key deployments that are still serving. While it waits at the head of the queue, the controller admits nothing new, so active users drain. The target reopens when teardown finishes.
- **Inside a PipelineRun:** commands use the PipelineRun's reservation and never create their own. Teardown never runs inside an experiment pipeline; it's only `bflow platform teardown`.
- With **`stages.cleanup: false`**, the finalizer leaves the model serving. Before the PipelineRun finishes, it takes these steps.

  1. Load the deployment reference and owner object recorded by `deploy apply`.
  2. Move the reservation and node leases to that owner.
  3. Record the reference in the bundle.

  The deployment keeps its reservation and participates in setup-key ordering until `deploy delete` completes.

Standalone `platform setup` and `platform teardown` record their operation in an owner ConfigMap in the execution namespace before requesting admission. It holds the target, action, resolved plan, reservation identity and last confirmed phase. The CLI watches the operation. The controller reconciles it using the same idempotent platform action, so it can finish after a disconnect or restart. Repeating the command attaches to the existing operation while it is active. The controller reopens admission only after it confirms teardown on the target.

On a target not registered with Kueue (for example a dev cluster), these commands run directly. Whether a reservation is used depends only on the target's registration; there is no flag.

**Controller changes:**

- The controller checks PipelineRuns, deployment owners and standalone platform operations during reconciliation and orphan detection. It releases a finished run's reservation once it confirms cleanup, including any resources from a partial apply. A deployment that keeps serving holds its transferred quota and node leases until confirmed deletion.
- Exclusive reservations (teardown) drain the target: while one is pending at the head of the queue, nothing else is admitted.
- `bflow cluster status` lists held reservations with owner and age. Retained capacity is released after confirmed cleanup.

**Matrix supervisor:** remove the setup it runs before admission. Each child's setup step is idempotent and runs under its own admission. The first admitted child installs the platform; the others find the key already matching.

---

## 9. Namespaces and cluster roles

### 9.1 Namespaces in the RunPlan

The RunPlan names each location explicitly:

| Location | Holds | Set by |
|---|---|---|
| Execution namespace (control plane) | PipelineRun, Kueue LocalQueue and Workload, submission ConfigMap, owners for deployments and standalone platform operations | `spec.execution.namespace`, falling back to the namespace configured at onboarding, then to `benchflow` |
| Coordination namespace (one per physical target) | platform state, setup lock, whole-node leases and admissions from the management and local controllers | discovered from the target registration |
| Deployment namespace (target) | model server, benchmark and collection Jobs, runtime PVCs | `spec.namespace` (current meaning) |

On a single cluster all three default to `benchflow`, so existing experiments behave as today. Setup-key locking and node leases live in the coordination namespace, so two workload namespaces targeting the same cluster can't clobber the shared platform or lease the same node twice.

### 9.2 Bootstrap roles

| Role | Installs | Where |
|---|---|---|
| `control-plane` | OpenShift Pipelines, Kueue, AdmissionCheck, the BenchFlow capacity controller, Grafana | management cluster |
| `target` | NFD, GPU Operator, DCGM metrics, user-workload monitoring, coordination namespace, hostPath SCC and runtime ServiceAccount, rook-ceph diagnostics RBAC. Registration on the control plane: kubeconfig Secret, ClusterQueue sized from discovered GPUs, coordination namespace | each target cluster; can be the management cluster itself |
| `namespace` | The execution namespace gets versioned Tekton Tasks and Pipelines, runner ServiceAccount and RBAC, results PVC, MLflow and Hugging Face Secrets, LocalQueues for its targets, scoped copies of their kubeconfig Secrets, a controller RoleBinding and a `benchflow-config` ConfigMap. The deployment namespace gets the models PVC, results PVC for target Jobs, Hugging Face Secret and runtime ServiceAccount binding. Both sides share a results PVC when they use the same namespace on the same cluster. Separate namespaces each have their own results claim. | any namespace |

```bash
bflow bootstrap                                   # single cluster: all three roles, namespace benchflow
bflow bootstrap control-plane
bflow bootstrap target --kubeconfig ~/.kube/gpu-1 --name gpu-1
bflow bootstrap namespace team-a --target gpu-1
```

**Notes on the roles:**

- **Single cluster:** the cluster registers itself as target `local` using in-cluster credentials, so every run resolves a target. The only difference between topologies is the executor ([5.4](#54-executor)).
- **Tekton assets are copied per namespace:** each onboarded execution namespace gets its own versioned copy. This fits the current named `pipelineRef`/`taskRef`. Pods mount Secrets only from their own namespace, so each execution namespace gets credentials scoped to its targets, while the controller keeps registration credentials centrally.
- **Names are configurable:** PVC, ServiceAccount and Secret names come from the namespace's `benchflow-config` ConfigMap and are rendered into the PipelineRun. Nothing is hardcoded in Python or task YAML.
- **The controller is scoped:** it runs once in the control-plane namespace and watches Workloads only in onboarded namespaces (the list is maintained by onboarding), with a RoleBinding per namespace rather than cluster-wide read access. It groups waves by target across all onboarded namespaces.

A physical GPU cluster can be a remote target, host a local control plane, or do both. Remote registration prepares the target resources. Installing its local Tekton and Kueue control plane is a separate operator action. Each controller owns its execution namespaces and kubeconfigs. Both use the same physical coordination namespace for GPU grants, whole-node leases and platform setup. Acknowledging existing grants before the second controller joins allows active and retained deployments to survive the upgrade. [Cluster installation and dual registration](site/guides/cluster.rst)

An operator can onboard an existing workload namespace and select its models claim. The deployment profile describes the cache layout. Sealed runs verify reusable weights against their recorded file digests. Standalone model preparation needs a model and a destination, which can be a local directory or storage selected from the onboarded target. [Standalone operations](site/guides/lifecycle.rst)

---

## 10. Pipeline

Operational tasks call the same commands as a laptop user. Tekton can pass the RunPlan through the hidden `--run-plan-json` option, or pass the deployment reference and bundle produced by an earlier stage.

| Task | Command |
|---|---|
| resolve-stages | `bflow internal resolve-stages` (writes Tekton results for `when` conditions) |
| platform-setup | `bflow platform setup` |
| download-model | `bflow model download` |
| deploy | `bflow deploy apply --bundle <dir>` |
| wait | `bflow deploy wait`: Kubernetes readiness, then the endpoint probe and test completion through the executor when `verify_completions` is set (read from the plan) |
| benchmark | `bflow benchmark run --bundle <dir>` (records the outcome in the bundle, even on failure) |
| collect-artifacts | `bflow collect artifacts --bundle <dir>` |
| collect-metrics | `bflow collect metrics --bundle <dir>` |
| finally: finalize | `bflow internal finalize` (steps below) |

One finalize task replaces the marker files shared by today's parallel `finally` tasks. It records failures and continues with each independent step in this order.

1. Collect missing evidence while the model is available. Record the run outcome in the bundle. If Tekton cancelled the run, record the cancellation even if the benchmark never wrote a result.
2. Run `deploy delete` when cleanup is enabled. When the run keeps a serving deployment, transfer the reservation and node leases to its owner and save the reference in the bundle. Attempt this step even if collection failed. [Reservation ownership](#82-reservations-for-standalone-commands)
3. Generate the report from the saved evidence with `report run`.
4. Run `mlflow publish` with the recorded outcome.
5. Publish the matrix result for a matrix child.
6. Report the benchmark and metrics status and any finalization failures.

Deletion or handoff happens before reporting and publication, so an MLflow outage cannot strand the deployment. If deletion or transfer itself fails, the controller keeps the reservation until it confirms the recorded action. A failed publication leaves the bundle and `publish.json` on the execution results PVC for a later `bflow mlflow publish` retry.

For a running PipelineRun, `bflow experiment cancel` requests Tekton's `CancelledRunFinally` status. This schedules the finalizer and gives a cancelled run the same cleanup or handoff as an ordinary completion. An interrupted matrix supervisor also cancels its unfinished children. The controller handles a queued child’s cancellation if it races admission. [Cancellation](../src/benchflow/orchestration/service.py) · [Tekton cancellation semantics](https://tekton.dev/docs/pipelines/pipelineruns/#gracefully-cancelling-a-pipelinerun)

The PipelineRun sets `timeouts.tasks` below `timeouts.pipeline` to reserve time for finalization after a task deadline.

Use `bflow platform teardown` for exclusive teardown across a target.

On any cluster, steps that need network access or volumes unavailable to the calling pod dispatch through `TargetJobExecutor`. Each task returns its evidence to the bundle before it finishes. [Executor selection](#54-executor)

A test checks every pipeline parameter binding against the task's declared parameters.

---

## 11. CLI

| Group | Commands |
|---|---|
| `bootstrap` | (all), `control-plane`, `target`, `namespace` |
| `cluster` | `list`, `status`, `register`, `remove` |
| `experiment` | `validate`, `resolve`, `render`, `run`, `list`, `watch`, `logs`, `cancel`, `rerun`, `results` |
| `platform` | `setup`, `teardown`, `status` |
| `deploy` | `render`, `apply`, `wait`, `list`, `delete` |
| `model` | `download` |
| `benchmark` | `check`, `run` |
| `collect` | `artifacts`, `metrics` |
| `report` | `run`, `compare`, `metrics` |
| `mlflow` | `publish`, `download` |
| `bundle` | `init`, `validate`, `compare-replays` |
| `profiles` | `list`, `show` |
| `image`, `skill` | `build`, `install` (unchanged) |
| `internal` (hidden) | `resolve-stages`, `finalize`, `matrix-supervisor`, `cancel-matrix-children`, `capacity-controller`, `probe` |

**Rules:**

- **Qualify each operation on its minimum inputs.** Invoke the public command from a fresh directory with only the files, executables, network access and credentials its work requires. Assert the observable result. For a pipeline stage, exercise its serialized inputs through the same operation and verify the corresponding result or failure. For example, an endpoint check should return advertised IDs with only HTTP access, while publication should round-trip a supplied bundle through the chosen tracking store. [Contributor acceptance rule](site/guides/extending.rst)
- **`run-plan` merges into `experiment`.** Commands detect the input by its `kind`. A matrix RunPlan file (a JSON array) is accepted wherever a matrix Experiment is.
- **Direct CLI experiments keep their selection flags,** so every experiment has a CLI equivalent: `--model`, `--deployment-profile`, `--benchmark-profile`, `--metrics-profile`, `--name`, `--workload-namespace`, `--cluster`, `--priority`, `--timeout`.
- **Overrides use `--set`** (see [12.1](#121-overrides-and---set)).
- **Common options are defined once.** Click commands call typed functions directly, without the `argparse.Namespace` adapter.
- **`--format json` output is stable,** because scripts already depend on `experiment list --format json`.

**Removed:**

- the per-platform `setup`/`teardown`/`deploy`/`undeploy` variants
- `wait endpoint` and `wait completions` (now `deploy wait`)
- `repo clone`
- `benchmark report` (an alias) and `benchmark plot run`/`comparison` (now `report run`/`compare`)
- `metrics serve` (now `report metrics`)
- `benchmark compare-replays` (now `bundle compare-replays`)
- `artifacts collect` and `metrics collect` (now `collect …`)
- `mlflow init` and `mlflow finalize`
- `experiment cleanup` and `run-plan cleanup` (now `deploy delete`, which reuses the recorded release instead of submitting a new cleanup-only run)
- the `task *` group (now `internal`)
- `target kubeconfig-secret create` (now `cluster register`)
- the top-level `watch` and `logs` (now under `experiment`)
- the 34 bespoke override flags
- legacy cluster adoption (`_legacy_cluster_platform_state`) and the queued-plan migration in `kueue.py`

---

## 12. Configuration

### 12.1 Overrides and `--set`

- **The schema doesn't change.** `spec.overrides` and `spec.model_overrides` keep their current shape and merge rules (documented in [ADVANCED.md](ADVANCED.md#profiles-and-runplans)). No fields move.
- **`--set` patches the Experiment before resolution.** Paths are relative to `spec`, and values parse as YAML: `--set overrides.scale.replicas=2`, `--set overrides.benchmark.concurrency=[4,8,16]`, `--set stages.cleanup=false`, `--set execution.priority=100`.
- **`--set` is limited to documented fields:** `overrides.*`, `model_overrides.*`, `stages.*`, `mlflow.*`, `execution.*`, `target.*`. The result is validated by the same loader as YAML, so CLI and YAML can't drift, and precedence is simply the Experiment's own.

### 12.2 Profiles

- **`extends: <name>`** gives single-parent inheritance within the same kind. Variants such as the CPU offload sizes and seed variants become short deltas. The merge rules:
  - mappings deep-merge
  - lists and scalars replace
  - a `null` value in the child removes the inherited key
  - cycles are rejected
  - the override-only fields `remove_requests` and `remove_limits` keep their current meaning and are unrelated to inheritance

  A difference inside a list field such as `vllm_args` still restates the whole list.
- **Search path:** built-in profiles ship in the package under `assets/profiles/`. The first matching kind and name wins in the explicit directory (or environment directories in order), the current BenchFlow checkout or local source installation, then the wheel. Duplicate definitions in one directory are errors. An override may extend its lower-priority namesake.
- **Study material moves out:** study profiles and experiments (KV fallback, EPP tracing, other one-off campaigns) leave the built-in set ([open items](#14-open-items)).
- **`report-metrics` becomes a proper profile kind** with `apiVersion` and `kind`, selectable by name.

### 12.3 Packaging

Profiles, Tekton tasks and pipelines, and bootstrap manifests ship in the package. `discover_repo_root` goes away, and an installed wheel works outside a checkout.

---

### 12.4 Public documentation on GitHub Pages

Ship a searchable documentation site alongside the CLI. Keep the README as the short entry point and give users a clear route from installation to the result they need. The site has four sections.

- **Get started.** Import a saved benchmark and open its HTML report on a laptop. A separate cluster quickstart takes a small experiment through resolution, admission and retrieval.
- **How-to guides.** Cover platform setup, deployment and deletion, running an external endpoint benchmark, collecting evidence, publishing to MLflow, restoring a historical run and comparing results. Each guide states what the reader needs, the commands to run and how to recognize success.
- **Concepts.** Explain profiles, immutable RunPlans, Tekton, Kueue, deployment ownership, namespaces and local versus target execution. Show both cluster topologies.
- **Reference and troubleshooting.** Generate the command reference from the actual Click groups. Document profile inheritance and the bundle layout with runnable examples. Explain how to inspect a queued execution, recover an interrupted publication and find a retained deployment.

Build the site with Sphinx and the Read the Docs theme. Use accessible navigation, search, syntax highlighting and copyable examples. CI builds documentation changes with warnings treated as errors and checks the examples against the CLI. Publishing uses GitHub Pages on the default branch. Pull requests build the same site for review. [Sphinx documentation](https://www.sphinx-doc.org/en/master/usage/quickstart.html) · [GitHub Pages workflow](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)

## 13. Delivery plan

### Implemented on the refactor branch

- Saved and external results support bundle import, HTML reporting, local comparison, resumable MLflow publication and restoration. Prometheus archives support named report profiles. Inference Perf exposes its lifecycle measurements alongside the GuideLLM, AIPerf and AgentX readers. [Results guide](site/guides/publish.rst)
- Tekton calls the same operational commands as the CLI. Benchmark steps write files. A single finalizer records the outcome, collects remaining evidence, deletes or hands off the deployment, generates reports and publishes to MLflow. Cancellation preserves finalization time. [Pipeline](../tekton/pipelines/e2e.yaml)
- Standalone releases carry a deployment owner with their sealed serving configuration and hold a reservation on registered targets. The bootstrap roles configure execution, deployment and coordination namespaces, credentials and persistent claims. Direct serving uses the platform identifier `vllm`. [Lifecycle guide](site/guides/lifecycle.rst) · [Cluster guide](site/guides/cluster.rst)
- The wheel carries the base profile and Tekton catalogs. Single-parent inheritance and an opt-in study catalog replace duplicate definitions. The missing 24 GiB RHOAI offload profile now resolves. LMCache examples require a supplied runtime image. [Study catalog](../studies/README.md)
- The searchable GitHub Pages site has working quickstarts, an extension guide, troubleshooting and a CLI reference generated from Click. [Site source](site/index.rst) · [Build and deployment workflow](../.github/workflows/docs.yaml)

A laptop wheel includes the shipped profile catalog. A source checkout adds a separate `profiles/` directory. Set `BENCHFLOW_PROFILES_DIR` for a shell or `--profiles-dir` for one invocation to select a higher-priority catalog. A same-name profile can extend the lower-priority definition. The resolved plan carries the resulting configuration and report panel selection. [Profiles and overrides](site/concepts/profiles.rst)

New Experiment executions seal their runner and serving images, Tekton definitions, model and tokenizer file inventories, workload inputs and platform-specific dependencies. The same RunPlan drives first execution and replay. A transport pack carries the referenced bytes for disconnected use. Historical plans retain their original contract. Cluster credentials, scheduling, physical infrastructure and external endpoint state stay with the execution environment. [RunPlan replay and offline packs](site/concepts/profiles.rst#what-a-saved-runplan-preserves)

The December 7 parity review includes the Mooncake restore buffer, eviction watermark and Qwen rerun example from the original `main` through `aa54b85`. Native report comparisons use a selectable baseline and can include a report-metrics profile. GuideLLM and Forge accept historical comparison CSVs. GuideLLM can also export SVG, PNG and PDF figures. A simulator records zero physical GPUs across collection, comparison and MLflow restoration. MLflow restoration preserves the recorded run lifetime, failed-load evidence and searchable parameters. Platform collectors own their diagnostics and all HTML reports share an offline document renderer. [Extension guide](site/guides/extending.rst) · [Migration guide](site/guides/upgrading.rst)

An operator can check an inference URL on a laptop, run a benchmark with the server's model ID and a workload profile, and report on the local bundle before choosing whether to publish. RHOAI and llm-d platform operations can start from a deployment profile and target. [Laptop quickstart](site/getting-started/local-results.rst) · [Platform operations](site/guides/lifecycle.rst)

Operators can retrieve a child bundle or a matrix by execution name directly from the results claim during a tracking outage. Reruns take their image and registered target from the recorded execution. Recovery and diagnostic collection share a bounded part of the finalizer window so deployment cleanup can proceed after a target timeout. [Results guide](site/guides/publish.rst)

The clean-checkout compatibility suite covers 123 experiments. With the default inputs, 120 resolve to 782 child or single PipelineRuns and 87 matrix supervisors. Three LMCache examples require a supplied runtime image. The suite also exercises two local experimental inputs when present. [Compatibility snapshot](../tests/fixtures/pipelinerun-compatibility.json)

The two Nemotron multi-node matrices cover native filesystem and Mooncake offload across 14 children. Raw vLLM matrices can queue independent releases together. Repeated measurements against the same external endpoint wait for each other. Each submitted child retains its own Kueue reservation. [Nemotron setup and storage guide](site/guides/nemotron-multinode.rst) · [Execution and ownership](site/concepts/execution.rst)

Managed raw vLLM supports delayed Python stack sampling with py-spy. A diagnostic bundle retains the capture for local reporting and MLflow publication. The runner workflow builds and checks separate native Linux images for AMD64 and ARM64 before publishing their image index. [Python profiling guide](site/guides/python-profiling.rst) · [Runner workflow](../.github/workflows/build-images.yaml)

A separate cross-check loaded all 64 tracked Experiment files from original `main` at `aa54b85`. All 59 that resolved there still resolve using the packaged and study catalogs. Two previously invalid examples now resolve. The three LMCache examples still need an operator-supplied image. Of 453 child RunPlans serialized by the original implementation, 431 load directly and 22 pinned to pre-v0.9.0 llm-d fail validation with their obsolete ref.

Pull requests run the full suite with local fixtures, including the shipped catalogs, rendered PipelineRuns, fake cluster APIs, llm-d Helm and Kustomize inputs, native GuideLLM replay and a disposable MLflow store. CI builds each native runtime and exercises the installed wheel outside the checkout. The delivery table identifies the live cluster checks that remain pending. The problem statements and Appendix A record the pre-refactor baseline. [Functional and native checks](../.github/workflows/test.yaml) · [Wheel and documentation checks](../.github/workflows/docs.yaml)

### Sequence

**Before the worktree (on `main`):**

- **Commit the baseline inputs.** Choose the base commit and commit only the uncommitted inputs needed to reproduce the compatibility baseline in [Appendix A](#appendix-a-compatibility-baseline): the profiles, the experiments, and the in-progress source and test changes they depend on.
- **Create the worktree and branch** from that commit, and merge `main` into the branch regularly. `deploy/llmd.py` and the profiles change almost weekly.
- **The rest is off the critical path.** Everything else in the working tree (196 untracked and 14 modified files as of 2026-12-04, including study notes, zips and launcher scripts) is sorted separately, as are profile inheritance and moving the study material.

Each slice keeps the full test suite and the compatibility test green, and ships its CLI changes, Tekton wiring and docs together.

| Slice | Scope | Acceptance check |
|---|---|---|
| 0. Safety net | Compatibility test: every experiment resolves, renders to PipelineRuns, and matches a stored snapshot. Pipeline-binding test. Import-rule test. | Snapshot matches [Appendix A](#appendix-a-compatibility-baseline); binding test catches the `verify-completions` bug, which is then fixed. |
| 1. Bundle, reports, MLflow | `bundle/`, `reporting/` on bundles, readers, `mlflow publish` with publication IDs, `mlflow download`, `bundle init`, `report run`/`compare`/`metrics`. | On a laptop with just the MLflow URI and credentials, run without a kubeconfig, `oc` or `kubectl`. Import raw GuideLLM output, generate a report, publish, and download into an empty directory. Regenerate the same plots and compare metric values at each step. Interrupt an upload and resume into the same run. Simulate a lost response after MLflow creates the run and verify the retry adopts the only run. Publishing again is a no-op. A historical run also downloads and reports. |
| 2. Explicit state and executors | `KubeContext`, per-step executor selection, MLflow-free runners that record their outcome, and `internal finalize` as the only publisher. Replace process-wide environment changes and marker files. Reserve time for finalization and support graceful cancellation. | Single-cluster and remote smoke runs produce equivalent bundles. A failed benchmark records `outcome: failed` and the finalizer publishes a FAILED run with partial evidence. Reaching the task deadline still allows publication and cleanup. An internal Service on a single cluster is reachable from a laptop through a target Job. With MLflow unavailable and `stages.cleanup: true`, cancel after the model starts serving. Verify deletion and release of its quota and node leases, then publish the cancelled run from the saved bundle after MLflow recovers. |
| 3. Platforms and deployment lifecycle | `Platform` with render/apply split (including llm-d), features with typed options, `DeploymentRef` (written ahead, sealed inputs in the owner object), `deploy list`, reservation ownership and transfer in the controller, recoverable exclusive teardown, matrix hoisting removed, llm-d ≥ v0.9.0 only with the affected profiles migrated. | Verify standalone commands and their PipelineRun equivalents. Run the migrated llm-d quickstart smoke experiment on a cluster. [Deployment and platform checks](#deployment-and-platform-checks-slice-3) |
| 4. Namespaces and roles | RunPlan namespace split, bootstrap roles, namespace onboarding, scoped controller, configurable names. | Exercise single-cluster and remote runs. Across two execution namespaces on one target, compatible keys share capacity, incompatible keys wait, a whole node has one owner, and failure or cancellation releases the right reservation. On one cluster, run Tekton in `team-a` with the models PVC in `team-b`. Verify `model download` runs as a Job in `team-b` and the serving pod reads the weights from that claim. |
| 5. Profiles, packaging, cleanup | `extends:`, packaged built-ins, profile pruning, removal of remaining dead code, README/ADVANCED/skill rewrite. | An installed wheel outside the checkout runs the smoke experiment. `bflow --help` matches [section 11](#11-cli). |

### Deployment and platform checks (slice 3)

- Deploy the same experiment twice. Each reference supports wait, benchmark, collection and deletion independently. From a fresh shell, a second operator with only the release name can find the deployment, load and verify its plan, collect results and delete it.
- Verify that an experiment with a different setup key stays queued while a standalone deployment holds its reservation. Request teardown while a same-key deployment is still serving and confirm that teardown waits for it to drain and blocks new admissions.
- Disconnect the submitting CLI after exclusive teardown starts. From a fresh shell, repeat the command and verify it follows the same operation and reservation. Queued work starts only after the controller confirms teardown finished.
- Complete a run with `stages.cleanup: false`, then repeat with MLflow unavailable and cancel after the model starts serving. In both cases the deployment reference identifies the serving model and its original reservation and node leases after the PipelineRun ends. They remain held until `deploy delete`. Once MLflow recovers, retry publication of the cancelled run from the bundle.
- Fail an apply after it takes a reservation and creates a PVC. Verify `deploy delete` removes the partial deployment, releases the reservation and leases, and preserves pre-provisioned PVCs.

### llm-d scope (slice 3)

**Why v0.9.0, not v0.8.0.** The router recipe (`guides/recipes/router/base.values.yaml`) already exists at [v0.8.0](https://raw.githubusercontent.com/llm-d/llm-d/v0.8.0/guides/recipes/router/base.values.yaml); it is absent at v0.7.0. The cutoff is about precise-prefix rendering:

- **At [v0.8.0](https://raw.githubusercontent.com/llm-d/llm-d/v0.8.0/guides/precise-prefix-cache-routing/README.md),** the guide serves rendering from a dedicated, three-replica `vllm launch render` deployment.
- **At [v0.9.0](https://raw.githubusercontent.com/llm-d/llm-d/v0.9.0/guides/precise-prefix-cache-routing/README.md),** the default `render/` overlay is a Service with no pods of its own that selects the vLLM model pods. A dedicated renderer pool (`render/standalone/`) is required only for SGLang, which BenchFlow doesn't deploy.

Starting at v0.9.0 removes BenchFlow's dedicated render-service path along with the older layouts.

**What changes:**

- **Kept:** the router-chart recipe layout only, minimum v0.9.0. The loader rejects `repo_ref` versions below v0.9.0; named refs such as `main` stay allowed.
- **Deleted:** the pre-recipe guide layout, the scheduler-recipe layout, the dedicated render-service path for precise-prefix, and the [old layout detection](https://github.com/albertoperdomo2/benchflow/blob/509b28eaa165547ab62b8f5a4b6f3abbffc2f182/src/benchflow/llmd_layout.py#L6).
- **Profiles:** the 12 pinned to v0.6.0–v0.8.0 are moved to v0.9.0 or retired. That includes three that experiments depend on: `llm-d-optimized-baseline-gateway` (v0.8.0, used by the quickstart smoke experiment), and `llm-d-inference-scheduling` and `llm-d-precise-prefix-cache` (both v0.6.0). The migrated quickstart and precise-prefix guide render offline. Their live deployment check is still pending. The affected experiments are listed in [Appendix A](#appendix-a-compatibility-baseline).

---

### Standalone operations and Tekton composition

A model and deployment profile can render and create a release, prepare its weights on target storage and select serving instrumentation. The owner stores a `DeploymentRequest` with the model, deployment settings and chosen serving instrumentation. Its reference is sufficient to wait, inspect and delete. A benchmark on that release records its actual workload and serving instrumentation. A later Prometheus collection supplies its own queries and time window. Experiment owners continue to carry their resolved RunPlan. Both kinds of owner use the same platform lifecycle and workers.

Platform status and teardown read the installed ownership record on the selected target. A deployment profile selects the desired setup, and on teardown it can guard the platform family. Pod snapshots accept a namespace and label selector on an accessible cluster. Metrics collection takes a named query profile, a reachable Prometheus service and either the bundle's measurement window or explicit timestamps. Both can add evidence to an existing benchmark or create a collection-only bundle. The CLI, target workers and experiment tasks share collectors and archive formats. The operational entry-point table describes credentials and inputs for each stage, including file-only reporting and MLflow exchange. [Execution guide](site/concepts/execution.rst) · [Standalone examples](site/guides/lifecycle.rst)

## 14. Reservation lifetime

Retained deployments hold capacity until confirmed cleanup. A time limit could admit a second workload onto GPUs that still serve the first release. A disconnected controller preserves its grants while it reconciles ownership. Operators inspect and release retained deployments from the owning control plane. [Reservation recovery](site/guides/cluster.rst#release-retained-capacity)

---

## Appendix A: Compatibility baseline

Recorded 2026-12-04 by an offline check of the working tree, including uncommitted experiments:

- 114 of 119 experiment YAMLs resolved without extra inputs.
- All 752 resulting single or child RunPlans rendered into PipelineRun manifests and reloaded identically from the serialized task input.
- Two experiments reference the missing `rhoai-cpu-kv-offload-24g` profile ([example](../experiments/rhoai/offloading/cpu-offloading-qwen3-32b.yaml#L11)).
- Three LMCache experiments require a user-supplied runtime image ([requirement](lmcache.md#L144)).

At the implementation baseline, two additional Mooncake experiment files contributed four child runs. A clean checkout contains 119 experiment files, with 114 resolving to 754 child PipelineRuns. The snapshot also checks two ignored experimental inputs when present. With both, it covers 121 files, 116 successful resolutions, 756 child runs and 83 matrix supervisors. The same five expected validation errors are checked by message. [Compatibility fixture](../tests/fixtures/pipelinerun-compatibility.json)

**llm-d v0.9.0 cutoff impact (slice 3):** 24 resolved RunPlans in 10 experiment files use llm-d profiles below v0.9.0. This was counted on 2026-12-04 by resolving every experiment against the working-tree profiles; 5 experiments don't resolve, as above.

| Experiment | Profiles below v0.9.0 | Plans |
|---|---|---|
| `experiments/smoke/qwen3-06b-llm-d-smoke.yaml` (quickstart) | `llm-d-optimized-baseline-gateway` (v0.8.0) | 1 |
| `experiments/smoke/qwen3-06b-llm-d-nsys-smoke.yaml` | `llm-d-optimized-baseline-gateway` (v0.8.0) | 1 |
| `experiments/smoke/qwen3-06b-llm-d-inference-perf-smoke.yaml` | `llm-d-optimized-baseline-gateway` (v0.8.0) | 1 |
| `experiments/smoke/qwen3-06b-llm-d-matrix-smoke.yaml` | `llm-d-inference-scheduling`, `llm-d-precise-prefix-cache` (v0.6.0) | 2 |
| `experiments/llm-d/release/gpt-oss-120b-release.yaml` | `llm-d-inference-scheduling`, `llm-d-precise-prefix-cache` (v0.6.0) | 6 |
| `experiments/llm-d/release/llama-33-70b-release.yaml` | `llm-d-inference-scheduling`, `llm-d-precise-prefix-cache` (v0.6.0) | 6 |
| `experiments/llm-d/speculative-placement.yaml` | `llm-d-precise-prefix-cache` (v0.6.0) | 1 |
| `experiments/llm-d/kv-cache-wins.yaml` | `llm-d-precise-prefix-cache-routing-gateway`, `…-cpu-offloading` (v0.8.0) | 2 |
| `experiments/llm-d/offloading/fs-tier-job-split.yaml` | `llm-d-multi-tier-offloading-nvme-split-{both,loads,none}` (v0.8.0) | 3 |
| `experiments/llm-d/offloading/qwen3-32b-storage-offloading.experimental.yaml` | `llm-d-storage-offloading` (v0.7.0) | 1 |
