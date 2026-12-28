# Operations

## Inspect and diagnose

Start with BenchFlow's own surface and then use cluster-native evidence:

```bash
bflow experiment list --namespace benchflow
bflow experiment logs <execution-name> --namespace benchflow
bflow experiment logs <execution-name> --namespace benchflow --step <step> --tail 200
```

Use the relevant command's `--help`. Without `--tail`, logs follow until the
step finishes. Correlate the management-cluster PipelineRun and TaskRuns with the
target-cluster Jobs, serving resources, Pods, events, scheduling state, and
endpoint readiness. Separate the primary failure from downstream collection,
upload, or cleanup failures.

For matrix runs, distinguish the parent supervisor from child executions.
Count succeeded, failed, running, and queued children rather than inferring the
matrix state from the parent alone.

## Mutating recovery

Do not cancel, delete, clean up, patch, or relaunch resources unless the user
has authorized that action. Resolve exact names first and avoid broad label
selectors when several matrices or users share a namespace.

Use BenchFlow commands when they cover the operation:

```bash
bflow experiment cancel <execution-name>
bflow deploy list --namespace <execution-namespace>
bflow deploy delete --deployment-ref ./release/deployment-ref.json
```

Confirm exact syntax with `--help`. After cancellation or cleanup, verify both
management-cluster orchestration state and target-cluster resources.

## MLflow evidence

BenchFlow treats benchmark results, reports, metrics, logs, and rendered
manifests as first-class outputs. Prefer the pre-authorized `mlflow` CLI for
read-only run and artifact inspection. Ask before deleting, renaming, or
otherwise mutating MLflow runs, experiments, or artifacts.

When reporting a failure or comparison, include the run link or run ID, profile
names, resolved model/runtime shape, benchmark load, validity caveats, and the
specific artifacts or metrics supporting the conclusion.


## Offline results

Use `bflow bundle init` to import native benchmark output. Run `bflow report run BUNDLE` for one run or `bflow report compare A B -o comparison.html` to compare like workloads. For collected Prometheus samples, use `bflow report metrics BUNDLE -o metrics.html`. Use `bflow mlflow download RUN_ID -o DIRECTORY` to recover an existing run. Publication uses `bflow mlflow publish BUNDLE --experiment NAME`; keep the receipt to resume an interrupted transfer.

When tracking is unavailable, `bflow experiment results EXECUTION --namespace NAMESPACE -o DIR` reads the retained execution claim. A matrix download writes a `matrix.json` index and a bundle per available child. Use `bflow report compare` with `--baseline` to choose a reference run and `--profile` to include archived infrastructure measurements.

For an existing endpoint, use `bflow benchmark check --target-url URL` to list models. Measure one with `bflow benchmark run --target-url URL --model MODEL --benchmark-profile PROFILE --bundle DIR`. A target workload, Kubernetes credentials and MLflow are independent inputs to the operations that use them.

Use a deployment profile with `bflow platform setup|status|teardown` for shared prerequisites. To create a serving release, pass `--model MODEL --deployment-profile PROFILE` to `bflow deploy render` and `bflow deploy apply`. The same flags with `bflow model download` prepare target storage. Use the resulting deployment reference to wait, benchmark, collect evidence or delete the release.

Collect pod manifests and logs with `bflow collect artifacts --namespace NAMESPACE --selector LABEL --bundle DIR`. Use `bflow collect metrics --metrics-profile PROFILE --prometheus-url URL --bundle DIR` with the query labels required by the profile and a window from the bundle or `--start` and `--end`. The CLI help lists each operation's inputs.
