---
name: benchflow
description: Use BenchFlow (bflow) to write, validate, run, monitor, diagnose or cancel LLM inference benchmark experiments, and to inspect, compare, report on or publish their results.
---

# BenchFlow

An Experiment names a model and one deployment, benchmark and metrics profile.
Lists of any of them form a matrix. `bflow` resolves it and runs it on a cluster.

The installed CLI is the reference. Look commands and fields up instead of
recalling them:

```bash
bflow describe --format json
bflow describe experiment run --format json
bflow profiles list --kind benchmark --format json
```

## Rules

- Pass `--format json`, except to `experiment logs --step`, which prints plain
  text. Stdout is then one document. On failure the last line of stderr is
  `{"error": {"code", "message", "retryable", "next"}}`. Repeat the command only
  if `retryable` is true. Otherwise use `next` or fix the cause.
- `describe` gives each command an effect. Use `read-only` and `writes-local`
  commands freely. Run `changes-remote` and `destructive` commands only when the
  user asked for that action. A request to diagnose is not a request to cancel,
  rerun or delete.
- Before a remote change, tell the user the current Kubernetes context, target,
  namespace, number of runs and GPUs per run.
- Choose the profiles that fit. Change replicas, tensor parallelism, load or vLLM
  arguments for one study with `--set`. For settings to reuse, write a profile
  that `extends` the closest one. Do not script around `bflow`.
- Keep tokens, kubeconfigs and credentials out of files, logs and reports.

## Run an experiment

```bash
bflow experiment create --model MODEL --deployment-profile NAME --benchmark-profile NAME --metrics-profile NAME --set 'overrides.scale.replicas=[1,2]' --timeout 2h -o exp.yaml --format json
bflow experiment validate exp.yaml --format json
bflow experiment run exp.yaml --format json
bflow experiment watch EXECUTION --namespace NAMESPACE --timeout 300 --format json
bflow experiment results EXECUTION --namespace NAMESPACE -o ./results --format json
```

1. `validate` is offline. Check the number of runs, `gpus`, `load`, `vllm_args` and
   `timeout`, which applies to each run. Check that the load can show the effect
   under study: one request at a time cannot tell two replicas from one.
   `warnings` names identical runs. Fix them, or confirm with the user that the
   repetition is intended.
2. `run` needs `skopeo` on this machine. It returns the execution `name` and
   `namespace`. Keep both.
3. `watch` exits 0 on success, 1 on failure and 124 while it still runs. Repeat
   it after 124. `experiment status` answers once without waiting.
4. The results of a matrix are one bundle per run and a `matrix.json` index.

## Diagnose a run

1. Given an experiment name, find its executions with `bflow experiment list`.
2. Follow `next` from `experiment status`: from a matrix to its failed run, then to
   the logs of the first failed task. Those logs have the cause. Cleanup,
   collection and `finalize` errors usually follow from it.
3. `settings` in the status is what the run used. In a matrix, compare the failed
   run's `settings` with those of the runs that succeeded.
4. To fix a setting, change the Experiment with `experiment create SOURCE --set`
   and submit it. `experiment rerun` repeats the recorded settings, so use it only
   for a failure that had nothing to do with them.
5. A queued run is waiting for capacity. `bflow cluster status` shows who holds it.

## Read results

```bash
bflow bundle show ./results --format json
bflow report compare ./baseline ./candidate --baseline baseline --format json
bflow report run ./results
```

`bundle show` has the outcome, the workload and the headline measurements at each
load. A run can succeed with failed requests, so check `requests_failed`.
`report compare` judges each run against the baseline and adds a `verdict`:

- `invalid`: do not rank the runs. Say why, from `reasons`.
- `conditional`: give the changes together with every reason. A run that is not
  compared cannot be ranked.
- `valid`: the runs are comparable. A small difference can still be noise unless
  the runs were repeated.

With any number you report, name the run, load and GPU count, and the profiles and
MLflow run ID if they were recorded. Say what was not recorded. Separate what was
measured from what you infer.

## Other tasks

- Measure a server that already runs: `bflow benchmark check`, then
  `bflow benchmark run --target-url URL --model MODEL --benchmark-profile NAME --bundle DIR`.
- Serve a model without an experiment: `bflow deploy render`, `apply`, `wait`. The
  release holds its GPUs until `bflow deploy delete`.
- Import results from another tool: `bflow bundle init`.
- Publish or fetch from MLflow: `bflow mlflow publish`, `bflow mlflow download`.
