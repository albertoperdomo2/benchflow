# AgentX benchmark profile

Use `--benchmark-profile agentx` with an existing deployment profile and model.
This invokes `agentx profile` from `agentx-harness==1.0.14` against the
deployment's OpenAI-compatible chat endpoint. It has no hardware-specific
deployment settings.

[The profile](../src/benchflow/assets/profiles/benchmark/agentx.yaml) uses the official full WEKA
corpus, concurrency 32, seed 42, a 60-minute profiling window, streaming,
and trajectory starts at 25–75%. The preset handles prefix priming,
10 warmup requests per lane, recorded think times, `ignore_eos`, and cache
busting. Preparation and warmup add to the profiling time; the process
limit is three hours.

Set `spec.benchmark_profile: agentx` in your experiment and run it with
`bflow experiment run <experiment.yaml>`. The CLI equivalent is:

```bash
bflow experiment run \
  --name agentx-run \
  --model <model-id> \
  --deployment-profile <existing-deployment-profile> \
  --benchmark-profile agentx \
  --benchflow-image <image-built-with-agentx-support>
```

Existing `overrides.benchmark.concurrency` scalar/list support also works.
Each concurrency point is a separate execution with its own deployment
lifecycle. Use a fresh serving stack between points when required by the
benchmark methodology.

Use a BenchFlow image built from this change. Older images, including
`v0.10.1`, do not support `tool: agentx`. The Containerfile installs AgentX
in its own environment because it ships the same Python modules as AIPerf.
For local benchmark execution, install it separately and expose its CLI:

```bash
python3 -m venv /tmp/benchflow-agentx
/tmp/benchflow-agentx/bin/pip install 'agentx-harness==1.0.14'
export PATH="/tmp/benchflow-agentx/bin:$PATH"
bflow benchmark run runplan.json --bundle ./results
```

The harness supports Python 3.11–3.13. Keep its environment separate from
AIPerf. Choose a model and context limit compatible with the corpus; inputs are not
truncated, and the harness checks context overflow.
The tokenizer defaults to the experiment model; add `tokenizer`
or `tokenizer_trust_remote_code: true` to a benchmark profile if needed.
Model families requiring the official 256K corpus should use
`semianalysis_cc_traces_weka_062126_256k` in their benchmark profile.

BenchFlow saves the command, JSON/CSV exports, request records, and logs.
The pipeline finalizer publishes available files to MLflow after a failure. A standalone benchmark leaves them in the bundle for `bflow mlflow publish`.
Throughput, TTFT, ITL, latency, and request errors use the existing
AIPerf-compatible metrics/report path. MLflow identifies these runs as
`benchmark_tool=agentx`; comparisons keep them separate from AIPerf runs.

A successful CLI exit also requires `metadata.submission_valid: true` in
`profile_export_aiperf.json`. False or missing validity fails the benchmark.
When the CLI completes and exports a summary, BenchFlow records the verdict
and invalid reasons in MLflow tags. Review request errors independently:
harness validity does not establish model accuracy or official InferenceX
submission approval.

Existing `aiperf-agentx-*` profiles retain their earlier MVP behavior.

References: [official standalone guide](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/docs/agentx-standalone.md)
and [pinned AgentX preset](https://github.com/SemiAnalysisAI/agentx-harness/blob/agentx-v1.0.14/src/aiperf/common/scenario/inferencex_agentx_mvp.py).
