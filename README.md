# BenchFlow

[![Image build](https://github.com/albertoperdomo2/benchflow/actions/workflows/build-images.yaml/badge.svg)](https://github.com/albertoperdomo2/benchflow/actions/workflows/build-images.yaml)
[![Documentation build](https://github.com/albertoperdomo2/benchflow/actions/workflows/docs.yaml/badge.svg)](https://github.com/albertoperdomo2/benchflow/actions/workflows/docs.yaml)

BenchFlow benchmarks LLM inference endpoints and turns the results into reports. You can use it from a laptop with an existing server, or run a managed experiment on OpenShift. An experiment combines a model with deployment, benchmark and metrics profiles. Tekton runs the resolved plan on llm-d, RHOAI or direct vLLM.

## Check an existing endpoint

Download and unpack the `benchflow-wheel` artifact from a successful Documentation workflow run. Install it in a Python 3.12 or newer environment. The wheel includes the profile catalog. [Documentation workflow runs](https://github.com/albertoperdomo2/benchflow/actions/workflows/docs.yaml)

Give the CLI the base URL of a reachable OpenAI-compatible server to list its advertised model IDs.

```bash
python -m pip install ./benchflow-0.1.0-py3-none-any.whl
bflow benchmark check --target-url http://127.0.0.1:8000
```

Add `--model <served-id>` to verify one small text completion. To measure load, install the profile's benchmark tool on the calling machine. This example uses GuideLLM 0.7.3 and the named model's Hugging Face tokenizer.

```bash
bflow benchmark run --target-url http://127.0.0.1:8000 --model Qwen/Qwen3-0.6B --benchmark-profile guidellm-smoke --bundle ./run
bflow report run ./run
```

Open `run/reports/run.html` offline. To publish the bundle, set `MLFLOW_TRACKING_URI` to your store and run `bflow mlflow publish ./run --experiment inference`. [MLflow and comparison guide](docs/site/guides/publish.rst)

## Start with local results

If you already have native GuideLLM measurements, import them into a fresh bundle and build the report directly. The quickstart includes a downloadable results file. [Laptop quickstart and sample data](docs/site/getting-started/local-results.rst)

```bash
bflow bundle init ./benchmarks.json --tool guidellm -o ./baseline
bflow report run ./baseline
```

## Start with an experiment

Resolve an experiment by profile name from any directory. Resolving image tags uses `skopeo` and access to the selected registry.

```bash
bflow experiment resolve --model Qwen/Qwen3-0.6B --deployment-profile vllm --benchmark-profile guidellm-smoke --metrics-profile default --format json > runplan.json
bflow experiment render runplan.json > pipelinerun.yaml
```

On an onboarded cluster, submit the saved plan with `bflow experiment run runplan.json`. Kueue admits workloads against target capacity. Tekton runs the selected stages and finalizes each bundle. Control and serving can share a cluster or use a management cluster with remote GPU targets. [First experiment](docs/site/getting-started/first-experiment.rst) · [Cluster installation](docs/site/guides/cluster.rst)

To see where vLLM workers spend time during a GuideLLM, AIPerf or AgentX run, enable a delayed py-spy capture. Its stacks and function summaries are available in the local bundle and in MLflow. [Python profiling guide](docs/site/guides/python-profiling.rst)

Deploy a model with a deployment profile, collect pod logs by label, or query Prometheus for a time range. The results use the same bundle as a managed experiment. A source install picks up the checkout’s `profiles/` overrides. Set `BENCHFLOW_PROFILES_DIR` to your catalog’s absolute path, or use `--profiles-dir` for one command. Hardware-specific tracing and KV fallback studies use an additional catalog. [Commands and required inputs](docs/site/concepts/execution.rst) · [Standalone examples](docs/site/guides/lifecycle.rst) · [Studies](studies/README.md)

## Use it from a script or a coding agent

Add `--format json` to read a result from stdout and a typed error from stderr. `bflow describe` lists every command and what it can change. `bflow skill install` teaches Claude Code and Codex the workflow. [Output, errors and exit codes](docs/site/reference/cli.rst)

## Documentation and development

From a checkout, install the CLI with `python -m pip install -e .`. To produce a distributable wheel, use `python -m pip wheel --no-deps . -w dist`.

Build the searchable GitHub Pages site locally with the same strict settings as CI.

```bash
python -m pip install '.[docs]'
python -m sphinx -W --keep-going -b html docs/site /tmp/benchflow-docs
```

Open `/tmp/benchflow-docs/index.html`. Pull requests build the site and exercise the examples. The workflow deploys from `main` when the repository's Pages publishing source is GitHub Actions. [GitHub Pages site](https://albertoperdomo2.github.io/benchflow/) · [Documentation source](docs/site/index.rst) · [Contributor and operator notes](docs/ADVANCED.md) · [Architecture](docs/refactoring-architecture.md)
