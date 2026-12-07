# BenchFlow

[![Image build](https://github.com/albertoperdomo2/benchflow/actions/workflows/build-images.yaml/badge.svg)](https://github.com/albertoperdomo2/benchflow/actions/workflows/build-images.yaml)
[![Documentation build](https://github.com/albertoperdomo2/benchflow/actions/workflows/docs.yaml/badge.svg)](https://github.com/albertoperdomo2/benchflow/actions/workflows/docs.yaml)

BenchFlow runs repeatable LLM inference benchmarks on OpenShift. An experiment selects a model and deployment, benchmark and metrics profiles. The CLI resolves those choices into a RunPlan that you can inspect, submit to Tekton or use for one operation. Serving platforms include llm-d, RHOAI and direct vLLM.

## Start with local results

Install BenchFlow from a checkout with Python 3.12 or newer. Import a GuideLLM result and open the generated HTML file.

```bash
python -m pip install .
bflow bundle init ./benchmarks.json --tool guidellm -o ./baseline
bflow report run ./baseline
```

The report is in `baseline/reports/run.html`. The tutorial includes a downloadable example. You can also publish this directory to MLflow, recover a historical run as a bundle, compare workloads, or plot collected Prometheus metrics. [Local quickstart](docs/site/getting-started/local-results.rst) · [MLflow and comparison guide](docs/site/guides/publish.rst)

## Benchmark an existing endpoint

From a machine with GuideLLM installed and network access to the server, supply its served model name and a benchmark profile. The resulting directory works with the same report and MLflow commands.

```bash
bflow benchmark run --target-url http://127.0.0.1:8000 --model Qwen/Qwen3-0.6B --benchmark-profile guidellm-smoke --bundle ./run
```

## Start with an experiment

Resolve and render a shipped example locally.

```bash
bflow experiment validate experiments/smoke/qwen3-06b-vllm-smoke.yaml
bflow experiment resolve experiments/smoke/qwen3-06b-vllm-smoke.yaml --format json > runplan.json
bflow experiment render runplan.json > pipelinerun.yaml
```

On an onboarded cluster, submit the experiment with `bflow experiment run`. Kueue admits workloads against target capacity. Tekton runs the selected stages and finalizes each bundle. Control and serving can share a cluster or use a management cluster with remote GPU targets. [First experiment](docs/site/getting-started/first-experiment.rst) · [Cluster installation](docs/site/guides/cluster.rst)

Use `bflow --help` to discover commands for model downloads, platform setup, deployment ownership, benchmarking, collection, reporting and MLflow. The built-in catalog ships in the wheel. Hardware-specific tracing and KV fallback studies have a separate catalog. [Standalone deployment](docs/site/guides/lifecycle.rst) · [Studies](studies/README.md)

## Documentation and development

Build the searchable GitHub Pages site locally with the same strict settings as CI.

```bash
python -m pip install '.[docs]'
python -m sphinx -W --keep-going -b html docs/site /tmp/benchflow-docs
```

Open `/tmp/benchflow-docs/index.html`. Pull requests build the site and exercise the examples. The workflow deploys from `main` when the repository's Pages publishing source is GitHub Actions. [GitHub Pages site](https://albertoperdomo2.github.io/benchflow/) · [Documentation source](docs/site/index.rst) · [Contributor and operator notes](docs/ADVANCED.md) · [Architecture](docs/refactoring-architecture.md)
