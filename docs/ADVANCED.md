# Operator and contributor notes

The public guides and generated CLI reference live in the [documentation site](site/index.rst). This page collects the details needed when extending or operating a checkout.

## Profiles and RunPlans

Use `bflow profiles list` and `bflow profiles show NAME` to inspect the installed catalog. An Experiment combines deployment, benchmark and metrics profile names with a model. Lists of supported axes expand into a matrix. A resolved RunPlan, or an array of plans, can be saved as JSON and passed to `bflow experiment render` or `run`. To apply a change to an Experiment, use a selected profile or a typed `--set` value. [Authoring profiles](site/concepts/profiles.rst) · [Example experiments](../experiments)

## Admission and deployment ownership

The execution namespace contains PipelineRuns, results storage and scoped tracking credentials. The target namespace hosts the serving release, its model claim and target Jobs. The target's coordination namespace holds shared setup and node state. The same commands operate all three on one cluster or across a management and target cluster. A retained release keeps its reservation until deletion. A failed apply can be retried or deleted using its saved reference. [Bootstrap and onboarding](site/guides/cluster.rst) · [Deployment lifecycle](site/guides/lifecycle.rst)

## Standalone results

Import native files with `bundle init`, render with `report run` or `report metrics`, and publish with `mlflow publish`. A downloaded run is also a local bundle. Keep the receipt when retrying a failed publication. [Bundle layout](site/reference/bundle.rst) · [Publishing and comparison](site/guides/publish.rst)

## Platform and benchmark details

- [LMCache requirements and image preparation](lmcache.md)
- [Mooncake image and serving configuration](mooncake.md)
- [Nemotron filesystem offload across H100 nodes](site/guides/nemotron-multinode.rst)
- [Nsight Systems profiling and coverage](nsys-profiling.md)
- [AgentX replay requirements](agentx.md)
- [Study catalog and pinned workloads](../studies/README.md)

## Development

For an editable install, use `python -m pip install -e '.[dev,docs]' pytest`. Run `KUBECONFIG=/dev/null python -m pytest -q -rs` to see which optional checks ran. The suite isolates the tracking store and profile and target defaults. CI also provides Helm, Kustomize, Skopeo, kubectl, an isolated GuideLLM 0.7.3 interpreter and Chrome for static figures. [Functional and native checks](../.github/workflows/test.yaml)

The CLI, orchestration, contracts, platform implementations and result readers each have a separate owner in the package. Changes to a task must match its Pipeline parameters and the installed command signature. Generate the documentation from the same package used for validation. [Extension guide](site/guides/extending.rst) · [Architecture and compatibility checks](refactoring-architecture.md)

Build a BenchFlow runtime image from `build/Containerfile` for cluster execution. Its isolated tool environments provide GuideLLM, AIPerf, AgentX and Inference Perf. The runtime image workflow builds on native Linux AMD64 and ARM64 runners. It runs the packaged CLI, benchmark tools, Skopeo and py-spy 0.4.4 with networking disabled on each architecture before publishing a shared tag. The `image build` command prepares the separate serving images from `config/images/`. [Image workflow](../.github/workflows/build-images.yaml)

To run the same checks on your machine’s native architecture, build from the repository root and run the image with networking disabled. A custom GuideLLM base image used for a multi-platform release must provide both architectures.

```bash
podman build -f build/Containerfile -t localhost/benchflow:dev .
podman run --rm --network=none --entrypoint /bin/sh localhost/benchflow:dev /usr/local/share/benchflow/check-image.sh
```

For saved plans, renamed profiles and study paths, see the [upgrade guide](site/guides/upgrading.rst). Use the [results guide](site/guides/publish.rst) to recover a run by execution name or MLflow ID.
