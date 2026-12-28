Run bundle
==========

``bundle.json`` identifies the schema version, producer, tool and relative
evidence paths. Optional fields describe the model, accelerator, topology,
outcome and measurement window. A restored MLflow run also records its
original run start and end under ``mlflow_lifecycle`` in milliseconds. The
benchmark measurement window describes the load generator interval. A
collection-only bundle uses ``tool: unknown`` in schema version 1. You can
publish it to MLflow without supplying a benchmark tool, model or profiles.

An existing endpoint records ``benchflow.target_source=external``. BenchFlow
uses a separately recorded physical GPU count for per-GPU rates and omits
those rates when the count is unknown. Historical static runs with deployment
disabled and no ownership record receive the same treatment. A measurement
of a saved deployment's own endpoint retains its topology. When a RunPlan
measures an external endpoint, the MLflow tag ``benchflow.plan.deployment_profile``
keeps the profile selected in that plan. The external server's versions and
GPU allocation require evidence from the server that handled the requests.

.. list-table::
   :header-rows: 1

   * - Path
     - Contents
   * - ``benchmark/``
     - Native tool output, request records and benchmark-side diagnostics.
   * - ``metrics/``
     - Prometheus query definitions, summaries and raw series.
   * - ``metadata/run-plan.json``
     - A full Experiment plan includes its benchmark and metrics configuration.
       A benchmark on an independently deployed release records the workload
       and serving instrumentation here. A later Prometheus collection writes
       its chosen queries and samples under ``metrics/``.
   * - ``metadata/endpoint-benchmark.json``
     - Served model, external endpoint and benchmark profile for an independent attempt.
   * - ``metadata/mlflow-metrics.json``
     - Downloaded metric names, values, steps and timestamps. When the bundle
       uses a metadata file, the manifest's ``mlflow-metric-history`` entry
       points to its separate history file.
   * - ``logs/``, ``manifests/``, ``traces/``
     - Collected deployment evidence.
   * - ``benchmark/profiling/py-spy/``
     - Per-pod native Python stacks, sample-weight summaries and function CSVs.
       MLflow exposes these files at ``profiling/py-spy/``. The bundle manifest
       records the local profiling directory when it differs.
   * - ``collection/``
     - Source identity, window, status and any error for independent evidence collection.
   * - ``reports/``
     - Generated local HTML files.
   * - ``publish.json``
     - The local publication receipt used for retries.

A partial bundle can describe a failed or cancelled run. Use
``bflow bundle show DIRECTORY`` for its outcome, measurements and evidence, and
``bflow bundle validate DIRECTORY`` to check the manifest and evidence paths.
Readers also recognize the historical BenchFlow directory layout.
