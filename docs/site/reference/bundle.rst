Run bundle
==========

``bundle.json`` identifies the schema version, producer, tool and relative
evidence paths. Optional fields describe the model, accelerator, topology,
outcome and measurement window. A restored MLflow run also records its
original run start and end under ``mlflow_lifecycle`` in milliseconds. The
benchmark measurement window describes the load generator interval. Missing measurements stay absent.

.. list-table::
   :header-rows: 1

   * - Path
     - Contents
   * - ``benchmark/``
     - Native tool output, request records and benchmark-side diagnostics.
   * - ``metrics/``
     - Prometheus query definitions, summaries and raw series.
   * - ``metadata/run-plan.json``
     - The resolved BenchFlow plan when available.
   * - ``metadata/endpoint-benchmark.json``
     - Served model, external endpoint and benchmark profile for an independent attempt.
   * - ``metadata/mlflow-metrics.json``
     - Downloaded metric names, values, steps and timestamps.
   * - ``logs/``, ``manifests/``, ``traces/``
     - Collected deployment evidence.
   * - ``reports/``
     - Generated local HTML files.
   * - ``publish.json``
     - The local publication receipt used for retries.

A partial bundle can describe a failed or cancelled run. Use
``bflow bundle validate DIRECTORY`` to check the manifest and evidence paths.
Readers also recognize the historical BenchFlow directory layout.
