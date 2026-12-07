Plot a saved benchmark
======================

You need Python 3.12 or newer and a GuideLLM result file. In a clone of the
BenchFlow repository, install the CLI into a Python environment.

.. code-block:: console

   $ python -m pip install .
   $ bflow --help

Download :download:`the small example <benchmarks.json>` into your working
directory, or use your own GuideLLM ``benchmarks.json``. The example contains
illustrative throughput values. Import the file and render a report.

.. code-block:: bash

   bflow bundle init ./benchmarks.json --tool guidellm -o ./baseline
   bflow bundle validate ./baseline
   bflow report run ./baseline

Open ``baseline/reports/run.html`` in a browser. The report includes the
measurements present in the input. When the bundle includes collected traces, the command also prints the trace distribution report path. If you know the GPU count, pass
``--gpu-count`` during import to include per-GPU rates. A GPU-free run can record
``--gpu-count 0``. Such runs omit GPU-efficiency plots.

For a sweep with separate load files, give ``bundle init`` their containing
directory. AIPerf and AgentX imports use ``--tool aiperf`` or ``--tool agentx``
and accept the directory containing ``profile_export_aiperf.json``. Inference Perf imports use ``--tool inference-perf`` with the native
``summary_lifecycle_metrics.json`` file or its output directory. An existing
collected BenchFlow directory can go directly to ``report run``.

For figures to include in a paper, install the ``figures`` extra and make
Chrome or Chromium available to Kaleido. Export the recorded native GuideLLM
plots and a combined PDF alongside the HTML report.

.. code-block:: bash

   python -m pip install '.[figures]'
   bflow report run ./baseline --figures ./figures

Each chart is written in PNG, SVG and PDF format. The combined document is
``figures/figures.pdf``. Standard HTML reports embed Plotly and open offline.

To share the bundle or compare it against another run, see :doc:`../guides/publish`.
