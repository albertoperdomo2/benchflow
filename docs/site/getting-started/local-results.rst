Benchmark and report from a laptop
==================================

Start with a running inference server or a native results file. Download and
unpack the ``benchflow-wheel`` artifact from a successful
`Documentation workflow run <https://github.com/albertoperdomo2/benchflow/actions/workflows/docs.yaml>`_.
Install the wheel in a Python 3.12 or newer environment. The installed CLI
includes the deployment, benchmark, collection and plotting profiles.

.. code-block:: console

   $ python -m pip install ./benchflow-0.1.0-py3-none-any.whl
   $ bflow --help

For development, run ``python -m pip install -e .`` from a checkout and put
local profile overrides in its ``profiles/`` directory. From either installation,
set ``BENCHFLOW_PROFILES_DIR`` to your catalog's absolute path, or select a
directory for one command with ``--profiles-dir``.

.. _existing-endpoint-quickstart:

Benchmark an existing endpoint
------------------------------

Give BenchFlow the root URL or ``/v1`` base of a reachable OpenAI-compatible
server. The first command lists the model IDs returned by ``GET /v1/models``.
To verify inference too, choose one of those IDs and pass it to the second
command. It requests one small text completion through ``POST /v1/completions``.
The check uses the system's HTTPS trust settings and sends an unauthenticated
request. For a service behind an authenticated gateway, use a local proxy that
supplies its credentials.

.. code-block:: console

   $ bflow benchmark check --target-url http://127.0.0.1:8000
   $ bflow benchmark check --target-url http://127.0.0.1:8000 --model Qwen/Qwen3-0.6B

To **measure performance**, install the load generator selected by your
benchmark profile in the environment where you run ``bflow``. The
``guidellm-smoke`` profile uses the ``guidellm`` executable (version 0.7.3)
and one concurrent stream. GuideLLM uses the served model ID to load its
Hugging Face tokenizer. The processor files must be cached or available from
the model repository. If the ID is a serving alias, select a profile whose
``guidellm.tokenizer.model`` points to the matching repository or local
tokenizer directory. With ``uv``, install the pinned load generator in its own
environment using ``uv tool install --python 3.12 'guidellm==0.7.3'`` and put
the tool on your ``PATH``. Use a fresh output directory for each benchmark attempt.

.. code-block:: bash

   bflow benchmark run --target-url http://127.0.0.1:8000 --model Qwen/Qwen3-0.6B --benchmark-profile guidellm-smoke --bundle ./external-run
   bflow report run ./external-run

Open ``external-run/reports/run.html``. The report reads the local files and
opens offline. The bundle preserves native measurements under ``benchmark/``
and the endpoint and workload settings in ``metadata/endpoint-benchmark.json``.
To publish the results, set ``MLFLOW_TRACKING_URI`` to your chosen store and run
the following command. See :doc:`../guides/publish` for a local SQLite example.

.. code-block:: bash

   bflow mlflow publish ./external-run --experiment inference

The endpoint-only benchmark also accepts AIPerf, AgentX and Inference Perf
profiles. Deployment-side captures and replay checks that inspect physical GPUs
use a deployment reference or RunPlan. See :doc:`../guides/lifecycle`.

Plot a saved benchmark
----------------------

Download :download:`the small example <benchmarks.json>` into your working
directory, or use your own GuideLLM ``benchmarks.json``. The example contains
illustrative throughput values. Import the file and render a report. These
two operations read local files and work without the load generator.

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

   python -m pip install './benchflow-0.1.0-py3-none-any.whl[figures]'
   bflow report run ./baseline --figures ./figures

Each chart is written in PNG, SVG and PDF format. The combined document is
``figures/figures.pdf``. Standard HTML reports embed Plotly and open offline.

To share the bundle or compare it against another run, see :doc:`../guides/publish`.
