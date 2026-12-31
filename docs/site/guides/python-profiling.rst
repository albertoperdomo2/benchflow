Profile vLLM Python processes
=============================

Use py-spy to see where Python threads spend time during a GuideLLM, AIPerf, or
AgentX workload. BenchFlow records one delayed window on every serving replica.
Each replica can span tensor or pipeline parallel workers on one node. The
supported deployment is a BenchFlow-owned raw vLLM server with data parallel
size 1. Inference-sim, hostPath volumes, Ray, external process launchers, and
multi-node model replicas are outside this backend's support.

Configure the experiment
------------------------

Set the Python profiler in the Experiment before deploying the server.

.. code-block:: yaml

   spec:
     execution:
       profiling:
         enabled: true
         backend: py-spy
         start_delay_seconds: 30
         duration_seconds: 15
         rate: 10

The delay starts when the first main load-generator subprocess launches.
GuideLLM's separate prewarm runs first. The delay can include initialization,
dataset preparation, or warmup inside the native client. A GuideLLM sweep
using distinct commands for each concurrency captures the first command.
Choose a workload long enough for both the delay and the full sampling window.
A GuideLLM load whose ``max_seconds`` is shorter than that is refused before the
run starts.
Exporting the finished capture can continue after the load generator exits.

``duration_seconds`` is wall-clock time from launching py-spy. BenchFlow does not
use py-spy's ``--duration``, which `counts sampling intervals
<https://github.com/benfred/py-spy/blob/v0.4.4/src/main.rs#L174-L188>`_ instead of
elapsed seconds. At the end of the window it sends SIGINT to the profiler and
allows up to 30 seconds for the export.

Set ``BENCHFLOW_IMAGE`` to a BenchFlow image containing py-spy 0.4.4. The serving pod's init container copies
the sampler and its Python helper from this image. A sealed RunPlan uses the
recorded runner digest and selects Linux serving nodes of the same architecture.
The profiler uses a dedicated OpenShift service account with the
``SYS_PTRACE`` capability, namespace-assigned UID and runtime-default seccomp.
Run ``bflow bootstrap`` for a single-cluster install. For an existing registered
target, reapply its workload-namespace setup with the namespace and target
already chosen for the deployment.

.. code-block:: bash

   bflow bootstrap namespace experiments --target lab --deployment-namespace models

The repository includes
``experiments/smoke/qwen3-06b-vllm-py-spy-smoke.yaml`` for a specific H200 node.
It configures Qwen3-0.6B, two tensor-parallel workers, a 30-second delay,
a 15-second window and 10 samples per second. To run it elsewhere, supply a
deployment profile with placement and a serving image appropriate to that target.

.. code-block:: bash

   bflow experiment run experiments/smoke/qwen3-06b-vllm-py-spy-smoke.yaml --cluster lab --benchflow-image "$BENCHFLOW_IMAGE" --follow

To measure a retained deployment that was created with py-spy enabled, use
its saved deployment reference and a fresh output bundle.

.. code-block:: bash

   bflow benchmark run --deployment-ref ./first-run/deployment-ref.json --benchmark-profile guidellm-smoke --bundle ./second-run

Read the evidence
-----------------

Before the workload starts, BenchFlow verifies the binary and inspects every
expected vLLM API, engine, and worker process. The benchmark fails if the load
generator or py-spy exits before the window ends, if the export fails or has no
samples, if a replica is unavailable or restarts, or if a process has no
samples. Partial captures and the reason are preserved in the bundle.
Profiling never signals the serving processes.
Each attempt uses a new directory in each pod, so retained releases can run
another capture after a failure.

Open the per-pod ``index.html`` beneath ``benchmark/profiling/py-spy/`` in the
bundle, or under ``profiling/py-spy/`` in MLflow. The directory also contains
``capture.speedscope.json``, ``functions.csv``, per-pod summaries, process
snapshots, and logs. The top-level ``summary.json`` records the timing and result
for every replica. Each pod's ``capture.json`` records
``requested_duration_seconds``, the ``elapsed_seconds`` of the sampling window,
``interrupt_sent_at``, ``export_elapsed_seconds``, the profiler's ``returncode``
and ``sample_count``. The export is not part of the window. The sample count is
the number of recorded thread stacks, not of requests, and it varies between
equal windows because sampling is randomized. MLflow tags identify these runs as
``profiling_backend=py-spy`` and ``profiling_diagnostic=true``.
Performance comparison reports exclude this diagnostic workload.

To replot a bundle from disk, run the following command and open
``second-run/reports/py-spy.html``. The same command works after downloading
the bundle with ``bflow mlflow download``.

.. code-block:: bash

   bflow report run ./second-run

Sample weights measure Python stack residency, including idle threads and
waits. Summed thread weights can exceed wall time. For a Python frame around a
native call, the stack identifies the caller. C++ and GPU kernel execution
require different instrumentation.

Start with 10 Hz for a full process tree. On an H200 with two tensor-parallel
workers, before BenchFlow controlled the window, 100 Hz fell behind and stretched
a requested 15 seconds to 32, while 10 Hz took about 16. A sampler that falls
behind now collects fewer samples in the same window. Check each pod's ``record.log`` for
``behind in sampling`` and its ``summary.json`` for failed stack reads.

Verify a serving interpreter locally
------------------------------------

The CPU fixture can exercise interpreter compatibility in an isolated Linux
container before running an experiment. Install the same py-spy binary used
by the runner and grant the container ptrace access. In one shell start the
fixture with the serving interpreter. It creates one API process, one engine
and two workers.

.. code-block:: bash

   python tests/fixtures/py_spy_process_tree.py --workers 2

After the workers start, use a second shell in the same container to inspect
and record the fixture. The helper uses only the Python standard library.

.. code-block:: bash

   output=$(mktemp -d)
   python src/benchflow/profiling/py_spy_capture.py inspect --binary "$(command -v py-spy)" --directory "$output" --workers 2
   python src/benchflow/profiling/py_spy_capture.py record --binary "$(command -v py-spy)" --directory "$output" --workers 2 --duration 5 --rate 10

The record command writes ``capture.json`` and the Speedscope profile into the
new directory. Stop the fixture once the capture finishes.
