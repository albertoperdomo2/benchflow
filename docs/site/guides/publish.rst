Publish, restore and compare runs
=================================

Choose an MLflow store. For a self-contained local example, use a SQLite
database in the current directory.

.. code-block:: bash

   unset MLFLOW_WORKSPACE MLFLOW_WORKSPACE_STORE_URI
   export MLFLOW_TRACKING_URI="sqlite:///$(pwd)/tracking.db"
   run_id=$(bflow mlflow publish ./baseline --experiment inference)
   bflow mlflow download "$run_id" -o ./recovered
   bflow report run ./recovered -o ./recovered.html

For a shared store, set its tracking URI and credentials in your environment.
Keep the source bundle's ``publish.json`` if a transfer is interrupted. Rerun
the same publish command against the same directory and MLflow experiment.
It adopts the run created by the earlier attempt and resumes its uploads.

Download also accepts historical BenchFlow run IDs. Choose a new or empty
directory. Raw files and recorded metric histories can be analyzed after the
tracking connection is closed.

.. code-block:: bash

   bflow report compare ./baseline ./candidate --baseline baseline -o comparison.html
   bflow report compare ./baseline ./candidate --baseline baseline --profile cpu-kv-offload -o offload-comparison.html
   bflow report metrics ./baseline ./candidate -o infrastructure.html

Choose runs with comparable workloads from the same tool. GuideLLM uses
the native load axis, including fractional request rates. AIPerf and AgentX
reports include recorded session and request measurements. Use a report
metrics profile to place the collected infrastructure panels in the same
comparison. These panels require matching Prometheus series in the bundles.

For the numbers without a page, use JSON. ``bundle show`` gives the outcome,
workload, headline measurements at each load and evidence files of one bundle.

.. code-block:: bash

   bflow bundle show ./baseline
   bflow report compare ./baseline ./candidate --baseline baseline --format json

The comparison judges each run against the baseline. It lists every measured
point and, where the baseline measured the same load, its ``change_percent``.
``verdict`` says how far to trust it:

``valid``
   The runs succeeded with the same workload, loads and recorded hardware.
``conditional``
   Changes are stated, but ``reasons`` limits them. Examples are failed
   requests, an unrecorded outcome, a different GPU count or a load that only
   one run measured. A run that failed, or that used another workload or tool
   than the baseline, is named there and not compared.
``invalid``
   No change is stated and the command exits ``1``. The baseline failed, no other
   run can be compared with it, or no load point matches.

``valid`` does not mean that a difference is significant. Repeat the runs to
measure their variation. Forge results need the HTML report, and an HTML report
needs the same workload in every run.

When a bundle contains py-spy captures, ``bflow report run`` also writes
``reports/py-spy.html``. It shows each pod and process, weighted self and
inclusive function percentages, and any capture failures. Open a pod's
``capture.speedscope.json`` in Speedscope for full stacks, or use its
``functions.csv`` for the complete table. Sample weights measure Python stack
residency, including idle threads. Instrumented runs are for diagnosis.
Use uninstrumented runs for benchmark and multi-run metrics comparisons.
The same commands work on a locally restored MLflow run. Capture requirements
and a managed example are in :doc:`/guides/python-profiling`.

Historical runs that contain only MLflow metric histories use the stored
integer steps and timestamps. Native fractional rates, hardware inventory and
request distributions require evidence for those measurements. For Forge,
supply a local artifact tree or import it with ``bundle init --tool forge``.
Use ``--forge-workload`` to select a workload from that tree.

Historical comparison CSVs
--------------------------

GuideLLM and Forge comparisons can include an existing historical results CSV.
Pass one ``--additional-csv`` option per file. Use the same workload and units
as the local runs. Each row supplies ``model``, ``version``, ``intended concurrency``,
a measurement such as ``output_tok/sec``, and its recorded workload (for
example ``prompt toks`` and ``output toks``). Set ``load axis`` to ``RPS``
for a request-rate sweep. A CSV version label can serve as the baseline.

.. code-block:: bash

   bflow report compare ./baseline ./candidate --additional-csv historical.csv -o comparison.html

Recover an execution during a tracking outage
---------------------------------------------

While the PipelineRun and its results claim exist, its execution namespace
can supply the bundle independently of MLflow. The command starts a temporary
reader with a read-only mount. It also works when the model ran on a separate
target cluster.

.. code-block:: bash

   bflow experiment results RUN_NAME --namespace team-a -o ./recovered-run
   bflow report run ./recovered-run
   bflow mlflow publish ./recovered-run --experiment inference

A snapshot taken while the execution is active is marked as running. Fetch
again into a new directory after it finishes to publish the terminal outcome.
The finalizer records the result in ``bundle.json`` after cleanup and report
generation. The PipelineRun can still fail while publishing to MLflow or
notifying the matrix. A recovered bundle keeps its finalized result in that
case. Retrying publication resumes the original run using ``publish.json``.
If finalization was interrupted, recovery uses the PipelineRun condition to
determine the outcome. For older bundles, a valid publication receipt confirms
the finalizer reached publication. If an earlier recovery produced a bundle
whose outcome conflicts with its recorded finalization, fetch a new snapshot
before retrying publication.

The retrieved directory includes ``pipelinerun-status.json`` with Tekton's
status and message. A suffixed filename preserves an existing file with the
same name. For a matrix, ``matrix.json`` lists each child's result, Tekton
status, directory and any missing child indices.
Once a run is published, ``mlflow download`` works with just its run ID and
tracking credentials, including after the PipelineRun expires.
