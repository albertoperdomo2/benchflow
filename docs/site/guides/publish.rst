Publish, restore and compare runs
=================================

Choose an MLflow store. For a self-contained local example, use a SQLite
database in the current directory.

.. code-block:: bash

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

   bflow report compare ./baseline ./candidate -o comparison.html
   bflow report metrics ./baseline ./candidate -o infrastructure.html
   bflow report metrics ./baseline --profile cpu-kv-offload -o offload.html

Use comparable workloads from the same benchmark tool. GuideLLM, AIPerf and
AgentX and Inference Perf comparisons preserve the recorded steps. For Forge, use each run's
local artifact tree directly or import it first with ``bundle init --tool forge`` and optionally choose ``--forge-workload``. A metrics
report reads saved Prometheus series and requires a collected metrics archive.
