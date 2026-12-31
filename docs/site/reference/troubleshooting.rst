Troubleshooting
===============

An experiment is waiting for admission
--------------------------------------

Run ``bflow experiment status EXECUTION --namespace NAMESPACE`` for the reason
and inspect the target with ``bflow cluster status``. Check requested GPUs, execution namespace, target
capacity and platform setup key. A retained deployment can still own capacity.

A task failed
-------------

Use ``bflow experiment status EXECUTION --namespace NAMESPACE`` to see which
task failed and the settings the run used. For a matrix, it lists the settings
that differ between runs. A task is ``NotRecorded`` when the execution has
finished and the cluster has no record of it. ``bflow experiment logs`` lists
the selectable steps. Add ``--step STEP`` to stream logs, and ``--tail N`` to
print the last lines and exit. Check the bundle for partial results and the
recorded failure before rerunning the workload.

``bflow experiment rerun`` repeats the recorded settings. To change one, submit
a new Experiment.

A benchmark stops before it finishes
------------------------------------

``spec.execution.timeout`` bounds the whole PipelineRun and defaults to
``3h``. Up to 30 minutes of it is reserved for collection, cleanup and
publication. Set a longer value in the Experiment or with ``--timeout``. A
RunPlan sealed by an earlier version also keeps its recorded two-hour benchmark
limit. Resolve the Experiment again to remove it.

A deployment is listed as Unreadable
------------------------------------

``bflow deploy list`` keeps showing a release whose ownership record it cannot
read, with the reason in ``error``. A record written by a newer BenchFlow
version is the usual cause. Upgrade the CLI and the capacity controller to that
version. Until then the controller admits no new work on that target, because
the release may still hold GPUs. Other targets are unaffected.

The report is missing plots
---------------------------

Run ``bflow bundle validate DIRECTORY`` and inspect the evidence mapping.
Request-level plots require the corresponding request samples. Per-GPU
plots require known hardware counts. ``report metrics`` reads the saved metrics
archive for that run.

A publication was interrupted
-----------------------------

Keep the original bundle and its receipt. Reissue ``bflow mlflow publish``
with the same directory, tracking URI and experiment. If a download was
interrupted, retry to a new or empty directory. See :doc:`../guides/publish`.
