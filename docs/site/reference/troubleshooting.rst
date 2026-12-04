Troubleshooting
===============

An experiment is waiting for admission
--------------------------------------

Run ``bflow experiment list --namespace NAMESPACE`` and inspect the target with
``bflow cluster status``. Check requested GPUs, execution namespace, target
capacity and platform setup key. A retained deployment can still own capacity.

A task failed
-------------

Use ``bflow experiment logs EXECUTION --namespace NAMESPACE`` to list the
selectable steps. Add ``--step STEP`` to stream logs. Check the bundle for
partial results and the recorded failure before rerunning the workload.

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
