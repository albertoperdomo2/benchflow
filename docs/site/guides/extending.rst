Extend BenchFlow
================

Start with a profile when an existing platform or benchmark already implements
the behavior. An additional catalog can ship independently of BenchFlow.
See :doc:`../concepts/profiles`.

Add a benchmark
---------------

Implement ``benchflow.benchmarks.runners.BenchmarkRunner`` for execution and
declare the tool in the runner registry. A runner receives a resolved plan,
endpoint, output directory and callbacks for load and measurement start.
Write native output and propagate the failure if a tool exits unsuccessfully.
Keep any partial files available for finalization.

Implement ``ResultReader`` in ``benchflow.benchmarks.readers`` to recognize
native files and yield metric samples for offline reports and publication.
Give each sample its native name, load step and recorded timestamp. Add unit
labels to the plotting layer. Choose a fixture from the real output format. Test
import, reporting and the MLflow round trip using a local tracking store.

Extend a serving platform
-------------------------

Start in ``benchflow.platforms``. Rendering writes reviewable manifests.
The deployment lifecycle acquires capacity, persists the owner and records
resources before creation. Keep endpoint discovery separate from the network
probe so both topologies can use the same platform. Put platform settings in
its typed options and exercise the new behavior with a saved RunPlan.

Change a pipeline stage
-----------------------

Use the same toolbox operation for the public command and the Tekton Task.
Pass the serialized RunPlan, deployment reference or bundle required by that
operation. Keep admission in Kueue and cluster calls behind the selected
execution context. Add a binding check for new Task parameters and cover
failure, cancellation or retry when the stage owns external state.
