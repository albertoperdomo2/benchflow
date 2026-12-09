Extend BenchFlow
================

Start with a profile when an existing platform or benchmark already implements
the behavior. An additional catalog can ship independently of BenchFlow.
See :doc:`../concepts/profiles`.

Define the standalone operation
-------------------------------

Write down the smallest invocation that performs the operation and the result
a caller can observe. For example, listing model IDs needs a reachable URL,
verifying text generation adds a model ID, and measuring throughput also
needs a workload, a load generator and somewhere to write its results.
A local report starts with recorded measurements. An MLflow transfer adds a
tracking store. A deployment change needs the target, its credentials and
the release it will create or manage.

Exercise the public command with just those inputs, from an empty working
directory, with unrelated tools and service credentials absent. Assert a
result that proves the work happened, such as a returned completion, a
measured value in the report, or the identity of the created release. For
a pipeline stage, exercise its serialized RunPlan or deployment reference
through the same operation and check the same outcome. Local HTTP fixtures
and saved tool output can cover an endpoint operation. Reserve live cluster
qualification for behavior that requires a real admission or deployed resource.

Add a benchmark
---------------

Implement ``benchflow.benchmarks.runners.BenchmarkRunner`` for execution and
register the runner, native reader, display label and report family in
``benchflow.benchmarks.registry.TOOLS``. The import command, report dispatcher
and native format detection use that same entry. Import-only formats can
supply a reader without a runner. A runner receives an endpoint-only benchmark
or a resolved RunPlan, the target URL, the output directory and callbacks for
load and measurement start.
Write native output and propagate the failure if a tool exits unsuccessfully.
Keep any partial files available for finalization.

Implement ``ResultReader`` in ``benchflow.benchmarks.readers`` to recognize
native files and yield metric samples for offline reports and publication.
Give each sample its native name, load step and recorded timestamp. Add unit
labels to the plotting layer. Choose a fixture from the real output format. Test
import, reporting and the MLflow round trip using a local tracking store.

Register a ``SealedWorkload`` alongside each executable tool. Its
``select(profile, model)`` returns the client's named ``InputRequest`` objects
and seed. Its ``bind`` function points a working copy of the native profile at
the verified local files. Keep dataset formats, tokenizer flags and seed
settings in ``benchflow.benchmarks.workloads`` beside the matching selector.
The replay store resolves, verifies and transports those inputs. Exercise
both functions with a local dataset and the upstream source removed before
execution.

Add a report or diagnostic
--------------------------

Native report modules read named evidence entries from the bundle. Build
Plotly figures and table sections in the tool's reporting module. Pass those
sections to ``benchflow.reporting.html`` to write the document, inline its
styles and include Plotly once. Keep units, load coordinates and baseline
selection in the native analysis. Test the plotted numbers with a small
native fixture and the same bundle restored from MLflow.

A new deployment diagnostic implements ``ArtifactCollector.collect`` in
``benchflow.features.collection``. The platform supplies its collectors and
each receives the same ``CollectionContext``, including the model pods, nodes,
measurement window and output directory. Register its evidence path in the
bundle and target transfer if it produces a new top-level directory.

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
