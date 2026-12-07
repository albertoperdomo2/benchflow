Execution and ownership
=======================

An Experiment selects profiles. BenchFlow expands matrix axes and resolves
each combination into a RunPlan that can be inspected or saved. Tekton
coordinates the same operations available through the CLI.

.. list-table::
   :header-rows: 1

   * - Component
     - Responsibility
   * - Kueue
     - Admit work when the target has capacity and a compatible platform setup.
   * - Tekton
     - Run the requested stages and perform finalization after a task failure.
   * - Model and benchmark Jobs
     - Use the network, runtime resources and volumes belonging to the target.
   * - Run bundle
     - Hold the plan, benchmark measurements, logs and other durable evidence.
   * - MLflow
     - Store published evidence and recorded metric history.

Runs that share a compatible platform setup may use the target concurrently.
On a managed target, exclusive platform changes wait for existing users.
The deployment reference identifies the release, namespace and ownership
needed for cleanup. If a model is retained for reuse, inspect its reservation
before scheduling more GPU work.

Choosing an entry point
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 23 37 40

   * - Operation
     - Inputs for standalone use
     - Command
   * - Install and onboard
     - Cluster credentials and the namespaces or targets to register
     - ``bflow bootstrap``, ``bflow cluster status``
   * - Manage a shared platform
     - A deployment profile and access to its target
     - ``bflow platform setup|status|teardown``
   * - Download weights
     - A model ID and a local cache root, or its target storage profile
     - ``bflow model download``
   * - Create or manage a release
     - Model, deployment profile and target for creation. A reference for wait or deletion
     - ``bflow deploy render|apply|wait|list|delete``
   * - Check or measure an endpoint
     - A reachable URL to check. A served model and benchmark profile to measure it
     - ``bflow benchmark check|run``
   * - Collect pod evidence
     - Kubernetes credentials, a workload namespace and label selector, or a deployment reference
     - ``bflow collect artifacts``
   * - Collect metrics
     - A metrics profile, reachable Prometheus, query variables and a time window
     - ``bflow collect metrics``
   * - Import or plot results
     - Native benchmark files, a bundle or saved metrics archives
     - ``bflow bundle init``, ``bflow report run|compare|metrics``
   * - Publish or restore
     - A tracking store and a local bundle or MLflow run ID
     - ``bflow mlflow publish|download``
   * - Coordinate an experiment
     - An Experiment or saved RunPlan and an onboarded execution namespace
     - ``bflow experiment run``

You can inspect local profiles with ``bflow profiles list`` and preview a
PipelineRun with ``bflow experiment render``. Cluster access is needed to
submit, watch, cancel or retrieve an execution. Image builds and agent skill
installation are separate commands with their own inputs. The
:doc:`CLI reference <../reference/cli>` lists every command and option.

A custom Tekton Task can run the exact same endpoint command as a laptop.
For example, the following step runs in a Task with a writable workspace
named ``results`` and a ``BENCHFLOW_IMAGE`` parameter selecting the runtime
image. Its pod must be able to reach the given URL. Choose a fresh directory
for each measurement.

.. code-block:: yaml

   steps:
     - name: measure
       image: $(params.BENCHFLOW_IMAGE)
       command: [bflow]
       args:
         - benchmark
         - run
         - --target-url
         - https://inference.example.org/v1
         - --model
         - Qwen/Qwen3-0.6B
         - --benchmark-profile
         - guidellm-smoke
         - --bundle
         - $(workspaces.results.path)/$(context.taskRun.name)

The built-in end-to-end PipelineRun takes a RunPlan, including the profiles
that identify the target and configure collection. It coordinates admission,
workspace recovery, finalization and publication. An Experiment targeting an
already-running endpoint still goes through Kueue. Its load generator requests
zero additional serving GPUs, and BenchFlow reports per-GPU rates only when
it has a recorded physical count. See :doc:`../guides/lifecycle` for the
individual operational commands.
