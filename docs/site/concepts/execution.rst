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
