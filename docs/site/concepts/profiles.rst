Profiles and overrides
======================

Use ``bflow profiles list`` to find deployment, benchmark, collection and
report-metrics profiles. Use ``bflow profiles show NAME --kind deployment``
to see resolved values. An installed CLI carries its built-in catalog.

An additional catalog can extend a built-in or another profile of the same
kind. Names must be unique within a kind. For example, save this YAML inside
a directory named ``team-profiles``.

.. code-block:: yaml

   apiVersion: benchflow.io/v1alpha1
   kind: DeploymentProfile
   metadata:
     name: team-vllm
   extends: vllm
   spec:
     runtime:
       replicas: 1
       tensor_parallelism: 1

.. code-block:: bash

   bflow profiles show team-vllm --profiles-dir ./team-profiles
   bflow experiment resolve smoke.yaml --set overrides.scale.replicas=2

Mappings merge by key, lists replace the inherited list and ``null`` removes
an inherited key. Only one parent is permitted. You can also set
``BENCHFLOW_PROFILES_PATH`` to a platform-separated list of profile directories.
An explicit ``--profiles-dir`` selects the additional directory for that command.

``--set`` accepts YAML values under ``overrides``, ``model_overrides``, ``stages``,
``mlflow``, ``execution``, ``target`` and ``target_cluster``. You can also set
``service_account`` or ``ttl_seconds_after_finished``. Paths are relative to the experiment's
``spec``. Quote values containing brackets or shell metacharacters. Escape a
literal dot in a mapping key with a backslash. Apply these overrides to the
Experiment before saving its RunPlan.

For the repository's EPP tracing and KV fallback campaigns, pass
``--profiles-dir studies/profiles`` when resolving their experiments.

Repeat a model or profile flag to select several values when defining an
experiment entirely on the command line. The following prints two RunPlans.

.. code-block:: bash

   bflow experiment resolve --model model-a --model model-b --deployment-profile vllm --benchmark-profile guidellm-smoke --metrics-profile default --format json

.. _saved-run-plans:

What a saved RunPlan preserves
------------------------------

A full Experiment RunPlan records the model ID, resolved deployment and
benchmark settings, metrics queries, stages, storage and target references.
BenchFlow reloads these values directly. Editing the profiles later affects
future Experiment resolution. To change a saved selection, edit the
Experiment and resolve it again.

``bflow experiment resolve`` and ``render`` work offline. The plan they print
uses the resource names available from the input and BenchFlow defaults.
Submitting an Experiment reads the execution namespace's onboarded target,
storage claims, Secret names and service accounts. Submitting a
saved RunPlan uses its recorded names. To inspect the settings a managed
run actually used, retrieve its bundle with ``bflow experiment results`` and
open ``metadata/run-plan.json``.

``bflow experiment rerun`` selects failed executions by default. Use
``--status all`` to repeat a completed run or all completed children of a
matrix. Each execution gets a new name, a new release name when deploying,
and a fresh admission decision against current target capacity.

Tekton looks up the installed Pipeline and Tasks by name. Rerun reuses the
original runner image parameter when present. Override it with
``--benchflow-image`` or ``BENCHFLOW_IMAGE``. An omitted parameter takes the
installed Pipeline default, which ships as ``:latest``. Pin runner and serving
images by digest when their exact contents matter.

Model download reuses a complete cache or fetches the Hugging Face model ID.
The plan stores no weight revision. Keep the weights used for the measurement.
llm-d resolves its configured Git ref when rendering and records the resulting
commit in ``rendered-manifests/llm-d-revision.txt``.
