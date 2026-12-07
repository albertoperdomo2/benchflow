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
literal dot in a mapping key with a backslash. A saved RunPlan is immutable.

For the repository's EPP tracing and KV fallback campaigns, pass
``--profiles-dir studies/profiles`` when resolving their experiments.

Repeat a model or profile flag to select several values when defining an
experiment entirely on the command line. The following prints two RunPlans.

.. code-block:: bash

   bflow experiment resolve --model model-a --model model-b --deployment-profile vllm --benchmark-profile guidellm-smoke --metrics-profile default --format json
