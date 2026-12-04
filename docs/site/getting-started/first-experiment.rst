Resolve and submit an experiment
================================

An experiment selects a model and three profiles. You can resolve and render
it on a laptop before you have cluster credentials. This small example uses a
direct vLLM deployment and a GuideLLM smoke benchmark.

.. code-block:: yaml
   :caption: smoke.yaml

   apiVersion: benchflow.io/v1alpha1
   kind: Experiment
   metadata:
     name: qwen-smoke
   spec:
     model:
       name: Qwen/Qwen3-0.6B
     deployment_profile: vllm
     benchmark_profile: guidellm-smoke
     metrics_profile: default
     overrides:
       scale:
         replicas: 1
         tensor_parallelism: 1

.. code-block:: bash

   bflow experiment validate smoke.yaml
   bflow experiment resolve smoke.yaml --format json > runplan.json
   bflow experiment render runplan.json > pipelinerun.yaml

Check the namespace, runtime image and GPU requests in the rendered manifest.
Once the target and namespace are onboarded, submit the experiment from a
shell with access to the execution cluster. Submitting the Experiment reads
the onboarded namespace settings. Submitting a saved RunPlan uses the
resource names already recorded in that plan.

.. code-block:: bash

   bflow experiment run smoke.yaml
   bflow experiment list --namespace benchflow

Use the execution name printed by ``run`` with ``bflow experiment watch``.
Use :doc:`../reference/troubleshooting` if admission or a step takes longer
than expected.
