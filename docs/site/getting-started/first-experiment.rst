Resolve and submit an experiment
================================

An experiment selects a model and three profiles. You can resolve and render
it on a laptop with access to the image registry and model repository. Install
``skopeo`` to resolve the runner and serving image tags. This small example uses a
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

``bflow experiment create`` writes a file like this one from the same options as
``experiment run``, and only if it resolves. Start from an existing Experiment by
naming it, for example ``bflow experiment create smoke.yaml --name longer --timeout
2h -o longer.yaml``.

``validate`` prints the settings that every run shares and, for a matrix, one
row per run with only what differs. It warns when runs are identical, which
happens when a list repeats a value or when ``model_overrides`` sets the same
field as a list in ``overrides`` and takes precedence. Check the GPU count and the offered load
there, then the namespace and runtime image in the rendered manifest.
Once the target and namespace are onboarded, submit the experiment from a
shell with access to the execution cluster. Submitting the Experiment reads
the onboarded namespace settings. Submitting a saved RunPlan uses the
resource names already recorded in that plan. See :ref:`saved-run-plans`
for what replay preserves.

.. code-block:: bash

   bflow experiment run smoke.yaml
   bflow experiment list --namespace benchflow

Use the execution name printed by ``run`` with ``bflow experiment status`` for
its current state, settings, tasks and suggested next command, or with ``bflow experiment
watch`` to follow it. Add ``--timeout SECONDS`` to stop watching after a while.
The execution continues.
Use :doc:`../reference/troubleshooting` if admission or a step takes longer
than expected.

After the run finishes, copy its retained evidence from the execution namespace
to a new or empty local directory. Replace ``RUN_NAME`` with the printed name.

.. code-block:: bash

   bflow experiment results RUN_NAME --namespace benchflow -o ./saved
   bflow bundle validate ./saved
   bflow report run ./saved

For a matrix, the download writes one bundle per available child and a
``matrix.json`` index. An incomplete download returns an error and identifies
the available children and missing evidence in the index. Choose a child
directory when running ``bundle validate`` or ``report run``.
