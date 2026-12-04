Manage a deployment independently
=================================

Start from the experiment in :doc:`../getting-started/first-experiment` and
an onboarded target with capacity for that model. Inspect the resolved plan
and render the serving manifests before applying them.

.. code-block:: bash

   bflow experiment resolve smoke.yaml --format json
   bflow deploy render smoke.yaml -o ./release

Inspect ``release/rendered-manifests/preview.yaml``. Passing the same bundle to apply verifies the preview digest before requesting capacity. For llm-d the first render also needs
access to the selected guide and chart, or a populated local Git cache.
Prepare the platform and weights, then create a serving release.

.. code-block:: bash

   bflow platform setup smoke.yaml
   bflow model download smoke.yaml
   bflow deploy apply smoke.yaml --bundle ./release
   bflow deploy wait --deployment-ref ./release/deployment-ref.json

Keep the reference written by apply. It identifies exactly which release owns
the resources and reservation, including after a partial apply. Use the same
reference for a benchmark and both kinds of evidence collection.

.. code-block:: bash

   bflow benchmark run --deployment-ref ./release/deployment-ref.json --bundle ./run
   bflow collect artifacts --deployment-ref ./release/deployment-ref.json --bundle ./run
   bflow collect metrics --deployment-ref ./release/deployment-ref.json --bundle ./run
   bflow report run ./run

Use the reference again to release the GPUs. From a new shell, list releases
and pass a release name and its execution namespace to ``deploy wait`` or
``deploy delete``.

.. code-block:: bash

   bflow deploy list
   bflow deploy delete --deployment-ref ./release/deployment-ref.json
   bflow platform status smoke.yaml

Use ``bflow platform teardown smoke.yaml`` when removing the shared platform.
Other serving reservations on the same target must drain first.


Benchmark an existing endpoint
------------------------------

This example runs GuideLLM on your laptop against an OpenAI-compatible server
at ``http://127.0.0.1:8000``. Install GuideLLM 0.7.3 in the environment where
you run ``bflow``. Use the server's root URL and its served model name in
``external.yaml``. The smoke profile runs one concurrent request stream for
up to a minute and uses the model's Hugging Face tokenizer.

.. code-block:: yaml
   :caption: external.yaml

   apiVersion: benchflow.io/v1alpha1
   kind: Experiment
   metadata:
     name: external-smoke
   spec:
     model:
       name: Qwen/Qwen3-0.6B
     deployment_profile: vllm
     benchmark_profile: guidellm-smoke
     metrics_profile: default
     target:
       base_url: http://127.0.0.1:8000
       endpoint_scope: external

.. code-block:: bash

   bflow experiment resolve external.yaml --format json > external-plan.json
   bflow benchmark run external-plan.json --bundle ./external-run
   bflow report run ./external-run

Open ``external-run/reports/run.html`` to see the measurements. The target
and smoke profile in this example use the local executor and need no cluster
credentials.
