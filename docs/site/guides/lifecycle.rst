Manage a deployment independently
=================================

If you already have an inference URL, start with the
:ref:`laptop endpoint quickstart <existing-endpoint-quickstart>`.
To create a serving release, use the experiment in
:doc:`../getting-started/first-experiment` and an onboarded target with capacity
for that model. Inspect the resolved plan and render the serving manifests
before applying them.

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

Populate a local model cache
----------------------------

To download weights into a directory your machine can write, supply a Hugging
Face model ID and the cache root. This operation needs access to the model
repository, including ``HF_TOKEN`` for a gated model.

.. code-block:: bash

   bflow model download --model Qwen/Qwen3-0.6B --models-storage-path ./cache

The command prints the prepared directory, ``cache/models/Qwen-Qwen3-0.6B``
in this example. For a managed release, ``bflow model download smoke.yaml``
uses the Experiment's configured models volume.


Manage only platform prerequisites
----------------------------------

For RHOAI or llm-d, select a deployment profile to manage shared
prerequisites. A registered target uses its onboarded execution and
coordination namespaces. On an unregistered target with a direct kubeconfig, choose
the target's journal namespace explicitly. The setup and teardown commands
use the same ownership and reservation checks as an experiment.

.. code-block:: bash

   bflow platform setup --deployment-profile rhoai-distributed-default --namespace team-a --cluster gpu-1
   bflow platform status --deployment-profile rhoai-distributed-default --namespace team-a --cluster gpu-1
   bflow platform teardown --deployment-profile rhoai-distributed-default --namespace team-a --cluster gpu-1

For direct target access, use ``--target-kubeconfig ./gpu.kubeconfig`` in
place of ``--cluster gpu-1``. Add ``--metrics-profile`` when provisioning
shared tracing. An LMCache setup also requires its model name and a profile
with a compatible runtime image. Direct vLLM releases use ``deploy`` and
have no shared platform prerequisites.
