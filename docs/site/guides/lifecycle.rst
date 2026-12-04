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

To benchmark an existing external endpoint from a laptop, install the chosen
benchmark tool locally, set ``spec.target.base_url`` to its root URL and
``spec.target.endpoint_scope`` to ``external``. Use the saved RunPlan with
``bflow benchmark run runplan.json --bundle ./run``. Target-side captures
or mounts can still require a target Job.

Use the reference again to release the GPUs. From a new shell, list releases
and pass a release name and its execution namespace to ``deploy wait`` or
``deploy delete``.

.. code-block:: bash

   bflow deploy list
   bflow deploy delete --deployment-ref ./release/deployment-ref.json
   bflow platform status smoke.yaml

Use ``bflow platform teardown smoke.yaml`` when removing the shared platform.
Other serving reservations on the same target must drain first.
