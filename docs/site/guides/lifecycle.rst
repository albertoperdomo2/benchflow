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

Benchmark an existing endpoint
------------------------------

Run a benchmark from the machine that can reach the endpoint. Install the
load generator selected by the profile in that environment. The example uses
GuideLLM 0.7.3, the server's base URL and its served model name. The smoke
profile uses a single concurrent stream and the model's Hugging Face tokenizer.

.. code-block:: bash

   bflow benchmark run --target-url http://127.0.0.1:8000 --model Qwen/Qwen3-0.6B --benchmark-profile guidellm-smoke --bundle ./external-run
   bflow report run ./external-run

Open ``external-run/reports/run.html``. The bundle records the endpoint and
benchmark configuration in ``metadata/endpoint-benchmark.json``. This form
also accepts AIPerf, AgentX and Inference Perf profiles. Each benchmark
attempt uses a fresh bundle directory. Deployment-side captures and
deterministic replays that verify physical GPUs require a deployment reference
or a RunPlan.
