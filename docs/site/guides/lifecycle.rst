Manage a deployment independently
=================================

If you already have an inference URL, start with the
:ref:`laptop endpoint quickstart <existing-endpoint-quickstart>`.
To create a release yourself, select the model and a deployment profile with
the desired GPU count and storage. These commands use the one-GPU
``team-vllm`` profile from :doc:`../concepts/profiles` and an onboarded
target named ``gpu-1`` in execution namespace ``team-a``.

.. code-block:: bash

   export BENCHFLOW_PROFILES_PATH=./team-profiles
   bflow deploy render --model Qwen/Qwen3-0.6B --deployment-profile team-vllm --namespace team-a --cluster gpu-1 -o ./release
   bflow model download --model Qwen/Qwen3-0.6B --deployment-profile team-vllm --namespace team-a --cluster gpu-1
   bflow deploy apply --model Qwen/Qwen3-0.6B --deployment-profile team-vllm --namespace team-a --cluster gpu-1 --bundle ./release
   bflow deploy wait --deployment-ref ./release/deployment-ref.json

Inspect ``release/rendered-manifests/preview.yaml`` before apply. Passing
the same release directory verifies the preview before applying resources.
llm-d rendering also needs the selected guide and chart, or a populated Git
cache. Use ``--metrics-profile`` at creation time when the serving platform
needs instrumentation specified by that profile.

The saved reference identifies the release, even after a partial apply.
Choose a benchmark profile when you want to measure it. The benchmark records
the time window that Prometheus will query. Run another benchmark on the
same release by giving it a fresh bundle directory.

.. code-block:: bash

   bflow benchmark run --deployment-ref ./release/deployment-ref.json --benchmark-profile guidellm-smoke --bundle ./run
   bflow collect artifacts --deployment-ref ./release/deployment-ref.json --bundle ./run
   bflow collect metrics --deployment-ref ./release/deployment-ref.json --metrics-profile default --bundle ./run
   bflow report run ./run
   bflow deploy delete --deployment-ref ./release/deployment-ref.json

Use ``bflow deploy list`` to find a release from another shell. A release
name and its execution namespace can also identify the owner. For an
Experiment-created release, its reference already supplies the original
benchmark and metrics profiles. Creating a fresh deployment for each
benchmark remains the normal managed experiment lifecycle.

Collect from a workload you did not deploy
------------------------------------------

With read access to a Kubernetes namespace, select the serving pods by label.
The archive includes redacted pod manifests and available container logs.
Use the current kubeconfig or select one with ``--target-kubeconfig``.

.. code-block:: bash

   bflow collect artifacts --namespace team-models --selector app=my-server --bundle ./evidence

For Prometheus, select a metrics profile and a reachable base URL.
The built-in ``default`` queries take a workload namespace and a release
name. A custom profile with a fixed query such as ``up`` needs neither.
Additional named query variables can be supplied with ``--query-value NAME=VALUE``.
For authenticated HTTP access, set ``PROMETHEUS_BEARER_TOKEN`` in the calling environment.

.. code-block:: bash

   bflow collect metrics --metrics-profile default --prometheus-url https://prometheus.example.org --namespace team-models --release my-server --start 2026-12-01T10:00:00Z --end 2026-12-01T10:05:00Z --bundle ./evidence
   bflow report metrics ./evidence -o infrastructure.html
   bflow bundle validate ./evidence

Supply both timestamps for a new bundle, or use the window already recorded
in a benchmark bundle. Collection can supplement a failed or successful run
and preserves its original outcome. A repeat of the same completed request
reuses its files. Use a fresh directory for a different workload or time
range. The bundle can be published and restored through :doc:`publish`.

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
