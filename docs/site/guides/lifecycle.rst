Manage a deployment independently
=================================

If you already have an inference URL, start with the
:ref:`laptop endpoint quickstart <existing-endpoint-quickstart>`.
To create a release yourself, select the model and a deployment profile with
the desired GPU count and storage. These commands use the one-GPU
``team-vllm`` profile from :doc:`../concepts/profiles` and an onboarded
target named ``gpu-1`` in execution namespace ``team-a``.

.. code-block:: bash

   export BENCHFLOW_PROFILES_DIR="$PWD/team-profiles"
   bflow deploy render --model Qwen/Qwen3-0.6B --deployment-profile team-vllm --namespace team-a --cluster gpu-1 -o ./release
   bflow model download --model Qwen/Qwen3-0.6B --deployment-profile team-vllm --namespace team-a --cluster gpu-1
   bflow deploy apply --model Qwen/Qwen3-0.6B --deployment-profile team-vllm --namespace team-a --cluster gpu-1 --bundle ./release
   bflow deploy wait --deployment-ref ./release/deployment-ref.json

Inspect ``release/rendered-manifests/preview.yaml`` before apply. Passing
the same release directory verifies the preview before applying resources.
llm-d rendering reads its configured Git source and charts. An llm-d profile
with hostPath volumes also reads the target namespace's security settings.
Supply ``--metrics-profile`` at creation time to enable serving features such
as tracing or llm-d EPP profiling. The owner records those settings so a
later benchmark can identify the instrumentation that was deployed.

The saved reference identifies the release, even after a partial apply.
Choose a benchmark profile when you want to measure it. The benchmark records
the measurement window and serving instrumentation. Prometheus collection
runs separately and needs a query profile and a reachable service. Select
the profile at collection time, as below. Give each new benchmark its own
bundle directory.

.. code-block:: bash

   bflow benchmark run --deployment-ref ./release/deployment-ref.json --benchmark-profile guidellm-smoke --bundle ./run
   bflow collect artifacts --deployment-ref ./release/deployment-ref.json --bundle ./run
   bflow collect metrics --deployment-ref ./release/deployment-ref.json --metrics-profile default --bundle ./run
   bflow report run ./run
   bflow deploy delete --deployment-ref ./release/deployment-ref.json

Use ``bflow deploy list`` to find a release from another shell. A release
name and its execution namespace can also identify the owner, for example
``bflow deploy wait my-release --namespace team-a``. A saved reference
already records its execution namespace. For an
Experiment-created release, its reference already supplies the original
benchmark and metrics profiles. Selecting a different benchmark on a sealed
release records the owner's replay digest, reuses its runner and matching
tokenizer, and seals the new workload inputs. Later collection reads that
measurement from ``metadata/run-plan.json``. To run it again, pass that file
to ``bflow benchmark run`` with a fresh bundle. For detached local files,
preload the target worker cache as described in :ref:`saved-run-plans`.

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
Supply additional query variables with ``--query-value NAME=VALUE``. For
authenticated HTTP access, set ``PROMETHEUS_BEARER_TOKEN`` in the calling
environment. An Experiment measuring an existing URL can use a profile
with self-contained queries such as ``up`` directly. For queries that depend
on the serving release, set ``spec.target.metrics_release_name`` to its actual
name. Set ``spec.stages.collect: false`` to skip collection for that run.

.. code-block:: bash

   bflow collect metrics --metrics-profile default --prometheus-url https://prometheus.example.org --namespace team-models --release my-server --start 2026-12-01T10:00:00Z --end 2026-12-01T10:05:00Z --bundle ./evidence
   bflow report metrics ./evidence -o infrastructure.html
   bflow bundle validate ./evidence

Supply both timestamps for a new bundle, or use the window already recorded
in a benchmark bundle. Collection can supplement a failed or successful run
and preserves its original outcome. A repeat of the same completed request
reuses its files. Use a fresh directory for a different workload or time
range. ``report metrics`` uses the dashboard panels that match the archive
and plots each remaining query by its stored name. This also works for a
custom metrics profile. The bundle can be published and restored through
:doc:`publish`.

To plot a saved trace export by itself, give ``report run`` the local
directory containing ``traces/trace-summary.json`` and ``traces/traces.jsonl.gz``.
A portable bundle can identify the trace directory through its manifest.
The report uses the numeric spans in the export and can be generated offline.

.. code-block:: bash

   bflow report run ./trace-export -o traces.html

Populate a model cache
----------------------

To download weights into a directory your machine can write, supply a Hugging
Face model ID and the cache root. This operation needs access to the model
repository, including ``HF_TOKEN`` for a gated model.

.. code-block:: bash

   bflow model download --model Qwen/Qwen3-0.6B --models-storage-path ./cache

The command prints the prepared directory, ``cache/models/Qwen-Qwen3-0.6B``
in this example. To populate an onboarded target's models PVC, give the
registered target and its execution namespace. BenchFlow looks up the
workload namespace, claim and download credentials there.

.. code-block:: bash

   bflow model download --model Qwen/Qwen3-0.6B --namespace team-a --cluster gpu-1

For an existing claim on a direct target, supply its name, workload namespace
and kubeconfig. The caller creates and observes a download Job. Its container
uses the namespace's default service account, mounts the selected claim and
needs network access to the model repository. For gated weights, provide
the ``HF_TOKEN`` key in that namespace's ``huggingface-token`` Secret.

.. code-block:: bash

   bflow model download --model Qwen/Qwen3-0.6B --models-pvc shared-weights --namespace team-models --target-kubeconfig ./gpu.kubeconfig

Supply a deployment profile when its cache layout, storage claim or helper
placement is part of the desired setup. For example, you can populate the
``rhoai-lmcache-smoke`` cache before choosing the LMCache serving image.

.. code-block:: bash

   bflow model download --model Qwen/Qwen3-0.6B --deployment-profile rhoai-lmcache-smoke --namespace team-a --cluster gpu-1

For a managed release, ``bflow model download smoke.yaml`` uses the
Experiment's configured models volume.


Manage only platform prerequisites
----------------------------------

For RHOAI or llm-d, select a deployment profile for setup. To inspect or
remove the installed platform, select the target. BenchFlow reads its
ownership record in the coordination namespace. On a registered target,
``--namespace`` selects the onboarded execution namespace. Teardown takes
an exclusive reservation and waits for active users to finish.

.. code-block:: bash

   bflow platform setup --deployment-profile rhoai-distributed-default --namespace team-a --cluster gpu-1
   bflow platform status --namespace team-a --cluster gpu-1
   bflow platform teardown --namespace team-a --cluster gpu-1

For an unregistered target, use ``--target-kubeconfig ./gpu.kubeconfig`` and
select the coordination namespace with ``--namespace``. You can also use
``bflow platform status`` or ``bflow platform teardown`` with the current
context. Supplying ``--deployment-profile`` on teardown guards the
operation by platform family. For example, a RHOAI profile preserves an
installed llm-d platform. An empty target needs no teardown. If the
ownership record is unclear or changes while teardown waits for admission,
BenchFlow preserves the installation. Inspect it with ``bflow platform status``
before retrying.

Add ``--metrics-profile`` to setup when provisioning shared tracing.
An LMCache setup also needs its model name and a profile with a compatible
runtime image. Direct vLLM releases use ``bflow deploy`` and need no shared
platform setup.
