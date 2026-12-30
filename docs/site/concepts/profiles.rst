Profiles and overrides
======================

Use ``bflow profiles list`` to find deployment, benchmark, collection and
report-metrics profiles. Use ``bflow profiles show NAME --kind deployment``
to see resolved values. In the listing, an absolute path identifies the active
file from a user or checkout catalog. Shipped paths are relative to the installed
catalog. Each profile is identified by its kind and name.
BenchFlow takes the first matching definition in this order.

1. The directory given by ``--profiles-dir`` for this command, or by
   ``BENCHFLOW_PROFILES_DIR`` for the shell. If both are unset, BenchFlow uses
   the directories in ``BENCHFLOW_PROFILES_PATH`` from left to right.
2. The ``profiles/`` directory of the BenchFlow checkout containing the current
   working directory. Outside a checkout, an editable or local-directory pip
   install also uses its source checkout while it is available.
3. The built-in catalog shipped in the wheel.

A directory can supply just the profiles you want to change. Other names
fall back to the remaining directories. Each directory may define a given
kind and name once. To add a profile derived from another, save this YAML
inside a directory named ``team-profiles``.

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

   export BENCHFLOW_PROFILES_DIR="$PWD/team-profiles"
   bflow profiles show team-vllm
   bflow experiment resolve smoke.yaml --set overrides.scale.replicas=2

Mappings merge by key, lists replace the inherited list and ``null`` removes
an inherited key. An override with no ``extends`` replaces the whole profile.
To change only a few fields on an existing profile, give your override the
same ``metadata.name`` as its parent and set ``extends`` to that name. It
inherits the next lower-priority definition. Put checkout overrides in
``profiles/``. The built-in definitions live in
``src/benchflow/assets/profiles/`` and are included in the wheel.
Use an absolute path for ``BENCHFLOW_PROFILES_DIR`` to keep using the same
catalog when you change working directories. For multiple directories,
separate entries in ``BENCHFLOW_PROFILES_PATH`` with ``:`` on Unix or ``;``
on Windows. A missing catalog is reported when a command looks up profiles.
Saved RunPlans use the profiles recorded at resolution.

``--set`` accepts YAML values under ``overrides``, ``model_overrides``, ``stages``,
``mlflow``, ``execution``, ``target`` and ``target_cluster``. You can also set
``service_account`` or ``ttl_seconds_after_finished``. Paths are relative to the experiment's
``spec``. Quote values containing brackets or shell metacharacters. Escape a
literal dot in a mapping key with a backslash. Apply these overrides to the
Experiment before saving its RunPlan.

A value in ``model_overrides`` replaces the same field in ``overrides`` for that
model. BenchFlow refuses a ``--set overrides`` value that this would discard.
Several smoke Experiments set the scale of their model this way. Change it there
instead.

.. code-block:: bash

   bflow experiment validate experiments/smoke/qwen3-06b-llm-d-smoke.yaml --set 'model_overrides.Qwen/Qwen3-0\.6B.scale.replicas=2'

``model_overrides`` holds one value per field. To vary such a field in a matrix,
set it to ``null`` there and give the list in ``overrides``.

For the repository's EPP tracing and KV fallback campaigns, pass
``--profiles-dir studies/profiles`` when resolving their experiments.

Repeat a model or profile flag to select several values when defining an
experiment entirely on the command line. The following prints two RunPlans.

.. code-block:: bash

   bflow experiment resolve --name smoke-matrix --model Qwen/Qwen3-0.6B --model Qwen/Qwen3-1.7B --deployment-profile vllm --benchmark-profile guidellm-smoke --metrics-profile default --format json

When an AIPerf or AgentX Experiment enables collection and benchmarking, the
resolved RunPlan includes the effective ``cpu-kv-offload`` report panels for
its archived Prometheus series. Its managed report uses those saved panels.
To replot a bundle with a different layout, pass a report-metrics profile
name or file to ``bflow report run --profile``. The same selector works with
``bflow report metrics`` and ``bflow report compare``.

.. _saved-run-plans:

What a saved RunPlan preserves
------------------------------

Resolving a new Experiment expands its effective profiles and seals its execution
inputs. Keep the resulting JSON or YAML. A collaborator can render or submit
it from an installed CLI after the original checkout and profiles have gone.

.. code-block:: bash

   bflow experiment resolve smoke.yaml --format json > run-plan.json
   bflow experiment validate run-plan.json
   bflow experiment render run-plan.json > pipelinerun.yaml
   bflow experiment run run-plan.json

The first execution and subsequent replays use the recorded runner and serving
image digests, embedded Tekton Pipeline and Task definitions, model and tokenizer
file inventories, and the selected workload. The inventory includes SHA-256
checksums. Workers check the bytes they use, including previously cached files.
For llm-d the plan also identifies its Git commit and Helm chart bytes. An
unavailable or changed input stops execution. Credentials stay in the target
environment. For a benchmark against an existing endpoint, BenchFlow can
attest to the client workload. The server operator controls the model behind that URL.

The standalone deployment command supports preprovisioned node-local models.
For example, the ``vllm-kimi-k3-tp8-dp4-ep32`` deployment reads serving weights
from ``/mnt/local/kimi-k3/models`` on four nodes and resolves its
``Inferact/Kimi-K3-DSpark`` draft from each node's offline Hub cache. The profile
records the mount and draft name. Sealing also requires a verified inventory of
the loose weights and the immutable draft commit on each host, so validation
rejects this profile before submission. Use the profile with ``bflow deploy apply`` on the prepared
target as described in :doc:`/guides/lifecycle`.

``experiment validate`` checks an Experiment locally and summarizes its runs.
Resolving an Experiment requires ``skopeo`` and access to the runner image
so BenchFlow can select its Linux platform and verify the image configuration.
Serving image tags are also resolved at this point. Model and dataset selection requires access to
the selected source. llm-d guide resolution also uses Git, Helm and Kustomize.
The router chart must have an OCI or HTTPS URL, and Kustomize bases must
live in the selected commit. Recipes with hostPath storage read the target
namespace's SCC annotations when rendering. Sealed llm-d runs require
established Gateway API and InferencePool CRDs. An Istio gateway also needs
a ready Istio install with ``ENABLE_GATEWAY_API_INFERENCE_EXTENSION=true``.
Prepare shared prerequisites with ``bflow platform setup`` before submitting.
RHOAI workloads that inherit operator templates need access to the target
that owns those templates. A saved plan can be validated or rendered
without any of those lookups. Choose the runner for a new plan with
``--benchflow-image`` or ``BENCHFLOW_IMAGE``. Use a runner built with support for the sealed plan
format. The Tekton installation must allow embedded Pipeline and Task specs.

Submitting a fresh Experiment reads onboarded namespace settings. A saved plan
uses the settings recorded at resolution. Each submission receives a fresh
execution identity, release name and Kueue admission decision. GPU hardware,
drivers, operators, external services and response timing still belong to the
target environment. Retrieve the executed plan with ``bflow experiment results``
and inspect ``metadata/run-plan.json``.

Offline replay
~~~~~~~~~~~~~~

Export a pack while the recorded inputs are available. This can require
substantial space for model weights and multi-architecture images.

.. code-block:: bash

   bflow experiment pack run-plan.json --output ./replay-pack
   bflow experiment validate ./replay-pack

Copy the directory to another machine and validate it there. It contains
``run-plan.json``, content-addressed input blobs, an OCI layout for each image,
and a Git bundle for each selected llm-d commit. Portable file inputs up to a
combined 32 KiB fit in the plan itself. Larger local workloads travel in the pack.

Local commands accepting a RunPlan can take the pack directory directly. For
cluster execution, preload the cache on the volumes visible to the workers and
import the image layouts into registries accessible to the nodes. A registry
mirror must serve the original digests. For each recorded image, substitute its
hexadecimal digest and mirror repository in the following command.

.. code-block:: bash

   skopeo copy --all --preserve-digests oci:./replay-pack/images/DIGEST:replay docker://MIRROR/REPOSITORY:replay

Preload the input blobs on the target models claim and the llm-d recipe and
chart on the execution results claim. Each uses the ``.benchflow-replay/``
subdirectory. See :doc:`execution` for the worker bindings.
After provisioning the volumes and registry mirror, submit the verified pack.

.. code-block:: bash

   bflow experiment run ./replay-pack

Run just the sealed benchmark from a laptop with a local Podman or Docker engine.
The runner must support the recorded Linux platform, including emulation on a
laptop with a different CPU architecture. Its host network must reach the exact
endpoint in the plan. Loopback endpoints, including port forwards, require the
container's loopback interface to reach that same laptop. BenchFlow checks this
before sending load. Registered internal Services still use a target-cluster Job.

.. code-block:: bash

   bflow benchmark run run-plan.json --bundle ./measurement
   bflow benchmark run ./replay-pack --bundle ./offline-measurement

The image workflow builds for Linux AMD64 and ARM64. Earlier releases such as
``v0.12.2`` provide only an AMD64 runner. When sealing a runner index that
offers both architectures, BenchFlow selects the AMD64
child digest. To seal a native ARM64 run, specify its Linux ARM64 child
manifest digest as the runner image. A saved plan selects its exact runner image digest. The engine can use an
existing image or pull that digest. A replay pack can also load the verified
archived runner into the engine with ``skopeo`` and serve its input blobs
locally. Each execution requires a fresh measurement bundle. Endpoint-only
commands with an explicit URL, model and profile use the installed native client.

Historical plans
~~~~~~~~~~~~~~~~

Saved v1alpha1 RunPlans retain their original contract. They can still be read,
rendered and submitted, and their recorded profile values survive changes to the
catalog. Their original image and input bytes cannot be reconstructed from their
names alone. Resolve the original Experiment to start a new sealed lineage.
``bflow experiment rerun`` selects failed executions by default. Use
``--status all`` to repeat a completed run or a saved pre-submission PipelineRun.
