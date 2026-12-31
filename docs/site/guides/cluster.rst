Install and onboard a cluster
=============================

The control cluster runs Tekton and Kueue. Its execution namespaces hold the
PipelineRuns. The target cluster hosts the serving pods, model PVC and Jobs that
need the target network or storage. A single cluster can perform both roles.

Use a cluster administrator context for bootstrap. Configure the tracking URI
and credentials on the control cluster, or provision the tracking Secret in
its control namespace. Onboarding gives the execution namespace its tracking
and object-store credentials and the workload namespace its Hugging Face Secret.

One cluster
-----------

With the current kubeconfig pointing to the experiment cluster, install all
three roles in the default ``benchflow`` namespace.

.. code-block:: bash

   bflow bootstrap
   bflow cluster list

To choose the control namespace or use a team's existing storage, install the
roles explicitly. This example runs Tekton in ``team-a`` and serves models
from the existing ``model-library.v2`` PVC in ``model-store``.

.. code-block:: bash

   bflow bootstrap --control-namespace bflow-system control-plane
   bflow bootstrap --control-namespace bflow-system target --name local
   bflow bootstrap --control-namespace bflow-system namespace team-a --target local --deployment-namespace model-store --models-pvc model-library.v2

Repeat the namespace command for each team. Use the same execution and
deployment namespace when the PipelineRun and serving pods belong together.
Onboarding creates missing namespaces and claims. It preserves existing
namespaces, PVC specifications and data. The storage class, size and access
mode options apply when creating a claim. PVCs belong to their namespace.
Select the namespace that owns the claim, even when Tekton runs elsewhere.

Set ``spec.execution.namespace`` in the Experiment to choose the execution
namespace. Set ``spec.namespace`` to select an onboarded workload namespace.
Select ``--cluster local`` when more than one target is available. The resolved
RunPlan records these bindings before submission.

Management cluster and remote targets
-------------------------------------

From the management context, install the control plane once. Each registered
target has its own name, kubeconfig Secret and Kueue ClusterQueue. An execution
namespace can use multiple targets. Onboard it for each one it needs.

.. code-block:: bash

   export KUBECONFIG=./management.kubeconfig
   bflow bootstrap --control-namespace bflow-system control-plane
   bflow bootstrap --control-namespace bflow-system target --name gpu-west --kubeconfig ./gpu-west.kubeconfig --coordination-namespace gpu-coordination
   bflow bootstrap --control-namespace bflow-system target --name gpu-east --kubeconfig ./gpu-east.kubeconfig
   bflow bootstrap --control-namespace bflow-system namespace team-a --target gpu-west --deployment-namespace model-store --models-pvc model-library.v2
   bflow bootstrap --control-namespace bflow-system namespace team-a --target gpu-east
   bflow cluster --control-namespace bflow-system status

Select ``--cluster gpu-west`` or ``--cluster gpu-east`` when authoring an
Experiment. For a shell that usually submits from ``team-a`` to the west target,
set the following defaults. The target registration supplies its workload
namespace unless the Experiment or deployment profile selects one explicitly.

.. code-block:: bash

   export BENCHFLOW_NAMESPACE=team-a
   export BENCHFLOW_CLUSTER=gpu-west
   bflow experiment list

Use ``--results-pvc`` for the execution claim and
``--target-results-pvc`` for Jobs on the target. For a target already prepared
with accelerators and monitoring, ``bflow cluster register`` installs the
registration and queue. Keep kubeconfig files out of source control and run
bundles.

Manage results storage
----------------------

Each execution keeps its bundle in a directory named after its PipelineRun on
the execution namespace's results claim. BenchFlow does not remove it, even
after publication, so that ``bflow experiment results`` can recover the
evidence. Size the claim with ``--results-size`` for the runs you expect to
keep, and monitor its usage. To free space, delete the directories of finished
runs you have published or downloaded. Leave ``.benchflow-replay/`` in place
while sealed runs are queued or active, since they read their inputs from it.

Run locally on a managed target
-------------------------------

Registering a remote target leaves Tekton on the management cluster. To also
submit runs directly on ``gpu-west``, switch to its kubeconfig, install a
control plane there, register ``local``, and onboard a local execution namespace.

.. code-block:: bash

   export KUBECONFIG=./gpu-west.kubeconfig
   bflow bootstrap --control-namespace west-system control-plane
   bflow cluster --control-namespace west-system register --name local
   bflow bootstrap --control-namespace west-system namespace west-team --target local --deployment-namespace model-store --models-pvc model-library.v2
   bflow cluster --control-namespace west-system status

Select ``--cluster local`` from ``west-team`` on the target. Operators on the
management cluster can continue using ``--cluster gpu-west`` from ``team-a``.
The reverse installation order also works. The second registration discovers
the same physical coordination namespace. It can join once the first
controller has synchronized its reservations. See :doc:`upgrading` for installations
from earlier versions.

Both Kueue controllers claim capacity in a shared target-side ConfigMap before
granting admission. Compatible workloads can share GPUs across control planes.
Pending deployments and retained releases count towards capacity, and an
exclusive platform teardown waits for users of either controller to drain.
A disconnected controller's grants stay on the target until their owner
reconciles them. Each control plane uses its own credentials and execution
records. A local run needs access to its target and the services it uses.

Release retained capacity
-------------------------

A standalone deployment or a release retained with ``stages.cleanup: false``
holds its allocation until cleanup completes. These reservations have no
expiry. The model can keep serving after the CLI exits or a PipelineRun ends.
Use the owning control plane's context to find the release and its execution
namespace, including after a partial deployment.

.. code-block:: bash

   bflow cluster --control-namespace bflow-system status
   bflow deploy list --namespace team-a

When the release is ready to retire, replace ``RELEASE`` with its recorded
name. Check the allocation again after deletion.

.. code-block:: bash

   bflow deploy delete RELEASE --namespace team-a
   bflow cluster --control-namespace bflow-system status

If the owning controller is disconnected, restore its target access so it
can reconcile the outstanding grants. A release held by a different control
plane must be retired through that plane.

Use preloaded model files
-------------------------

Choose the models claim during namespace onboarding. A deployment profile
describes the directory inside that claim. For example, if the PVC already
contains the files in ``/weights/Qwen3-0.6B`` relative to its root, set these
fields in the profile.

.. code-block:: yaml

   spec:
     model_storage:
       cache_dir: /weights
       model_subpath: Qwen3-0.6B

Use ``model_subpath: "."`` when the files are directly in ``cache_dir``.
A sealed RunPlan verifies the model files against its pinned content hashes
and prepares its revision-specific serving path under
``<cache_dir>/benchflow-revisions/``. An existing verified snapshot can
serve from a read-only claim. Creating a snapshot needs writable space.
Matching preloaded files supply it locally. A fresh plan still resolves the
upstream revision and file manifest when it is sealed. For replay with detached inputs
or a fully offline target, see :ref:`saved-run-plans`.

For standalone operations and the inputs each command requires, see
:doc:`lifecycle` and :doc:`../concepts/execution`.
