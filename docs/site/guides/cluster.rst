Install and onboard a cluster
=============================

The control plane runs Tekton and the admission controller. A target hosts the
model and runs Jobs that need its network or volumes. An execution namespace
contains the PipelineRuns and their scoped credentials. These roles can share
a cluster.

For an installation, use a cluster administrator context and supply the
credentials and storage required for the selected workloads.
Set the tracking service URI and credentials in the control environment or
provision the tracking Secret in the control namespace. The namespace role
binds tracking and object-store credentials to the execution namespace and
the Hugging Face Secret to model download where needed. Choose storage
classes that satisfy the requested claims. Check the names and credentials
before registering additional targets.

Single cluster
--------------

.. code-block:: bash

   bflow bootstrap
   bflow cluster list

Management cluster and a GPU target
-----------------------------------

Start from the management cluster context. Give the target a stable name
when registering its kubeconfig, then onboard the team's execution namespace.

.. code-block:: bash

   bflow bootstrap control-plane
   bflow bootstrap target --name gpu-1 --kubeconfig ./gpu-1.kubeconfig
   bflow bootstrap namespace team-a --target gpu-1
   bflow cluster status

Set ``spec.execution.namespace`` to select the PipelineRun namespace. Set
``spec.namespace`` to select where the model runs. Use ``--cluster gpu-1``
on the experiment to choose the registered target. Kubeconfig files are
credentials. Keep them out of source control and run bundles.


To use separate management and model namespaces, pass
``--control-namespace`` before the role and ``--deployment-namespace`` to
the namespace role. The execution results and target results claims can have
different names on different clusters.

.. code-block:: bash

   bflow bootstrap --control-namespace bflow-system namespace team-a --target gpu-1 --deployment-namespace team-a-models --models-pvc team-models --results-pvc team-results --target-results-pvc gpu-results

Successful onboarding creates the namespace configuration, runner access,
queue and claims. Use ``bflow cluster --control-namespace bflow-system status``
to inspect the registered target and active reservations.

Registration records the target name, control namespace identity and
coordination namespace in ``kube-public/benchflow-target-registration``.
Standalone mutations check that identity before acquiring an owner. For an
unregistered target, the operator using a direct kubeconfig needs permission
to get that named ConfigMap. On registered targets the registration command
installs the required scoped read access. See :doc:`upgrading` when upgrading
an existing target.
