CLI reference
#############

These commands, options and defaults are generated from the installed
``bflow`` command tree. Run any command with ``--help`` for its local version.

.. rubric:: Output

A command's result goes to stdout. Progress, warnings, errors and the output
of underlying tools go to stderr, so a script can read stdout directly.

.. rubric:: Environment defaults

``BENCHFLOW_PROFILES_DIR``
   Directory to search first for named profiles. Use ``--profiles-dir`` to
   select a different catalog for one command. See :doc:`../concepts/profiles`.

``BENCHFLOW_NAMESPACE``
   Execution namespace for a new Experiment without ``spec.execution.namespace``
   and for independent deploy, platform and target model commands. It also
   scopes execution and release lookups by name. With direct pod or Prometheus
   collection it can supply the workload namespace. An explicit namespace wins.
   On ``experiment validate|resolve|render|run``, use
   ``--set execution.namespace=NAME`` to select the execution namespace once.
   ``--workload-namespace`` selects where the model runs (``spec.namespace``).

``BENCHFLOW_CLUSTER``
   Registered target name for new Experiments and standalone commands that
   accept ``--cluster``, including ``local``. An explicit ``--cluster``, a direct
   target kubeconfig, or a target selected in the Experiment takes precedence.
   Without a selection, an onboarded namespace uses its configured default target.
   Saved RunPlans, packs, PipelineRuns and deployment reference files use their
   recorded targets and namespaces when these environment variables change.

``KUBECONFIG``
   Kubeconfig used by the Kubernetes client. Its current context selects the
   cluster for a direct connection. A managed Experiment can select a registered
   remote target on that control plane.

``BENCHFLOW_CONTROL_NAMESPACE``
   Default for ``--control-namespace`` on ``bflow bootstrap`` and ``bflow cluster``.
   The built-in default is ``benchflow``.

``MLFLOW_TRACKING_URI``
   Tracking store for ``bflow mlflow publish`` and ``bflow mlflow download``.
   Use ``--tracking-uri`` to select a store for one transfer.

.. contents:: Command groups
   :local:
   :depth: 1
