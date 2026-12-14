CLI reference
#############

These commands, options and defaults are generated from the installed
``bflow`` command tree. Run any command with ``--help`` for its local version.

.. rubric:: Environment defaults

``BENCHFLOW_PROFILES_DIR``
   Directory to search first for named profiles. Use ``--profiles-dir`` to
   select a different catalog for one command. See :doc:`../concepts/profiles`.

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
