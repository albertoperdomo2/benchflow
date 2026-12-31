CLI reference
#############

These commands, options and defaults are generated from the installed
``bflow`` command tree. Run any command with ``--help`` for its local version.

.. rubric:: Output

A command's result goes to stdout. Progress, warnings, errors and the output
of underlying tools go to stderr, so a script can read stdout directly.

Commands that return a result accept ``--format json``. Stdout then holds that
one JSON document. A result that is a saved input, such as a RunPlan, keeps its
own schema. If a command fails, the last line of stderr is one JSON object:

.. code-block:: json

   {"error": {"code": "not_found", "message": "PipelineRun smoke-x in namespace team was not found", "retryable": false, "next": "bflow experiment list --namespace team"}}

``next`` is the command that helps to continue, or ``null``. ``retryable`` is
true when the same command can succeed later without a change. ``code`` is one of:

``usage``
   The arguments are wrong. The exit code is 2.
``invalid_input``
   An Experiment, profile, RunPlan or bundle is malformed.
``not_found``
   A named execution, release, profile or file does not exist.
``conflict``
   The object's current state does not allow the operation.
``forbidden``, ``unauthorized``
   The cluster refused the credentials or their permissions.
``unavailable``, ``timeout``
   The cluster could not be reached, or a wait ran out. Both are retryable.
``missing_tool``
   A required executable is not on ``PATH``.
``execution_failed``
   A followed execution finished without success.
``not_comparable``
   ``report compare`` printed an ``invalid`` verdict.
``command_failed``, ``failed``
   The operation or an underlying tool reported a failure.
``internal``
   BenchFlow has a bug. The traceback precedes the JSON line.

.. rubric:: Discovery

``bflow describe`` lists every command with its effect: ``read-only``,
``writes-local``, ``changes-remote`` or ``destructive``. Name a command, such as
``bflow describe experiment run``, for its arguments, options and the
Experiment fields that ``--set`` accepts. Add ``--format json`` to read either
from a program.

.. rubric:: Exit codes

``0`` for success, ``1`` for a failure, ``2`` for wrong arguments, ``124`` when
a wait ran out and ``130`` after an interrupt. ``bflow experiment watch`` uses
``124`` while the execution is still going and ``1`` once it has failed.
``bflow experiment status`` exits ``0`` whenever it could read the state.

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
