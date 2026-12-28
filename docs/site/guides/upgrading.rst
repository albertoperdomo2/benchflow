Bring an existing experiment or run forward
===========================================

Experiments can still use the previous deployment profile names listed below.
Use the current names when editing or sharing YAML. Saved RunPlans and result
bundles contain their resolved inputs.

Direct vLLM deployments
-----------------------

Use the following deployment profile names in Experiment YAML and direct CLI
arguments. Custom deployment profiles for this platform use
``spec.platform: vllm``. Repository examples are under ``experiments/vllm/``.

.. list-table::
   :header-rows: 1

   * - Previous deployment profile
     - Current deployment profile
   * - ``rhaiis-raw-vllm``
     - ``vllm``
   * - ``rhaiis-py-spy-smoke``
     - ``vllm-py-spy-smoke``
   * - ``rhaiis-glm-5-2-fp8-h200-node2``
     - ``vllm-glm-5-2-fp8-h200-node2``
   * - ``rhaiis-kimi-k3-tp8-dp4-ep32``
     - ``vllm-kimi-k3-tp8-dp4-ep32``

The loader translates the old platform identifier in saved RunPlans. It
preserves the original release name and recorded profile identity so an
existing release or historical result can still be identified.

llm-d releases
--------------

Running a saved plan pinned to llm-d before v0.9.0 requires resolving its
source Experiment again with a supported deployment profile. Validation names
the obsolete ref. The command below resolves the migrated quickstart and
renders the immutable plan for review.

.. code-block:: bash

   bflow experiment resolve experiments/smoke/qwen3-06b-llm-d-smoke.yaml --format json > runplan.json
   bflow experiment render runplan.json

Analysis of a historical run uses its retained evidence. It requires no
llm-d checkout, running deployment or compatible serving image.

Study catalogs
--------------

The llm-d EPP tracing and KV fallback campaigns, and the RHOAI Qwen 3.6
tracing reproduction, live under ``studies/experiments/`` in the repository.
The hardware placement and pinned images are recorded in ``studies/profiles/``.
Keep the catalog with your copy of the experiment.

.. code-block:: bash

   bflow experiment validate studies/experiments/llm-d/epp-tracing/epp-tracing-v1-primary.yaml --profiles-dir studies/profiles
   bflow experiment validate studies/experiments/rhoai/tracing/qwen36-35b-vllm-027-traces-70pct.yaml --profiles-dir studies/profiles

For a prepared runtime image, set the deployment profile's ``runtime.image``
or use ``--set overrides.images.runtime=IMAGE`` on the Experiment command.
Deploying the three LMCache examples requires a compatible serving image.
You can prepare the weights on the profile's model PVC first. See
:doc:`lifecycle`.

Refresh registered targets
--------------------------

Upgrade the existing control plane and re-register each target under its
original name and coordination namespace. Use a runner image containing the
updated capacity controller. Registration refreshes the ClusterQueue and
grants access to the target admission ConfigMap. On its first successful
reconciliation, the controller records its active reservations there,
including retained deployments and zero-GPU operations.

.. code-block:: bash

   bflow bootstrap --control-namespace bflow-system control-plane
   bflow cluster --control-namespace bflow-system register --name gpu-1 --coordination-namespace gpu-coordination --kubeconfig ./gpu-1.kubeconfig

For a target on the control cluster, use ``--name local`` and omit
``--kubeconfig``. The other control plane can join once the incumbent
controller has acknowledged that synchronization. If registration reports
that it is waiting for the incumbent, check that controller's rollout and
target access, then repeat registration. Keep both controllers on a version
that supports shared admission while both memberships are active.

Use the registered name for operations that reserve capacity. Direct target
credentials also support inspecting status and recovering an existing release.
The :doc:`cluster` guide shows how to add local submission to a managed target.

Command-line scripts
--------------------

On ``experiment validate``, ``resolve``, ``render`` and ``run``, the workload
namespace option is now ``--workload-namespace``. The previous spelling,
``--namespace``, selects the execution namespace everywhere else and is
rejected on these four commands. Experiment YAML is unchanged.

Progress messages now go to stderr. A script that searched stdout for them
needs ``2>&1``. ``experiment list`` exits with an error when it cannot read
PipelineRuns, and ``experiment logs`` does so when the log client fails.

``experiment validate`` prints a summary after its first line, ``valid``. Check
the exit code instead of comparing the whole output. A followed execution that
fails also prints an error. A wait that runs out exits ``124``.

``deploy wait --timeout`` covers readiness and the endpoint probes together.

Results from earlier runs
-------------------------

Download a historical MLflow run ID with ``bflow mlflow download``, or use
``bflow experiment results`` while the execution and results claim are
available. Native exports, archived metric histories and failed-run evidence
can be inspected locally. See :doc:`publish` for the comparison commands.
