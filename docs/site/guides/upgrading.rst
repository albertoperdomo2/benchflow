Bring an existing experiment or run forward
===========================================

Experiments reference named profiles. Existing Experiments resolve the three
renamed profiles below. Use their current names when editing or sharing YAML. Saved RunPlans and result bundles contain their resolved inputs.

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

Re-run registration once for each target managed by an earlier release. Supply
its existing control namespace, target name and coordination namespace. This
writes a target-side registration marker and grants read access to that one
ConfigMap. It also refreshes the ClusterQueue so zero-GPU reservations,
including exclusive platform teardown, pass the target admission check.
Re-running the command for the same registration is safe.

.. code-block:: bash

   bflow cluster --control-namespace bflow-system register --name gpu-1 --coordination-namespace gpu-coordination --kubeconfig ./gpu-1.kubeconfig

For a target on the control cluster, omit ``--kubeconfig``. Once registered,
use ``--cluster gpu-1`` for operations that change the target so Kueue can
reserve capacity. Direct target credentials still support inspecting status
and recovering an existing release.

Results from earlier runs
-------------------------

Download a historical MLflow run ID with ``bflow mlflow download``, or use
``bflow experiment results`` while the execution and results claim are
available. Native exports, archived metric histories and failed-run evidence
can be inspected locally. See :doc:`publish` for the comparison commands.
