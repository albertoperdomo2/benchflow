"""Reconstruct an execution using its recorded plans and selected child outcomes."""

import json
from dataclasses import replace
from pathlib import Path

from ..cluster import CommandError
from ..config.profiles import read_mapping
from ..contracts import ValidationError
from ..kueue import TARGET_KUBECONFIG_SECRET_LABEL
from ..loaders import load_run_plan_data
from ..plans import reset_matrix_child_release_for_rerun
from .tekton import pipeline_parameter, TektonOrchestrator
from .templates import recorded_pipeline_name
from .matrix_payloads import (
    RUN_PLANS_ANNOTATION,
    RUN_PLANS_PARAM,
    RUN_PLANS_CONFIGMAP_PARAM,
    expand_matrix_payload,
    is_matrix_manifest,
    read_matrix_run_plans,
)
from .service import (
    DEFAULT_EXECUTION_NAME,
    DEFAULT_MATRIX_EXECUTION_NAME,
    MATRIX_CHILD_INDEX_LABEL,
    MATRIX_PARENT_EXECUTION_LABEL,
    MATRIX_SIZE_LABEL,
    get_execution,
    list_execution_payloads,
    render_execution_manifest,
    render_matrix_execution_manifest,
    summarize_execution,
)


def _execution_status_matches(summary: dict[str, object], status: str) -> bool:
    if not bool(summary.get("finished")):
        return False
    if status == "all":
        return True
    succeeded = bool(summary.get("succeeded"))
    if status == "failed":
        return not succeeded
    if status == "succeeded":
        return succeeded
    raise CommandError(f"unsupported status selector: {status}")


def _execution_run_plan(namespace: str, payload: dict, parent_target: str = ""):
    metadata = payload.get("metadata") or {}
    execution_name = (
        metadata.get("name") or metadata.get("generateName") or "saved PipelineRun"
    )
    run_plan_json = pipeline_parameter(payload, "RUN_PLAN")
    if not run_plan_json:
        raise CommandError(
            f"execution {execution_name} in {namespace} does not expose a RUN_PLAN param"
        )
    try:
        run_plan_payload = json.loads(run_plan_json)
    except json.JSONDecodeError as exc:
        raise CommandError(
            f"execution {execution_name} in {namespace} has an invalid RUN_PLAN payload"
        ) from exc
    # Historical PipelineRuns store the execution namespace in metadata and the
    # mounted Secret path inside the serialized plan. Only the Secret is portable.
    if not isinstance(run_plan_payload, dict):
        raise ValidationError("The recorded RUN_PLAN must be an object")
    if run_plan_payload.get("replay") is None:
        run_plan_payload.setdefault("execution", {}).setdefault("namespace", namespace)
    plan = load_run_plan_data(run_plan_payload)
    labels = metadata.get("labels", {})
    if getattr(plan, "replay", None):
        if (
            (namespace and namespace != plan.execution.namespace)
            or (
                TARGET_KUBECONFIG_SECRET_LABEL in labels
                and labels[TARGET_KUBECONFIG_SECRET_LABEL]
                != plan.target_cluster.kubeconfig_secret
            )
            or (
                parent_target and parent_target != plan.target_cluster.kubeconfig_secret
            )
        ):
            raise ValidationError(
                "The recorded namespace or target differs from the sealed RunPlan"
            )
        if pipeline_parameter(payload, "BENCHFLOW_IMAGE") != plan.replay.runner_image:
            raise ValidationError(
                "The recorded runner image differs from the sealed RunPlan"
            )
        return replace(plan, target_cluster=replace(plan.target_cluster, kubeconfig=""))
    secret = plan.target_cluster.kubeconfig_secret or labels.get(
        TARGET_KUBECONFIG_SECRET_LABEL, parent_target
    )
    if secret:
        plan = replace(
            plan,
            target_cluster=replace(
                plan.target_cluster, kubeconfig="", kubeconfig_secret=secret
            ),
        )
    return plan


def _render_recorded_single(namespace, payload, image):
    plan = _execution_run_plan(namespace, payload)
    if plan.metadata.labels.get("benchflow.io/matrix-release-scope"):
        plan = reset_matrix_child_release_for_rerun(plan)
    return render_execution_manifest(
        plan,
        execution_name=recorded_pipeline_name(payload) or DEFAULT_EXECUTION_NAME,
        benchflow_image=image,
    )


def render_rerun_manifest(payload: dict, *, benchflow_image=None, status="all") -> dict:
    """Rebuild a saved single PipelineRun or an unsubmitted, self-contained matrix."""
    if payload.get("kind") != "PipelineRun":
        raise ValidationError(
            "The saved execution file must contain one Tekton PipelineRun"
        )
    namespace = (payload.get("metadata") or {}).get("namespace", "")
    if status != "all":
        if is_matrix_manifest(payload):
            raise ValidationError(
                "Use --status all for a saved matrix or select children from its execution history"
            )
        if not _execution_status_matches(
            TektonOrchestrator().summarize(payload).to_dict(), status
        ):
            raise ValidationError(
                f"The saved PipelineRun does not match --status {status}. Use --status all to replay its recorded input."
            )
    image = benchflow_image or pipeline_parameter(payload, "BENCHFLOW_IMAGE") or None
    if not is_matrix_manifest(payload):
        return _render_recorded_single(namespace, payload, image)
    raw = (payload.get("metadata", {}).get("annotations") or {}).get(
        RUN_PLANS_ANNOTATION
    ) or pipeline_parameter(payload, RUN_PLANS_PARAM)
    if not raw:
        raise ValidationError(
            "The saved matrix references a cluster ConfigMap. Supply the original RunPlan array or rerun the matrix by its execution name."
        )
    try:
        children = expand_matrix_payload(json.loads(raw))
    except (ValueError, TypeError) as exc:
        raise ValidationError(f"Invalid saved matrix RunPlans: {exc}") from exc
    plans = [load_run_plan_data(child) for child in children]
    if getattr(plans[0], "replay", None) and any(
        namespace and plan.execution.namespace != namespace for plan in plans
    ):
        raise ValidationError(
            "The saved matrix namespace differs from the sealed RunPlans"
        )
    return render_matrix_execution_manifest(
        plans,
        execution_name=recorded_pipeline_name(payload) or DEFAULT_MATRIX_EXECUTION_NAME,
        child_execution_name=pipeline_parameter(payload, "CHILD_PIPELINE_NAME")
        or DEFAULT_EXECUTION_NAME,
        benchflow_image=image,
    )


def render_rerun(
    namespace: str,
    execution_ref: str,
    status: str,
    *,
    benchflow_image: str | None = None,
) -> dict:
    source = Path(execution_ref)
    if source.is_file():
        payload = read_mapping(source)
        recorded_namespace = (payload.get("metadata") or {}).get("namespace")
        if namespace and recorded_namespace and namespace != recorded_namespace:
            raise ValidationError(
                f"The saved PipelineRun belongs to namespace {recorded_namespace!r}"
            )
        return render_rerun_manifest(
            payload, benchflow_image=benchflow_image, status=status
        )
    summary = summarize_execution(namespace, execution_ref)
    if not summary.get("finished"):
        raise CommandError(f"execution {execution_ref} is not finished yet")

    payload = get_execution(namespace, execution_ref)
    labels = (payload.get("metadata", {}) or {}).get("labels", {}) or {}
    image = benchflow_image or pipeline_parameter(payload, "BENCHFLOW_IMAGE") or None
    if not is_matrix_manifest(payload):
        if not _execution_status_matches(summary, status):
            raise CommandError(
                f"execution {execution_ref} does not match --status {status}"
            )
        return _render_recorded_single(namespace, payload, image)

    if status == "all":
        # A failed supervisor may never have created every child. Replay its
        # submitted inputs, including those without a historical PipelineRun.
        annotations = dict((payload.get("metadata") or {}).get("annotations") or {})
        configmap = pipeline_parameter(payload, RUN_PLANS_CONFIGMAP_PARAM)
        if configmap and RUN_PLANS_ANNOTATION not in annotations:
            try:
                annotations[RUN_PLANS_ANNOTATION] = read_matrix_run_plans(
                    namespace=namespace, configmap_name=configmap
                )
            except CommandError as exc:
                # Older runs may have already garbage-collected their inputs.
                if (
                    "notfound" not in str(exc).lower()
                    and "not found" not in str(exc).lower()
                ):
                    raise
        if annotations.get(RUN_PLANS_ANNOTATION) or pipeline_parameter(
            payload, RUN_PLANS_PARAM
        ):
            saved = {
                **payload,
                "kind": "PipelineRun",
                "metadata": {**payload["metadata"], "annotations": annotations},
            }
            return render_rerun_manifest(saved, benchflow_image=benchflow_image)
    child_payloads = list_execution_payloads(
        namespace, label_selector=f"{MATRIX_PARENT_EXECUTION_LABEL}={execution_ref}"
    )
    if not child_payloads:
        raise CommandError(
            f"matrix execution {execution_ref} has no linked child executions; "
            "only matrix runs submitted after parent-child linkage support can be rerun this way"
        )

    plans = []

    def index(child):
        value = str(
            (child.get("metadata", {}).get("labels") or {}).get(
                MATRIX_CHILD_INDEX_LABEL, ""
            )
        )
        return int(value) if value.isdecimal() else len(child_payloads) + 1

    for child_payload in sorted(child_payloads, key=index):
        child_name = str(
            ((child_payload.get("metadata", {}) or {}).get("name") or "")
        ).strip()
        if not child_name:
            continue
        child_summary = summarize_execution(namespace, child_name)
        if _execution_status_matches(child_summary, status):
            plan = _execution_run_plan(
                namespace, child_payload, labels.get(TARGET_KUBECONFIG_SECRET_LABEL, "")
            )
            plans.append(reset_matrix_child_release_for_rerun(plan))

    if not plans:
        raise CommandError(
            f"matrix execution {execution_ref} has no child executions matching --status {status}"
        )
    size = str(labels.get(MATRIX_SIZE_LABEL, ""))
    if status == "all" and size.isdecimal() and len(plans) != int(size):
        raise CommandError(
            f"Only {len(plans)} of {size} original matrix inputs are available. Supply the archived RunPlans to rerun this matrix."
        )

    child_pipeline_name = (
        pipeline_parameter(payload, "CHILD_PIPELINE_NAME") or "benchflow-e2e"
    )
    if len(plans) == 1:
        return render_execution_manifest(
            plans[0],
            execution_name=child_pipeline_name,
            benchflow_image=image,
        )
    return render_matrix_execution_manifest(
        plans,
        execution_name=recorded_pipeline_name(payload) or DEFAULT_MATRIX_EXECUTION_NAME,
        child_execution_name=child_pipeline_name,
        benchflow_image=image,
    )
