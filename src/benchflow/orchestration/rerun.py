"""Reconstruct an execution using its recorded plans and selected child outcomes."""

import json
from dataclasses import replace

from ..cluster import CommandError
from ..kueue import TARGET_KUBECONFIG_SECRET_LABEL
from ..loaders import load_run_plan_data
from ..plans import reset_matrix_child_release_for_rerun
from .tekton import pipeline_parameter
from .matrix_payloads import is_matrix_manifest
from .service import (
    MATRIX_PARENT_EXECUTION_LABEL,
    get_execution,
    list_execution_payloads,
    render_execution_manifest,
    render_matrix_execution_manifest,
    summarize_execution,
)


def _pipeline_ref_name(payload: dict[str, object]) -> str:
    spec = payload.get("spec", {}) or {}
    pipeline_ref = spec.get("pipelineRef", {}) or {}
    return str(pipeline_ref.get("name") or "").strip()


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
    execution_name = payload["metadata"]["name"]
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
    run_plan_payload.setdefault("execution", {}).setdefault("namespace", namespace)
    plan = load_run_plan_data(run_plan_payload)
    labels = payload["metadata"].get("labels", {})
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


def render_rerun(
    namespace: str,
    execution_ref: str,
    status: str,
    *,
    benchflow_image: str | None = None,
) -> dict:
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
        plan = _execution_run_plan(namespace, payload)
        return render_execution_manifest(
            plan,
            execution_name=_pipeline_ref_name(payload) or "benchflow-e2e",
            benchflow_image=image,
        )

    child_payloads = list_execution_payloads(
        namespace,
        label_selector=f"{MATRIX_PARENT_EXECUTION_LABEL}={execution_ref}",
    )
    if not child_payloads:
        raise CommandError(
            f"matrix execution {execution_ref} has no linked child executions; "
            "only matrix runs submitted after parent-child linkage support can be rerun this way"
        )

    plans = []
    for child_payload in child_payloads:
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
        plans, child_execution_name=child_pipeline_name, benchflow_image=image
    )
