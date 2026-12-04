"""Reconstruct an execution using its recorded plans and selected child outcomes."""

import json

from ..cluster import CommandError
from ..loaders import load_run_plan_data
from ..plans import reset_matrix_child_release_for_rerun
from .service import (
    MATRIX_PARENT_EXECUTION_LABEL,
    get_execution,
    list_execution_payloads,
    render_execution_manifest,
    render_matrix_execution_manifest,
    summarize_execution,
)


def _pipeline_param_value(payload: dict[str, object], param_name: str) -> str:
    params = (payload.get("spec", {}) or {}).get("params", []) or []
    for param in params:
        if str((param or {}).get("name") or "").strip() != param_name:
            continue
        return str((param or {}).get("value") or "").strip()
    return ""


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


def _execution_run_plan(namespace: str, execution_name: str):
    payload = get_execution(namespace, execution_name)
    run_plan_json = _pipeline_param_value(payload, "RUN_PLAN")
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
    return load_run_plan_data(run_plan_payload)


def render_rerun(namespace: str, execution_ref: str, status: str) -> dict:
    summary = summarize_execution(namespace, execution_ref)
    if not summary.get("finished"):
        raise CommandError(f"execution {execution_ref} is not finished yet")

    payload = get_execution(namespace, execution_ref)
    labels = (payload.get("metadata", {}) or {}).get("labels", {}) or {}
    is_matrix = (
        str(labels.get("benchflow.io/platform") or "").strip() == "matrix"
        and str(labels.get("benchflow.io/mode") or "").strip() == "matrix"
    )

    if not is_matrix:
        if not _execution_status_matches(summary, status):
            raise CommandError(
                f"execution {execution_ref} does not match --status {status}"
            )
        plan = _execution_run_plan(namespace, execution_ref)
        manifest = render_execution_manifest(
            plan,
            execution_name=_pipeline_ref_name(payload) or "benchflow-e2e",
            benchflow_image=None,
        )
        return manifest

    child_payloads = list_execution_payloads(
        namespace,
        label_selector=f"{MATRIX_PARENT_EXECUTION_LABEL}={execution_ref}",
    )
    if not child_payloads:
        raise CommandError(
            f"matrix execution {execution_ref} has no linked child executions; "
            "only matrix runs submitted after parent-child linkage support can be rerun this way"
        )

    matching_children: list[tuple[str, object]] = []
    for child_payload in child_payloads:
        child_name = str(
            ((child_payload.get("metadata", {}) or {}).get("name") or "")
        ).strip()
        if not child_name:
            continue
        child_summary = summarize_execution(namespace, child_name)
        if _execution_status_matches(child_summary, status):
            matching_children.append(
                (child_name, _execution_run_plan(namespace, child_name))
            )

    if not matching_children:
        raise CommandError(
            f"matrix execution {execution_ref} has no child executions matching --status {status}"
        )

    child_pipeline_name = (
        _pipeline_param_value(payload, "CHILD_PIPELINE_NAME") or "benchflow-e2e"
    )
    plans = [
        reset_matrix_child_release_for_rerun(plan) for _, plan in matching_children
    ]
    if len(plans) == 1:
        manifest = render_execution_manifest(
            plans[0],
            execution_name=child_pipeline_name,
            benchflow_image=None,
        )
    else:
        manifest = render_matrix_execution_manifest(
            plans,
            child_execution_name=child_pipeline_name,
            benchflow_image=None,
        )
    return manifest
