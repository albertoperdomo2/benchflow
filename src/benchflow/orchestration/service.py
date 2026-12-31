from __future__ import annotations

import copy
import json
import secrets
import time
from pathlib import Path
from typing import Any

from ..cluster import (
    INTERACTIVE_RETRY_SECONDS,
    CommandError,
    create_manifest,
    is_transient_kubernetes_error,
    transient_retry_limit,
)
from ..contracts import ResolvedRunPlan, ValidationError
from ..contracts.endpoint import endpoint_identity
from ..kube.admission import POD_RELEASE, RELEASE_NAMESPACE
from ..kueue import (
    create_reservation_workload,
    delete_reservation_workload,
    create_submission_configmap,
    delete_submission_configmap,
    list_reservation_workloads,
    reservation_workload_by_execution_name,
    request_reservation_cancellation,
    queue_name_from_labels,
    priority_from_labels,
    requested_gpus_from_labels,
    reservation_required_for_labels,
    summarize_reservation_workload,
)
from ..loaders import load_run_plan_data, load_run_plan_file
from ..contracts.models import sanitize_name
from ..matrix import runs_in_parallel
from ..node_exclusive import NODE_EXCLUSIVE_RELEASE_LABEL, lease_owner
from ..plans import scope_execution_release, scope_matrix_child_release
from ..plan_summary import summarize_plans
from ..platform_state import setup_key_for_plan
from .matrix_payloads import (
    _run_plans_json_from_manifest,
    expand_matrix_payload,
    is_matrix_manifest,
    adopt_matrix_run_plans_configmap,
    create_matrix_results_configmap,
    delete_matrix_run_plans_configmap,
    MATRIX_RESULTS_CONFIGMAP_PARAM,
    materialize_matrix_run_plans_configmap,
)
from .matrix_results import print_matrix_results_summary
from ..ui import detail, step, success, warning
from ..contracts.transport import run_plan_argument
from .templates import recorded_pipeline_name
from .tekton import (
    TektonOrchestrator,
    cancellation_requested,
    execution_not_found,
    pipeline_parameter,
    wait_for_next_poll,
)

DEFAULT_EXECUTION_NAME = "benchflow-e2e"
DEFAULT_MATRIX_EXECUTION_NAME = "benchflow-matrix"
MATRIX_PARENT_EXECUTION_LABEL = "benchflow.io/parent-execution"
MATRIX_CHILD_INDEX_LABEL = "benchflow.io/matrix-index"
MATRIX_SIZE_LABEL = "benchflow.io/matrix-size"

_TEKTON = TektonOrchestrator()


def _materialize_execution_name(
    manifest: dict[str, Any], namespace: str | None = None
) -> tuple[dict[str, Any], str]:
    rendered = copy.deepcopy(manifest)
    metadata = rendered.setdefault("metadata", {})
    explicit_name = str(metadata.get("name") or "").strip()
    if explicit_name:
        labels = metadata.setdefault("labels", {})
        labels["benchflow.io/execution-name"] = explicit_name
        _scope_manifest_run_plan(rendered, explicit_name, namespace)
        return rendered, explicit_name

    raw_prefix = str(metadata.get("generateName") or "benchflow-").strip().rstrip("-")
    prefix = sanitize_name(raw_prefix or "benchflow", max_length=56)
    execution_name = f"{prefix}-{secrets.token_hex(3)}"
    metadata["name"] = execution_name
    metadata.pop("generateName", None)
    labels = metadata.setdefault("labels", {})
    labels["benchflow.io/execution-name"] = execution_name
    _scope_manifest_run_plan(rendered, execution_name, namespace)
    return rendered, execution_name


def _scope_manifest_run_plan(
    manifest: dict[str, Any], execution_name: str, namespace: str | None = None
) -> None:
    """Scope a single-run manifest's RunPlan to its concrete execution name."""
    params = (manifest.get("spec", {}) or {}).get("params", []) or []
    for param in params:
        if str((param or {}).get("name") or "").strip() != "RUN_PLAN":
            continue
        raw_value = (param or {}).get("value")
        if not isinstance(raw_value, str) or not raw_value.strip():
            raise ValidationError("execution manifest has an empty RUN_PLAN param")
        try:
            payload = json.loads(raw_value)
        except json.JSONDecodeError as exc:
            raise ValidationError(
                "execution manifest has an invalid RUN_PLAN param"
            ) from exc
        plan = load_run_plan_data(payload)
        if getattr(plan, "replay", None):
            expected = render_execution_manifest(
                plan,
                execution_name=recorded_pipeline_name(manifest)
                or DEFAULT_EXECUTION_NAME,
            )
            _validate_sealed_bindings(manifest, expected, namespace)
        scoped_plan = scope_execution_release(plan, execution_name=execution_name)
        param["value"] = run_plan_argument(scoped_plan.to_dict())
        # Some shared services (LMCache) have execution-scoped compatibility.
        manifest.setdefault("metadata", {}).setdefault("annotations", {})[
            "benchflow.io/setup-key"
        ] = setup_key_for_plan(scoped_plan)
        if scoped_plan.stages.deploy:
            labels = manifest["metadata"].setdefault("labels", {})
            labels[POD_RELEASE] = scoped_plan.deployment.release_name
            labels[RELEASE_NAMESPACE] = scoped_plan.deployment.namespace
        if (
            scoped_plan.stages.deploy
            and scoped_plan.deployment.runtime.placement.mode == "node-exclusive"
        ):
            labels = manifest.setdefault("metadata", {}).setdefault("labels", {})
            labels[NODE_EXCLUSIVE_RELEASE_LABEL] = lease_owner(scoped_plan)
            labels["benchflow.io/coordination-namespace"] = (
                scoped_plan.target_cluster.coordination_namespace
            )
        return


def _validate_sealed_bindings(manifest, expected, namespace):
    """Reject changes to the execution identity, admission request or sealed code before queuing."""
    metadata = manifest["metadata"]
    if (namespace and expected["metadata"]["namespace"] != namespace) or metadata.get(
        "namespace"
    ) != expected["metadata"]["namespace"]:
        raise ValidationError(
            "The submission namespace differs from the sealed RunPlan"
        )
    for key, value in expected["metadata"]["labels"].items():
        if metadata.get("labels", {}).get(key) != value:
            raise ValidationError(
                f"PipelineRun label {key} differs from the sealed RunPlan"
            )
    spec = manifest["spec"]
    for key in spec.keys() | expected["spec"].keys():
        if key != "params" and spec.get(key) != expected["spec"].get(key):
            raise ValidationError(f"PipelineRun {key} differs from the sealed RunPlan")
    names = [param["name"] for param in spec["params"]]
    allowed = {param["name"] for param in expected["spec"]["params"]}
    if metadata.get("labels", {}).get(MATRIX_PARENT_EXECUTION_LABEL):
        allowed.add(MATRIX_RESULTS_CONFIGMAP_PARAM)
    if len(set(names)) != len(names) or set(names) - allowed:
        raise ValidationError(
            "Unexpected or duplicate PipelineRun parameters for the sealed RunPlan"
        )
    for param in expected["spec"]["params"]:
        if (
            param["name"] not in {"RUN_PLAN", "RUN_PLANS_CONFIGMAP"}
            and pipeline_parameter(manifest, param["name"]) != param["value"]
        ):
            raise ValidationError(
                f"PipelineRun {param['name']} differs from the sealed RunPlan"
            )


def _pending_execution_summary(namespace: str, name: str) -> dict[str, Any] | None:
    workload = reservation_workload_by_execution_name(namespace, name)
    if workload is None:
        return None
    return summarize_reservation_workload(workload).to_dict()


def load_run_plan_from_sources(
    *,
    run_plan_file: str | None = None,
    run_plan_json: str | None = None,
) -> ResolvedRunPlan:
    if run_plan_file:
        return load_run_plan_file(Path(run_plan_file).resolve())
    if run_plan_json:
        try:
            raw = json.loads(run_plan_json)
        except json.JSONDecodeError as exc:
            raise ValidationError("invalid JSON passed to --run-plan-json") from exc
        return load_run_plan_data(raw)
    raise ValidationError("provide --run-plan-file or --run-plan-json")


def require_platform(plan: ResolvedRunPlan, platform: str) -> None:
    if plan.deployment.platform != platform:
        raise ValidationError(
            f"unsupported deployment platform: {plan.deployment.platform}; only {platform} is implemented"
        )


def render_execution_manifest(
    plan: ResolvedRunPlan,
    *,
    execution_name: str = DEFAULT_EXECUTION_NAME,
    skip_kueue_reservation: bool = False,
    benchflow_image: str | None = None,
) -> dict[str, Any]:
    return _TEKTON.render_run(
        plan,
        execution_name=execution_name,
        skip_kueue_reservation=skip_kueue_reservation,
        benchflow_image=benchflow_image,
    )


def render_matrix_execution_manifest(
    plans: list[ResolvedRunPlan],
    *,
    execution_name: str = DEFAULT_MATRIX_EXECUTION_NAME,
    child_execution_name: str = DEFAULT_EXECUTION_NAME,
    benchflow_image: str | None = None,
) -> dict[str, Any]:
    if not plans:
        raise ValidationError("matrix submission requires at least one RunPlan")
    return _TEKTON.render_matrix(
        plans,
        execution_name=execution_name,
        child_execution_name=child_execution_name,
        benchflow_image=benchflow_image,
    )


def list_benchflow_executions(
    namespace: str,
    *,
    include_completed: bool = True,
) -> list[dict[str, Any]]:
    summaries = [
        _TEKTON.summarize(item).to_dict()
        for item in _TEKTON.list(
            namespace, label_selector="app.kubernetes.io/name=benchflow"
        )
    ]
    active_names = {str(item.get("name") or "") for item in summaries}
    pending_entries: list[dict[str, Any]] = []
    for workload in list_reservation_workloads(namespace):
        summary = summarize_reservation_workload(workload).to_dict()
        if not summary["name"] or summary["name"] in active_names:
            continue
        pending_entries.append(summary)
    summaries.extend(pending_entries)
    summaries.sort(key=lambda item: item.get("start_time", "") or "", reverse=True)
    if not include_completed:
        summaries = [item for item in summaries if not item.get("finished")]
    return summaries


def list_execution_payloads(
    namespace: str,
    *,
    label_selector: str = "",
) -> list[dict[str, Any]]:
    return _TEKTON.list(namespace, label_selector=label_selector)


def _ensure_execution_exists(namespace: str, name: str) -> None:
    if (
        _TEKTON.get(namespace, name) is None
        and _pending_execution_summary(namespace, name) is None
    ):
        raise execution_not_found(namespace, name)


def get_execution(namespace: str, name: str) -> dict[str, Any]:
    payload = _TEKTON.get(namespace, name)
    if payload is None:
        raise execution_not_found(namespace, name)
    return payload


def summarize_execution(namespace: str, name: str) -> dict[str, Any]:
    payload = _TEKTON.get(namespace, name)
    if payload is not None:
        return _TEKTON.summarize(payload).to_dict()
    pending = _pending_execution_summary(namespace, name)
    if pending is not None:
        return pending
    raise execution_not_found(namespace, name)


def execution_status(namespace: str, name: str) -> dict[str, Any]:
    """Describe one execution, its settings, tasks and matrix children."""
    payload = _TEKTON.get(namespace, name)
    record = _present(
        _TEKTON.summarize(payload).to_dict()
        if payload is not None
        else summarize_execution(namespace, name)
    )
    record["tasks"] = _TEKTON.tasks(payload) if payload is not None else []
    if record["finished"]:
        for task in record["tasks"]:
            if task["status"] == "Pending":
                task["status"] = "NotRecorded"
    failed_child = ""
    if payload is not None and is_matrix_manifest(payload):
        children, plans = _matrix_children(namespace, name)
        record["children"] = [_child_status(entry) for entry in children]
        size = next((e["matrix_size"] for e in children if e["matrix_size"]), "")
        record["matrix_size"] = size or record.get("matrix_size", "")
        # Until every run exists, what they share is not known.
        if plans and len(plans) == len(children) == int(size or 0):
            settings = summarize_plans([plans[entry["name"]] for entry in children])
            record["settings"] = settings["shared"]
            for child, run in zip(record["children"], settings.get("matrix", [])):
                child["settings"] = {k: v for k, v in run.items() if k != "index"}
        failed_child = next(
            (e["name"] for e in children if e["finished"] and not e["succeeded"]), ""
        )
    elif payload is not None and (plan := _recorded_plan(payload)):
        record["settings"] = summarize_plans([plan])["shared"]
    record["next"] = _next_command(record, failed_child)
    return _present(record)


def _recorded_plan(payload: dict[str, Any]) -> ResolvedRunPlan | None:
    """Return the submitted plan, or nothing for a run that did not keep a usable one."""
    try:
        return load_run_plan_data(json.loads(pipeline_parameter(payload, "RUN_PLAN")))
    except ValueError:
        return None


def _matrix_children(
    namespace: str, parent: str
) -> tuple[list[dict[str, Any]], dict[str, ResolvedRunPlan]]:
    """Return the submitted and queued children in matrix order, with their plans."""
    children, plans = {}, {}
    selector = f"{MATRIX_PARENT_EXECUTION_LABEL}={parent}"
    for payload in _TEKTON.list(namespace, label_selector=selector):
        entry = _TEKTON.summarize(payload).to_dict()
        if entry["parent_execution"] == parent:
            children[entry["name"]] = entry
            if plan := _recorded_plan(payload):
                plans[entry["name"]] = plan
    for workload in list_reservation_workloads(namespace):
        entry = summarize_reservation_workload(workload).to_dict()
        if entry["parent_execution"] == parent:
            children.setdefault(entry["name"], entry)
    ordered = sorted(children.values(), key=lambda e: int(e["matrix_index"] or 0))
    return ordered, plans


def _present(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if value not in ("", None)}


def _child_status(entry: dict[str, Any]) -> dict[str, Any]:
    child = {key: entry[key] for key in ("name", "matrix_index", "status")}
    if entry["finished"] and not entry["succeeded"]:
        child["message"] = entry["message"]
    return child


def _next_command(record: dict[str, Any], failed_child: str) -> str:
    name, scope = record["name"], f"--namespace {record['namespace']}"
    if not record["finished"]:
        return f"bflow experiment watch {name} {scope} --timeout 300"
    if record["succeeded"]:
        return f"bflow experiment results {name} {scope} --output {name}"
    if failed_child:
        return f"bflow experiment status {failed_child} {scope}"
    for task in record["tasks"]:
        if task["status"] == "Failed":
            return (
                f"bflow experiment logs {name} {scope} --step {task['name']} --tail 200"
            )
    return ""


def cancel_execution(namespace: str, name: str) -> None:
    payload = _TEKTON.get(namespace, name)
    if payload is not None:
        if not _TEKTON.summarize(payload).finished and not cancellation_requested(
            payload
        ):
            _TEKTON.cancel(namespace, name)
        return
    workload = reservation_workload_by_execution_name(namespace, name)
    if workload is None:
        raise execution_not_found(namespace, name)
    request_reservation_cancellation(namespace, workload)


def cancel_matrix_children(namespace: str, parent: str) -> None:
    """Run after the supervisor has stopped submitting children."""
    selector = f"{MATRIX_PARENT_EXECUTION_LABEL}={parent}"
    runs = {
        summary.name: summary.finished
        for item in _TEKTON.list(namespace, label_selector=selector)
        if (summary := _TEKTON.summarize(item)).parent_execution == parent
    }
    for workload in list_reservation_workloads(namespace):
        queued = summarize_reservation_workload(workload)
        if queued.parent_execution == parent:
            runs.setdefault(queued.name, queued.finished)
    failures = []
    for name, finished in runs.items():
        if not finished:
            try:
                cancel_execution(namespace, name)
            except CommandError as exc:
                failures.append(f"{name}: {exc}")
    if failures:
        raise CommandError(
            "Could not cancel all matrix children: " + "; ".join(failures)
        )


def follow_execution(
    namespace: str,
    name: str,
    *,
    poll_interval: int = 5,
    timeout_seconds: float | None = None,
) -> bool | None:
    """Wait for the outcome. Return None if it is still pending after the timeout."""
    # Fail promptly on a bad name or cluster, then ride out outages while following.
    with transient_retry_limit(INTERACTIVE_RETRY_SECONDS):
        _ensure_execution_exists(namespace, name)
        if timeout_seconds is not None:
            # The caller sets the pace and can repeat a bounded wait after an outage.
            deadline = time.monotonic() + timeout_seconds
            return _follow_until(namespace, name, poll_interval, deadline)
    return _follow_until(namespace, name, poll_interval, None)


def _follow_until(
    namespace: str, name: str, poll_interval: int, deadline: float | None
) -> bool | None:
    queued_state: tuple[str, str] | None = None
    while True:
        payload = _TEKTON.get(namespace, name)
        if payload is not None:
            return _TEKTON.follow(
                namespace, name, poll_interval=poll_interval, deadline=deadline
            )
        workload = reservation_workload_by_execution_name(namespace, name)
        if workload is None:
            raise CommandError(
                f"queued BenchFlow execution {name!r} disappeared before it started"
            )
        summary = summarize_reservation_workload(workload)
        current_state = (summary.status, summary.message)
        if current_state != queued_state:
            if summary.message:
                detail(f"{name}: {summary.status} ({summary.message})")
            else:
                detail(f"{name}: {summary.status}")
            queued_state = current_state
        if not wait_for_next_poll(max(1, int(poll_interval)), deadline):
            return None


def list_execution_steps(namespace: str, name: str) -> list[str]:
    if _TEKTON.get(namespace, name) is None:
        if _pending_execution_summary(namespace, name) is not None:
            raise CommandError(
                f"execution {name!r} is still queued and has no Pipeline tasks yet"
            )
    _ensure_execution_exists(namespace, name)
    return _TEKTON.list_steps(namespace, name)


def stream_execution_logs(
    namespace: str,
    name: str,
    *,
    step_name: str | None = None,
    all_logs: bool = False,
    all_containers: bool = False,
    tail: int | None = None,
) -> None:
    if _TEKTON.get(namespace, name) is None:
        if _pending_execution_summary(namespace, name) is not None:
            raise CommandError(
                f"execution {name!r} is still queued and has no logs yet"
            )
    _ensure_execution_exists(namespace, name)
    _TEKTON.logs(
        namespace,
        name,
        step_name=step_name,
        all_logs=all_logs,
        all_containers=all_containers,
        tail=tail,
    )


def submit_execution_manifest(manifest: dict[str, Any], namespace: str) -> str:
    manifest, execution_name = _materialize_execution_name(manifest, namespace)
    if is_matrix_manifest(manifest):
        raw = json.loads(_run_plans_json_from_manifest(manifest))
        if (
            isinstance(raw, dict)
            and raw.get("kind") == "SealedMatrixPlans"
            or (
                isinstance(raw, list)
                and raw
                and isinstance(raw[0], dict)
                and raw[0].get("replay")
            )
        ):
            plans = [load_run_plan_data(data) for data in expand_matrix_payload(raw)]
            expected = render_matrix_execution_manifest(
                plans,
                execution_name=recorded_pipeline_name(manifest)
                or DEFAULT_MATRIX_EXECUTION_NAME,
                child_execution_name=pipeline_parameter(manifest, "CHILD_PIPELINE_NAME")
                or DEFAULT_EXECUTION_NAME,
            )
            _validate_sealed_bindings(manifest, expected, namespace)
    labels = {
        str(key): str(value)
        for key, value in (manifest.get("metadata", {}) or {}).get("labels", {}).items()
    }
    metadata = manifest.setdefault("metadata", {})
    metadata["namespace"] = namespace
    matrix_run_plans_configmap = ""
    if not reservation_required_for_labels(labels):
        try:
            manifest, matrix_run_plans_configmap = (
                materialize_matrix_run_plans_configmap(
                    namespace=namespace,
                    execution_name=execution_name,
                    manifest=manifest,
                )
            )
            submitted = create_manifest(
                json.dumps(manifest, separators=(",", ":"), sort_keys=True), namespace
            )
        except BaseException:
            if matrix_run_plans_configmap:
                delete_matrix_run_plans_configmap(namespace, matrix_run_plans_configmap)
            raise
        name = submitted.get("metadata", {}).get("name")
        if not name:
            raise ValidationError("execution submission returned no name")
        adopt_matrix_run_plans_configmap(
            namespace=namespace,
            configmap_name=matrix_run_plans_configmap,
            owner_payload=submitted,
        )
        return str(name)

    cluster_name = queue_name_from_labels(labels)
    requested_gpus = requested_gpus_from_labels(labels)
    priority = priority_from_labels(labels)
    configmap_name = ""
    reservation_name = ""
    try:
        manifest, matrix_run_plans_configmap = materialize_matrix_run_plans_configmap(
            namespace=namespace,
            execution_name=execution_name,
            manifest=manifest,
        )
        materialized_metadata = manifest.get("metadata", {}) or {}
        materialized_labels = {
            str(key): str(value)
            for key, value in (materialized_metadata.get("labels", {}) or {}).items()
        }
        materialized_annotations = {
            str(key): str(value)
            for key, value in (
                materialized_metadata.get("annotations", {}) or {}
            ).items()
        }
        configmap_name = create_submission_configmap(
            namespace=namespace,
            execution_name=execution_name,
            manifest=manifest,
        )
        reservation_name = create_reservation_workload(
            namespace=namespace,
            cluster_name=cluster_name,
            execution_prefix=execution_name,
            execution_name=execution_name,
            submission_configmap_name=configmap_name,
            requested_gpu_count=requested_gpus,
            priority=priority,
            execution_labels=materialized_labels,
            execution_annotations=materialized_annotations,
        )
        return execution_name
    except BaseException:
        if reservation_name:
            delete_reservation_workload(namespace, reservation_name)
        if configmap_name:
            delete_submission_configmap(namespace, configmap_name)
        if matrix_run_plans_configmap:
            delete_matrix_run_plans_configmap(namespace, matrix_run_plans_configmap)
        raise


def _matrix_submission_order(
    plans: list[ResolvedRunPlan], parallel: bool
) -> list[tuple[int, int | None]]:
    """Return original child indices and the prior child each must wait for."""
    if not parallel:
        return [
            (index, index - 1 if index > 1 else None)
            for index in range(1, len(plans) + 1)
        ]

    waves: list[list[tuple[int, int | None]]] = [[]]
    next_for_target: dict[tuple, tuple[int, int]] = {}
    for index, plan in enumerate(plans, start=1):
        wave, previous = 0, None
        if plan.stages.benchmark and not plan.stages.deploy:
            target = plan.deployment.target
            if target.discovery == "static":
                key = endpoint_identity(target.base_url)
            else:
                key = (
                    target.discovery,
                    plan.deployment.namespace,
                    target.resource_name,
                )
            wave, previous = next_for_target.get(key, (0, None))
            next_for_target[key] = (wave + 1, index)
        if wave == len(waves):
            waves.append([])
        waves[wave].append((index, previous))
    # Queue the first measurement for every destination before waiting for a repeat.
    return [child for wave in waves for child in wave]


def _wait_for_matrix_children(
    child_names: list[str],
    *,
    namespace: str,
    failures: list[str],
) -> None:
    if not child_names:
        return
    step_label = (
        f"Watching {len(child_names)} child execution(s)"
        if len(child_names) > 1
        else f"Watching child execution {child_names[0]}"
    )
    step(step_label)
    last_states: dict[str, tuple[str, bool, str]] = {}
    pending = set(child_names)
    while pending:
        for name in list(pending):
            try:
                summary = summarize_execution(namespace, name)
            except CommandError as exc:
                if not is_transient_kubernetes_error(exc):
                    raise
                warning(
                    f"Transient Kubernetes API error while watching {name}; "
                    f"the matrix will keep waiting: {exc}"
                )
                continue
            state = (
                str(summary.get("status") or ""),
                bool(summary.get("finished")),
                str(summary.get("message") or ""),
            )
            if last_states.get(name) != state:
                status_text = state[0]
                message_text = state[2]
                if message_text:
                    detail(f"{name}: {status_text} ({message_text})")
                else:
                    detail(f"{name}: {status_text}")
                last_states[name] = state
            if not summary.get("finished"):
                continue
            pending.remove(name)
            if summary.get("succeeded"):
                success(f"{name} succeeded")
                continue
            warning(f"{name} failed")
            failures.append(name)
        if pending:
            time.sleep(5)


def run_matrix_supervisor(
    plans: list[ResolvedRunPlan],
    *,
    child_execution_name: str,
    parent_execution_name: str = "",
    benchflow_image: str | None = None,
) -> list[str]:
    if not plans:
        raise ValidationError("matrix execution requires at least one RunPlan")

    order = _matrix_submission_order(plans, runs_in_parallel(plans))
    release_scope = parent_execution_name or f"local-{secrets.token_hex(5)}"
    plans = [
        scope_matrix_child_release(plan, matrix_execution_name=release_scope)
        for plan in plans
    ]
    detail(
        "Matrix child target releases are scoped to "
        f"{parent_execution_name or 'this local matrix execution'}"
    )

    namespaces = {plan.execution.namespace for plan in plans}
    if len(namespaces) != 1:
        raise ValidationError(
            "matrix execution requires all child RunPlans to target the same namespace"
        )

    step(
        f"Running matrix supervisor for {plans[0].metadata.name} "
        f"with {len(plans)} profile combination(s)"
    )
    failures: list[str] = []
    total = len(plans)
    submitted: dict[int, str] = {}
    pending: dict[int, str] = {}
    results_configmap_name = ""

    if any(plan.execution.mode == "sequential" for plan in plans):
        detail(
            "Sequential execution requested; child executions will run one at a time"
        )
    if parent_execution_name:
        parent_payload = _TEKTON.get(
            plans[0].execution.namespace,
            parent_execution_name,
        )
        results_configmap_name = create_matrix_results_configmap(
            namespace=plans[0].execution.namespace,
            execution_name=parent_execution_name,
            owner_payload=parent_payload,
        )
        detail(f"Matrix results ConfigMap: {results_configmap_name}")

    for index, predecessor in order:
        plan = plans[index - 1]
        if predecessor is not None and predecessor in pending:
            _wait_for_matrix_children(
                [pending.pop(predecessor)],
                namespace=plan.execution.namespace,
                failures=failures,
            )
        descriptor = (
            f"deployment={plan.profiles.deployment}, "
            f"benchmark={plan.profiles.benchmark}, "
            f"metrics={plan.profiles.metrics}"
        )
        if plan.benchmark.tool in {"aiperf", "agentx"}:
            concurrency = getattr(plan.benchmark, plan.benchmark.tool).args.get(
                "concurrency"
            )
            if concurrency is not None:
                descriptor += f", concurrency={concurrency}"
        step(f"[{index}/{total}] Submitting child execution")
        detail(descriptor)
        manifest = render_execution_manifest(
            plan,
            execution_name=child_execution_name,
            skip_kueue_reservation=False,
            benchflow_image=benchflow_image,
        )
        if parent_execution_name:
            metadata = manifest.setdefault("metadata", {})
            labels = metadata.setdefault("labels", {})
            labels[MATRIX_PARENT_EXECUTION_LABEL] = parent_execution_name
            labels[MATRIX_CHILD_INDEX_LABEL] = str(index)
            labels[MATRIX_SIZE_LABEL] = str(total)
        if results_configmap_name:
            spec = manifest.setdefault("spec", {})
            params = list(spec.get("params", []) or [])
            params.append(
                {
                    "name": MATRIX_RESULTS_CONFIGMAP_PARAM,
                    "value": results_configmap_name,
                }
            )
            spec["params"] = params
        try:
            name = submit_execution_manifest(manifest, plan.execution.namespace)
        except Exception as exc:  # noqa: BLE001 - one failed child must not abort a matrix.
            failure = f"[{index}/{total}] {descriptor}: submission failed ({exc})"
            failures.append(failure)
            warning(failure)
            continue
        submitted[index] = name
        pending[index] = name
        detail(f"Queued execution {name} in namespace {plan.execution.namespace}")

    if pending:
        _wait_for_matrix_children(
            list(pending.values()),
            namespace=plans[0].execution.namespace,
            failures=failures,
        )
    if results_configmap_name:
        print_matrix_results_summary(
            namespace=plans[0].execution.namespace,
            configmap_name=results_configmap_name,
            child_names=[submitted[index] for index in sorted(submitted)],
        )

    if failures:
        raise ValidationError("matrix child execution failures: " + "; ".join(failures))

    success(f"Matrix supervisor completed {total} child execution(s)")
    return failures
