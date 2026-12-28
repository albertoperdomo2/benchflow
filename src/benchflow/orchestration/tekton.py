from __future__ import annotations

import json
from decimal import Decimal
import re
import shutil
import subprocess
import sys
import time
from typing import Any

from ..cluster import (
    CommandError,
    require_any_command,
    retry_transient_kubernetes_operation,
    run_command,
    run_json_command,
)
from ..contracts.replay import bind_wire_digest
from ..contracts import ExecutionSummary, ResolvedRunPlan, ValidationError
from ..contracts.transport import run_plan_argument
from ..kube import MOUNTED_TARGET_KUBECONFIG
from ..kueue import execution_labels_for_matrix, execution_labels_for_plan
from ..platform_state import SETUP_KEY_ANNOTATION, setup_key_for_plan
from ..replay.runner_image import runner_node_selector
from .matrix_payloads import (
    RUN_PLANS_ANNOTATION,
    RUN_PLANS_CONFIGMAP_PARAM,
    matrix_payload_json,
)
from .templates import (
    PIPELINE_ANNOTATION,
    pipeline_binding,
    packaged_pipeline_specs as packaged_pipeline_specs,
)
from ..ui import detail, step, success, warning

_SPINNER_FRAMES = ("◐", "◓", "◑", "◒")
_ANSI_RESET = "\033[0m"
_ANSI_DIM = "\033[2m"
_ANSI_GREEN = "\033[32m"
_ANSI_RED = "\033[31m"
_ANSI_CYAN = "\033[36m"
_DURATION_PART_RE = re.compile(r"(?P<value>\d+(?:\.\d+)?)(?P<unit>ms|us|µs|ns|h|m|s)")


def pipeline_parameter(payload: dict[str, object], param_name: str) -> str:
    params = (payload.get("spec", {}) or {}).get("params", []) or []
    for param in params:
        if str((param or {}).get("name") or "").strip() != param_name:
            continue
        return str((param or {}).get("value") or "").strip()
    for source in ("spec", "status"):
        pipeline = (payload.get(source) or {}).get("pipelineSpec") or {}
        for param in pipeline.get("params", []):
            if param.get("name") == param_name:
                return str(param.get("default") or "").strip()
    return ""


def _common_labels(plan: ResolvedRunPlan, *, backend: str) -> dict[str, str]:
    return {
        "app.kubernetes.io/name": "benchflow",
        "benchflow.io/experiment": plan.metadata.name,
        "benchflow.io/platform": plan.deployment.platform,
        "benchflow.io/mode": plan.deployment.mode,
        "benchflow.io/execution-backend": backend,
    }


def _common_annotations(plan: ResolvedRunPlan) -> dict[str, str]:
    return {
        SETUP_KEY_ANNOTATION: setup_key_for_plan(plan),
    }


def _worker_plan(plan: ResolvedRunPlan) -> dict:
    payload = plan.to_dict()
    target_cluster = dict(payload.get("target_cluster") or {})
    if plan.target_cluster.kubeconfig_secret:
        target_cluster["kubeconfig"] = MOUNTED_TARGET_KUBECONFIG
    payload["target_cluster"] = target_cluster
    bind_wire_digest(payload)
    return payload


def _pod_host_aliases(host_aliases: dict[str, str]) -> list[dict[str, Any]]:
    by_ip: dict[str, list[str]] = {}
    for hostname, ip_address in sorted(host_aliases.items()):
        cleaned_hostname = str(hostname).strip()
        cleaned_ip = str(ip_address).strip()
        if not cleaned_hostname or not cleaned_ip:
            continue
        by_ip.setdefault(cleaned_ip, []).append(cleaned_hostname)
    return [
        {"ip": ip_address, "hostnames": hostnames}
        for ip_address, hostnames in by_ip.items()
    ]


def _task_run_template(plan, *, children=()):
    template = {"serviceAccountName": plan.service_account}
    pod = {}
    if aliases := _pod_host_aliases(plan.target_cluster.host_aliases):
        pod["hostAliases"] = aliases
    if getattr(plan, "replay", None):
        pod["nodeSelector"] = runner_node_selector(plan.replay.runner_platform)
    if not (plan.target_cluster.kubeconfig_secret or plan.target_cluster.kubeconfig):
        from ..platforms.rhoai_dra import exclude_helper_nodes, helper_exclusions

        excluded = sorted(
            {node for child in children or [plan] for node in helper_exclusions(child)}
        )
        exclude_helper_nodes(pod, excluded)
    if pod:
        template["podTemplate"] = pod
    return template


def _duration_ns(value: str) -> int:
    cleaned = str(value).strip().lower()
    parts = list(_DURATION_PART_RE.finditer(cleaned))
    if not parts or "".join(part.group() for part in parts) != cleaned:
        raise ValidationError(f"Invalid execution timeout: {value!r}")
    scales = {
        "h": 3_600_000_000_000,
        "m": 60_000_000_000,
        "s": 1_000_000_000,
        "ms": 1_000_000,
        "us": 1000,
        "µs": 1000,
        "ns": 1,
    }
    return int(sum(Decimal(part["value"]) * scales[part["unit"]] for part in parts))


def _format_duration(seconds: int) -> str:
    remaining = max(1, int(seconds))
    hours, remaining = divmod(remaining, 3600)
    minutes, seconds = divmod(remaining, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if seconds or not parts:
        parts.append(f"{seconds}s")
    return "".join(parts)


def cancellation_requested(run: dict | None) -> bool:
    return bool(
        run
        and (run.get("spec") or {}).get("status")
        in {
            "Cancelled",
            "CancelledRunFinally",
            "StoppedRunFinally",
        }
    )


def _execution_timeouts(duration: str) -> dict[str, str]:
    total = _duration_ns(duration)
    if total == 0:
        return {"pipeline": duration, "tasks": "0s", "finally": "0s"}
    if total < 2:
        raise ValidationError(
            "Execution timeout must reserve time for tasks and finalization"
        )
    # Leave up to 30 minutes for collection, cleanup/handoff and publication.
    final = min(1_800_000_000_000, max(1, total // 4))

    def render(ns):
        seconds, fraction = divmod(ns, 1_000_000_000)
        return f"{ns}ns" if fraction else _format_duration(seconds)

    return {
        "pipeline": duration,
        "tasks": render(total - final),
        "finally": render(final),
    }


def _matrix_timeout(plans: list[ResolvedRunPlan]) -> str:
    budgets = [_duration_ns(plan.execution.timeout) for plan in plans]
    if 0 in budgets:
        return "0s"
    total_seconds = (sum(budgets) + 999_999_999) // 1_000_000_000
    # Leave time for supervisor reconciliation and publishing matrix results.
    total_seconds += 3600
    return _format_duration(total_seconds)


def render_pipelinerun(
    plan: ResolvedRunPlan,
    *,
    pipeline_name: str,
    skip_kueue_reservation: bool = False,
    benchflow_image: str | None = None,
) -> dict[str, Any]:
    if (
        plan.stages.benchmark
        and plan.benchmark.guidellm.replay
        and not plan.stages.deploy
    ):
        raise ValidationError(
            "A fixed-GPU replay PipelineRun must deploy its serving release. "
            "Use benchmark run --deployment-ref to replay on an existing release."
        )
    if plan.target_cluster.kubeconfig and not plan.target_cluster.kubeconfig_secret:
        raise ValidationError(
            "Tekton execution requires a registered target_cluster.kubeconfig_secret. "
            "Register the target with bflow cluster register and onboard its execution namespace."
        )
    binding, benchflow_image = pipeline_binding(plan, pipeline_name, benchflow_image)
    if "pipelineSpec" in binding and skip_kueue_reservation:
        raise ValidationError("A sealed single-run execution requires Kueue admission")
    annotations = _common_annotations(plan)
    if "pipelineSpec" in binding:
        annotations[PIPELINE_ANNOTATION] = pipeline_name
    run_plan_json = run_plan_argument(_worker_plan(plan))
    models_remote = (
        plan.target_cluster.enabled()
        or plan.execution.namespace != plan.deployment.namespace
    )
    workspaces: list[dict[str, Any]] = [
        {
            "name": "results",
            "persistentVolumeClaim": {"claimName": plan.resources.results_pvc},
        },
        {
            "name": "models-storage",
            ("emptyDir" if models_remote else "persistentVolumeClaim"): (
                {}
                if models_remote
                else {"claimName": plan.deployment.model_storage.pvc_name}
            ),
        },
        {"name": "target-kubeconfig", "emptyDir": {}},
    ]
    if plan.target_cluster.kubeconfig_secret:
        workspaces[-1] = {
            "name": "target-kubeconfig",
            "secret": {"secretName": plan.target_cluster.kubeconfig_secret},
        }
    return {
        "apiVersion": "tekton.dev/v1",
        "kind": "PipelineRun",
        "metadata": {
            "namespace": plan.execution.namespace,
            "generateName": f"{plan.metadata.name}-",
            "labels": {
                **_common_labels(plan, backend="tekton"),
                **execution_labels_for_plan(
                    plan, skip_reservation=skip_kueue_reservation
                ),
            },
            "annotations": annotations,
        },
        "spec": {
            **binding,
            "taskRunTemplate": _task_run_template(plan),
            "ttlSecondsAfterFinished": plan.ttl_seconds_after_finished,
            "timeouts": _execution_timeouts(plan.execution.timeout),
            "params": [
                {"name": "RUN_PLAN", "value": run_plan_json},
                *(
                    [{"name": "BENCHFLOW_IMAGE", "value": benchflow_image}]
                    if benchflow_image
                    else []
                ),
                {"name": "HF_SECRET", "value": plan.resources.hf_secret},
                {"name": "MLFLOW_SECRET", "value": plan.resources.mlflow_secret},
                {"name": "MLFLOW_S3_SECRET", "value": plan.resources.mlflow_s3_secret},
            ],
            "workspaces": workspaces,
        },
    }


def render_matrix_pipelinerun(
    plans: list[ResolvedRunPlan],
    *,
    pipeline_name: str,
    child_pipeline_name: str,
    benchflow_image: str | None = None,
) -> dict[str, Any]:
    if not plans:
        raise ValidationError("matrix submission requires at least one RunPlan")

    namespaces = {plan.execution.namespace for plan in plans}
    service_accounts = {plan.service_account for plan in plans}
    ttl_values = {plan.ttl_seconds_after_finished for plan in plans}
    kubeconfig_secrets = {plan.target_cluster.kubeconfig_secret for plan in plans}
    if len(namespaces) != 1:
        raise ValidationError(
            "matrix submission requires all runs to target one namespace"
        )
    if len(service_accounts) != 1:
        raise ValidationError(
            "matrix submission requires all runs to use the same service account"
        )
    if len(ttl_values) != 1:
        raise ValidationError("matrix submission requires a consistent TTL")
    if len(kubeconfig_secrets) != 1:
        raise ValidationError(
            "matrix submission requires all runs to use the same target kubeconfig secret"
        )
    if any(
        plan.target_cluster.kubeconfig and not plan.target_cluster.kubeconfig_secret
        for plan in plans
    ):
        raise ValidationError(
            "Tekton matrix submission requires a registered target_cluster.kubeconfig_secret. "
            "Register the target with bflow cluster register and onboard its execution namespace."
        )

    first_plan = plans[0]
    binding, benchflow_image = pipeline_binding(
        first_plan, pipeline_name, benchflow_image
    )
    first_lock = getattr(first_plan, "replay", None)
    for plan in plans:
        lock = getattr(plan, "replay", None)
        if (lock is None) != (first_lock is None) or (
            lock is not None
            and (
                lock.runner_image != first_lock.runner_image
                or lock.runner_platform != first_lock.runner_platform
                or lock.pipelines.get(pipeline_name)
                != first_lock.pipelines[pipeline_name]
            )
        ):
            raise ValidationError(
                "Matrix children must share one sealed runner image, platform and supervisor Pipeline"
            )
        if lock:
            pipeline_binding(plan, child_pipeline_name, benchflow_image)
    annotations = {
        RUN_PLANS_ANNOTATION: matrix_payload_json(
            [_worker_plan(plan) for plan in plans]
        )
    }
    if first_lock:
        annotations[PIPELINE_ANNOTATION] = pipeline_name
    workspaces: list[dict[str, Any]] = [{"name": "target-kubeconfig", "emptyDir": {}}]
    kubeconfig_secret = next(iter(kubeconfig_secrets))
    if kubeconfig_secret:
        workspaces[0] = {
            "name": "target-kubeconfig",
            "secret": {"secretName": kubeconfig_secret},
        }

    return {
        "apiVersion": "tekton.dev/v1",
        "kind": "PipelineRun",
        "metadata": {
            "namespace": first_plan.execution.namespace,
            "generateName": f"{first_plan.metadata.name}-matrix-",
            "annotations": annotations,
            "labels": {
                "app.kubernetes.io/name": "benchflow",
                "benchflow.io/experiment": first_plan.metadata.name,
                "benchflow.io/platform": "matrix",
                "benchflow.io/mode": "matrix",
                "benchflow.io/execution-backend": "tekton",
                "benchflow.io/matrix-size": str(len(plans)),
                **execution_labels_for_matrix(plans, skip_reservation=True),
            },
        },
        "spec": {
            **binding,
            "taskRunTemplate": _task_run_template(first_plan, children=plans),
            "ttlSecondsAfterFinished": next(iter(ttl_values)),
            "timeouts": _execution_timeouts(_matrix_timeout(plans)),
            "params": [
                {"name": RUN_PLANS_CONFIGMAP_PARAM, "value": ""},
                *(
                    [{"name": "BENCHFLOW_IMAGE", "value": benchflow_image}]
                    if benchflow_image
                    else []
                ),
                {"name": "CHILD_PIPELINE_NAME", "value": child_pipeline_name},
            ],
            "workspaces": workspaces,
        },
    }


def wait_for_next_poll(poll_interval: float, deadline: float | None) -> bool:
    """Sleep until the next read. Return False when the deadline has passed."""
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        poll_interval = min(poll_interval, remaining)
    time.sleep(poll_interval)
    return True


def execution_not_found(namespace: str, name: str) -> CommandError:
    return CommandError(
        f"PipelineRun {name} in namespace {namespace} was not found",
        code="not_found",
        next_command=f"bflow experiment list --namespace {namespace}",
    )


def _get_pipelinerun(namespace: str, name: str) -> dict[str, Any] | None:
    client = require_any_command("oc", "kubectl")

    def read() -> dict[str, Any] | None:
        result = run_command(
            [client, "get", "pipelinerun", name, "-n", namespace, "-o", "json"],
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            return json.loads(result.stdout)
        output = str(result.stderr or result.stdout or "").strip()
        if "notfound" in output.lower() or "not found" in output.lower():
            return None
        raise CommandError(
            f"{client} get pipelinerun {name} -n {namespace} -o json: "
            f"{output or 'command failed'}"
        )

    return retry_transient_kubernetes_operation(
        read,
        description=f"reading PipelineRun {namespace}/{name}",
    )


def _list_pipelineruns(
    namespace: str, *, label_selector: str = ""
) -> list[dict[str, Any]]:
    argv = [
        require_any_command("oc", "kubectl"),
        "get",
        "pipelinerun",
        "-n",
        namespace,
    ]
    if label_selector:
        argv.extend(["-l", label_selector])
    argv.extend(["-o", "json"])
    payload = retry_transient_kubernetes_operation(
        lambda: run_json_command(argv),
        description=f"listing PipelineRuns in namespace {namespace}",
    )
    items = payload.get("items", [])
    return items if isinstance(items, list) else []


def _get_pipeline(namespace: str, name: str) -> dict[str, Any] | None:
    client = require_any_command("oc", "kubectl")
    result = run_command(
        [client, "get", "pipeline", name, "-n", namespace, "-o", "json"],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return json.loads(result.stdout)


def _list_taskruns(namespace: str, pipeline_run_name: str) -> list[dict[str, Any]]:
    argv = [
        require_any_command("oc", "kubectl"),
        "get",
        "taskrun",
        "-n",
        namespace,
        "-l",
        f"tekton.dev/pipelineRun={pipeline_run_name}",
        "-o",
        "json",
    ]
    payload = retry_transient_kubernetes_operation(
        lambda: run_json_command(argv),
        description=(
            f"listing TaskRuns for PipelineRun {namespace}/{pipeline_run_name}"
        ),
    )
    items = payload.get("items", [])
    return items if isinstance(items, list) else []


def _taskrun_state(taskrun: dict[str, Any]) -> str:
    conditions = (taskrun.get("status", {}) or {}).get("conditions", []) or []
    if not conditions:
        return "Pending"
    condition = conditions[0]
    status = str(condition.get("status", "") or "")
    if status == "True":
        return "Succeeded"
    if status == "False":
        return "Failed"
    if (taskrun.get("status", {}) or {}).get("startTime"):
        return "Running"
    return "Pending"


def _pipelinerun_state(pipelinerun: dict[str, Any]) -> tuple[str, bool, bool, str]:
    conditions = (pipelinerun.get("status", {}) or {}).get("conditions", []) or []
    if not conditions:
        return ("Pending", False, False, "")
    condition = conditions[0]
    status = str(condition.get("status", "") or "")
    reason = str(condition.get("reason", "") or "")
    message = str(condition.get("message", "") or "")
    if status == "True":
        return (reason or "Succeeded", True, True, message)
    if status == "False":
        return (reason or "Failed", True, False, message)
    if (pipelinerun.get("status", {}) or {}).get("startTime"):
        return ("Running", False, False, message)
    return ("Pending", False, False, message)


def _pipeline_task_names(pipelinerun: dict[str, Any]) -> list[str]:
    metadata = pipelinerun.get("metadata", {}) or {}
    namespace = str(metadata.get("namespace", "") or "").strip()
    spec = pipelinerun.get("spec", {}) or {}
    pipeline_ref = spec.get("pipelineRef", {}) or {}
    pipeline_name = str(pipeline_ref.get("name", "") or "").strip()
    pipeline_spec = spec.get("pipelineSpec") or (pipelinerun.get("status") or {}).get(
        "pipelineSpec"
    )
    if not pipeline_spec and namespace and pipeline_name:
        pipeline = _get_pipeline(namespace, pipeline_name)
        pipeline_spec = (pipeline or {}).get("spec")
    if pipeline_spec:
        names = [
            task["name"]
            for key in ("tasks", "finally")
            for task in pipeline_spec.get(key, [])
            if task.get("name")
        ]
        if names:
            return names

    seen: list[str] = []
    child_refs = (pipelinerun.get("status", {}) or {}).get("childReferences", []) or []
    for child in child_refs:
        task_name = str(child.get("pipelineTaskName", "") or "").strip()
        if task_name and task_name not in seen:
            seen.append(task_name)
    return seen


def _task_records(pipelinerun: dict[str, Any]) -> list[dict[str, str]]:
    """Describe every pipeline task, including those that have not started."""
    metadata = pipelinerun.get("metadata", {}) or {}
    namespace = str(metadata.get("namespace", "") or "").strip()
    pipeline_run_name = str(metadata.get("name", "") or "").strip()
    step_names = _pipeline_task_names(pipelinerun)
    records = {name: {"name": name, "status": "Pending"} for name in step_names}

    skipped = (pipelinerun.get("status", {}) or {}).get("skippedTasks", []) or []
    for item in skipped:
        name = str(item.get("name", "") or "").strip()
        if name:
            records[name] = {"name": name, "status": "Skipped"}

    if namespace and pipeline_run_name:
        for taskrun in _list_taskruns(namespace, pipeline_run_name):
            labels = (taskrun.get("metadata", {}) or {}).get("labels", {}) or {}
            step_name = str(labels.get("tekton.dev/pipelineTask", "") or "").strip()
            if not step_name:
                continue
            status = taskrun.get("status", {}) or {}
            state = _taskrun_state(taskrun)
            condition = (status.get("conditions") or [{}])[0]
            record = {
                "name": step_name,
                "status": state,
                "start_time": str(status.get("startTime") or ""),
                "completion_time": str(status.get("completionTime") or ""),
                "message": str(condition.get("message") or "")
                if state == "Failed"
                else "",
            }
            records[step_name] = {k: v for k, v in record.items() if v}

    return list(records.values())


def _task_status_pairs(pipelinerun: dict[str, Any]) -> list[tuple[str, str]]:
    return [(task["name"], task["status"]) for task in _task_records(pipelinerun)]


def _taskruns_for_step(
    namespace: str, pipeline_run_name: str, step_name: str
) -> list[dict[str, Any]]:
    taskruns = _list_taskruns(namespace, pipeline_run_name)
    matches = []
    for taskrun in taskruns:
        labels = (taskrun.get("metadata", {}) or {}).get("labels", {}) or {}
        if str(labels.get("tekton.dev/pipelineTask", "") or "").strip() == step_name:
            matches.append(taskrun)
    return matches


def _stream_logs(command: list[str]) -> None:
    """Pass log lines through to stdout and report a client that could not read them."""
    status = subprocess.run(command, check=False).returncode
    if status:
        raise CommandError(f"{' '.join(command)} exited with status {status}")


def _stream_taskrun_logs(
    namespace: str,
    taskrun: dict[str, Any],
    *,
    all_containers: bool,
    tail: int | None = None,
) -> None:
    taskrun_name = str(
        (taskrun.get("metadata", {}) or {}).get("name", "") or ""
    ).strip()
    if not taskrun_name:
        return
    if tail is None and shutil.which("tkn") is not None:
        step(f"Following logs for TaskRun {taskrun_name} in namespace {namespace}")
        command = ["tkn", "taskrun", "logs", "-f", "-n", namespace, taskrun_name]
        if all_containers:
            command.append("--all")
        _stream_logs(command)
        return

    client = require_any_command("oc", "kubectl")
    payload = run_json_command(
        [
            client,
            "get",
            "pod",
            "-n",
            namespace,
            "-l",
            f"tekton.dev/taskRun={taskrun_name}",
            "-o",
            "json",
        ]
    )
    items = payload.get("items", [])
    if not isinstance(items, list) or not items:
        raise CommandError(
            f"TaskRun {taskrun_name} exists but has no pod logs yet in namespace {namespace}"
        )
    for item in items:
        pod_name = str((item.get("metadata", {}) or {}).get("name", "") or "").strip()
        if not pod_name:
            continue
        step(f"Reading logs from pod {pod_name} in namespace {namespace}")
        command = [client, "logs", "pod/" + pod_name, "-n", namespace, "--prefix"]
        command.append("-f" if tail is None else f"--tail={tail}")
        if all_containers:
            command.append("--all-containers=true")
        _stream_logs(command)


def _pipelinerun_log_stream_limit(client: str, namespace: str, name: str) -> int:
    payload = run_json_command(
        [
            client,
            "get",
            "pod",
            "-n",
            namespace,
            "-l",
            f"tekton.dev/pipelineRun={name}",
            "-o",
            "json",
        ]
    )
    items = payload.get("items", [])
    if not isinstance(items, list) or not items:
        return 20
    stream_count = 0
    for item in items:
        spec = item.get("spec", {}) or {}
        stream_count += len(spec.get("containers", []) or [])
        stream_count += len(spec.get("initContainers", []) or [])
    return max(20, stream_count)


def _styled_token(value: str, ansi: str, *, interactive: bool) -> str:
    if not interactive:
        return value
    return f"{ansi}{value}{_ANSI_RESET}"


def _render_step_segment(
    step_name: str, phase: str, *, interactive: bool, spinner_frame: str
) -> str:
    if phase == "Succeeded":
        return _styled_token(f"✓ {step_name}", _ANSI_GREEN, interactive=interactive)
    if phase in {"Failed", "Error"}:
        return _styled_token(f"✗ {step_name}", _ANSI_RED, interactive=interactive)
    if phase == "Running":
        return _styled_token(
            f"{spinner_frame} {step_name}", _ANSI_CYAN, interactive=interactive
        )
    if phase in {"Skipped", "Omitted"}:
        return _styled_token(f"⊘ {step_name}", _ANSI_DIM, interactive=interactive)
    return _styled_token(step_name, _ANSI_DIM, interactive=interactive)


def _render_status_line(
    step_statuses: list[tuple[str, str]], *, interactive: bool, spinner_frame: str
) -> str:
    return " › ".join(
        _render_step_segment(
            step_name,
            phase,
            interactive=interactive,
            spinner_frame=spinner_frame,
        )
        for step_name, phase in step_statuses
    )


def _truncate_live_line(line: str) -> str:
    if "\033[" in line:
        return line
    columns = shutil.get_terminal_size((120, 20)).columns
    if len(line) <= columns:
        return line
    if columns <= 1:
        return line
    return line[: max(columns - 1, 0)]


class _TerminalWatchUI:
    def __init__(self) -> None:
        self._initialized = False

    def update(self, line: str) -> None:
        if self._initialized:
            sys.stderr.write("\033[1F")
        sys.stderr.write("\033[2K")
        sys.stderr.write(f"  {_truncate_live_line(line)}\n")
        sys.stderr.flush()
        self._initialized = True


class TektonOrchestrator:
    name = "tekton"

    def render_run(
        self,
        plan: ResolvedRunPlan,
        *,
        execution_name: str,
        skip_kueue_reservation: bool = False,
        benchflow_image: str | None = None,
    ) -> dict[str, Any]:
        return render_pipelinerun(
            plan,
            pipeline_name=execution_name,
            skip_kueue_reservation=skip_kueue_reservation,
            benchflow_image=benchflow_image,
        )

    def render_matrix(
        self,
        plans: list[ResolvedRunPlan],
        *,
        execution_name: str,
        child_execution_name: str,
        benchflow_image: str | None = None,
    ) -> dict[str, Any]:
        return render_matrix_pipelinerun(
            plans,
            pipeline_name=execution_name,
            child_pipeline_name=child_execution_name,
            benchflow_image=benchflow_image,
        )

    def get(self, namespace: str, name: str) -> dict[str, Any] | None:
        return _get_pipelinerun(namespace, name)

    def list(self, namespace: str, *, label_selector: str = "") -> list[dict[str, Any]]:
        return _list_pipelineruns(namespace, label_selector=label_selector)

    def summarize(self, resource: dict[str, Any]) -> ExecutionSummary:
        metadata = resource.get("metadata", {}) or {}
        labels = metadata.get("labels", {}) or {}
        status, finished, succeeded, message = _pipelinerun_state(resource)
        status_payload = resource.get("status", {}) or {}
        return ExecutionSummary(
            name=str(metadata.get("name", "")),
            namespace=str(metadata.get("namespace", "")),
            experiment=str(labels.get("benchflow.io/experiment", "")),
            platform=str(labels.get("benchflow.io/platform", "")),
            mode=str(labels.get("benchflow.io/mode", "")),
            backend="tekton",
            status=status,
            finished=finished,
            succeeded=succeeded,
            start_time=str(
                status_payload.get("startTime") or metadata.get("creationTimestamp", "")
            ),
            completion_time=str(status_payload.get("completionTime", "")),
            message=str(message),
            parent_execution=str(labels.get("benchflow.io/parent-execution", "")),
            matrix_index=str(labels.get("benchflow.io/matrix-index", "")),
            matrix_size=str(labels.get("benchflow.io/matrix-size", "")),
        )

    def cancel(self, namespace: str, name: str) -> None:
        client = require_any_command("oc", "kubectl")
        run_command(
            [
                client,
                "patch",
                "pipelinerun",
                name,
                "-n",
                namespace,
                "--type",
                "merge",
                "-p",
                '{"spec":{"status":"CancelledRunFinally"}}',
            ]
        )

    def tasks(self, resource: dict[str, Any]) -> list[dict[str, str]]:
        return _task_records(resource)

    def follow(
        self,
        namespace: str,
        name: str,
        *,
        poll_interval: int = 5,
        deadline: float | None = None,
    ) -> bool | None:
        """Return the outcome, or None when the deadline passes first."""
        step(f"Watching PipelineRun {name} in namespace {namespace}")
        interactive = sys.stderr.isatty()
        watch_ui: _TerminalWatchUI | None = _TerminalWatchUI() if interactive else None
        last_state: tuple[str, bool, bool, str] | None = None
        last_pairs: list[tuple[str, str]] | None = None
        spinner_index = 0
        while True:
            payload = _get_pipelinerun(namespace, name)
            if payload is None:
                raise execution_not_found(namespace, name)
            state = _pipelinerun_state(payload)
            pairs = _task_status_pairs(payload)
            spinner_frame = _SPINNER_FRAMES[spinner_index % len(_SPINNER_FRAMES)]
            spinner_index += 1

            if interactive and watch_ui is not None:
                watch_ui.update(
                    _render_status_line(
                        pairs, interactive=True, spinner_frame=spinner_frame
                    )
                )
            elif state != last_state or pairs != last_pairs:
                if pairs:
                    detail(
                        _render_status_line(
                            pairs, interactive=False, spinner_frame=spinner_frame
                        )
                    )
                label, _, _, message = state
                detail(f"{name}: {label}")
                if message:
                    detail(message)

            last_state = state
            last_pairs = pairs
            label, finished, succeeded, message = state
            if finished:
                if succeeded:
                    success(f"{name}: {label}")
                else:
                    warning(f"{name}: {label}")
                if message:
                    detail(message)
                return succeeded
            if not wait_for_next_poll(poll_interval, deadline):
                return None

    def list_steps(self, namespace: str, name: str) -> list[str]:
        pipelinerun = _get_pipelinerun(namespace, name)
        if pipelinerun is None:
            raise execution_not_found(namespace, name)
        return _pipeline_task_names(pipelinerun)

    def logs(
        self,
        namespace: str,
        name: str,
        *,
        step_name: str | None = None,
        all_logs: bool = False,
        all_containers: bool = False,
        tail: int | None = None,
    ) -> None:
        pipelinerun = _get_pipelinerun(namespace, name)
        if pipelinerun is None:
            raise execution_not_found(namespace, name)

        if all_logs:
            if tail is None and shutil.which("tkn") is not None:
                step(f"Following PipelineRun {name} logs in namespace {namespace}")
                _stream_logs(
                    ["tkn", "pipelinerun", "logs", "-f", "-n", namespace, name]
                )
                return

            step(f"Reading PipelineRun {name} logs in namespace {namespace}")
            client = require_any_command("oc", "kubectl")
            max_log_requests = _pipelinerun_log_stream_limit(client, namespace, name)
            _stream_logs(
                [
                    client,
                    "logs",
                    "-f" if tail is None else f"--tail={tail}",
                    "-n",
                    namespace,
                    "-l",
                    f"tekton.dev/pipelineRun={name}",
                    "--all-containers=true",
                    "--prefix",
                    "--max-log-requests",
                    str(max_log_requests),
                ]
            )
            return

        available_steps = _pipeline_task_names(pipelinerun)
        if not step_name:
            raise ValidationError(
                "step logs require a step name; use list_steps first or pass --all"
            )
        if step_name not in available_steps:
            choices = ", ".join(available_steps) or "<none>"
            raise ValidationError(
                f"unknown step {step_name!r} for PipelineRun {name}; available steps: {choices}",
                code="not_found",
                next_command=f"bflow experiment logs {name} --namespace {namespace}",
            )

        taskruns = _taskruns_for_step(namespace, name, step_name)
        if not taskruns:
            raise CommandError(
                f"PipelineRun step {step_name!r} exists but has no TaskRun logs yet"
            )
        for taskrun in taskruns:
            _stream_taskrun_logs(
                namespace, taskrun, all_containers=all_containers, tail=tail
            )
