from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .cluster import (
    CommandError,
    create_manifest,
    require_any_command,
    retry_transient_kubernetes_operation,
    run_command,
    run_json_command,
    use_kubeconfig,
)
from .contracts import ExecutionSummary, ResolvedRunPlan, ValidationError
from .gpu_resources import deployment_gpus
from .kube.admission import (
    GpuUsage,
    POD_RELEASE,
    RELEASE_NAMESPACE,
    Reservation,
    TargetAdmission,
)
from .kube.namespaces import config_data, NAMESPACES_NAME, TARGETS_NAME
from .loaders import load_run_plan_data
from .contracts.models import sanitize_name, scoped_resource_name
from .node_exclusive import (
    NODE_EXCLUSIVE_RELEASE_LABEL,
    release_reservation,
    reserve_nodes,
)
from .platform_state import SETUP_KEY_ANNOTATION

from .ui import detail, step, success, warning

KUEUE_NAMESPACE = "kueue-system"
KUEUE_API_VERSION = "kueue.x-k8s.io/v1beta2"
REMOTE_GPU_RESOURCE = "benchflow.io/remote-gpu"
REMOTE_CAPACITY_ADMISSION_CHECK = "benchflow-remote-capacity"
REMOTE_CAPACITY_CONTROLLER_NAME = "benchflow.io/remote-capacity"
REMOTE_CAPACITY_CONTROLLER_DEPLOYMENT = "benchflow-remote-capacity-controller"
DEFAULT_RESOURCE_FLAVOR = "default-flavor"
LOCAL_CLUSTER_QUEUE = "local"
DEFAULT_CONTROLLER_IMAGE = "ghcr.io/albertoperdomo2/benchflow:latest"
KUEUE_SKIP_RESERVATION_LABEL = "benchflow.io/kueue-skip-reservation"
_NVIDIA_GPU_RESOURCE = "nvidia.com/gpu"
_NVIDIA_DRA_GPU_DEVICE_CLASS = "gpu.nvidia.com"
REQUESTED_GPUS_LABEL = "benchflow.io/requested-gpus"
PRIORITY_LABEL = "benchflow.io/priority"
CLUSTER_QUEUE_LABEL = "benchflow.io/cluster-name"
TARGET_KUBECONFIG_SECRET_LABEL = "benchflow.io/target-kubeconfig-secret"
EXECUTION_NAME_LABEL = "benchflow.io/execution-name"
SUBMISSION_CONFIGMAP_LABEL = "benchflow.io/submission-configmap"
SUBMISSION_MANIFEST_KEY = "manifest.json"
_CANCEL_REQUEST = "benchflow.io/cancel-requested"
NODE_EXCLUSIVE_FINALIZER = "benchflow.io/node-exclusive-reservation"
OWNER_WORKLOAD_FINALIZER = "benchflow.io/deployment-reservation"
PHYSICAL_ADMISSION_FINALIZER = "benchflow.io/target-admission"
_RUN_PLAN_PARAM = "RUN_PLAN"


def _now_rfc3339() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def cluster_queue_name(cluster_name: str) -> str:
    normalized = str(cluster_name).strip()
    if not normalized:
        raise ValidationError("cluster queue name must not be empty")
    return sanitize_name(normalized, max_length=63)


def cluster_name_from_plan(plan: ResolvedRunPlan) -> str:
    if plan.target_cluster.name:
        return cluster_queue_name(plan.target_cluster.name)
    if plan.target_cluster.kubeconfig_secret:
        return cluster_queue_name(plan.target_cluster.kubeconfig_secret)
    return LOCAL_CLUSTER_QUEUE


def cluster_name_from_plans(plans: list[ResolvedRunPlan]) -> str:
    if not plans:
        raise ValidationError("at least one RunPlan is required")
    names = {cluster_name_from_plan(plan) for plan in plans}
    if len(names) != 1:
        raise ValidationError("matrix runs must resolve to one cluster queue")
    return next(iter(names))


def target_kubeconfig_secret_from_plan(plan: ResolvedRunPlan) -> str:
    return str(plan.target_cluster.kubeconfig_secret or "").strip()


def target_kubeconfig_secret_from_plans(plans: list[ResolvedRunPlan]) -> str:
    if not plans:
        raise ValidationError("at least one RunPlan is required")
    secret_names = {target_kubeconfig_secret_from_plan(plan) for plan in plans}
    if len(secret_names) != 1:
        raise ValidationError(
            "matrix runs must resolve to one target kubeconfig Secret"
        )
    return next(iter(secret_names))


def requested_gpus(plan: ResolvedRunPlan) -> int:
    # A load generator consumes the serving release's existing allocation.
    # Its Workload still participates in setup-key ordering and exclusive teardown.
    if not plan.stages.deploy:
        return 0
    return deployment_gpus(plan.deployment)


def requested_gpus_for_matrix(plans: list[ResolvedRunPlan]) -> int:
    if not plans:
        raise ValidationError("at least one RunPlan is required")
    return max(requested_gpus(plan) for plan in plans)


def execution_labels_for_plan(
    plan: ResolvedRunPlan,
    *,
    skip_reservation: bool = False,
) -> dict[str, str]:
    labels = {
        CLUSTER_QUEUE_LABEL: cluster_name_from_plan(plan),
        REQUESTED_GPUS_LABEL: str(requested_gpus(plan)),
        PRIORITY_LABEL: str(plan.execution.priority),
        KUEUE_SKIP_RESERVATION_LABEL: str(skip_reservation).lower(),
    }
    secret_name = target_kubeconfig_secret_from_plan(plan)
    if secret_name:
        labels[TARGET_KUBECONFIG_SECRET_LABEL] = secret_name
    return labels


def execution_labels_for_matrix(
    plans: list[ResolvedRunPlan],
    *,
    skip_reservation: bool = False,
) -> dict[str, str]:
    if not plans:
        raise ValidationError("at least one RunPlan is required")
    priorities = {plan.execution.priority for plan in plans}
    if len(priorities) != 1:
        raise ValidationError("matrix runs must resolve to one execution priority")
    labels = {
        CLUSTER_QUEUE_LABEL: cluster_name_from_plans(plans),
        REQUESTED_GPUS_LABEL: str(
            0 if skip_reservation else requested_gpus_for_matrix(plans)
        ),
        PRIORITY_LABEL: str(next(iter(priorities))),
        KUEUE_SKIP_RESERVATION_LABEL: str(skip_reservation).lower(),
    }
    secret_name = target_kubeconfig_secret_from_plans(plans)
    if secret_name:
        labels[TARGET_KUBECONFIG_SECRET_LABEL] = secret_name
    return labels


def reservation_required_for_labels(labels: dict[str, str] | None) -> bool:
    if not labels:
        return False
    return (
        str(labels.get(KUEUE_SKIP_RESERVATION_LABEL, "false")).strip().lower() != "true"
    )


def requested_gpus_from_labels(labels: dict[str, str] | None) -> int:
    if not labels:
        return 0
    try:
        return int(str(labels.get(REQUESTED_GPUS_LABEL) or "0"))
    except ValueError:
        return 0


def priority_from_labels(labels: dict[str, str] | None) -> int:
    if not labels:
        return 0
    try:
        priority = int(str(labels.get(PRIORITY_LABEL) or "0"))
    except ValueError:
        return 0
    return max(0, min(priority, 2_147_483_647))


def queue_name_from_labels(labels: dict[str, str] | None) -> str:
    raw = "" if not labels else str(labels.get(CLUSTER_QUEUE_LABEL) or "").strip()
    return cluster_queue_name(raw or LOCAL_CLUSTER_QUEUE)


def target_secret_from_labels(labels: dict[str, str] | None) -> str:
    if not labels:
        return ""
    return str(labels.get(TARGET_KUBECONFIG_SECRET_LABEL) or "").strip()


def execution_name_from_labels(labels: dict[str, str] | None) -> str:
    if not labels:
        return ""
    return str(labels.get(EXECUTION_NAME_LABEL) or "").strip()


def submission_configmap_name_from_labels(labels: dict[str, str] | None) -> str:
    if not labels:
        return ""
    return str(labels.get(SUBMISSION_CONFIGMAP_LABEL) or "").strip()


def ensure_queue_registration(namespace: str, cluster_name: str) -> None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    normalized_name = cluster_queue_name(cluster_name)
    admissioncheck_result = run_command(
        [
            kubectl_cmd,
            "get",
            "admissioncheck",
            REMOTE_CAPACITY_ADMISSION_CHECK,
            "-o",
            "json",
        ],
        capture_output=True,
        check=False,
    )
    if admissioncheck_result.returncode != 0:
        details = (admissioncheck_result.stderr or "").strip() or (
            admissioncheck_result.stdout or ""
        ).strip()
        if details:
            raise CommandError(
                "failed to read BenchFlow Kueue AdmissionCheck "
                f"{REMOTE_CAPACITY_ADMISSION_CHECK!r}: {details}"
            )
        raise CommandError(
            "BenchFlow Kueue support is not installed in the management cluster; "
            "run bflow bootstrap in the management cluster first"
        )
    localqueue_result = run_command(
        [
            kubectl_cmd,
            "get",
            "localqueue",
            normalized_name,
            "-n",
            namespace,
            "-o",
            "json",
        ],
        capture_output=True,
        check=False,
    )
    if localqueue_result.returncode != 0:
        details = (localqueue_result.stderr or "").strip() or (
            localqueue_result.stdout or ""
        ).strip()
        if details:
            raise CommandError(
                f"failed to read Kueue LocalQueue {normalized_name!r} in namespace "
                f"{namespace}: {details}"
            )
        raise CommandError(
            f"no Kueue LocalQueue named {normalized_name!r} found in namespace {namespace}; "
            f"bootstrap the cluster registration for {cluster_name!r} first"
        )
    admissioncheck = json.loads(admissioncheck_result.stdout or "{}")
    active = False
    for condition in admissioncheck.get("status", {}).get("conditions", []) or []:
        if (
            str(condition.get("type") or "") == "Active"
            and str(condition.get("status") or "") == "True"
        ):
            active = True
            break
    if not active:
        raise CommandError(
            "BenchFlow remote-capacity AdmissionCheck exists but is not Active yet; "
            "wait for the controller deployment to become ready and retry"
        )


def _workload_json(
    *,
    namespace: str,
    cluster_name: str,
    execution_prefix: str,
    execution_name: str,
    submission_configmap_name: str,
    requested_gpu_count: int,
    priority: int,
    execution_labels: dict[str, str] | None = None,
    execution_annotations: dict[str, str] | None = None,
) -> dict[str, Any]:
    requests = (
        {REMOTE_GPU_RESOURCE: str(requested_gpu_count)} if requested_gpu_count else {}
    )
    name = scoped_resource_name(execution_name or execution_prefix, "reservation")
    labels = {
        "app.kubernetes.io/name": "benchflow",
        "benchflow.io/managed-by": "benchflow",
        CLUSTER_QUEUE_LABEL: cluster_name,
        REQUESTED_GPUS_LABEL: str(requested_gpu_count),
        EXECUTION_NAME_LABEL: execution_name,
        SUBMISSION_CONFIGMAP_LABEL: submission_configmap_name,
    }
    for key, value in (execution_labels or {}).items():
        cleaned_key = str(key).strip()
        cleaned_value = str(value).strip()
        if cleaned_key and cleaned_value:
            labels[cleaned_key] = cleaned_value
    finalizers = (
        [NODE_EXCLUSIVE_FINALIZER] if labels.get(NODE_EXCLUSIVE_RELEASE_LABEL) else []
    )
    return {
        "apiVersion": KUEUE_API_VERSION,
        "kind": "Workload",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": labels,
            **({"finalizers": finalizers} if finalizers else {}),
            "annotations": {
                str(key): str(value)
                for key, value in (execution_annotations or {}).items()
                if str(key).strip() and str(value).strip()
            },
        },
        "spec": {
            "active": True,
            "queueName": cluster_name,
            "priority": priority,
            "podSets": [
                {
                    "name": "main",
                    "count": 1,
                    "template": {
                        "spec": {
                            "restartPolicy": "Never",
                            "containers": [
                                {
                                    "name": "reservation",
                                    "image": "registry.k8s.io/pause:3.10",
                                    "resources": {"requests": requests}
                                    if requests
                                    else {},
                                }
                            ],
                        }
                    },
                }
            ],
        },
    }


def create_reservation_workload(
    *,
    namespace: str,
    cluster_name: str,
    execution_prefix: str,
    execution_name: str,
    submission_configmap_name: str,
    requested_gpu_count: int,
    priority: int,
    execution_labels: dict[str, str] | None = None,
    execution_annotations: dict[str, str] | None = None,
) -> str:
    kubectl_cmd = require_any_command("oc", "kubectl")
    ensure_queue_registration(namespace, cluster_name)
    workload = _workload_json(
        namespace=namespace,
        cluster_name=cluster_name,
        execution_prefix=execution_prefix,
        execution_name=execution_name,
        submission_configmap_name=submission_configmap_name,
        requested_gpu_count=requested_gpu_count,
        priority=priority,
        execution_labels=execution_labels,
        execution_annotations=execution_annotations,
    )
    result = run_command(
        [kubectl_cmd, "create", "-n", namespace, "-f", "-", "-o", "json"],
        input_text=json.dumps(workload),
        capture_output=True,
    )
    payload = json.loads(result.stdout or "{}")
    name = str(payload.get("metadata", {}).get("name") or "")
    if not name:
        raise CommandError("reservation workload creation returned no name")
    detail(f"Created Kueue reservation workload {name} for cluster {cluster_name}")
    return name


def _workload_status(namespace: str, name: str) -> dict[str, Any] | None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    result = run_command(
        [
            kubectl_cmd,
            "get",
            "workload",
            name,
            "-n",
            namespace,
            "--ignore-not-found",
            "-o",
            "json",
        ],
        capture_output=True,
    )
    return json.loads(result.stdout) if result.stdout.strip() else None


def wait_for_reservation(
    *,
    namespace: str,
    workload_name: str,
    timeout_seconds: int = 86400,
) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        payload = _workload_status(namespace, workload_name)
        if payload is None:
            raise CommandError(f"reservation workload {workload_name} disappeared")
        status = payload.get("status", {}) or {}
        if workload_can_start(payload):
            success(f"Kueue admitted reservation workload {workload_name}")
            return
        for check_state in status.get("admissionChecks", []) or []:
            state = str(check_state.get("state") or "")
            if state == "Rejected":
                message = str(check_state.get("message") or "rejected")
                raise CommandError(
                    f"reservation workload {workload_name} was rejected: {message}"
                )
        time.sleep(3)
    raise CommandError(f"timed out waiting for reservation workload {workload_name}")


def delete_reservation_workload(namespace: str, workload_name: str) -> None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    run_command(
        [
            kubectl_cmd,
            "delete",
            "workload",
            workload_name,
            "-n",
            namespace,
            "--ignore-not-found",
            "--wait=false",
        ],
        check=False,
    )


def request_reservation_cancellation(namespace: str, workload: dict) -> None:
    # The controller is the single writer for admission and release. A request
    # survives an in-flight create and is still present after a controller restart.
    run_command(
        [
            require_any_command("oc", "kubectl"),
            "annotate",
            "workload",
            workload["metadata"]["name"],
            "-n",
            namespace,
            f"{_CANCEL_REQUEST}=true",
            "--overwrite",
        ]
    )


def _cancel_started_execution(namespace: str, workload: dict) -> bool:
    """Request a graceful stop. Return true for a cancelled child that never started."""
    metadata = workload.get("metadata", {})
    if metadata.get("annotations", {}).get(_CANCEL_REQUEST) != "true":
        return False
    execution_name = _workload_execution_name(workload)
    if not execution_name:
        return False
    run = _pipeline_run_payload(namespace, execution_name)
    if run is not None:
        _cancel_active_run(namespace, execution_name, run)
        return False  # The execution finalizer/controller still own its reservation.
    return True


def _cancel_active_run(namespace, name, run):
    from .orchestration.tekton import TektonOrchestrator, cancellation_requested

    if run is None or _pipeline_run_finished(run):
        return False
    if not cancellation_requested(run):
        TektonOrchestrator().cancel(namespace, name)
    return True


def _remove_cancelled_submission(namespace: str, workload: dict) -> None:
    metadata = workload["metadata"]
    from .orchestration.matrix_payloads import (
        delete_matrix_run_plans_configmap,
        matrix_run_plans_configmap_name_from_labels,
    )

    delete_submission_configmap(
        namespace, _workload_submission_configmap_name(workload)
    )
    delete_matrix_run_plans_configmap(
        namespace,
        matrix_run_plans_configmap_name_from_labels(metadata.get("labels", {})),
    )
    _release_and_unfinalize_workload(namespace, workload)
    delete_reservation_workload(namespace, metadata["name"])


def submission_configmap_name(execution_name: str) -> str:
    return scoped_resource_name(execution_name, "submission")


def create_submission_configmap(
    *,
    namespace: str,
    execution_name: str,
    manifest: dict[str, Any],
) -> str:
    configmap_name = submission_configmap_name(execution_name)
    stored = json.dumps(manifest, separators=(",", ":"), sort_keys=True)
    if len(stored.encode()) > 1024 * 1024:
        raise ValidationError(
            "The execution manifest exceeds the 1 MiB Kubernetes ConfigMap limit for queued work"
        )
    payload = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": configmap_name,
            "namespace": namespace,
            "labels": {
                "app.kubernetes.io/name": "benchflow",
                "benchflow.io/managed-by": "benchflow",
                EXECUTION_NAME_LABEL: execution_name,
                SUBMISSION_CONFIGMAP_LABEL: configmap_name,
            },
        },
        "data": {SUBMISSION_MANIFEST_KEY: stored},
    }
    create_manifest(
        json.dumps(payload, separators=(",", ":"), sort_keys=True), namespace
    )
    detail(f"Stored queued execution manifest in ConfigMap {configmap_name}")
    return configmap_name


def _submission_configmap_payload(namespace: str, name: str) -> dict[str, Any] | None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    result = run_command(
        [
            kubectl_cmd,
            "get",
            "configmap",
            name,
            "-n",
            namespace,
            "--ignore-not-found",
            "-o",
            "json",
        ],
        capture_output=True,
    )
    return json.loads(result.stdout) if result.stdout.strip() else None


def _manifest_from_submission_configmap(configmap: dict[str, Any]) -> dict[str, Any]:
    manifest_text = str(
        (configmap.get("data", {}) or {}).get(SUBMISSION_MANIFEST_KEY) or ""
    ).strip()
    if not manifest_text:
        raise CommandError(f"submission ConfigMap is missing {SUBMISSION_MANIFEST_KEY}")
    try:
        manifest = json.loads(manifest_text)
    except json.JSONDecodeError as exc:
        raise CommandError(
            "submission ConfigMap contains invalid manifest JSON"
        ) from exc
    if not isinstance(manifest, dict):
        raise CommandError("submission ConfigMap manifest must be a JSON object")
    return manifest


def _queued_run_plan(manifest: dict[str, Any]) -> ResolvedRunPlan:
    params = (manifest.get("spec", {}) or {}).get("params", []) or []
    for param in params:
        if str((param or {}).get("name") or "") != _RUN_PLAN_PARAM:
            continue
        raw = str((param or {}).get("value") or "").strip()
        if not raw:
            break
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CommandError("queued execution has invalid RunPlan JSON") from exc
        if not isinstance(payload, dict):
            raise CommandError("queued execution RunPlan must be a JSON object")
        return load_run_plan_data(payload)
    raise CommandError("queued execution manifest has no RunPlan")


def delete_submission_configmap(namespace: str, configmap_name: str) -> None:
    if not configmap_name:
        return
    kubectl_cmd = require_any_command("oc", "kubectl")
    run_command(
        [
            kubectl_cmd,
            "delete",
            "configmap",
            configmap_name,
            "-n",
            namespace,
            "--ignore-not-found",
            "--wait=false",
        ],
        check=False,
    )


def list_reservation_workloads(namespace: str) -> list[dict[str, Any]]:
    kubectl_cmd = require_any_command("oc", "kubectl")
    argv = [
        kubectl_cmd,
        "get",
        "workloads",
        "-n",
        namespace,
        "-l",
        "app.kubernetes.io/name=benchflow,benchflow.io/managed-by=benchflow",
        "-o",
        "json",
    ]
    payload = retry_transient_kubernetes_operation(
        lambda: run_json_command(argv),
        description=f"listing BenchFlow reservation workloads in {namespace}",
    )
    return list(payload.get("items", []) or [])


def reservation_workload_by_execution_name(
    namespace: str, execution_name: str
) -> dict[str, Any] | None:
    for workload in list_reservation_workloads(namespace):
        if _workload_execution_name(workload) == execution_name:
            return workload
    return None


def _workload_status_summary(workload: dict[str, Any]) -> tuple[str, bool, bool, str]:
    status = workload.get("status", {}) or {}
    if (
        workload.get("metadata", {}).get("annotations", {}).get(_CANCEL_REQUEST)
        == "true"
    ):
        return ("Cancelling", False, False, "awaiting controller cancellation")
    if workload_can_start(workload):
        return ("Starting", False, False, "admitted; waiting for PipelineRun start")
    if _workload_is_admitted(workload):
        return (
            "Queued",
            False,
            False,
            "Waiting for the BenchFlow target admission check. Refresh the target registration if the ClusterQueue predates zero-GPU checks.",
        )
    for check_state in status.get("admissionChecks", []) or []:
        state = str(check_state.get("state") or "")
        message = str(check_state.get("message") or "")
        if state == "Rejected":
            return ("Rejected", True, False, message)
        if state in {"Ready", "Retry", "Pending"}:
            return ("Queued", False, False, message)
    return ("Queued", False, False, "")


def summarize_reservation_workload(workload: dict[str, Any]) -> ExecutionSummary:
    metadata = workload.get("metadata", {}) or {}
    labels = metadata.get("labels", {}) or {}
    status, finished, succeeded, message = _workload_status_summary(workload)
    return ExecutionSummary(
        name=_workload_execution_name(workload) or str(metadata.get("name", "")),
        namespace=str(metadata.get("namespace", "")),
        experiment=str(labels.get("benchflow.io/experiment", "")),
        platform=str(labels.get("benchflow.io/platform", "")),
        mode=str(labels.get("benchflow.io/mode", "")),
        backend="tekton",
        status=status,
        finished=finished,
        succeeded=succeeded,
        start_time=str(metadata.get("creationTimestamp", "")),
        completion_time="",
        message=message,
        parent_execution=str(labels.get("benchflow.io/parent-execution", "")),
        matrix_index=str(labels.get("benchflow.io/matrix-index", "")),
        matrix_size=str(labels.get("benchflow.io/matrix-size", "")),
    )


def _ready_schedulable_node_names(payload: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for item in payload.get("items", []) or []:
        spec = item.get("spec", {}) or {}
        if spec.get("unschedulable"):
            continue
        ready = any(
            condition.get("type") == "Ready"
            and str(condition.get("status") or "") == "True"
            for condition in item.get("status", {}).get("conditions", []) or []
        )
        if ready:
            name = str((item.get("metadata", {}) or {}).get("name") or "").strip()
            if name:
                names.add(name)
    return names


def _legacy_gpu_capacity(payload: dict[str, Any]) -> int:
    total = 0
    for item in payload.get("items", []) or []:
        spec = item.get("spec", {}) or {}
        if spec.get("unschedulable"):
            continue
        ready = False
        for condition in item.get("status", {}).get("conditions", []) or []:
            if (
                condition.get("type") == "Ready"
                and str(condition.get("status") or "") == "True"
            ):
                ready = True
                break
        if not ready:
            continue
        allocatable = item.get("status", {}).get("allocatable", {}) or {}
        try:
            total += int(str(allocatable.get(_NVIDIA_GPU_RESOURCE) or "0"))
        except ValueError:
            continue
    return total


def _optional_json_command(command: list[str]) -> dict[str, Any]:
    result = run_command(command, capture_output=True, check=False)
    if result.returncode != 0:
        return {}
    try:
        payload = json.loads(result.stdout or "{}")
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _dra_gpu_capacity(kubectl_cmd: str, ready_node_names: set[str]) -> int:
    device_class = _optional_json_command(
        [kubectl_cmd, "get", "deviceclass", _NVIDIA_DRA_GPU_DEVICE_CLASS, "-o", "json"]
    )
    spec = device_class.get("spec", {}) or {}
    if spec.get("extendedResourceName") != _NVIDIA_GPU_RESOURCE:
        return 0

    payload = _optional_json_command(
        [kubectl_cmd, "get", "resourceslice", "-o", "json"]
    )
    devices: set[tuple[str, str, str]] = set()
    for item in payload.get("items", []) or []:
        slice_spec = item.get("spec", {}) or {}
        if str(slice_spec.get("driver") or "") != _NVIDIA_DRA_GPU_DEVICE_CLASS:
            continue
        node_name = str(slice_spec.get("nodeName") or "")
        if node_name not in ready_node_names:
            continue
        pool = slice_spec.get("pool", {}) or {}
        pool_name = str(pool.get("name") or "")
        if not pool_name:
            continue
        for device in slice_spec.get("devices", []) or []:
            device_name = str(device.get("name") or "")
            if device_name:
                devices.add((_NVIDIA_DRA_GPU_DEVICE_CLASS, pool_name, device_name))
    return len(devices)


def discover_cluster_gpu_capacity(kubeconfig: str | Path | None = None) -> int:
    kubectl_cmd = require_any_command("oc", "kubectl")
    with use_kubeconfig(kubeconfig):
        payload = run_json_command([kubectl_cmd, "get", "nodes", "-o", "json"])
        legacy_capacity = _legacy_gpu_capacity(payload)
        if legacy_capacity:
            return legacy_capacity
        return _dra_gpu_capacity(kubectl_cmd, _ready_schedulable_node_names(payload))


def discover_live_gpu_usage(kubeconfig: str | Path | None = None) -> GpuUsage:
    binary = require_any_command("oc", "kubectl")
    with use_kubeconfig(kubeconfig):
        nodes = run_json_command([binary, "get", "nodes", "-o", "json"])
        pods = run_json_command([binary, "get", "pods", "-A", "-o", "json"]).get(
            "items", []
        )
        if _legacy_gpu_capacity(nodes):
            return GpuUsage.from_pods(pods)
        claims = run_json_command([binary, "get", "resourceclaim", "-A", "-o", "json"])
        return GpuUsage.from_claims(claims.get("items", []), pods)


def ensure_cluster_queue_resources(
    *,
    namespace: str,
    cluster_name: str,
    gpu_capacity: int,
    include_local_queue: bool = True,
) -> None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    queue_name = cluster_queue_name(cluster_name)
    documents = [
        {
            "apiVersion": KUEUE_API_VERSION,
            "kind": "ResourceFlavor",
            "metadata": {"name": DEFAULT_RESOURCE_FLAVOR},
        },
        {
            "apiVersion": KUEUE_API_VERSION,
            "kind": "ClusterQueue",
            "metadata": {
                "name": queue_name,
                "labels": {
                    "app.kubernetes.io/name": "benchflow",
                    CLUSTER_QUEUE_LABEL: queue_name,
                },
            },
            "spec": {
                "namespaceSelector": {},
                "queueingStrategy": "BestEffortFIFO",
                "resourceGroups": [
                    {
                        "coveredResources": [REMOTE_GPU_RESOURCE],
                        "flavors": [
                            {
                                "name": DEFAULT_RESOURCE_FLAVOR,
                                "resources": [
                                    {
                                        "name": REMOTE_GPU_RESOURCE,
                                        "nominalQuota": str(max(0, gpu_capacity)),
                                    }
                                ],
                            }
                        ],
                    }
                ],
                "admissionChecksStrategy": {
                    # Platform operations request zero GPUs but share the same target.
                    "admissionChecks": [{"name": REMOTE_CAPACITY_ADMISSION_CHECK}]
                },
            },
        },
        {
            "apiVersion": KUEUE_API_VERSION,
            "kind": "LocalQueue",
            "metadata": {
                "namespace": namespace,
                "name": queue_name,
                "labels": {
                    "app.kubernetes.io/name": "benchflow",
                    CLUSTER_QUEUE_LABEL: queue_name,
                },
            },
            "spec": {"clusterQueue": queue_name},
        },
    ]
    if not include_local_queue:
        documents = [
            document for document in documents if document["kind"] != "LocalQueue"
        ]
    manifest = yaml.safe_dump_all(documents, sort_keys=False)
    run_command([kubectl_cmd, "apply", "-f", "-"], input_text=manifest)
    success(
        f"Registered Kueue LocalQueue and ClusterQueue for {queue_name} with {gpu_capacity} GPU(s)"
    )


def _patch_admission_check_active(name: str) -> None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    payload = run_json_command(
        [kubectl_cmd, "get", "admissioncheck", name, "-o", "json"]
    )
    conditions = list(payload.get("status", {}).get("conditions", []) or [])
    for condition in conditions:
        if (
            str(condition.get("type") or "") == "Active"
            and str(condition.get("status") or "") == "True"
        ):
            return
    active = {
        "type": "Active",
        "status": "True",
        "reason": "ControllerReady",
        "message": "BenchFlow remote capacity controller is running",
        "lastTransitionTime": _now_rfc3339(),
        "observedGeneration": int(
            payload.get("metadata", {}).get("generation", 1) or 1
        ),
    }
    updated = [
        condition for condition in conditions if condition.get("type") != "Active"
    ]
    updated.append(active)
    run_command(
        [
            kubectl_cmd,
            "patch",
            "admissioncheck",
            name,
            "--subresource=status",
            "--type",
            "merge",
            "-p",
            json.dumps({"status": {"conditions": updated}}),
        ]
    )


def _workload_requests_gpus(workload: dict[str, Any]) -> int:
    labels = workload.get("metadata", {}).get("labels", {}) or {}
    return requested_gpus_from_labels(labels)


def _workload_execution_name(workload: dict[str, Any]) -> str:
    labels = workload.get("metadata", {}).get("labels", {}) or {}
    return execution_name_from_labels(labels)


def _workload_submission_configmap_name(workload: dict[str, Any]) -> str:
    labels = workload.get("metadata", {}).get("labels", {}) or {}
    return submission_configmap_name_from_labels(labels)


def _workload_setup_key(workload: dict[str, Any]) -> str:
    annotations = workload.get("metadata", {}).get("annotations", {}) or {}
    return str(annotations.get(SETUP_KEY_ANNOTATION) or "").strip()


def _pipeline_run_payload(namespace: str, name: str) -> dict[str, Any] | None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    result = run_command(
        [
            kubectl_cmd,
            "get",
            "pipelinerun",
            name,
            "-n",
            namespace,
            "--ignore-not-found",
            "-o",
            "json",
        ],
        capture_output=True,
    )
    return json.loads(result.stdout) if result.stdout.strip() else None


def _pipeline_run_finished(payload: dict[str, Any] | None) -> bool:
    if not payload:
        return False
    status = payload.get("status", {}) or {}
    if status.get("completionTime"):
        return True
    for condition in status.get("conditions", []) or []:
        if condition.get("type") == "Succeeded" and str(
            condition.get("status") or ""
        ) in {"True", "False"}:
            reason = str(condition.get("reason") or "")
            if reason in {"Succeeded", "Failed", "Cancelled", "PipelineRunTimeout"}:
                return True
    return False


def _workload_has_quota_reservation(workload: dict[str, Any]) -> bool:
    """Return whether Kueue has reserved quota for a workload."""
    status = workload.get("status", {}) or {}
    return bool(status.get("admission"))


def _workload_is_admitted(workload: dict[str, Any]) -> bool:
    """Return whether Kueue has admitted a workload after all checks passed."""
    status = workload.get("status", {}) or {}
    return any(
        str(condition.get("type") or "") == "Admitted"
        and str(condition.get("status") or "") == "True"
        for condition in status.get("conditions", []) or []
    )


def remote_capacity_ready(workload: dict[str, Any]) -> bool:
    return any(
        item.get("name") == REMOTE_CAPACITY_ADMISSION_CHECK
        and item.get("state") == "Ready"
        for item in (workload.get("status", {}).get("admissionChecks") or [])
    )


def workload_can_start(workload: dict[str, Any]) -> bool:
    if not _workload_is_admitted(workload):
        return False
    # Older ClusterQueues limited the check to GPU flavors and could admit a
    # zero-GPU operation while an exclusive teardown held the same target.
    labels = workload.get("metadata", {}).get("labels", {})
    return labels.get(REQUESTED_GPUS_LABEL) != "0" or remote_capacity_ready(workload)


def _capacity_held(workload):
    # A Ready admission check commits quota before Kueue sets Admitted.
    return _workload_is_admitted(workload) or remote_capacity_ready(workload)


def exclusive_blocker(workload, cluster_workloads):
    """Stop overtaking the first teardown, including across execution namespaces."""

    def exclusive(item):
        return (
            item.get("metadata", {}).get("labels", {}).get("benchflow.io/action")
            == "teardown"
        )

    if any(
        exclusive(item) and _capacity_held(item)
        for item in cluster_workloads
        if item is not workload
    ):
        return "an exclusive platform teardown is running"
    pending = sorted(
        (item for item in cluster_workloads if not _capacity_held(item)),
        key=_workload_creation_key,
    )
    barrier = next((item for item in pending if exclusive(item)), None)
    if barrier is None:
        return ""
    if workload is barrier:
        if pending[0] is not workload or any(
            _capacity_held(item) for item in cluster_workloads
        ):
            return (
                "exclusive platform teardown is waiting for all earlier users to drain"
            )
    elif _workload_creation_key(workload) >= _workload_creation_key(barrier):
        return "an earlier exclusive platform teardown must finish"
    return ""


def _workload_needs_capacity_check(workload: dict[str, Any]) -> bool:
    """Return whether a quota-reserved workload is awaiting admission checks."""
    return (
        not workload.get("metadata", {}).get("deletionTimestamp")
        and _workload_has_quota_reservation(workload)
        and not _capacity_held(workload)
    )


def _create_execution_from_workload(namespace: str, workload: dict[str, Any]) -> None:
    execution_name = _workload_execution_name(workload)
    if not execution_name:
        return
    if _pipeline_run_payload(namespace, execution_name) is not None:
        return
    configmap_name = _workload_submission_configmap_name(workload)
    if not configmap_name:
        raise CommandError(
            f"reservation workload {workload.get('metadata', {}).get('name', '')} "
            "is missing its submission ConfigMap label"
        )
    configmap = _submission_configmap_payload(namespace, configmap_name)
    if configmap is None:
        raise CommandError(
            f"submission ConfigMap {configmap_name} for execution {execution_name} was not found"
        )
    manifest_text = str(
        (configmap.get("data", {}) or {}).get(SUBMISSION_MANIFEST_KEY) or ""
    ).strip()
    if not manifest_text:
        raise CommandError(
            f"submission ConfigMap {configmap_name} is missing {SUBMISSION_MANIFEST_KEY}"
        )
    try:
        manifest = json.loads(manifest_text)
    except json.JSONDecodeError as exc:
        raise CommandError(
            f"submission ConfigMap {configmap_name} does not contain valid JSON"
        ) from exc
    metadata = manifest.setdefault("metadata", {})
    metadata["name"] = execution_name
    metadata["namespace"] = namespace
    metadata.pop("generateName", None)
    submitted = create_manifest(
        json.dumps(manifest, separators=(",", ":"), sort_keys=True), namespace
    )
    # A cancellation may arrive while the API server is creating this run.
    # Recheck the retained reservation before handing the execution to Tekton.
    current = _workload_status(namespace, workload["metadata"]["name"])
    if (
        current is None
        or current.get("metadata", {}).get("annotations", {}).get(_CANCEL_REQUEST)
        == "true"
    ):
        from .orchestration.tekton import TektonOrchestrator

        TektonOrchestrator().cancel(namespace, execution_name)
    from .orchestration.matrix_payloads import (
        adopt_matrix_run_plans_configmap,
        matrix_run_plans_configmap_name_from_labels,
    )

    adopt_matrix_run_plans_configmap(
        namespace=namespace,
        configmap_name=matrix_run_plans_configmap_name_from_labels(
            metadata.get("labels", {}) or {}
        ),
        owner_payload=submitted,
    )
    detail(f"Created PipelineRun {execution_name} from reservation workload")
    delete_submission_configmap(namespace, configmap_name)


def _patch_workload_check(
    namespace: str,
    workload: dict[str, Any],
    *,
    state: str,
    message: str,
    requeue_after_seconds: int | None = None,
) -> None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    status = workload.get("status", {}) or {}
    current_checks = list(status.get("admissionChecks", []) or [])
    existing = next(
        (
            entry
            for entry in current_checks
            if entry.get("name") == REMOTE_CAPACITY_ADMISSION_CHECK
        ),
        None,
    )
    desired = {
        "name": REMOTE_CAPACITY_ADMISSION_CHECK,
        "state": state,
        "lastTransitionTime": _now_rfc3339(),
        "message": message,
    }
    if state == "Retry" and requeue_after_seconds is not None:
        desired["requeueAfterSeconds"] = int(requeue_after_seconds)
    if existing:
        same_state = existing.get("state") == desired["state"]
        same_message = str(existing.get("message") or "") == desired["message"]
        same_retry = int(existing.get("requeueAfterSeconds") or 0) == int(
            desired.get("requeueAfterSeconds") or 0
        )
        if same_state and same_message and same_retry:
            return
    updated = [
        entry
        for entry in current_checks
        if entry.get("name") != REMOTE_CAPACITY_ADMISSION_CHECK
    ]
    updated.append(desired)
    # A name may be reused while a target-side claim is in flight. Never
    # grant a replacement UID or overwrite another controller's newer status.
    metadata = workload.get("metadata", {})
    preconditions = {
        key: metadata[key] for key in ("uid", "resourceVersion") if key in metadata
    }
    run_command(
        [
            kubectl_cmd,
            "patch",
            "workload",
            str(workload.get("metadata", {}).get("name") or ""),
            "-n",
            namespace,
            "--subresource=status",
            "--type",
            "merge",
            "-p",
            json.dumps(
                {"metadata": preconditions, "status": {"admissionChecks": updated}}
            ),
        ],
        capture_output=True,
    )


def _workload_creation_key(workload: dict[str, Any]) -> tuple[str, str, str, str]:
    metadata = workload.get("metadata", {}) or {}
    return (
        str(metadata.get("creationTimestamp") or ""),
        str(metadata.get("name") or ""),
        str(metadata.get("namespace") or ""),
        str(metadata.get("uid") or ""),
    )


def _cluster_active_setup_key(
    workloads: list[dict[str, Any]],
) -> tuple[str | None, str]:
    admitted_workloads = [
        workload for workload in workloads if _capacity_held(workload)
    ]
    if not admitted_workloads:
        return None, ""
    active_keys = {_workload_setup_key(workload) for workload in admitted_workloads}
    non_empty_keys = {key for key in active_keys if key}
    if not non_empty_keys:
        return "", ""
    if "" in active_keys:
        return (
            None,
            "cluster has admitted workloads with mixed known and unknown setup keys",
        )
    if len(non_empty_keys) == 1:
        return next(iter(non_empty_keys)), ""
    keys = ", ".join(sorted(non_empty_keys))
    return None, f"cluster has mixed admitted setup keys: {keys}"


def _kubeconfig_path_for_secret(namespace: str, secret_name: str) -> Path:
    kubectl_cmd = require_any_command("oc", "kubectl")
    secret = run_json_command(
        [kubectl_cmd, "get", "secret", secret_name, "-n", namespace, "-o", "json"]
    )
    encoded = str(secret.get("data", {}).get("kubeconfig") or "")
    if not encoded:
        raise CommandError(f"kubeconfig secret {secret_name} is missing key kubeconfig")
    with tempfile.NamedTemporaryFile(
        prefix=f"benchflow-{secret_name}-",
        suffix=".kubeconfig",
        delete=False,
    ) as handle:
        handle.write(base64.b64decode(encoded))
        return Path(handle.name)


def _target_kubeconfig_for_workload(
    namespace: str, workload: dict[str, Any]
) -> Path | None:
    labels = (workload.get("metadata", {}) or {}).get("labels", {}) or {}
    secret_name = target_secret_from_labels(labels)
    if not secret_name:
        return None
    return _kubeconfig_path_for_secret(
        os.environ.get("BENCHFLOW_CONTROL_NAMESPACE", namespace), secret_name
    )


def _reserve_node_exclusive_workload(
    namespace: str, workload: dict[str, Any]
) -> bool | None:
    """Reserve whole nodes before admission. Standard placement needs no node leases."""
    from .deployment_lifecycle import OWNER, OPERATION, reserve_owner_nodes

    labels = workload["metadata"].get("labels", {})
    if OWNER in labels or OPERATION in labels:
        return reserve_owner_nodes(namespace, workload)
    configmap_name = _workload_submission_configmap_name(workload)
    configmap = _submission_configmap_payload(namespace, configmap_name)
    if configmap is None:
        raise CommandError(
            f"submission ConfigMap {configmap_name} was not found for node placement"
        )
    manifest = _manifest_from_submission_configmap(configmap)
    plan = _queued_run_plan(manifest)
    if (
        not plan.stages.deploy
        or plan.deployment.runtime.placement.mode != "node-exclusive"
    ):
        return None
    from .kube import target_plan

    # The original RunPlan stays sealed. Apply reads these leases from the
    # target's coordination namespace and binds the actual model affinity.
    with target_plan(plan, as_runner=True) as scoped:
        return reserve_nodes(scoped) is not None


def _release_node_exclusive_workload(namespace: str, workload: dict[str, Any]) -> None:
    labels = (workload.get("metadata", {}) or {}).get("labels", {}) or {}
    release = str(labels.get(NODE_EXCLUSIVE_RELEASE_LABEL) or "").strip()
    if not release:
        return
    kubeconfig_path = _target_kubeconfig_for_workload(namespace, workload)
    try:
        release_reservation(
            namespace=labels.get("benchflow.io/coordination-namespace") or namespace,
            release=release,
            kubeconfig=str(kubeconfig_path or ""),
        )
    finally:
        if kubeconfig_path is not None:
            kubeconfig_path.unlink(missing_ok=True)


def _remove_node_exclusive_finalizer(namespace: str, workload: dict[str, Any]) -> None:
    metadata = workload.get("metadata", {}) or {}
    finalizers = list(metadata.get("finalizers", []) or [])
    managed = {
        NODE_EXCLUSIVE_FINALIZER,
        OWNER_WORKLOAD_FINALIZER,
        PHYSICAL_ADMISSION_FINALIZER,
    }
    if not managed.intersection(finalizers):
        return
    finalizers = [item for item in finalizers if item not in managed]
    kubectl_cmd = require_any_command("oc", "kubectl")
    run_command(
        [
            kubectl_cmd,
            "patch",
            "workload",
            str(metadata.get("name") or ""),
            "-n",
            namespace,
            "--type=merge",
            "-p",
            json.dumps(
                {
                    "metadata": {
                        **{
                            k: metadata[k]
                            for k in ("uid", "resourceVersion")
                            if k in metadata
                        },
                        "finalizers": finalizers,
                    }
                }
            ),
        ]
    )


def _release_and_unfinalize_workload(namespace: str, workload: dict[str, Any]) -> None:
    _release_node_exclusive_workload(namespace, workload)
    _remove_node_exclusive_finalizer(namespace, workload)


def _controller_registry(namespace):
    # Read a current namespace list before acknowledging readiness for a second
    # authority. A projected volume can lag a completed namespace onboarding.
    targets = config_data(namespace, TARGETS_NAME)
    namespaces = config_data(namespace, NAMESPACES_NAME)
    if targets is None or namespaces is None:
        raise CommandError(
            f"Missing BenchFlow registration in control namespace {namespace}"
        )
    try:
        return sorted(namespaces), {
            name: json.loads(value) for name, value in targets.items()
        }
    except ValueError as exc:
        raise CommandError(f"Invalid target registration in {namespace}") from exc


def _physical_request(authority, workload):
    from .deployment_lifecycle import OWNER, OPERATION

    metadata = workload["metadata"]
    labels = metadata.get("labels", {})
    return Reservation(
        authority=authority,
        uid=metadata["uid"],
        name=metadata["name"],
        namespace=metadata["namespace"],
        created=metadata.get("creationTimestamp", ""),
        gpus=_workload_requests_gpus(workload),
        setup=_workload_setup_key(workload),
        exclusive=labels.get("benchflow.io/action") == "teardown",
        release=labels.get(POD_RELEASE, ""),
        release_namespace=labels.get(RELEASE_NAMESPACE, ""),
        execution=_workload_execution_name(workload),
        owner=labels.get(OWNER, ""),
        operation=labels.get(OPERATION, ""),
    )


def _sync_target(admission, workloads, retired):
    from .deployment_lifecycle import reservation_owner_uses_target

    active, held, waiting = {}, {}, {}
    for workload in workloads:
        reservation = _physical_request(admission.authority, workload)
        uid = reservation.uid
        active[uid] = reservation, _workload_has_quota_reservation(workload)
        if _capacity_held(workload):
            held[uid] = reservation
        elif reservation.exclusive:
            waiting[uid] = reservation
    admission.sync(
        active, held, waiting, retired, _workload_status, reservation_owner_uses_target
    )


def _protect_target_workload(namespace, workload):
    # Enroll at the controller to support older submitting clients and controllers.
    meta = workload["metadata"]
    finalizers = meta.get("finalizers", [])
    if PHYSICAL_ADMISSION_FINALIZER in finalizers:
        return
    patch = {
        "metadata": {
            "uid": meta["uid"],
            "resourceVersion": meta["resourceVersion"],
            "finalizers": [*finalizers, PHYSICAL_ADMISSION_FINALIZER],
        }
    }
    result = run_json_command(
        [
            require_any_command("oc", "kubectl"),
            "patch",
            "workload",
            meta["name"],
            "-n",
            namespace,
            "--type=merge",
            "-p",
            json.dumps(patch),
            "-o",
            "json",
        ]
    )
    workload["metadata"] = result["metadata"]


def _retry_capacity(workload, message, default_namespace):
    _patch_workload_check(
        workload["metadata"].get("namespace") or default_namespace,
        workload,
        state="Retry",
        message=message,
        requeue_after_seconds=30,
    )


def _reconcile_target(control, cluster_name, registration, workloads, retired):
    awaiting = [
        w
        for w in sorted(workloads, key=_workload_creation_key)
        if _workload_needs_capacity_check(w)
    ]
    authority = registration.get("authority_uid")
    if not awaiting and not authority:
        return
    path = None
    try:
        secret = registration.get("secret", "")
        if secret:
            path = _kubeconfig_path_for_secret(control, secret)
        admission = None
        if authority:
            admission = TargetAdmission(
                registration["coordination_namespace"], authority, path
            )
            _sync_target(admission, workloads, retired)
        if awaiting:
            _admit_wave(
                control, cluster_name, secret, workloads, awaiting, path, admission
            )
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


def _admit_wave(control, cluster_name, secret, workloads, awaiting, path, admission):
    active_key, error = _cluster_active_setup_key(workloads)
    if error:
        for workload in awaiting:
            _retry_capacity(workload, error, control)
        return
    capacity = discover_cluster_gpu_capacity(path)
    usage = discover_live_gpu_usage(path) if capacity else GpuUsage()
    available = max(0, capacity - usage.total)
    head = awaiting[0]
    head_requested = _workload_requests_gpus(head)
    head_fits = available >= head_requested
    wave_key = _workload_setup_key(head) if active_key is None else active_key
    wave_label = wave_key or "<unspecified>"
    for workload in awaiting:
        namespace = workload["metadata"].get("namespace") or control
        requested = _workload_requests_gpus(workload)
        reason = exclusive_blocker(workload, workloads)
        if target_secret_from_labels(workload["metadata"].get("labels")) != secret:
            reason = "reservation credentials differ from the registered target"
        elif not reason and active_key is None and not head_fits:
            reason = (
                f"target cluster {cluster_name} currently has {available}/{capacity} GPU(s) free; "
                f"head-of-line workload requires {head_requested}"
                if workload is head
                else f"target cluster {cluster_name} is waiting for head-of-line setup key {wave_label}"
            )
        elif not reason and _workload_setup_key(workload) != wave_key:
            state = (
                "is locked to"
                if active_key is not None
                else "is waiting for head-of-line setup key"
            )
            reason = f"target cluster {cluster_name} {state} {wave_label}"
        elif not reason and requested > available:
            reason = f"target cluster {cluster_name} currently has {available}/{capacity} GPU(s) free; workload requires {requested}"
        request = None
        if not reason and admission:
            _protect_target_workload(namespace, workload)
            request = _physical_request(admission.authority, workload)
            reason = admission.reserve(request, capacity, usage)
        if reason:
            _retry_capacity(workload, reason, control)
            continue
        try:
            if _reserve_node_exclusive_workload(namespace, workload) is False:
                reason = "target cluster has insufficient free whole nodes in the requested BenchFlow placement pool"
        except (CommandError, ValidationError) as exc:
            reason = f"queued execution is invalid: {exc}"
        if reason:
            _retry_capacity(workload, reason, control)
            if request:
                admission.release(request)
            continue
        _patch_workload_check(
            namespace,
            workload,
            state="Ready",
            message=f"target cluster {cluster_name} has {available} GPU(s) available for a {requested}-GPU workload using setup key {wave_label}",
        )
        available -= requested


def run_remote_capacity_controller(
    *,
    namespace: str,
    poll_interval_seconds: int = 10,
) -> None:
    step(f"Starting BenchFlow remote capacity controller for namespace {namespace}")
    from .deployment_lifecycle import (
        recover_platform_operations,
        reconcile_owner_workload,
    )

    control_namespace = namespace
    workers = ThreadPoolExecutor(max_workers=8, thread_name_prefix="bflow-platform")
    jobs = {}

    def submit(key, action, owner):
        if key in jobs and not jobs[key].done():
            return
        jobs[key] = workers.submit(action, owner)

    while True:
        try:
            _patch_admission_check_active(REMOTE_CAPACITY_ADMISSION_CHECK)
            for key, job in list(jobs.items()):
                if job.done():
                    if error := job.exception():
                        warning(f"Platform operation {key} will retry: {error}")
                    del jobs[key]
            namespaces, registrations = _controller_registry(control_namespace)
            for ns in namespaces:
                recover_platform_operations(ns, submit)
            active_workloads: list[dict[str, Any]] = []
            retired = set()
            failed_targets = set()
            for workload in sorted(
                (
                    workload
                    for ns in namespaces
                    for workload in list_reservation_workloads(ns)
                ),
                key=_workload_creation_key,
            ):
                metadata = workload.get("metadata", {}) or {}
                namespace = str(metadata.get("namespace") or control_namespace)
                workload_name = str(metadata.get("name") or "")
                labels = metadata.get("labels", {}) or {}
                try:
                    cancelled_before_start = _cancel_started_execution(
                        namespace, workload
                    )
                    owned = reconcile_owner_workload(namespace, workload)
                except (CommandError, ValidationError) as exc:
                    warning(
                        f"Keeping reservation {workload_name} until owner reconciliation succeeds: {exc}"
                    )
                    failed_targets.add(queue_name_from_labels(labels))
                    owned = True
                if owned is True:
                    active_workloads.append(workload)
                    continue
                if owned is False:
                    retired.add(metadata.get("uid"))
                    continue
                if metadata.get("deletionTimestamp"):
                    execution = _workload_execution_name(workload)
                    if execution and _cancel_active_run(
                        namespace,
                        execution,
                        _pipeline_run_payload(namespace, execution),
                    ):
                        active_workloads.append(workload)
                        continue
                    _release_and_unfinalize_workload(namespace, workload)
                    retired.add(metadata.get("uid"))
                    continue
                if cancelled_before_start:
                    _remove_cancelled_submission(namespace, workload)
                    retired.add(metadata.get("uid"))
                    continue
                execution_name = _workload_execution_name(workload)
                payload = None
                if execution_name:
                    payload = _pipeline_run_payload(namespace, execution_name)
                    if _pipeline_run_finished(payload):
                        detail(
                            f"Releasing Kueue reservation {workload_name} for finished PipelineRun {execution_name}"
                        )
                        delete_submission_configmap(
                            namespace, _workload_submission_configmap_name(workload)
                        )
                        _release_and_unfinalize_workload(namespace, workload)
                        delete_reservation_workload(namespace, workload_name)
                        retired.add(metadata.get("uid"))
                        continue

                    if payload is None:
                        configmap_name = _workload_submission_configmap_name(workload)
                        if (
                            not configmap_name
                            or _submission_configmap_payload(namespace, configmap_name)
                            is None
                        ):
                            warning(
                                "Releasing orphaned Kueue reservation "
                                f"{workload_name}: PipelineRun {execution_name} and its "
                                "submission ConfigMap are both absent"
                            )
                            _release_and_unfinalize_workload(namespace, workload)
                            delete_reservation_workload(namespace, workload_name)
                            retired.add(metadata.get("uid"))
                            continue

                if workload_can_start(workload):
                    if execution_name and payload is None:
                        try:
                            _create_execution_from_workload(namespace, workload)
                        except CommandError as exc:
                            warning(
                                "remote capacity controller could not create "
                                f"PipelineRun for reservation {workload_name}: {exc}"
                            )
                active_workloads.append(workload)

            workloads_by_cluster: dict[str, list[dict[str, Any]]] = {}
            for workload in active_workloads:
                labels = (workload.get("metadata", {}) or {}).get("labels", {}) or {}
                cluster_name = queue_name_from_labels(labels)
                workloads_by_cluster.setdefault(cluster_name, []).append(workload)

            for cluster_name in sorted(
                registrations.keys() | workloads_by_cluster.keys()
            ):
                if cluster_name in failed_targets:
                    continue
                workloads = workloads_by_cluster.get(cluster_name, [])
                try:
                    if cluster_name not in registrations:
                        raise CommandError(
                            f"Target {cluster_name!r} is not registered in {control_namespace}"
                        )
                    _reconcile_target(
                        control_namespace,
                        cluster_name,
                        registrations[cluster_name],
                        workloads,
                        retired,
                    )
                except (CommandError, ValidationError) as exc:
                    warning(f"Target {cluster_name} admission will retry: {exc}")
        except CommandError as exc:
            warning(f"remote capacity controller reconciliation failed: {exc}")
        time.sleep(max(1, int(poll_interval_seconds)))
