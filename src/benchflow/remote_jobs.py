from __future__ import annotations

import json
import math
import os
import secrets
import shutil
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import yaml

from .cluster import (
    CommandError,
    create_manifest,
    is_transient_kubernetes_error,
    retry_transient_kubernetes_operation as _retry_transient_kubernetes_operation,
    remaining_command_time,
    command_deadline,
    require_any_command,
    require_command,
    run_command,
    run_json_command,
    use_kubeconfig,
)
from .contracts.replay import bind_wire_digest
from .contracts.deployment import DeploymentSource, source_labels
from .contracts.model_cache import ModelCacheRequest, workload_namespace
from .contracts.models import sanitize_name
from .contracts.transport import remote_worker_args, run_plan_argument
from .ui import detail, warning

DEFAULT_REMOTE_IMAGE = "ghcr.io/albertoperdomo2/benchflow:latest"
REMOTE_RESULTS_MOUNT = "/benchmark-results"
REMOTE_RESULTS_ROOT = f"{REMOTE_RESULTS_MOUNT}/remote-jobs"
REMOTE_API_RETRY_TIMEOUT_SECONDS = 600
# Large traces can outlast the ten-minute readiness wait. Bound the reader
# independently so a disconnected client cannot leave a running Pod forever.
READER_MAX_LIFETIME_SECONDS = 24 * 60 * 60

_PASSTHROUGH_ENV = (
    "HF_HUB_DOWNLOAD_TIMEOUT",
    "HF_HUB_ETAG_TIMEOUT",
    "HF_HUB_ENABLE_HF_TRANSFER",
)


@dataclass(frozen=True, slots=True)
class RemoteJobResult:
    job_name: str
    pod_name: str


class RemoteJobFailed(CommandError):
    def __init__(self, *, job_name: str, pod_name: str = "") -> None:
        super().__init__(f"remote job {job_name} failed")
        self.job_name = job_name
        self.pod_name = pod_name


def _resource_payload_or_none(
    *, namespace: str, kind: str, name: str
) -> dict[str, Any] | None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    result = run_command(
        [kubectl_cmd, "get", kind, name, "-n", namespace, "-o", "json"],
        capture_output=True,
        check=False,
    )
    if result.returncode == 0:
        return json.loads(result.stdout or "{}")
    details = (result.stderr or result.stdout or "command failed").strip()
    if "notfound" in details.lower() or "not found" in details.lower():
        return None
    raise CommandError(
        f"{kubectl_cmd} get {kind} {name} -n {namespace} -o json: {details}"
    )


def _create_manifest_idempotently(
    manifest_yaml: str,
    *,
    namespace: str,
    kind: str,
    name: str,
) -> None:
    def create_or_confirm() -> None:
        try:
            create_manifest(manifest_yaml, namespace)
            return
        except CommandError as exc:
            try:
                existing = _resource_payload_or_none(
                    namespace=namespace, kind=kind, name=name
                )
            except CommandError:
                if is_transient_kubernetes_error(exc):
                    raise exc
                raise
            if existing is not None:
                detail(
                    f"Confirmed {kind} {name} exists after an ambiguous create response"
                )
                return
            raise

    _retry_transient_kubernetes_operation(
        create_or_confirm,
        description=f"creating {kind} {name} in namespace {namespace}",
    )


def _remote_image(plan=None) -> str:
    if replay := getattr(plan, "replay", None):
        return replay.runner_image
    return (
        os.environ.get("BENCHFLOW_REMOTE_IMAGE")
        or os.environ.get("BENCHFLOW_IMAGE")
        or DEFAULT_REMOTE_IMAGE
    )


def remote_run_plan_json(plan: DeploymentSource | ModelCacheRequest) -> str:
    payload = plan.to_dict()
    payload["target_cluster"] = {
        **payload["target_cluster"],
        "kubeconfig": "",
        "kubeconfig_secret": "",
    }
    bind_wire_digest(payload)
    return run_plan_argument(payload)


def _job_labels(plan, *, require_release: bool = True) -> dict[str, str]:
    # Standalone cache Jobs retain their original release label for recovery,
    # even when no serving release has been created.
    if isinstance(plan, ModelCacheRequest):
        return {"benchflow.io/release": plan.metadata.name}
    return {
        **source_labels(plan),
        **(
            {"benchflow.io/release": plan.deployment.release_name}
            if require_release
            else {}
        ),
    }


def _remote_env(
    plan: DeploymentSource | ModelCacheRequest, extra_env: dict[str, str] | None = None
) -> list[dict[str, str]]:
    env: list[dict[str, str]] = []
    env.append({"name": "BENCHFLOW_TARGET_JOB", "value": "1"})
    env.append(
        {
            "name": "HF_TOKEN",
            "valueFrom": {
                "secretKeyRef": {
                    "name": plan.resources.hf_secret,
                    "key": "HF_TOKEN",
                    "optional": True,
                }
            },
        }
    )
    for name in _PASSTHROUGH_ENV:
        value = os.environ.get(name)
        if value:
            env.append({"name": name, "value": value})
    for name, value in (extra_env or {}).items():
        if value:
            env.append({"name": str(name), "value": str(value)})
    return env


def _create_remote_job(
    plan: DeploymentSource | ModelCacheRequest,
    *,
    job_name: str,
    job_kind: str,
    args: list[str],
    env: dict[str, str] | None = None,
    volume_mounts: list[dict[str, Any]] | None = None,
    volumes: list[dict[str, Any]] | None = None,
) -> None:
    safe_kind = sanitize_name(job_kind, max_length=20)
    if getattr(plan, "replay", None) and job_kind in {"benchmark", "model-download"}:
        env = {
            **(env or {}),
            "BENCHFLOW_REPLAY_CACHE": "/models-storage/.benchflow-replay",
            "BENCHFLOW_RUNNER_IMAGE": plan.replay.runner_image,
        }
        volume_mounts = _merge_volume_mounts(
            volume_mounts, [{"name": "models-storage", "mountPath": "/models-storage"}]
        )
        volumes = _merge_volumes(
            volumes,
            [
                {
                    "name": "models-storage",
                    "persistentVolumeClaim": {
                        "claimName": plan.deployment.model_storage.pvc_name
                    },
                }
            ],
        )
    pod_spec: dict[str, Any] = {
        "restartPolicy": "Never",
        "serviceAccountName": plan.resources.target_service_account,
        "containers": [
            {
                "name": "main",
                "image": _remote_image(plan),
                "imagePullPolicy": "Always",
                "command": ["bflow"],
                "args": remote_worker_args(args),
                "env": _remote_env(plan, env),
                "volumeMounts": volume_mounts or [],
            }
        ],
        "volumes": volumes or [],
    }
    if lock := getattr(plan, "replay", None):
        from .replay.runner_image import runner_node_selector

        pod_spec["nodeSelector"] = runner_node_selector(lock.runner_platform)
    from .platforms.rhoai_dra import exclude_helper_nodes, helper_exclusions

    exclude_helper_nodes(pod_spec, helper_exclusions(plan))
    manifest = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": job_name,
            "namespace": workload_namespace(plan),
            "labels": {
                "app.kubernetes.io/name": "benchflow",
                **_job_labels(plan),
                "benchflow.io/remote-job-kind": safe_kind,
            },
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": plan.ttl_seconds_after_finished,
            "template": {
                "metadata": {
                    "labels": {
                        "app.kubernetes.io/name": "benchflow",
                        **_job_labels(plan),
                        "benchflow.io/remote-job-kind": safe_kind,
                    }
                },
                "spec": pod_spec,
            },
        },
    }
    if budget := remaining_command_time():
        manifest["spec"]["activeDeadlineSeconds"] = max(1, int(budget))
    with use_kubeconfig(plan.target_cluster.kubeconfig):
        _create_manifest_idempotently(
            yaml.safe_dump(manifest, sort_keys=False),
            namespace=workload_namespace(plan),
            kind="job",
            name=job_name,
        )
    detail(f"Created remote {job_kind} job {job_name}")


def remote_job_prefix(
    plan: DeploymentSource | ModelCacheRequest, job_kind: str, *, legacy: bool = False
) -> str:
    def component(value: str, limit: int) -> str:
        # Older target Job journals kept hyphens at the truncation boundary.
        if legacy:
            return sanitize_name(value, max_length=len(value))[:limit]
        return sanitize_name(value, max_length=limit)

    safe_kind = component(job_kind, 20)
    # Leave twelve hex digits for identity and keep the Job-name label <= 63.
    safe_name = component(plan.metadata.name, min(20, 39 - len(safe_kind)))
    return f"benchflow-{safe_kind}-{safe_name}-"


def generate_remote_job_name(
    plan: DeploymentSource | ModelCacheRequest, job_kind: str
) -> str:
    return remote_job_prefix(plan, job_kind) + secrets.token_hex(6)


def remote_job_results_dir(job_name: str) -> str:
    return f"{REMOTE_RESULTS_ROOT}/{job_name}"


def _merge_volume_mounts(
    current: list[dict[str, Any]] | None,
    extra: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = list(current or [])
    existing_names = {str(item.get("name") or "") for item in merged}
    for item in extra:
        if str(item.get("name") or "") not in existing_names:
            merged.append(item)
    return merged


def _merge_volumes(
    current: list[dict[str, Any]] | None,
    extra: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = list(current or [])
    existing_names = {str(item.get("name") or "") for item in merged}
    for item in extra:
        if str(item.get("name") or "") not in existing_names:
            merged.append(item)
    return merged


def _results_volume_mounts() -> list[dict[str, Any]]:
    return [{"name": "benchmark-results", "mountPath": REMOTE_RESULTS_MOUNT}]


def _results_volumes(plan: DeploymentSource) -> list[dict[str, Any]]:
    return [
        {
            "name": "benchmark-results",
            "persistentVolumeClaim": {"claimName": plan.resources.target_results_pvc},
        }
    ]


def _list_job_pods(namespace: str, job_name: str, kubeconfig: str) -> list[str]:
    kubectl_cmd = require_any_command("oc", "kubectl")
    with use_kubeconfig(kubeconfig):
        payload = run_json_command(
            [
                kubectl_cmd,
                "get",
                "pods",
                "-n",
                namespace,
                "-l",
                f"job-name={job_name}",
                "-o",
                "json",
            ]
        )
    return [
        str(item.get("metadata", {}).get("name") or "")
        for item in payload.get("items", [])
        if str(item.get("metadata", {}).get("name") or "").strip()
    ]


def _remote_job_logs(namespace: str, pod_name: str, kubeconfig: str) -> str:
    kubectl_cmd = require_any_command("oc", "kubectl")
    with use_kubeconfig(kubeconfig):
        result = run_command(
            [kubectl_cmd, "logs", pod_name, "-n", namespace, "-c", "main"],
            capture_output=True,
            check=False,
        )
    return (result.stdout or result.stderr or "").strip()


def stop_target_job(
    plan: DeploymentSource | ModelCacheRequest,
    *,
    job_name: str,
    job_kind: str,
    cancel_running: bool = True,
) -> None:
    """Stop only a matching active Job before reading its final PVC contents."""
    binary = require_any_command("oc", "kubectl")
    namespace = workload_namespace(plan)
    with use_kubeconfig(plan.target_cluster.kubeconfig):
        job = _resource_payload_or_none(namespace=namespace, kind="job", name=job_name)
        if not job:
            return  # The Job may have expired; evidence on the PVC survives its TTL.
        labels = job.get("metadata", {}).get("labels", {})
        release = labels.get("benchflow.io/release")
        if any(
            labels.get(key) != value
            for key, value in _job_labels(
                plan, require_release=release is not None
            ).items()
        ) or labels.get("benchflow.io/remote-job-kind") != sanitize_name(
            job_kind, max_length=20
        ):
            raise CommandError(
                f"Job {namespace}/{job_name} does not belong to this operation"
            )
        status = job.get("status", {})
        if not status.get("active") and (
            status.get("succeeded") or status.get("failed")
        ):
            return
        if cancel_running:
            run_command(
                [
                    binary,
                    "delete",
                    "job",
                    job_name,
                    "-n",
                    namespace,
                    "--ignore-not-found",
                    "--cascade=foreground",
                    "--wait=true",
                    "--timeout=120s",
                ]
            )
        else:
            try:
                wait_for_remote_job(plan, job_name=job_name, timeout_seconds=None)
            except RemoteJobFailed:
                pass  # The failed Job may still have usable evidence.


def wait_for_remote_job(
    plan: DeploymentSource | ModelCacheRequest,
    *,
    job_name: str,
    timeout_seconds: int | None = 3600,
) -> RemoteJobResult:
    kubectl_cmd = require_any_command("oc", "kubectl")
    deadline = time.time() + timeout_seconds if timeout_seconds is not None else None
    last_pod_name = ""
    with use_kubeconfig(plan.target_cluster.kubeconfig):
        while deadline is None or time.time() < deadline:
            remaining = (
                REMOTE_API_RETRY_TIMEOUT_SECONDS
                if deadline is None
                else max(
                    1.0, min(REMOTE_API_RETRY_TIMEOUT_SECONDS, deadline - time.time())
                )
            )
            payload = _retry_transient_kubernetes_operation(
                lambda: run_json_command(
                    [
                        kubectl_cmd,
                        "get",
                        "job",
                        job_name,
                        "-n",
                        workload_namespace(plan),
                        "-o",
                        "json",
                    ]
                ),
                description=f"reading remote job {job_name}",
                timeout_seconds=remaining,
            )
            status = payload.get("status", {}) or {}
            pod_names = _retry_transient_kubernetes_operation(
                lambda: _list_job_pods(
                    workload_namespace(plan),
                    job_name,
                    plan.target_cluster.kubeconfig,
                ),
                description=f"listing pods for remote job {job_name}",
                timeout_seconds=remaining,
            )
            if pod_names:
                last_pod_name = pod_names[0]
            if int(status.get("succeeded", 0) or 0) > 0:
                if not last_pod_name:
                    raise CommandError(
                        f"remote job {job_name} succeeded but no pod was found"
                    )
                return RemoteJobResult(job_name=job_name, pod_name=last_pod_name)
            if int(status.get("failed", 0) or 0) > 0:
                logs = (
                    _remote_job_logs(
                        workload_namespace(plan),
                        last_pod_name,
                        plan.target_cluster.kubeconfig,
                    )
                    if last_pod_name
                    else ""
                )
                detail(logs) if logs else None
                raise RemoteJobFailed(job_name=job_name, pod_name=last_pod_name)
            time.sleep(3)
    raise CommandError(f"timed out waiting for remote job {job_name}")


@dataclass(frozen=True)
class ResultsVolume:
    namespace: str
    claim: str
    service_account: str
    image: str
    experiment: str
    kubeconfig: str = ""
    owner_reference: dict | None = None
    runner_platform: str = ""
    affinity: dict | None = None


def _create_reader_pod(
    volume: ResultsVolume, *, pod_name: str, read_only: bool
) -> None:
    from .replay.runner_image import runner_node_selector

    lifetime = max(1, math.ceil(remaining_command_time(READER_MAX_LIFETIME_SECONDS)))
    manifest = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": pod_name,
            "namespace": volume.namespace,
            "labels": {
                "app.kubernetes.io/name": "benchflow",
                "benchflow.io/experiment": volume.experiment,
                "benchflow.io/remote-job-kind": "reader",
            },
        },
        "spec": {
            "restartPolicy": "Never",
            "activeDeadlineSeconds": lifetime,
            **(
                {"nodeSelector": runner_node_selector(volume.runner_platform)}
                if volume.runner_platform
                else {}
            ),
            "serviceAccountName": volume.service_account,
            "automountServiceAccountToken": False,
            "containers": [
                {
                    "name": "main",
                    "image": volume.image,
                    "command": ["sleep", str(lifetime)],
                    "volumeMounts": [
                        {
                            "name": "benchmark-results",
                            "mountPath": REMOTE_RESULTS_MOUNT,
                            "readOnly": read_only,
                        }
                    ],
                }
            ],
            "volumes": [
                {
                    "name": "benchmark-results",
                    "persistentVolumeClaim": {
                        "claimName": volume.claim,
                        "readOnly": read_only,
                    },
                }
            ],
        },
    }
    if volume.affinity:
        manifest["spec"]["affinity"] = volume.affinity
    if volume.owner_reference:
        manifest["metadata"]["ownerReferences"] = [volume.owner_reference]
    with use_kubeconfig(volume.kubeconfig):
        _create_manifest_idempotently(
            yaml.safe_dump(manifest, sort_keys=False),
            namespace=volume.namespace,
            kind="pod",
            name=pod_name,
        )


def _wait_for_reader_pod(
    volume: ResultsVolume, *, pod_name: str, timeout_seconds: int = 600
) -> None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    deadline = time.time() + timeout_seconds
    with use_kubeconfig(volume.kubeconfig):
        while time.time() < deadline:
            payload = _retry_transient_kubernetes_operation(
                lambda: run_json_command(
                    [
                        kubectl_cmd,
                        "get",
                        "pod",
                        pod_name,
                        "-n",
                        volume.namespace,
                        "-o",
                        "json",
                    ]
                ),
                description=f"reading remote reader pod {pod_name}",
                timeout_seconds=max(
                    1.0, min(REMOTE_API_RETRY_TIMEOUT_SECONDS, deadline - time.time())
                ),
            )
            phase = str(payload.get("status", {}).get("phase") or "")
            conditions = payload.get("status", {}).get("conditions") or []
            ready = False
            if isinstance(conditions, list):
                for condition in conditions:
                    if not isinstance(condition, dict):
                        continue
                    if condition.get("type") == "Ready":
                        ready = str(condition.get("status") or "").lower() == "true"
                        break
            if phase == "Running" and ready:
                return
            if phase in {"Failed", "Succeeded"}:
                raise CommandError(
                    f"remote reader pod {pod_name} exited before becoming ready"
                )
            time.sleep(2)
    raise CommandError(f"timed out waiting for remote reader pod {pod_name}")


def _reader_supports_rsync(volume: ResultsVolume, *, pod_name: str) -> bool:
    kubectl_cmd = require_any_command("oc", "kubectl")
    with use_kubeconfig(volume.kubeconfig):
        result = run_command(
            [
                kubectl_cmd,
                "exec",
                "-n",
                volume.namespace,
                pod_name,
                "-c",
                "main",
                "--",
                "sh",
                "-c",
                "command -v rsync >/dev/null 2>&1",
            ],
            capture_output=True,
            check=False,
        )
    return result.returncode == 0


def _copy_remote_results_directory_with_rsync(
    volume: ResultsVolume,
    *,
    reader_pod: str,
    remote_path: str,
    local_dir: Path,
) -> None:
    require_command("oc")
    require_command("rsync")
    source = f"{reader_pod}:{remote_path.rstrip('/')}/"
    with use_kubeconfig(volume.kubeconfig):
        run_command(
            [
                "rsync",
                "-rltz",
                "--no-perms",
                "--no-owner",
                "--no-group",
                "--blocking-io",
                "--omit-dir-times",
                f"--rsh=oc rsh -n {volume.namespace} -c main",
                source,
                str(local_dir),
            ]
        )


def _copy_remote_results_directory_with_oc_cp(
    volume: ResultsVolume,
    *,
    reader_pod: str,
    remote_path: str,
    local_dir: Path,
) -> None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    with use_kubeconfig(volume.kubeconfig):
        run_command(
            [
                kubectl_cmd,
                "cp",
                f"{volume.namespace}/{reader_pod}:{remote_path}/.",
                str(local_dir),
            ]
        )


def _validated_remote_results_path(remote_path: str) -> str:
    target = PurePosixPath(str(remote_path).strip())
    root = PurePosixPath(REMOTE_RESULTS_ROOT)
    if (
        not target.is_absolute()
        or ".." in target.parts
        or target == root
        or root not in target.parents
    ):
        raise CommandError(
            f"refusing to delete path outside a remote job result directory: {remote_path}"
        )
    return target.as_posix()


def _delete_remote_path_from_reader(
    volume: ResultsVolume,
    *,
    reader_pod: str,
    remote_path: str,
) -> None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    validated_path = _validated_remote_results_path(remote_path)

    def delete_once() -> None:
        with use_kubeconfig(volume.kubeconfig):
            run_command(
                [
                    kubectl_cmd,
                    "exec",
                    "-n",
                    volume.namespace,
                    reader_pod,
                    "-c",
                    "main",
                    "--",
                    "sh",
                    "-c",
                    (
                        "set -eu; target=$1; "
                        '[ ! -e "$target" ] && exit 0; '
                        '[ -d "$target" ] && [ ! -L "$target" ]; '
                        'rm -rf -- "$target"'
                    ),
                    "benchflow-delete",
                    validated_path,
                ]
            )

    _retry_transient_kubernetes_operation(
        delete_once,
        description=f"deleting uploaded remote results at {validated_path}",
    )


def copy_results_volume(
    volume: ResultsVolume,
    *,
    remote_path: str,
    local_dir: Path,
    cleanup: bool = False,
    before_cleanup: Callable[[], None] | None = None,
    allow_missing: bool = False,
) -> None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    reader_pod = f"benchflow-reader-{sanitize_name(volume.experiment, max_length=20)}-{secrets.token_hex(6)}"
    local_dir.mkdir(parents=True, exist_ok=True)
    remaining_command_time()
    try:
        _create_reader_pod(volume, pod_name=reader_pod, read_only=not cleanup)
        _wait_for_reader_pod(volume, pod_name=reader_pod)
        if allow_missing:
            with use_kubeconfig(volume.kubeconfig):
                check = run_command(
                    [
                        kubectl_cmd,
                        "exec",
                        reader_pod,
                        "-n",
                        volume.namespace,
                        "-c",
                        "main",
                        "--",
                        "sh",
                        "-c",
                        'if [ -d "$1" ]; then echo present; else echo missing; fi',
                        "benchflow-evidence",
                        remote_path,
                    ],
                    capture_output=True,
                )
            if check.stdout.strip() == "missing":
                if before_cleanup:
                    before_cleanup()
                return
        used_rsync = False
        attempted_rsync = False
        rsync_available = shutil.which("rsync") is not None
        oc_available = shutil.which("oc") is not None
        if (
            rsync_available
            and oc_available
            and _reader_supports_rsync(volume, pod_name=reader_pod)
        ):
            attempted_rsync = True
            try:
                detail(
                    f"Copying remote results from {reader_pod} with rsync over oc rsh"
                )
                _retry_transient_kubernetes_operation(
                    lambda: _copy_remote_results_directory_with_rsync(
                        volume,
                        reader_pod=reader_pod,
                        remote_path=remote_path,
                        local_dir=local_dir,
                    ),
                    description=f"copying remote results from {reader_pod} with rsync",
                )
                used_rsync = True
            except CommandError as exc:
                detail(f"rsync copy failed, falling back to oc cp: {exc}")
        if not used_rsync:
            if attempted_rsync:
                pass
            elif not rsync_available:
                detail("rsync not available locally, falling back to oc cp")
            elif not oc_available:
                detail(
                    "oc not available locally for rsync transport, falling back to oc cp"
                )
            else:
                detail("reader pod does not have rsync, falling back to oc cp")
            _retry_transient_kubernetes_operation(
                lambda: _copy_remote_results_directory_with_oc_cp(
                    volume,
                    reader_pod=reader_pod,
                    remote_path=remote_path,
                    local_dir=local_dir,
                ),
                description=f"copying remote results from {reader_pod} with oc cp",
            )
        if before_cleanup:
            before_cleanup()
        kubectl_cmd = require_any_command("oc", "kubectl")
        with use_kubeconfig(volume.kubeconfig):
            if cleanup:
                _delete_remote_path_from_reader(
                    volume,
                    reader_pod=reader_pod,
                    remote_path=remote_path,
                )
    finally:
        # Allow one short cleanup request even when copying exhausted the evidence budget.
        try:
            with (
                command_deadline(time.monotonic() + 5, cleanup=True),
                use_kubeconfig(volume.kubeconfig),
            ):
                run_command(
                    [
                        kubectl_cmd,
                        "delete",
                        "pod",
                        reader_pod,
                        "-n",
                        volume.namespace,
                        "--ignore-not-found",
                        "--wait=false",
                    ],
                    capture_output=True,
                )
        except CommandError as exc:
            warning(
                f"Reader Pod cleanup failed in {volume.namespace}. Delete pod/{reader_pod} when the API is available: {exc}"
            )


def copy_remote_results_directory(
    plan: DeploymentSource,
    *,
    remote_path: str,
    local_dir: Path,
    cleanup: bool = True,
    before_cleanup: Callable[[], None] | None = None,
    allow_missing: bool = False,
) -> None:
    from .platforms.rhoai_dra import exclude_helper_nodes, helper_exclusions

    placement = {}
    exclude_helper_nodes(placement, helper_exclusions(plan))
    volume = ResultsVolume(
        workload_namespace(plan),
        plan.resources.target_results_pvc,
        plan.resources.target_service_account,
        _remote_image(plan),
        plan.metadata.name,
        plan.target_cluster.kubeconfig,
        affinity=placement.get("affinity"),
        runner_platform=plan.replay.runner_platform
        if getattr(plan, "replay", None)
        else "",
    )
    copy_results_volume(
        volume,
        remote_path=remote_path,
        local_dir=local_dir,
        cleanup=cleanup,
        before_cleanup=before_cleanup,
        allow_missing=allow_missing,
    )


def run_remote_job(
    plan: DeploymentSource | ModelCacheRequest,
    *,
    job_kind: str,
    args: list[str] | None = None,
    args_builder: Callable[[str], list[str]] | None = None,
    env: dict[str, str] | None = None,
    volume_mounts: list[dict[str, Any]] | None = None,
    volumes: list[dict[str, Any]] | None = None,
    timeout_seconds: int | None = 3600,
    mount_results_pvc: bool = False,
    job_name: str | None = None,
) -> RemoteJobResult:
    if (args is None) == (args_builder is None):
        raise CommandError(
            "provide exactly one of args or args_builder for remote jobs"
        )
    job_name = str(job_name or generate_remote_job_name(plan, job_kind)).strip()
    if not job_name:
        raise CommandError("remote job name must not be empty")
    resolved_args = list(
        args_builder(job_name) if args_builder is not None else args or []
    )
    resolved_volume_mounts = volume_mounts
    resolved_volumes = volumes
    if mount_results_pvc:
        resolved_volume_mounts = _merge_volume_mounts(
            resolved_volume_mounts, _results_volume_mounts()
        )
        resolved_volumes = _merge_volumes(resolved_volumes, _results_volumes(plan))
    _create_remote_job(
        plan,
        job_name=job_name,
        job_kind=job_kind,
        args=resolved_args,
        env=env,
        volume_mounts=resolved_volume_mounts,
        volumes=resolved_volumes,
    )
    return wait_for_remote_job(plan, job_name=job_name, timeout_seconds=timeout_seconds)
