from __future__ import annotations

import shlex
from hashlib import sha256

from ..cluster import CommandError, run_json_command
from ..contracts.models import ResolvedRunPlan
from ..rhoai_mooncake import (
    mooncake_store_release_directory,
    rhoai_mooncake_spec,
)
from ..ui import detail
from .retry import run_cleanup_command_with_retry


def dra_scratch_jobs(plan, nodes: list[str], owner_uid: str) -> list[dict]:
    """Clean private native/Mooncake directories after the model pods have gone."""
    from ..contracts.models import resource_name
    from ..platforms.rhoai_dra import HOSTNAME, validate_selected_nodes
    from ..remote_jobs import _remote_image

    release = resource_name(plan.deployment.release_name, "release")
    runtime = plan.deployment.runtime
    mooncake = rhoai_mooncake_spec(plan)
    paths = [
        mount
        for mount in runtime.host_paths
        if not mount.read_only
        and (
            mount.cleanup
            or (
                mooncake
                and mooncake.is_standalone
                and mount.name == mooncake.volume_name
            )
        )
    ]
    if not paths:
        return []
    validate_selected_nodes(plan, nodes)
    # Each mount exposes only the same release subdirectory used by the model.
    # Repeating this job, even after an interrupted delete, cannot erase a sibling.
    container = {
        "name": "clean",
        "image": runtime.image or _remote_image(plan),
        "command": [
            "sh",
            "-ec",
            'for dir in "$@"; do find "$dir" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +; done',
            "clean",
        ],
        "args": [f"/scratch/{path.name}" for path in paths],
        "volumeMounts": [
            {
                "name": path.name,
                "mountPath": f"/scratch/{path.name}",
                "subPath": release,
            }
            for path in paths
        ],
    }
    jobs = []
    for node in nodes:
        # A retry recognizes the job by owner and node, even after losing its first API response.
        identity = sha256(f"{owner_uid}/{node}".encode()).hexdigest()[:20]
        pod = {
            "restartPolicy": "Never",
            "nodeSelector": {HOSTNAME: node},
            "serviceAccountName": runtime.service_account_name
            or plan.resources.target_service_account,
            "automountServiceAccountToken": False,
            "containers": [container],
            "volumes": [
                {
                    "name": path.name,
                    "hostPath": {"path": path.host_path, "type": path.type},
                }
                for path in paths
            ],
        }
        if runtime.tolerations:
            pod["tolerations"] = runtime.tolerations
        jobs.append(
            {
                "apiVersion": "batch/v1",
                "kind": "Job",
                "metadata": {
                    "name": f"bflow-clean-{identity}",
                    "namespace": plan.deployment.namespace,
                    "labels": {"benchflow.io/owner-uid": owner_uid},
                },
                "spec": {
                    "backoffLimit": 1,
                    "activeDeadlineSeconds": 600,
                    "ttlSecondsAfterFinished": 600,
                    "template": {"spec": pod},
                },
            }
        )
    return jobs


def _clean_mooncake_store(
    plan: ResolvedRunPlan, *, kubectl_cmd: str, namespace: str
) -> None:
    release_dir = mooncake_store_release_directory(plan)
    if release_dir is None:
        return
    payload = run_json_command(
        [kubectl_cmd, "get", "pods", "-n", namespace, "-o", "json"]
    )
    for item in payload.get("items", []):
        if not isinstance(item, dict):
            continue
        metadata = item.get("metadata") or {}
        pod_name = str(metadata.get("name") or "")
        if not pod_name.startswith(plan.deployment.release_name):
            continue
        spec = item.get("spec") or {}
        containers = spec.get("containers") or []
        container_names = {
            str(container.get("name") or "")
            for container in containers
            if isinstance(container, dict)
        }
        if "mooncake-store" not in container_names:
            continue
        target = shlex.quote(f"{release_dir}/{pod_name}")
        result = run_cleanup_command_with_retry(
            [
                kubectl_cmd,
                "exec",
                pod_name,
                "-n",
                namespace,
                "-c",
                "mooncake-store",
                "--",
                "/bin/sh",
                "-ec",
                f"rm -rf -- {target}",
            ],
            description=(f"cleaning rhoai Mooncake store cache through pod {pod_name}"),
        )
        if result.returncode != 0:
            detail(
                "Failed to delete Mooncake store cache from "
                f"{pod_name}: {str(result.stderr or result.stdout or '').strip()}"
            )
            continue
        detail(f"Deleted Mooncake store cache from {pod_name}")


def _runtime_container_with_host_path(pod: dict, host_path_name: str) -> str:
    containers = pod.get("spec", {}).get("containers", [])
    if not isinstance(containers, list):
        return ""
    for container in containers:
        if not isinstance(container, dict):
            continue
        mounts = container.get("volumeMounts", [])
        if not isinstance(mounts, list):
            continue
        if any(
            isinstance(mount, dict) and mount.get("name") == host_path_name
            for mount in mounts
        ):
            return str(container.get("name") or "").strip()
    return ""


def _clean_runtime_host_path_contents(
    plan: ResolvedRunPlan, *, kubectl_cmd: str, namespace: str
) -> None:
    host_paths = [
        host_path
        for host_path in plan.deployment.runtime.host_paths
        if host_path.cleanup and not host_path.read_only
    ]
    if not host_paths:
        return

    payload = run_json_command(
        [kubectl_cmd, "get", "pods", "-n", namespace, "-o", "json"]
    )
    pods_by_node: dict[tuple[str, str], tuple[str, str]] = {}
    for item in payload.get("items", []):
        if not isinstance(item, dict):
            continue
        metadata = item.get("metadata") or {}
        pod_name = str(metadata.get("name") or "")
        if not pod_name.startswith(plan.deployment.release_name):
            continue
        if str((item.get("status") or {}).get("phase") or "") != "Running":
            continue
        node_name = str((item.get("spec") or {}).get("nodeName") or "")
        if not node_name:
            continue
        for host_path in host_paths:
            container = _runtime_container_with_host_path(item, host_path.name)
            if container:
                pods_by_node.setdefault(
                    (node_name, host_path.name), (pod_name, container)
                )

    if not pods_by_node:
        raise CommandError(
            "cannot clean rhoai runtime hostPath contents: no running model pod "
            f"was found for release {plan.deployment.release_name}"
        )

    failures: list[str] = []
    cleaned_nodes: set[str] = set()
    host_paths_by_name = {host_path.name: host_path for host_path in host_paths}
    for (node_name, host_path_name), (pod_name, container) in sorted(
        pods_by_node.items()
    ):
        host_path = host_paths_by_name[host_path_name]
        target = shlex.quote(host_path.mount_path.rstrip("/"))
        script = (
            "set -eu; "
            f"if [ -d {target} ]; then "
            f"find {target} -mindepth 1 -maxdepth 1 -exec rm -rf -- {{}} +; "
            "fi"
        )
        result = run_cleanup_command_with_retry(
            [
                kubectl_cmd,
                "exec",
                pod_name,
                "-n",
                namespace,
                "-c",
                container,
                "--",
                "sh",
                "-lc",
                script,
            ],
            description=(
                f"cleaning rhoai runtime hostPath {host_path.mount_path} "
                f"through pod {pod_name}"
            ),
        )
        if result.returncode != 0:
            failures.append(
                f"{pod_name} ({host_path.mount_path}): "
                f"{str(result.stderr or result.stdout or '').strip()}"
            )
            continue
        cleaned_nodes.add(node_name)

    if failures:
        raise CommandError(
            "failed to clean rhoai runtime hostPath contents: " + "; ".join(failures)
        )
    detail(
        "Deleted rhoai runtime hostPath contents on node(s): "
        + ", ".join(sorted(cleaned_nodes))
    )
