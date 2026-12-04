from __future__ import annotations

import shlex

from ..cluster import (
    CommandError,
    run_command,
)
from ..contracts.models import ResolvedRunPlan
from ..storage_offloading import (
    STORAGE_OFFLOADING_TYPE_HOST_PATH,
    storage_offloading_config,
)
from ..ui import detail
from .retry import run_cleanup_command_with_retry


def _pod_container_name(pod: dict) -> str:
    containers = pod.get("spec", {}).get("containers", [])
    if not isinstance(containers, list):
        return ""
    for container in containers:
        if not isinstance(container, dict):
            continue
        name = str(container.get("name") or "").strip()
        if name:
            return name
    return ""


def _release_pods(kubectl_cmd: str, namespace: str, release_label: str) -> list[dict]:
    result = run_command(
        [
            kubectl_cmd,
            "get",
            "pods",
            "-n",
            namespace,
            "-l",
            release_label,
            "-o",
            "json",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        return []
    import json

    payload = json.loads(result.stdout or "{}")
    items = payload.get("items", [])
    return [item for item in items if isinstance(item, dict)]


def _delete_storage_offloading_host_path_contents(
    plan: ResolvedRunPlan,
    kubectl_cmd: str,
    release_label: str,
) -> bool:
    config = storage_offloading_config(plan)
    if not config or config["type"] != STORAGE_OFFLOADING_TYPE_HOST_PATH:
        return False

    namespace = plan.deployment.namespace
    directory_path = str(config["directory_path"])
    target = shlex.quote(directory_path)
    script = (
        "set -eu; "
        f"if [ -d {target} ]; then "
        f"du -sh {target} 2>/dev/null || true; "
        f"find {target} -mindepth 1 -maxdepth 1 -exec rm -rf -- {{}} +; "
        "fi"
    )
    deleted = False
    for pod in _release_pods(kubectl_cmd, namespace, release_label):
        metadata = pod.get("metadata", {})
        pod_name = str(metadata.get("name") or "").strip()
        if not pod_name or not pod_name.startswith(
            f"ms-{plan.deployment.release_name}"
        ):
            continue
        container = _pod_container_name(pod)
        if not container:
            continue
        result = run_command(
            [
                kubectl_cmd,
                "exec",
                pod_name,
                "-c",
                container,
                "-n",
                namespace,
                "--",
                "sh",
                "-lc",
                script,
            ],
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            detail(
                "Failed to delete storage offloading hostPath contents from "
                f"{pod_name}: {str(result.stderr or result.stdout or '').strip()}"
            )
            continue
        deleted = True
    if deleted:
        detail(
            f"Deleted storage offloading hostPath contents mounted at {directory_path}"
        )
    return deleted


def _delete_runtime_host_path_contents(
    plan: ResolvedRunPlan,
    kubectl_cmd: str,
    release_label: str,
) -> None:
    host_paths = [
        host_path
        for host_path in plan.deployment.runtime.host_paths
        if host_path.cleanup and not host_path.read_only
    ]
    if not host_paths:
        return

    namespace = plan.deployment.namespace
    pods_by_node: dict[str, tuple[str, str]] = {}
    for pod in _release_pods(kubectl_cmd, namespace, release_label):
        metadata = pod.get("metadata", {})
        pod_name = str(metadata.get("name") or "").strip()
        if not pod_name.startswith(f"ms-{plan.deployment.release_name}"):
            continue
        if str(pod.get("status", {}).get("phase") or "") != "Running":
            continue
        node_name = str(pod.get("spec", {}).get("nodeName") or "").strip()
        container = _pod_container_name(pod)
        if node_name and container and node_name not in pods_by_node:
            pods_by_node[node_name] = (pod_name, container)

    if not pods_by_node:
        raise CommandError(
            "cannot clean llm-d runtime hostPath contents: no running model pod "
            f"was found for release {plan.deployment.release_name}"
        )

    failures: list[str] = []
    cleaned_nodes: set[str] = set()
    for node_name, (pod_name, container) in sorted(pods_by_node.items()):
        for host_path in host_paths:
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
                    "-c",
                    container,
                    "-n",
                    namespace,
                    "--",
                    "sh",
                    "-lc",
                    script,
                ],
                description=(
                    f"cleaning llm-d runtime hostPath {host_path.mount_path} "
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
            "failed to clean llm-d runtime hostPath contents: " + "; ".join(failures)
        )
    if cleaned_nodes:
        detail(
            "Deleted llm-d runtime hostPath contents on node(s): "
            + ", ".join(sorted(cleaned_nodes))
        )
