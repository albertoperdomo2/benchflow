"""Capture CephFS logs and node-local offload directory usage for a run."""

import json
import shlex
from datetime import datetime, timezone
from pathlib import Path

from ..cluster import CommandError, run_command, run_json_command
from ..contracts import ResolvedRunPlan
from ..kube.evidence import pod_container_names, write_command_snapshot
from ..ui import detail

ROOK_CEPH_NAMESPACE = "rook-ceph"


def _parse_timestamp(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(
            timezone.utc
        )
    except (TypeError, ValueError):
        return None


def _uses_cephfs_runtime(plan: ResolvedRunPlan) -> bool:
    return any(
        "cephfs" in str(pvc_mount.storage_class_name or "").lower()
        for pvc_mount in plan.deployment.runtime.pvc_mounts
    )


def _filter_timestamped_logs(logs: str, end_time: datetime) -> str:
    lines: list[str] = []
    include_line = True
    for line in logs.splitlines(keepends=True):
        fields = line.split(maxsplit=1)
        timestamp = _parse_timestamp(fields[0]) if fields else None
        if timestamp is not None:
            include_line = timestamp <= end_time
        if include_line:
            lines.append(line)
    return "".join(lines)


def _collect_cephfs_pod_logs(
    kubectl_cmd: str,
    pod: dict[str, object],
    log_dir: Path,
    *,
    benchmark_start_time: str,
    benchmark_end_time: datetime,
) -> tuple[int, list[str]]:
    metadata = pod.get("metadata") or {}
    if not isinstance(metadata, dict):
        return 0, []
    pod_name = str(metadata.get("name") or "")
    if not pod_name:
        return 0, []

    collected = 0
    failures: list[str] = []
    for container in pod_container_names(pod):
        result = run_command(
            [
                kubectl_cmd,
                "logs",
                pod_name,
                "-c",
                container,
                "-n",
                ROOK_CEPH_NAMESPACE,
                "--since-time",
                benchmark_start_time,
                "--timestamps=true",
            ],
            capture_output=True,
            check=False,
        )
        output = result.stdout or result.stderr or ""
        if result.returncode != 0:
            failures.append(
                f"{pod_name}/{container}: {output.strip() or 'log request failed'}"
            )
            continue
        output = _filter_timestamped_logs(output, benchmark_end_time)
        if not output.strip():
            continue
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f"{pod_name}_{container}.log").write_text(
            output,
            encoding="utf-8",
        )
        collected += 1
    return collected, failures


def collect_cephfs_diagnostics(
    kubectl_cmd: str,
    plan: ResolvedRunPlan,
    artifacts_dir: Path,
    *,
    benchmark_start_time: str,
    benchmark_end_time: str,
    workload_nodes: set[str],
) -> dict[str, object]:
    start_time = _parse_timestamp(benchmark_start_time)
    end_time = _parse_timestamp(benchmark_end_time)
    result: dict[str, object] = {
        "enabled": _uses_cephfs_runtime(plan),
        "namespace": ROOK_CEPH_NAMESPACE,
        "benchmark_start_time": benchmark_start_time,
        "benchmark_end_time": benchmark_end_time,
        "workload_nodes": sorted(workload_nodes),
        "log_files": 0,
        "state_files": 0,
        "failures": [],
    }
    if not result["enabled"]:
        return result
    if start_time is None or end_time is None or end_time < start_time:
        result["failures"] = [
            "CephFS diagnostics require valid benchmark start and end timestamps"
        ]
        return result

    state_dir = artifacts_dir / "platform-state" / "cephfs"
    state_files = 0
    for name, command in (
        (
            "cephclusters",
            [
                "get",
                "cephclusters.ceph.rook.io",
                "-n",
                ROOK_CEPH_NAMESPACE,
                "-o",
                "yaml",
            ],
        ),
        (
            "cephfilesystems",
            [
                "get",
                "cephfilesystems.ceph.rook.io",
                "-n",
                ROOK_CEPH_NAMESPACE,
                "-o",
                "yaml",
            ],
        ),
        (
            "events",
            ["get", "events", "-n", ROOK_CEPH_NAMESPACE, "--sort-by=.lastTimestamp"],
        ),
    ):
        if write_command_snapshot(kubectl_cmd, state_dir, name, command):
            state_files += 1
    result["state_files"] = state_files

    pods_result = run_command(
        [kubectl_cmd, "get", "pods", "-n", ROOK_CEPH_NAMESPACE, "-o", "json"],
        capture_output=True,
        check=False,
    )
    if pods_result.returncode != 0 or not pods_result.stdout.strip():
        result["failures"] = [
            str(
                pods_result.stderr
                or pods_result.stdout
                or "unable to list Rook Ceph pods"
            ).strip()
        ]
        return result
    try:
        pods = json.loads(pods_result.stdout).get("items") or []
    except json.JSONDecodeError:
        result["failures"] = ["Rook Ceph pod list was not valid JSON"]
        return result

    selected: dict[str, list[dict[str, object]]] = {"mds": [], "osd": [], "csi": []}
    for pod in pods:
        if not isinstance(pod, dict):
            continue
        metadata = pod.get("metadata") or {}
        spec = pod.get("spec") or {}
        if not isinstance(metadata, dict) or not isinstance(spec, dict):
            continue
        name = str(metadata.get("name") or "")
        node_name = str(spec.get("nodeName") or "")
        if name.startswith("rook-ceph-mds-"):
            selected["mds"].append(pod)
        elif name.startswith("rook-ceph-osd-") and "-prepare-" not in name:
            selected["osd"].append(pod)
        elif (
            name.startswith("rook-ceph.cephfs.csi.ceph.com-nodeplugin-")
            and node_name in workload_nodes
        ):
            selected["csi"].append(pod)

    failures: list[str] = []
    log_files = 0
    for component, component_pods in selected.items():
        for pod in component_pods:
            collected, pod_failures = _collect_cephfs_pod_logs(
                kubectl_cmd,
                pod,
                artifacts_dir / "logs" / "cephfs" / component,
                benchmark_start_time=benchmark_start_time,
                benchmark_end_time=end_time,
            )
            log_files += collected
            failures.extend(pod_failures)
    result["log_files"] = log_files
    result["failures"] = failures
    result["pods"] = {
        component: sorted(
            str((pod.get("metadata") or {}).get("name") or "") for pod in component_pods
        )
        for component, component_pods in selected.items()
    }
    diagnostics_path = artifacts_dir / "logs" / "cephfs" / "diagnostics.json"
    diagnostics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    detail(
        f"Collected {log_files} CephFS diagnostic log file(s) from "
        f"{len(selected['mds'])} MDS, {len(selected['osd'])} OSD, and "
        f"{len(selected['csi'])} CSI pod(s)"
    )
    return result


def collect_storage_offloading_dir_size(
    kubectl_cmd: str,
    namespace: str,
    pod_name: str,
    container_name: str,
    artifacts_dir: Path,
    mount_path: str,
) -> bool:
    try:
        payload = run_json_command(
            [kubectl_cmd, "get", "pod", pod_name, "-n", namespace, "-o", "json"]
        )
    except CommandError:
        return False

    containers = pod_container_names(payload)
    if not containers:
        return False

    quoted_path = shlex.quote(mount_path)
    script = (
        "set -u; "
        f"target={quoted_path}; "
        'echo "path=${target}"; '
        'if [ ! -d "${target}" ]; then echo "status=missing"; exit 0; fi; '
        'echo "status=present"; '
        'du -sh "${target}" 2>/dev/null || true; '
        'du -sb "${target}" 2>/dev/null || true; '
        'find "${target}" -mindepth 1 -maxdepth 2 '
        "-exec du -sh {} + 2>/dev/null | sort -h | tail -50 || true"
    )
    container = containers[0]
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

    output = result.stdout or result.stderr or ""
    if not output.strip():
        return False

    log_dir = artifacts_dir / "logs" / "storage-offloading"
    log_dir.mkdir(parents=True, exist_ok=True)
    suffix = "log" if result.returncode == 0 else "error.log"
    (log_dir / f"{pod_name}_{container}_dir-size.{suffix}").write_text(
        output,
        encoding="utf-8",
    )
    return result.returncode == 0
