from __future__ import annotations

import json
import re
import shlex
from datetime import datetime, timezone
from pathlib import Path

from .benchmark import runtime as runtime_module
from .benchmark import benchmark_version_from_plan
from .benchmark.common import resolved_accelerator
from .cluster import CommandError, require_any_command, run_command, run_json_command
from .llmd_epp import resolve_llmd_epp_identity
from .lmcache import LABELS as LMCACHE_LABELS, lmcache_spec
from .models import ResolvedRunPlan, RuntimeArtifactDirectorySpec
from .storage_offloading import storage_offloading_config
from .tracing import collect_traces
from .ui import detail, step, success

RHOAI_PROFILER_OUTPUT_DIR = "/tmp/benchflow-profiler"
ROOK_CEPH_NAMESPACE = "rook-ceph"
_SENSITIVE_ARGUMENT_RE = re.compile(
    r"(?i)(?:secret|password|passwd|credential|api[-_]?key|authorization|"
    r"(?:^|[-_])token(?:$|[-_=]))"
)
_SENSITIVE_OPTION_VALUE_RE = re.compile(
    r"(?i)(--?(?:secret|password|passwd|credential|api[-_]?key|"
    r"authorization|token)(?:=|\s+))\S+"
)


def _redact_command_values(values: object) -> object:
    """Keep command shape while removing likely credentials from arguments."""
    if not isinstance(values, list):
        return values

    redacted: list[object] = []
    redact_next = False
    for value in values:
        if not isinstance(value, str):
            redacted.append(value)
            continue
        if redact_next:
            redacted.append("<redacted>")
            redact_next = False
            continue
        if not _SENSITIVE_ARGUMENT_RE.search(value):
            redacted.append(value)
            continue
        if "=" in value:
            redacted.append(f"{value.split('=', maxsplit=1)[0]}=<redacted>")
        elif value.startswith("-"):
            redacted.append(value)
            redact_next = True
        else:
            redacted.append("<redacted>")
    return redacted


def _redact_describe_output(output: str) -> str:
    """Preserve pod diagnostics without retaining explicit credentials."""
    redacted_lines: list[str] = []
    for line in output.splitlines(keepends=True):
        field, separator, _ = line.partition(":")
        if separator and _SENSITIVE_ARGUMENT_RE.search(field.strip()):
            suffix = "\n" if line.endswith("\n") else ""
            redacted_lines.append(f"{field}: <redacted>{suffix}")
            continue
        redacted_lines.append(_SENSITIVE_OPTION_VALUE_RE.sub(r"\1<redacted>", line))
    return "".join(redacted_lines)


def _redact_env_reference(value: object) -> object:
    """Retain secret/config reference identity without exposing values."""
    if not isinstance(value, dict):
        return "<redacted>"

    references: dict[str, object] = {}
    for ref_type in (
        "secretKeyRef",
        "configMapKeyRef",
        "fieldRef",
        "resourceFieldRef",
        "secretRef",
        "configMapRef",
    ):
        ref = value.get(ref_type)
        if not isinstance(ref, dict):
            continue
        references[ref_type] = {
            key: item
            for key, item in ref.items()
            if key
            in {
                "name",
                "key",
                "optional",
                "apiVersion",
                "fieldPath",
                "containerName",
                "resource",
                "divisor",
            }
        }
    return references or "<redacted>"


def _redact_env_from_entry(entry: dict[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}
    if "prefix" in entry:
        result["prefix"] = entry["prefix"]
    reference = _redact_env_reference(entry)
    if isinstance(reference, dict):
        result.update(reference)
    else:
        result["source"] = reference
    return result


def _redact_pod_artifact(value: object, *, field_name: str = "") -> object:
    """Redact secret-bearing pod fields while retaining useful diagnostics."""
    if isinstance(value, list):
        if field_name in {"command", "args"}:
            return _redact_command_values(value)
        return [_redact_pod_artifact(item) for item in value]
    if not isinstance(value, dict):
        return value

    redacted: dict[str, object] = {}
    for key, item in value.items():
        if key == "annotations":
            # Annotations commonly contain a complete applied manifest.
            continue
        if key == "env":
            if not isinstance(item, list):
                continue
            redacted[key] = [
                {
                    **(
                        {"name": entry["name"]}
                        if isinstance(entry, dict) and "name" in entry
                        else {}
                    ),
                    **(
                        {"value": "<redacted>"}
                        if isinstance(entry, dict) and "value" in entry
                        else {}
                    ),
                    **(
                        {"valueFrom": _redact_env_reference(entry["valueFrom"])}
                        if isinstance(entry, dict) and "valueFrom" in entry
                        else {}
                    ),
                }
                for entry in item
                if isinstance(entry, dict)
            ]
            continue
        if key == "envFrom":
            # References are operationally useful; Kubernetes never returns
            # their resolved values, so preserve only the reference metadata.
            redacted[key] = (
                [
                    _redact_env_from_entry(entry)
                    for entry in item
                    if isinstance(entry, dict)
                ]
                if isinstance(item, list)
                else "<redacted>"
            )
            continue
        if key in {"data", "stringData"} or _SENSITIVE_ARGUMENT_RE.search(key):
            redacted[key] = "<redacted>"
            continue
        redacted[key] = _redact_pod_artifact(item, field_name=key)
    return redacted


def _write_redacted_pods_snapshot(
    kubectl_cmd: str,
    state_dir: Path,
    namespace: str,
    release_name: str,
    release_aliases: tuple[str, ...] = (),
) -> bool:
    result = run_command(
        [kubectl_cmd, "get", "pods", "-n", namespace, "-o", "json"],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return False
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return False
    items = payload.get("items")
    if not isinstance(items, list):
        return False
    payload["items"] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        metadata = item.get("metadata") or {}
        if not isinstance(metadata, dict) or not _matches_release(
            metadata, release_name, release_aliases
        ):
            continue
        payload["items"].append(_redact_pod_artifact(item))
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "pods-json.txt").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return True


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
        timestamp = _parse_timestamp(line.split(maxsplit=1)[0])
        if timestamp is not None:
            include_line = timestamp <= end_time
        if include_line:
            lines.append(line)
    return "".join(lines)


def _release_token_matches(candidate: str, release_name: str) -> bool:
    if candidate == release_name:
        return True
    for separator in ("-", ".", "/", "_"):
        if candidate.startswith(f"{release_name}{separator}"):
            return True
        if candidate.endswith(f"{separator}{release_name}"):
            return True
        if f"{separator}{release_name}{separator}" in candidate:
            return True
    return False


def _matches_release(
    metadata: dict[str, object],
    release_name: str,
    release_aliases: tuple[str, ...] = (),
) -> bool:
    candidates = tuple(dict.fromkeys((release_name, *release_aliases)))
    name = metadata.get("name")
    if isinstance(name, str) and any(
        _release_token_matches(name, candidate) for candidate in candidates
    ):
        return True

    labels = metadata.get("labels")
    if isinstance(labels, dict):
        for value in labels.values():
            if isinstance(value, str) and any(
                _release_token_matches(value, candidate) for candidate in candidates
            ):
                return True

    annotations = metadata.get("annotations")
    if isinstance(annotations, dict):
        helm_release = annotations.get("meta.helm.sh/release-name")
        if isinstance(helm_release, str) and helm_release in candidates:
            return True

    owner_references = metadata.get("ownerReferences")
    if isinstance(owner_references, list):
        for owner in owner_references:
            if not isinstance(owner, dict):
                continue
            owner_name = owner.get("name")
            if isinstance(owner_name, str) and any(
                _release_token_matches(owner_name, candidate)
                for candidate in candidates
            ):
                return True

    return False


def _pod_type(pod_name: str) -> str:
    lowered = pod_name.lower()
    if any(token in lowered for token in ("gaie", "scheduler", "epp", "kserve-router")):
        return "gaie"
    if any(
        token in lowered
        for token in (
            "ms-",
            "model-service",
            "inference",
            "decode",
            "prefill",
            "predictor",
            "kserve-",
            "vllm",
        )
    ):
        return "model"
    return "infra"


def _collect_pod_logs(
    kubectl_cmd: str, namespace: str, pod_name: str, log_dir: Path
) -> bool:
    try:
        payload = run_json_command(
            [kubectl_cmd, "get", "pod", pod_name, "-n", namespace, "-o", "json"]
        )
    except CommandError:
        return False
    describe_dir = log_dir.parent / "pod-describes"
    describe_dir.mkdir(parents=True, exist_ok=True)
    describe_result = run_command(
        [kubectl_cmd, "describe", "pod", pod_name, "-n", namespace],
        capture_output=True,
        check=False,
    )
    if describe_result.returncode == 0 and describe_result.stdout.strip():
        (describe_dir / f"{pod_name}.txt").write_text(
            _redact_describe_output(describe_result.stdout), encoding="utf-8"
        )

    containers = _pod_container_names(payload)
    has_logs = False
    for container in containers:
        log_file = log_dir / f"{pod_name}_{container}.log"
        result = run_command(
            [kubectl_cmd, "logs", pod_name, "-c", container, "-n", namespace],
            capture_output=True,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            log_file.write_text(result.stdout, encoding="utf-8")
            has_logs = True
        elif log_file.exists():
            log_file.unlink()
        previous_log_file = log_dir / f"{pod_name}_{container}.previous.log"
        previous_result = run_command(
            [
                kubectl_cmd,
                "logs",
                pod_name,
                "-c",
                container,
                "-n",
                namespace,
                "--previous",
            ],
            capture_output=True,
            check=False,
        )
        if previous_result.returncode == 0 and previous_result.stdout.strip():
            previous_log_file.write_text(previous_result.stdout, encoding="utf-8")
            has_logs = True
        elif previous_log_file.exists():
            previous_log_file.unlink()
    return has_logs


def _pod_container_names(pod: dict) -> list[str]:
    containers = pod.get("spec", {}).get("containers", [])
    if not isinstance(containers, list):
        return []
    return [
        str(entry.get("name") or "")
        for entry in containers
        if isinstance(entry, dict) and entry.get("name")
    ]


def _model_runtime_container_name(pod: dict) -> str:
    """Resolve BenchFlow's model runtime container without a profile knob."""
    container_names = _pod_container_names(pod)
    for preferred_name in ("main", "vllm"):
        if preferred_name in container_names:
            return preferred_name
    if len(container_names) == 1:
        return container_names[0]
    return ""


def _ensure_artifact_layout(artifacts_dir: Path) -> None:
    for relative in (
        "logs/pipeline",
        "logs/model",
        "logs/gaie",
        "logs/infra",
        "logs/pod-describes",
        "logs/storage-offloading",
        "logs/cephfs",
        "manifests",
        "platform-state",
        "profiling",
        "runtime-artifacts",
    ):
        (artifacts_dir / relative).mkdir(parents=True, exist_ok=True)


def _write_command_snapshot(
    kubectl_cmd: str,
    output_dir: Path,
    name: str,
    command: list[str],
) -> bool:
    result = run_command([kubectl_cmd, *command], capture_output=True, check=False)
    output = result.stdout or result.stderr or ""
    if not output.strip():
        return False
    suffix = "txt" if result.returncode == 0 else "error.txt"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{name}.{suffix}").write_text(output, encoding="utf-8")
    return result.returncode == 0


def _collect_platform_state(
    kubectl_cmd: str,
    namespace: str,
    release_name: str,
    artifacts_dir: Path,
    release_aliases: tuple[str, ...] = (),
) -> int:
    state_dir = artifacts_dir / "platform-state"
    snapshot_count = 0
    for name, command in (
        ("pods-wide", ["get", "pods", "-n", namespace, "-o", "wide"]),
        (
            "workloads",
            [
                "get",
                "deployments,statefulsets,replicasets,jobs,pods,services",
                "-n",
                namespace,
                "-o",
                "wide",
            ],
        ),
        ("httproutes", ["get", "httproutes", "-n", namespace, "-o", "wide"]),
        ("gateways", ["get", "gateways", "-n", namespace, "-o", "wide"]),
        (
            "inferenceservices",
            ["get", "inferenceservices", "-n", namespace, "-o", "wide"],
        ),
        (
            "llminferenceservices",
            ["get", "llminferenceservices", "-n", namespace, "-o", "wide"],
        ),
        (
            "events",
            [
                "get",
                "events",
                "-n",
                namespace,
                "--sort-by=.lastTimestamp",
            ],
        ),
    ):
        if _write_command_snapshot(kubectl_cmd, state_dir, name, command):
            snapshot_count += 1

    if _write_redacted_pods_snapshot(
        kubectl_cmd,
        state_dir,
        namespace,
        release_name,
        release_aliases,
    ):
        snapshot_count += 1

    return snapshot_count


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
    for container in _pod_container_names(pod):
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


def _collect_cephfs_diagnostics(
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
        if _write_command_snapshot(kubectl_cmd, state_dir, name, command):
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


def _collect_storage_offloading_dir_size(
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

    containers = _pod_container_names(payload)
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


def _collect_profiling_artifacts(
    kubectl_cmd: str,
    namespace: str,
    pod_name: str,
    artifacts_dir: Path,
) -> int:
    probe = run_command(
        [
            kubectl_cmd,
            "exec",
            pod_name,
            "-c",
            "main",
            "-n",
            namespace,
            "--",
            "sh",
            "-lc",
            (
                f"test -d {RHOAI_PROFILER_OUTPUT_DIR} && "
                f"find {RHOAI_PROFILER_OUTPUT_DIR} -maxdepth 1 -type f | head -n 1"
            ),
        ],
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0 or not probe.stdout.strip():
        return 0

    target_dir = artifacts_dir / "profiling" / pod_name
    target_dir.mkdir(parents=True, exist_ok=True)
    copy_result = run_command(
        [
            kubectl_cmd,
            "cp",
            "-c",
            "main",
            "-n",
            namespace,
            f"{pod_name}:{RHOAI_PROFILER_OUTPUT_DIR}/.",
            str(target_dir),
        ],
        capture_output=True,
        check=False,
    )
    if copy_result.returncode != 0:
        detail(f"Failed to copy profiling artifacts from pod {pod_name}")
        return 0
    return sum(1 for path in target_dir.rglob("*") if path.is_file())


def _collect_runtime_artifact_directory(
    kubectl_cmd: str,
    namespace: str,
    pod_name: str,
    container_name: str,
    artifacts_dir: Path,
    source: RuntimeArtifactDirectorySpec,
) -> int:
    """Copy one profile-declared directory from a model runtime pod."""
    source_path = shlex.quote(source.path)
    probe = run_command(
        [
            kubectl_cmd,
            "exec",
            pod_name,
            "-c",
            container_name,
            "-n",
            namespace,
            "--",
            "sh",
            "-lc",
            (f"test -d {source_path} && find {source_path} -type f -print -quit"),
        ],
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0 or not probe.stdout.strip():
        return 0

    target_dir = artifacts_dir / "runtime-artifacts" / source.name / pod_name
    target_dir.mkdir(parents=True, exist_ok=True)
    copy_result = run_command(
        [
            kubectl_cmd,
            "cp",
            "-c",
            container_name,
            "-n",
            namespace,
            f"{pod_name}:{source.path}/.",
            str(target_dir),
        ],
        capture_output=True,
        check=False,
    )
    if copy_result.returncode != 0:
        detail(
            f"Failed to copy runtime artifact directory {source.name!r} "
            f"from pod {pod_name}"
        )
        return 0
    return sum(1 for path in target_dir.rglob("*") if path.is_file())


def collect_execution_logs(
    plan: ResolvedRunPlan,
    *,
    artifacts_dir: Path,
    execution_name: str,
) -> int:
    if not execution_name:
        return 0
    kubectl_cmd = require_any_command("oc", "kubectl")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    _ensure_artifact_layout(artifacts_dir)

    namespace = plan.deployment.namespace
    detail("Collecting execution pod logs")
    seen_execution_pods: set[str] = set()
    payload = run_json_command(
        [
            kubectl_cmd,
            "get",
            "pods",
            "-n",
            namespace,
            "-l",
            f"tekton.dev/pipelineRun={execution_name}",
            "-o",
            "json",
        ]
    )
    for item in payload.get("items", []):
        pod_name = item.get("metadata", {}).get("name", "")
        if pod_name:
            seen_execution_pods.add(pod_name)

    execution_pod_count = 0
    for pod_name in sorted(seen_execution_pods):
        if _collect_pod_logs(
            kubectl_cmd, namespace, pod_name, artifacts_dir / "logs" / "pipeline"
        ):
            execution_pod_count += 1
    detail(f"Collected logs from {execution_pod_count} execution pod(s)")
    return execution_pod_count


def collect_artifacts(
    plan: ResolvedRunPlan,
    *,
    artifacts_dir: Path,
    execution_name: str = "",
    benchmark_start_time: str = "",
    benchmark_end_time: str = "",
    include_execution_logs: bool = True,
    include_workload: bool = True,
    include_manifests: bool = True,
) -> Path:
    kubectl_cmd = require_any_command("oc", "kubectl")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    step(
        f"Collecting artifacts for release {plan.deployment.release_name} "
        f"in namespace {plan.deployment.namespace}"
    )
    if execution_name:
        detail(f"Execution: {execution_name}")
    detail(f"Artifacts directory: {artifacts_dir}")
    _ensure_artifact_layout(artifacts_dir)

    namespace = plan.deployment.namespace

    def matches_lmcache(metadata: dict) -> bool:
        return lmcache_spec(plan.deployment) is not None and all(
            metadata.get("labels", {}).get(key) == value
            for key, value in LMCACHE_LABELS.items()
        )

    release_name = plan.deployment.release_name
    release_aliases: tuple[str, ...] = ()
    if str(plan.deployment.platform or "").strip().lower() == "llm-d":
        release_aliases = resolve_llmd_epp_identity(
            namespace,
            release_name,
            str(plan.deployment.gateway or "").strip(),
            kubectl_cmd,
        ).release_aliases
    platform_state_count = _collect_platform_state(
        kubectl_cmd,
        namespace,
        release_name,
        artifacts_dir,
        release_aliases,
    )
    detail(f"Collected {platform_state_count} platform state snapshot(s)")

    execution_pod_count = 0
    execution_pods: list[str] = []
    if include_execution_logs and execution_name:
        detail("Collecting execution pod logs")
        seen_execution_pods: set[str] = set()
        payload = run_json_command(
            [
                kubectl_cmd,
                "get",
                "pods",
                "-n",
                namespace,
                "-l",
                f"tekton.dev/pipelineRun={execution_name}",
                "-o",
                "json",
            ]
        )
        for item in payload.get("items", []):
            pod_name = item.get("metadata", {}).get("name", "")
            if pod_name:
                seen_execution_pods.add(pod_name)
        execution_pods = sorted(seen_execution_pods)
        for pod_name in execution_pods:
            if _collect_pod_logs(
                kubectl_cmd, namespace, pod_name, artifacts_dir / "logs" / "pipeline"
            ):
                execution_pod_count += 1
        detail(f"Collected logs from {execution_pod_count} execution pod(s)")

    model_count = 0
    gaie_count = 0
    infra_count = 0
    model_pod_names: list[str] = []
    model_pod_containers: dict[str, str] = {}
    model_pod_nodes: set[str] = set()
    storage_offloading_log_count = 0
    cephfs_diagnostics: dict[str, object] = {"enabled": False}
    storage_offloading = storage_offloading_config(plan)
    if include_workload:
        payload = run_json_command(
            [kubectl_cmd, "get", "pods", "-n", namespace, "-o", "json"]
        )
        for item in payload.get("items", []):
            metadata = item.get("metadata", {})
            if not isinstance(metadata, dict) or not (
                _matches_release(metadata, release_name, release_aliases)
                or matches_lmcache(metadata)
            ):
                continue
            pod_name = metadata.get("name", "")
            if not pod_name or pod_name.endswith("-pod") or pod_name in execution_pods:
                continue
            pod_type = _pod_type(pod_name)
            if pod_type == "model":
                model_pod_names.append(pod_name)
                runtime_container = _model_runtime_container_name(item)
                if runtime_container:
                    model_pod_containers[pod_name] = runtime_container
                spec = item.get("spec") or {}
                if isinstance(spec, dict):
                    node_name = str(spec.get("nodeName") or "").strip()
                    if node_name:
                        model_pod_nodes.add(node_name)
            if _collect_pod_logs(
                kubectl_cmd, namespace, pod_name, artifacts_dir / "logs" / pod_type
            ):
                if pod_type == "model":
                    model_count += 1
                elif pod_type == "gaie":
                    gaie_count += 1
                else:
                    infra_count += 1
            if matches_lmcache(metadata):
                metrics = run_command(
                    [
                        kubectl_cmd,
                        "exec",
                        "-n",
                        namespace,
                        pod_name,
                        "-c",
                        "lmcache-server",
                        "--",
                        "python3",
                        "-c",
                        "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8080/metrics', timeout=15).read().decode())",
                    ],
                    capture_output=True,
                    check=False,
                )
                if metrics.returncode == 0:
                    metrics_dir = artifacts_dir / "metrics" / "lmcache"
                    metrics_dir.mkdir(parents=True, exist_ok=True)
                    (metrics_dir / f"{pod_name}.prom").write_text(
                        metrics.stdout, encoding="utf-8"
                    )
            if (
                pod_type == "model"
                and storage_offloading
                and _collect_storage_offloading_dir_size(
                    kubectl_cmd,
                    namespace,
                    pod_name,
                    artifacts_dir,
                    str(storage_offloading["directory_path"]),
                )
            ):
                storage_offloading_log_count += 1
        detail(
            f"Collected workload logs from {model_count} model pod(s), "
            f"{gaie_count} gaie pod(s), and {infra_count} infra pod(s)"
        )
        if storage_offloading:
            detail(
                "Collected storage offloading directory size logs from "
                f"{storage_offloading_log_count} model pod(s)"
            )
        cephfs_diagnostics = _collect_cephfs_diagnostics(
            kubectl_cmd,
            plan,
            artifacts_dir,
            benchmark_start_time=benchmark_start_time,
            benchmark_end_time=benchmark_end_time,
            workload_nodes=model_pod_nodes,
        )

    profiling_pods: list[str] = []
    profiling_file_count = 0
    if (
        include_workload
        and plan.deployment.platform == "rhoai"
        and plan.execution.profiling.enabled
        and plan.execution.profiling.backend == "torch"
        and model_pod_names
    ):
        for pod_name in sorted(model_pod_names):
            collected = _collect_profiling_artifacts(
                kubectl_cmd,
                namespace,
                pod_name,
                artifacts_dir,
            )
            if collected <= 0:
                continue
            profiling_pods.append(pod_name)
            profiling_file_count += collected
        detail(
            f"Collected {profiling_file_count} profiling artifact file(s) "
            f"from {len(profiling_pods)} pod(s)"
        )

    runtime_artifacts: list[dict[str, object]] = []
    if (
        include_workload
        and model_pod_names
        and plan.deployment.runtime.artifact_directories
    ):
        for source in plan.deployment.runtime.artifact_directories:
            source_pods: list[str] = []
            source_file_count = 0
            for pod_name in sorted(model_pod_names):
                container_name = model_pod_containers.get(pod_name, "")
                if not container_name:
                    detail(
                        f"Could not identify the model runtime container in pod "
                        f"{pod_name}; skipping runtime artifact directory "
                        f"{source.name!r}"
                    )
                    continue
                collected = _collect_runtime_artifact_directory(
                    kubectl_cmd,
                    namespace,
                    pod_name,
                    container_name,
                    artifacts_dir,
                    source,
                )
                if collected <= 0:
                    continue
                source_pods.append(pod_name)
                source_file_count += collected
            runtime_artifacts.append(
                {
                    "name": source.name,
                    "path": source.path,
                    "pods": source_pods,
                    "files": source_file_count,
                }
            )
            detail(
                f"Collected {source_file_count} runtime artifact file(s) "
                f"for {source.name!r} from {len(source_pods)} pod(s)"
            )

    manifest_root = artifacts_dir / "manifests"
    manifest_count = 0
    if include_manifests:
        detail("Collecting Kubernetes manifests for deployed resources")
        for resource_type in (
            "deployments",
            "daemonsets",
            "networkpolicies",
            "pods",
            "services",
            "configmaps",
            "servingruntimes",
            "inferenceservices",
            "gateways",
            "inferencepool",
            "llminferenceservices",
            "httproutes",
            "podmonitors",
            "servicemonitors",
        ):
            get_result = run_command(
                [kubectl_cmd, "get", resource_type, "-n", namespace, "-o", "json"],
                capture_output=True,
                check=False,
            )
            if get_result.returncode != 0:
                continue
            payload = json.loads(get_result.stdout or "{}")
            items = payload.get("items", [])
            if not items:
                continue
            resource_dir = manifest_root / resource_type
            resource_dir.mkdir(parents=True, exist_ok=True)
            for item in items:
                metadata = item.get("metadata", {})
                if not isinstance(metadata, dict) or not (
                    _matches_release(metadata, release_name, release_aliases)
                    or matches_lmcache(metadata)
                ):
                    continue
                name = metadata.get("name")
                if not name:
                    continue
                result = run_command(
                    [
                        kubectl_cmd,
                        "get",
                        resource_type,
                        name,
                        "-n",
                        namespace,
                        "-o",
                        "yaml",
                    ],
                    capture_output=True,
                    check=False,
                )
                if result.returncode == 0 and result.stdout.strip():
                    (resource_dir / f"{name}.yaml").write_text(
                        result.stdout, encoding="utf-8"
                    )
                    manifest_count += 1

    guidellm_data = (
        runtime_module.guidellm_data_mapping(plan.benchmark.guidellm.args)
        if plan.benchmark.tool == "guidellm"
        else {}
    )
    guidellm_backend = (
        runtime_module.guidellm_backend_mapping(plan.benchmark.guidellm.args)
        if plan.benchmark.tool == "guidellm"
        else {}
    )

    trace_summary = collect_traces(
        plan,
        artifacts_dir=artifacts_dir,
        benchmark_start_time=benchmark_start_time,
        benchmark_end_time=benchmark_end_time,
    )

    metadata = {
        "namespace": namespace,
        "release": plan.deployment.release_name,
        "execution_name": execution_name,
        "model_name": plan.model.resolved_name(),
        "platform": plan.deployment.platform,
        "mode": plan.deployment.mode,
        "version": benchmark_version_from_plan(plan),
        "accelerator": resolved_accelerator(plan),
        "runtime_args": " ".join(plan.deployment.runtime.vllm_args),
        "replicas": plan.deployment.runtime.replicas,
        "tp": plan.deployment.runtime.tensor_parallelism,
        "data_spec": (
            json.dumps(guidellm_data, separators=(",", ":"))
            if plan.benchmark.tool == "guidellm"
            else (
                getattr(plan.benchmark, plan.benchmark.tool).args.get("public_dataset")
                or getattr(plan.benchmark, plan.benchmark.tool).dataset_name
                or getattr(plan.benchmark, plan.benchmark.tool).dataset_url
                if plan.benchmark.tool in {"aiperf", "agentx"}
                else json.dumps(
                    plan.benchmark.inference_perf.config.get("data") or {},
                    separators=(",", ":"),
                )
            )
        ),
        "profile": plan.profiles.benchmark,
        "backend": (
            guidellm_backend.get("kind", "openai_http")
            if plan.benchmark.tool == "guidellm"
            else "openai_http"
        ),
        "execution_pods": execution_pod_count,
        "model_pods": model_count,
        "gaie_pods": gaie_count,
        "infra_pods": infra_count,
        "profiling_pods": profiling_pods,
        "profiling_files": profiling_file_count,
        "runtime_artifacts": runtime_artifacts,
        "storage_offloading_logs": storage_offloading_log_count,
        "cephfs_diagnostics": cephfs_diagnostics,
        "manifest_files": manifest_count,
        "platform_state_files": platform_state_count,
        "tracing": trace_summary,
        "timestamp": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
    }
    (artifacts_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    success(
        f"Artifacts collected in {artifacts_dir} ({manifest_count} manifest file(s))"
    )
    return artifacts_dir
