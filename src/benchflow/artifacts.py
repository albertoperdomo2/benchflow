from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .benchmark import runtime as runtime_module
from .benchmark import benchmark_version_from_plan
from .benchmark.common import resolved_accelerator
from .cluster import CommandError, require_any_command, run_command, run_json_command
from .platforms import platform_for
from .lmcache import LABELS as LMCACHE_LABELS, lmcache_spec
from .contracts.models import ResolvedRunPlan
from .contracts.endpoint import plan_targets_external
from .features.collection import CollectionContext
from .kube.evidence import pod_container_names, write_command_snapshot
from .gpu_resources import gpu_count_per_pod
from .runtime_images import is_inference_sim_image
from .ui import detail, step, success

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
    labels = metadata.get("labels")
    if isinstance(labels, dict) and labels.get("benchflow.io/release"):
        return labels["benchflow.io/release"] in candidates
    name = metadata.get("name")
    if isinstance(name, str) and any(
        _release_token_matches(name, candidate) for candidate in candidates
    ):
        return True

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
    kubectl_cmd: str,
    namespace: str,
    pod_name: str,
    log_dir: Path,
    *,
    pod: dict | None = None,
    errors: list[str] | None = None,
) -> bool:
    if pod is None:
        try:
            pod = run_json_command(
                [kubectl_cmd, "get", "pod", pod_name, "-n", namespace, "-o", "json"]
            )
        except CommandError:
            return False
    log_dir.mkdir(parents=True, exist_ok=True)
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
    elif errors is not None:
        errors.append(
            f"describe {pod_name}: {describe_result.stderr.strip() or 'no description returned'}"
        )

    containers = pod_container_names(pod, include_all=True)
    status = pod.get("status") or {}
    restarted = {
        entry["name"]
        for key in (
            "containerStatuses",
            "initContainerStatuses",
            "ephemeralContainerStatuses",
        )
        for entry in status.get(key, [])
        if entry.get("name") and entry.get("restartCount", 0) > 0
    }
    has_logs = False
    for container in containers:
        if Path(container).name != container or container in {".", ".."}:
            raise CommandError("Kubernetes returned an invalid container name")
        log_file = log_dir / f"{pod_name}_{container}.log"
        result = run_command(
            [kubectl_cmd, "logs", pod_name, "-c", container, "-n", namespace],
            capture_output=True,
            check=False,
        )
        if result.returncode == 0 and (result.stdout.strip() or errors is not None):
            log_file.write_text(result.stdout, encoding="utf-8")
            has_logs = True
        else:
            if result.returncode and errors is not None:
                errors.append(
                    f"logs {pod_name}/{container}: {result.stderr.strip() or 'could not read logs'}"
                )
            log_file.unlink(missing_ok=True)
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
        else:
            if (
                previous_result.returncode
                and errors is not None
                and container in restarted
            ):
                errors.append(
                    f"previous logs {pod_name}/{container}: {previous_result.stderr.strip() or 'could not read logs'}"
                )
            previous_log_file.unlink(missing_ok=True)
    return has_logs


def _write_pod_manifest(pod: dict, root: Path) -> None:
    directory = root / "pods"
    directory.mkdir(parents=True, exist_ok=True)
    name = pod["metadata"]["name"]
    if not name or Path(name).name != name or name in {".", ".."}:
        raise CommandError("Kubernetes returned an invalid pod name")
    document = {"apiVersion": "v1", "kind": "Pod", **pod}
    (directory / f"{name}.yaml").write_text(
        yaml.safe_dump(_redact_pod_artifact(document), sort_keys=False),
        encoding="utf-8",
    )


def collect_pod_artifacts(
    kubectl: str,
    namespace: str,
    root: Path,
    *,
    selector: str = "",
    release: str = "",
    release_aliases: tuple[str, ...] = (),
) -> None:
    """Snapshot the selected pods and their logs without assuming a serving platform."""
    if bool(selector) == bool(release):
        raise CommandError(
            "Choose one workload label selector or recorded deployment release"
        )
    selection = ["-l", selector] if selector else []
    response = run_json_command(
        [kubectl, "get", "pods", "-n", namespace, *selection, "-o", "json"]
    )
    pods = response.get("items") if isinstance(response, dict) else None
    if not isinstance(pods, list):
        raise CommandError(
            f"Kubernetes did not return a pod list for namespace {namespace!r}"
        )
    errors: list[str] = []
    count = 0
    for pod in pods:
        metadata = pod.get("metadata") if isinstance(pod, dict) else None
        if not isinstance(metadata, dict) or not metadata.get("name"):
            raise CommandError("Kubernetes returned a pod without a name")
        if metadata.get("namespace", namespace) != namespace:
            raise CommandError(
                f"Kubernetes returned a pod outside namespace {namespace!r}"
            )
        if release and not _matches_release(metadata, release, release_aliases):
            continue
        count += 1
        _write_pod_manifest(pod, root / "manifests")
        name = metadata["name"]
        _collect_pod_logs(
            kubectl,
            namespace,
            name,
            root / "logs" / _pod_type(name),
            pod=pod,
            errors=errors,
        )
    if not count:
        subject = f"selector {selector!r}" if selector else f"release {release!r}"
        raise CommandError(f"No pods match {subject} in namespace {namespace!r}")
    if errors:
        raise CommandError(
            f"Collected partial evidence for {count} pod(s) in {namespace!r}: "
            + "; ".join(errors)
        )


def _model_runtime_container_name(pod: dict) -> str:
    """Resolve BenchFlow's model runtime container without a profile knob."""
    container_names = pod_container_names(pod)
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


def _collect_platform_state(
    kubectl_cmd: str,
    namespace: str,
    release_name: str,
    artifacts_dir: Path,
    release_aliases: tuple[str, ...] = (),
    snapshot_resources: tuple[str, ...] = (),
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
        *(
            (kind, ["get", kind, "-n", namespace, "-o", "wide"])
            for kind in snapshot_resources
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
        if write_command_snapshot(kubectl_cmd, state_dir, name, command):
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

    namespace = plan.execution.namespace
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
    adapter = platform_for(plan)
    release_aliases = ()
    platform_state_count = 0
    if include_workload or include_manifests:
        release_aliases = adapter.release_aliases(plan, kubectl_cmd)
        platform_state_count = _collect_platform_state(
            kubectl_cmd,
            namespace,
            release_name,
            artifacts_dir,
            release_aliases,
            adapter.snapshot_resources,
        )
    detail(f"Collected {platform_state_count} platform state snapshot(s)")

    execution_pod_count = (
        collect_execution_logs(
            plan, artifacts_dir=artifacts_dir, execution_name=execution_name
        )
        if include_execution_logs and execution_name
        else 0
    )
    model_count = 0
    gaie_count = 0
    infra_count = 0
    model_pod_names: list[str] = []
    model_pod_containers: dict[str, str] = {}
    model_pod_nodes: set[str] = set()
    cache_pods: list[tuple[str, str]] = []
    if include_workload:
        items = [
            (namespace, item)
            for item in run_json_command(
                [kubectl_cmd, "get", "pods", "-n", namespace, "-o", "json"]
            ).get("items", [])
        ]
        coordination = plan.target_cluster.coordination_namespace
        if coordination != namespace and lmcache_spec(plan.deployment) is not None:
            selector = ",".join(
                f"{key}={value}" for key, value in LMCACHE_LABELS.items()
            )
            items.extend(
                (coordination, item)
                for item in run_json_command(
                    [
                        kubectl_cmd,
                        "get",
                        "pods",
                        "-n",
                        coordination,
                        "-l",
                        selector,
                        "-o",
                        "json",
                    ]
                ).get("items", [])
            )
        for pod_namespace, item in items:
            metadata = item.get("metadata", {})
            if not isinstance(metadata, dict) or not (
                _matches_release(metadata, release_name, release_aliases)
                or matches_lmcache(metadata)
            ):
                continue
            pod_name = metadata.get("name", "")
            if (
                not pod_name
                or pod_name.endswith("-pod")
                or metadata.get("labels", {}).get("tekton.dev/pipelineRun")
            ):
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
                kubectl_cmd, pod_namespace, pod_name, artifacts_dir / "logs" / pod_type
            ):
                if pod_type == "model":
                    model_count += 1
                elif pod_type == "gaie":
                    gaie_count += 1
                else:
                    infra_count += 1
            if matches_lmcache(metadata):
                cache_pods.append((pod_namespace, pod_name))

    platform_evidence = adapter.collect(
        CollectionContext(
            plan=plan,
            kubectl=kubectl_cmd,
            output=artifacts_dir,
            model_pods={
                pod: model_pod_containers.get(pod, "") for pod in model_pod_names
            },
            workload_nodes=model_pod_nodes,
            cache_pods=cache_pods,
            start=benchmark_start_time,
            end=benchmark_end_time,
            include_workload=include_workload,
        )
    )

    manifest_root = artifacts_dir / "manifests"
    manifest_count = 0
    if include_manifests:
        detail("Collecting Kubernetes manifests for deployed resources")
        kinds = (
            "deployments",
            "daemonsets",
            "networkpolicies",
            "pods",
            "services",
            "configmaps",
            *adapter.manifest_resources,
            "podmonitors",
            "servicemonitors",
        )
        scopes = [(namespace, kind) for kind in kinds]
        coordination = plan.target_cluster.coordination_namespace
        if coordination != namespace and lmcache_spec(plan.deployment) is not None:
            scopes.extend(
                (coordination, kind)
                for kind in (
                    "daemonsets",
                    "networkpolicies",
                    "pods",
                    "services",
                    "servicemonitors",
                )
            )
        scopes.extend(adapter.extra_manifest_scopes(plan))
        for resource_namespace, resource_type in dict.fromkeys(scopes):
            get_result = run_command(
                [
                    kubectl_cmd,
                    "get",
                    resource_type,
                    "-n",
                    resource_namespace,
                    "-o",
                    "json",
                ],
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
                if resource_type == "pods":
                    _write_pod_manifest(item, manifest_root)
                    manifest_count += 1
                    continue
                result = run_command(
                    [
                        kubectl_cmd,
                        "get",
                        resource_type,
                        name,
                        "-n",
                        resource_namespace,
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

    external = plan_targets_external(plan) or not (
        include_workload or include_manifests
    )
    metadata = {
        "namespace": namespace,
        "release": plan.deployment.target.scoped_release_name(
            plan.deployment.release_name
        ),
        "execution_name": execution_name,
        "model_name": plan.model.resolved_name(),
        "version": plan.mlflow.version
        if external
        else benchmark_version_from_plan(plan),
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
        **platform_evidence,
        "manifest_files": manifest_count,
        "platform_state_files": platform_state_count,
        "timestamp": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
    }
    if not external:
        gpu_count = None
        if is_inference_sim_image(plan.deployment.runtime.image):
            gpu_count = 0
        elif model_pod_names:
            gpu_count = (
                gpu_count_per_pod(plan.deployment) * plan.deployment.runtime.replicas
            )
        metadata.update(
            platform=plan.deployment.platform,
            mode=plan.deployment.mode,
            accelerator=resolved_accelerator(plan),
            runtime_args=" ".join(plan.deployment.runtime.vllm_args),
            replicas=plan.deployment.runtime.replicas,
            tp=plan.deployment.runtime.tensor_parallelism,
            pipeline_parallelism=plan.deployment.runtime.pipeline_parallelism,
            gpu_count=gpu_count,
        )
    (artifacts_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    success(
        f"Artifacts collected in {artifacts_dir} ({manifest_count} manifest file(s))"
    )
    return artifacts_dir
