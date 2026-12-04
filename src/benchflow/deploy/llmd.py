from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from ..assets import render_jinja_text
from ..cluster import (
    CommandError,
    require_any_command,
    require_command,
    run_command,
    run_json_command,
)
from ..llmd_layout import recipe_gateway_name as _llmd_recipe_gateway_name
from ..llmd_epp import resolve_llmd_epp_identity
from ..profiling.nsys import enabled as nsys_enabled, instrument as instrument_nsys
from ..serving_diagnostics import (
    diagnostics_enabled,
    epp_node_name,
    gateway_access_log_manifest,
)
from ..models import ResolvedRunPlan, model_storage_relative_path, sanitize_name
from ..placement import runtime_node_selector, runtime_topology_spread_constraints
from ..renderers.deployment import render_runtime_pvc_manifests
from ..platform_state import (
    load_cluster_platform_state,
    persist_cluster_platform_state,
    setup_key_for_plan,
)
from ..repository import clone_repo
from ..runtime_images import is_inference_sim_image
from ..storage_offloading import (
    STORAGE_OFFLOADING_TYPE_HOST_PATH,
    STORAGE_OFFLOADING_TYPE_PVC,
    storage_offloading_config as _storage_offloading_config,
)
from ..tracing import (
    otlp_endpoint,
    routing_proxy_tracing_args,
    tracing_enabled,
    tracing_component_enabled,
    tracing_environment,
    tracing_service_name,
    tracing_spec,
    vllm_tracing_args,
)
from ..ui import detail, step, success

_LLMD_INFERENCE_SERVING_LABEL = "llm-d.ai/inferenceServing"
_LLMD_MODEL_LABEL = "llm-d.ai/model"
_BENCHFLOW_GUIDE_LABEL = "llm-d.ai/guide"
_BENCHFLOW_RELEASE_LABEL = "benchflow.io/release"
_BENCHFLOW_EPP_CONFIG_FILE = "benchflow-epp-config.yaml"
_STORAGE_OFFLOADING_VOLUME_NAME = "storage-offloading"
_STORAGE_OFFLOADING_SERVICE_FILE = "benchflow-storage-events-service.yaml"
_MODELSERVER_PODMONITOR_FILE = "benchflow-modelserver-podmonitor.yaml"
_MANAGED_HOSTPATH_RUNTIME_SERVICE_ACCOUNT = "benchflow-hostpath-runtime"
_MANAGED_HOSTPATH_RUNTIME_SCC = "benchflow-hostpath-runtime"
_TRACING_ENV_NAMES = {
    "OTEL_SERVICE_NAME",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_TRACES_EXPORTER",
    "OTEL_TRACES_SAMPLER",
    "OTEL_TRACES_SAMPLER_ARG",
    "OTEL_RESOURCE_ATTRIBUTES",
}


def _apply_vllm_tracing(
    container: dict[str, Any], plan: ResolvedRunPlan, *, role: str
) -> None:
    if not tracing_component_enabled(plan, role):
        return
    container["args"] = vllm_tracing_args(
        plan, [str(item) for item in (container.get("args") or [])]
    )

    env = [
        item
        for item in (container.get("env") or [])
        if str(item.get("name") or "") not in _TRACING_ENV_NAMES
    ]
    env.extend(
        {"name": name, "value": value}
        for name, value in tracing_environment(plan, role).items()
    )
    container["env"] = env


def _apply_pd_proxy_tracing(container: dict[str, Any], plan: ResolvedRunPlan) -> None:
    if not tracing_component_enabled(plan, "routing-proxy"):
        return
    container["args"] = routing_proxy_tracing_args(
        [str(item) for item in (container.get("args") or [])]
    )
    env = [
        item
        for item in (container.get("env") or [])
        if str(item.get("name") or "") not in _TRACING_ENV_NAMES
    ]
    env.extend(
        {"name": name, "value": value}
        for name, value in tracing_environment(plan, "routing-proxy").items()
    )
    container["env"] = env


def _patch_pd_tracing_sources(guide_dir: Path, plan: ResolvedRunPlan) -> None:
    """Patch upstream P/D components when the selected guide references them."""
    if not tracing_component_enabled(plan, "routing-proxy") and not nsys_enabled(plan):
        return
    for path in guide_dir.rglob("*.yaml"):
        if path.name not in {
            "patch-sidecar.yaml",
            "patch-prefill.yaml",
            "patch-decode.yaml",
        }:
            continue
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            continue
        pod_spec = manifest.get("spec", {}).get("template", {}).get("spec", {})
        changed = False
        for container in pod_spec.get("initContainers", []) or []:
            if str(container.get("name") or "") == "routing-proxy":
                _apply_pd_proxy_tracing(container, plan)
                changed = True
        role = "vllm-prefill" if "prefill" in path.name else "vllm-decode"
        for container in pod_spec.get("containers", []) or []:
            command = [str(item) for item in (container.get("command") or [])]
            if command[:2] == ["vllm", "serve"]:
                _apply_vllm_tracing(container, plan, role=role)
                instrument_nsys(container, pod_spec, plan)
                changed = True
        if changed:
            path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")


def _llmd_guide_layout(plan: ResolvedRunPlan) -> dict[str, str]:
    mode = str(plan.deployment.mode or "").strip()
    if mode == "precise-prefix-cache":
        return {
            "guide_dirname": "precise-prefix-cache-aware",
            "model_values_relpath": "ms-kv-events/values.yaml",
            "scheduler_values_relpath": "gaie-kv-events/values.yaml",
        }
    return {
        "guide_dirname": "inference-scheduling",
        "model_values_relpath": "ms-inference-scheduling/values.yaml",
        "scheduler_values_relpath": "gaie-inference-scheduling/values.yaml",
    }


def _llmd_recipe_layout_available(checkout_dir: Path) -> bool:
    return _llmd_recipe_scheduler_layout_available(
        checkout_dir
    ) or _llmd_recipe_router_layout_available(checkout_dir)


def _llmd_recipe_scheduler_layout_available(checkout_dir: Path) -> bool:
    return (
        checkout_dir / "guides" / "recipes" / "scheduler" / "base.values.yaml"
    ).exists()


def _llmd_recipe_router_layout_available(checkout_dir: Path) -> bool:
    return (
        checkout_dir / "guides" / "recipes" / "router" / "base.values.yaml"
    ).exists()


def _record_llmd_repo_head(
    plan: ResolvedRunPlan, kubectl_cmd: str, repo_head: str
) -> None:
    if str(plan.deployment.repo_ref or "").strip() != "main":
        return
    if not repo_head:
        return

    cluster_state = load_cluster_platform_state(kubectl_cmd, plan.deployment.namespace)
    setup_state = dict(cluster_state.get("setup_state") or {})
    if setup_state and setup_state.get("platform") not in {"llm-d", None}:
        return

    setup_state = {
        **setup_state,
        "platform": "llm-d",
        "repo_url": plan.deployment.repo_url,
        "repo_ref": plan.deployment.repo_ref,
        "repo_head": repo_head,
        "gateway": plan.deployment.gateway,
    }
    persist_cluster_platform_state(
        kubectl_cmd,
        plan.deployment.namespace,
        {
            "installed_key": str(cluster_state.get("installed_key") or "").strip()
            or setup_key_for_plan(plan),
            "setup_state": setup_state,
        },
    )


def _llmd_recipe_guide_name(plan: ResolvedRunPlan, *, router_chart: bool) -> str:
    mode = str(plan.deployment.mode or "").strip()
    if mode == "precise-prefix-cache":
        return (
            "precise-prefix-cache-routing"
            if router_chart
            else "precise-prefix-cache-aware"
        )
    return "optimized-baseline"


def _llmd_recipe_scheduler_values_path(
    checkout_dir: Path, plan: ResolvedRunPlan, *, router_chart: bool
) -> Path:
    guide_name = _llmd_recipe_guide_name(plan, router_chart=router_chart)
    subdir = "router" if router_chart else "scheduler"
    return checkout_dir / "guides" / guide_name / subdir / f"{guide_name}.values.yaml"


def _llmd_recipe_modelserver_overlay_dir(
    checkout_dir: Path, plan: ResolvedRunPlan, *, router_chart: bool
) -> Path:
    guide_name = _llmd_recipe_guide_name(plan, router_chart=router_chart)
    provider = (
        str(plan.deployment.options.get("infra_provider") or "base").strip().lower()
    )
    modelserver_root = checkout_dir / "guides" / guide_name / "modelserver"
    for backend_dir in _llmd_recipe_modelserver_backend_dirs(plan):
        if backend_dir.startswith(("gpu/", "cpu/")):
            backend_root = modelserver_root / backend_dir
            overlay_dir = backend_root / ("gke" if provider == "gke" else "base")
            if not overlay_dir.exists():
                overlay_dir = backend_root
        else:
            overlay_dir = modelserver_root / backend_dir
        if overlay_dir.exists():
            return overlay_dir
    return modelserver_root / _llmd_recipe_modelserver_backend_dirs(plan)[0]


def _llmd_recipe_render_dir(
    checkout_dir: Path, plan: ResolvedRunPlan, *, router_chart: bool
) -> Path | None:
    if not router_chart:
        return None
    if str(plan.deployment.mode or "").strip() != "precise-prefix-cache":
        return None
    render_dir = (
        checkout_dir
        / "guides"
        / _llmd_recipe_guide_name(plan, router_chart=router_chart)
        / "render"
    )
    # BenchFlow deploys a dedicated renderer only for the root-level render/
    # contract. Otherwise its vLLM recipe renders on model-server endpoints,
    # including guides whose defaults reference a separate tokenizer pool.
    required_files = ("deployment.yaml", "service.yaml", "kustomization.yaml")
    if all((render_dir / filename).is_file() for filename in required_files):
        return render_dir
    return None


def _llmd_recipe_render_service_name(release_name: str) -> str:
    return f"{release_name}-render"


def _llmd_router_chart_settings(
    checkout_dir: Path, gateway_mode: str
) -> tuple[str, str]:
    env_path = checkout_dir / "guides" / "env.sh"
    if not env_path.exists():
        raise CommandError(f"llm-d router environment file not found: {env_path}")

    values: dict[str, str] = {}
    assignment = re.compile(r"^export\s+(ROUTER_[A-Z_]+)=(.+?)\s*$")
    shell_default = re.compile(
        r"^\$\{(?P<name>[A-Z_][A-Z0-9_]*):-(?P<default>[^}]*)\}$"
    )
    for line in env_path.read_text(encoding="utf-8").splitlines():
        match = assignment.match(line.strip())
        if match is None:
            continue
        value = match.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        default_match = shell_default.fullmatch(value)
        if default_match is not None:
            value = os.environ.get(default_match.group("name")) or default_match.group(
                "default"
            )
        values[match.group(1)] = value

    chart_key = (
        "ROUTER_STANDALONE_CHART"
        if gateway_mode == "standalone"
        else "ROUTER_GATEWAY_CHART"
    )
    chart_ref = values.get(chart_key, "").strip()
    chart_version = values.get("ROUTER_CHART_VERSION", "").strip()
    if not chart_ref or not chart_version:
        raise CommandError(
            f"{env_path} must define {chart_key} and ROUTER_CHART_VERSION"
        )
    unresolved = [
        value for value in (chart_ref, chart_version) if "${" in value or "$(" in value
    ]
    if unresolved:
        raise CommandError(
            f"{env_path} contains unsupported shell expressions in router chart settings: "
            + ", ".join(unresolved)
        )
    return chart_ref, chart_version


def _llmd_recipe_gateway_dir(checkout_dir: Path) -> Path:
    return checkout_dir / "guides" / "recipes" / "gateway" / "istio"


def _llmd_recipe_scheduler_release_name(plan: ResolvedRunPlan) -> str:
    return f"gaie-{plan.deployment.release_name}"


def _llmd_recipe_scheduler_release_name_for(release_name: str) -> str:
    return f"gaie-{release_name}"


def _llmd_router_chart_label_key(gateway_mode: str) -> str:
    return (
        "llm-d-router-standalone"
        if gateway_mode == "standalone"
        else "llm-d-router-gateway"
    )


def _llmd_router_epp_selectors_for_release(
    namespace: str, release_name: str, gateway_mode: str, kubectl_cmd: str
) -> list[str]:
    """Return the actual EPP pod selector for a Helm-installed router.

    The router chart truncates generated resource names to satisfy Kubernetes'
    63-character name limit.  The Helm release name itself is not truncated, so
    find the owned Deployment by its Helm annotation and use its pod selector.
    Keep the deterministic selector as a fallback for older chart layouts and
    during the short interval before Helm has created the Deployment.
    """
    return list(
        resolve_llmd_epp_identity(
            namespace, release_name, gateway_mode, kubectl_cmd
        ).selectors
    )


def _llmd_router_httproute_gateway_override(release_name: str) -> str:
    """Return the v0.10 router chart value for this deployment's Gateway."""
    return f"httpRoute.inferenceGatewayName={_llmd_recipe_gateway_name(release_name)}"


def _llmd_recipe_standalone_envoy_configmap_name(plan: ResolvedRunPlan) -> str:
    return f"gaie-{plan.deployment.release_name}-envoy"


def _llmd_recipe_modelserver_backend_dirs(plan: ResolvedRunPlan) -> list[str]:
    if is_inference_sim_image(plan.deployment.runtime.image):
        return ["cpu/vllm"]
    accelerator = (
        str(
            plan.mlflow.tags.get("accelerator")
            or plan.deployment.options.get("accelerator")
            or ""
        )
        .strip()
        .upper()
    )
    if not accelerator:
        return ["gpu/vllm"]
    if "AMD" in accelerator or accelerator.startswith("MI"):
        return ["amd/vllm"]
    if "HPU" in accelerator or "GAUDI" in accelerator:
        return ["hpu/vllm"]
    if "XPU" in accelerator or "INTEL" in accelerator:
        return ["xpu/vllm"]
    if "CPU" in accelerator:
        return ["cpu/vllm"]
    if "TPU" in accelerator:
        if "V6" in accelerator:
            return ["tpu/v6/vllm", "tpu-v6/vllm"]
        return ["tpu/v7/vllm", "tpu-v7/vllm"]
    return ["gpu/vllm"]


def _llmd_uses_nvidia_gpu(plan: ResolvedRunPlan) -> bool:
    if is_inference_sim_image(plan.deployment.runtime.image):
        return False
    return any(
        backend.startswith("gpu/")
        for backend in _llmd_recipe_modelserver_backend_dirs(plan)
    )


def _llmd_model_label_value(plan: ResolvedRunPlan) -> str:
    # Kubernetes label values must be DNS-like and cannot contain the raw model
    # identifier when it includes characters such as "/".
    return sanitize_name(plan.model.resolved_name(), max_length=63)


def _llmd_inference_model_api_group(repo_ref: str) -> str:
    # Temporary compatibility fix: llm-d v0.4.x still uses the legacy x-k8s
    # API group, while newer refs route through the promoted
    # inference.networking.k8s.io group.
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?", repo_ref.strip())
    if match is None:
        return "inference.networking.k8s.io"
    version = tuple(int(part) for part in match.groups())
    if version <= (0, 4, 0):
        return "inference.networking.x-k8s.io"
    return "inference.networking.k8s.io"


def _release_exists(namespace: str, release_name: str) -> bool:
    helm_json = run_json_command(["helm", "list", "-n", namespace, "-o", "json"])
    expected = {f"ms-{release_name}", f"gaie-{release_name}"}
    return any(entry.get("name") in expected for entry in helm_json)


def _gaie_service_account_name(release_name: str) -> str:
    return f"gaie-{release_name}-epp"


def _gaie_rbac_name(release_name: str) -> str:
    suffix = hashlib.sha1(release_name.encode("utf-8")).hexdigest()[:10]
    return f"benchflow-gaie-epp-rbac-{suffix}"


def _epp_pprof_rbac_name(release_name: str) -> str:
    suffix = hashlib.sha1(release_name.encode("utf-8")).hexdigest()[:10]
    return f"benchflow-epp-pprof-{suffix}"


def _environment_name(plan: ResolvedRunPlan) -> str:
    gateway = plan.deployment.gateway
    if gateway in {"istio", "kgateway", "agentgateway", "gke", "standalone"}:
        return gateway
    return "default"


def _model_uri(plan: ResolvedRunPlan) -> str:
    storage = plan.deployment.model_storage
    return (
        f"pvc://{storage.pvc_name}/{model_storage_relative_path(storage, plan.model)}"
    )


def _model_mount_path(plan: ResolvedRunPlan) -> str:
    storage = plan.deployment.model_storage
    return f"{storage.mount_path.rstrip('/')}/{model_storage_relative_path(storage, plan.model)}"


def _cuda_visible_devices(tp: int) -> str:
    if tp <= 1:
        return "0"
    return ",".join(str(index) for index in range(tp))


def _port_from_values(values: dict[str, Any]) -> int:
    try:
        container = values["decode"]["containers"][0]
    except (KeyError, IndexError, TypeError):
        return 8000

    for probe_name in ("startupProbe", "readinessProbe", "livenessProbe"):
        try:
            return int(container[probe_name]["httpGet"]["port"])
        except (KeyError, TypeError, ValueError):
            continue

    try:
        for port_spec in container.get("ports", []):
            if port_spec.get("name") == "metrics":
                return int(port_spec["containerPort"])
    except (TypeError, ValueError, KeyError):
        pass

    try:
        return int(container["ports"][0]["containerPort"])
    except (KeyError, IndexError, TypeError, ValueError):
        return 8000


def _recipe_modelserver_podmonitor_manifest(
    plan: ResolvedRunPlan, guide_name: str
) -> dict[str, Any]:
    release_name = plan.deployment.release_name
    return {
        "apiVersion": "monitoring.coreos.com/v1",
        "kind": "PodMonitor",
        "metadata": {
            "name": "modelserver",
            "labels": {
                "app.kubernetes.io/name": "benchflow",
                "benchflow.io/platform": "llm-d",
                _BENCHFLOW_RELEASE_LABEL: release_name,
            },
        },
        "spec": {
            "selector": {
                "matchLabels": {
                    _BENCHFLOW_RELEASE_LABEL: release_name,
                    _BENCHFLOW_GUIDE_LABEL: guide_name,
                }
            },
            "podMetricsEndpoints": [
                {
                    "port": "modelserver",
                    "path": "/metrics",
                    "interval": "30s",
                }
            ],
        },
    }


def _recipe_epp_podmonitor_manifest(
    plan: ResolvedRunPlan, *, router_chart: bool
) -> dict[str, Any]:
    release_name = plan.deployment.release_name
    epp_name = f"{_llmd_recipe_scheduler_release_name(plan)}-epp"
    selector = (
        {
            "matchLabels": {
                _llmd_router_chart_label_key(
                    str(plan.deployment.gateway or "").strip()
                ): epp_name
            }
        }
        if router_chart
        else {"matchLabels": {"inferencepool": epp_name}}
    )
    return {
        "apiVersion": "monitoring.coreos.com/v1",
        "kind": "PodMonitor",
        "metadata": {
            "name": epp_name,
            "namespace": plan.deployment.namespace,
            "labels": {
                "app.kubernetes.io/name": "benchflow",
                "benchflow.io/platform": "llm-d",
                _BENCHFLOW_RELEASE_LABEL: release_name,
            },
        },
        "spec": {
            "selector": selector,
            "podMetricsEndpoints": [
                {
                    "port": "metrics",
                    "path": "/metrics",
                    "interval": "30s",
                }
            ],
        },
    }


def _apply_recipe_epp_podmonitor(
    plan: ResolvedRunPlan, kubectl_cmd: str, *, router_chart: bool
) -> None:
    if router_chart:
        return
    manifest = _recipe_epp_podmonitor_manifest(plan, router_chart=router_chart)
    step(f"Applying llm-d EPP PodMonitor {manifest['metadata']['name']}")
    run_command(
        [kubectl_cmd, "apply", "-f", "-"],
        input_text=yaml.safe_dump(manifest, sort_keys=False),
    )


def _ensure_storage_offloading_pvc(
    plan: ResolvedRunPlan, kubectl_cmd: str, config: dict[str, Any]
) -> None:
    if config["type"] != STORAGE_OFFLOADING_TYPE_PVC:
        return
    pvc_name = config["pvc_name"]
    step(f"Ensuring shared storage offloading PVC {pvc_name}")
    spec: dict[str, Any] = {
        "accessModes": [config["access_mode"]],
        "resources": {"requests": {"storage": config["size"]}},
    }
    if config["storage_class"]:
        spec["storageClassName"] = config["storage_class"]
    manifest = {
        "apiVersion": "v1",
        "kind": "PersistentVolumeClaim",
        "metadata": {
            "name": pvc_name,
            "namespace": plan.deployment.namespace,
            "labels": {
                "app.kubernetes.io/name": "benchflow",
                "benchflow.io/purpose": "llm-d-storage-offloading",
            },
        },
        "spec": spec,
    }
    run_command(
        [kubectl_cmd, "apply", "-f", "-"],
        input_text=yaml.safe_dump(manifest, sort_keys=False),
    )


def _ensure_container(values: dict[str, Any]) -> dict[str, Any]:
    decode = values.setdefault("decode", {})
    containers = decode.setdefault("containers", [])
    if not containers:
        containers.append({"name": "vllm"})
    return containers[0]


def _apply_runtime_resources(
    container: dict[str, Any],
    plan: ResolvedRunPlan,
    *,
    include_nvidia_gpu: bool = False,
) -> None:
    runtime_resources = plan.deployment.runtime.resources
    if (
        not runtime_resources.requests
        and not runtime_resources.limits
        and not runtime_resources.remove_requests
        and not runtime_resources.remove_limits
        and not include_nvidia_gpu
    ):
        return

    resources = container.setdefault("resources", {})
    requests = resources.setdefault("requests", {})
    limits = resources.setdefault("limits", {})
    for key in runtime_resources.remove_requests:
        requests.pop(key, None)
    for key in runtime_resources.remove_limits:
        limits.pop(key, None)
    if not requests:
        resources.pop("requests", None)
    if not limits:
        resources.pop("limits", None)
    if runtime_resources.requests:
        resources.setdefault("requests", {}).update(runtime_resources.requests)
    if runtime_resources.limits:
        resources.setdefault("limits", {}).update(runtime_resources.limits)
    if include_nvidia_gpu:
        gpu_count = str(
            plan.deployment.runtime.tensor_parallelism
            * plan.deployment.runtime.pipeline_parallelism
        )
        resources.setdefault("requests", {})["nvidia.com/gpu"] = gpu_count
        resources.setdefault("limits", {})["nvidia.com/gpu"] = gpu_count


def _apply_runtime_pvc_manifests(plan: ResolvedRunPlan, kubectl_cmd: str) -> None:
    for manifest in render_runtime_pvc_manifests(plan):
        name = str(manifest.get("metadata", {}).get("name") or "").strip()
        step(f"Ensuring runtime PVC {name} in namespace {plan.deployment.namespace}")
        run_command(
            [kubectl_cmd, "apply", "-f", "-"],
            input_text=yaml.safe_dump(manifest, sort_keys=False),
        )


def _upsert_named_item(items: list[Any], item: dict[str, Any]) -> None:
    name = str(item.get("name") or "").strip()
    for index, existing in enumerate(items):
        if not isinstance(existing, dict):
            continue
        if str(existing.get("name") or "").strip() == name:
            items[index] = item
            return
    items.append(item)


def _host_path_volume(host_path: Any) -> dict[str, Any]:
    host_path_spec: dict[str, Any] = {"path": host_path.host_path}
    if host_path.type:
        host_path_spec["type"] = host_path.type
    return {"name": host_path.name, "hostPath": host_path_spec}


def _pvc_volume(pvc_mount: Any) -> dict[str, Any]:
    return {
        "name": pvc_mount.name,
        "persistentVolumeClaim": {"claimName": pvc_mount.claim_name},
    }


def _openshift_range_start(raw: str) -> int | None:
    value = str(raw or "").strip().split("/", 1)[0]
    if not value:
        return None
    try:
        resolved = int(value)
    except ValueError:
        return None
    return resolved if resolved >= 0 else None


@lru_cache(maxsize=32)
def _openshift_namespace_annotations(namespace: str) -> dict[str, str]:
    kubectl_cmd = require_any_command("oc", "kubectl")
    payload = run_json_command(
        [kubectl_cmd, "get", "namespace", namespace, "-o", "json"]
    )
    annotations = payload.get("metadata", {}).get("annotations") or {}
    if not isinstance(annotations, dict):
        return {}
    return {
        str(key): str(value)
        for key, value in annotations.items()
        if isinstance(key, str) and value is not None
    }


def _openshift_runtime_security_context(plan: ResolvedRunPlan) -> dict[str, Any]:
    annotations = _openshift_namespace_annotations(plan.deployment.namespace)
    if not annotations:
        return {}

    security_context: dict[str, Any] = {}
    uid_range_start = _openshift_range_start(
        annotations.get("openshift.io/sa.scc.uid-range", "")
    )
    if uid_range_start is not None:
        security_context["runAsNonRoot"] = True
        security_context["runAsUser"] = uid_range_start

    supplemental_group_start = _openshift_range_start(
        annotations.get("openshift.io/sa.scc.supplemental-groups", "")
    )
    if supplemental_group_start is not None:
        security_context["fsGroup"] = supplemental_group_start

    mcs_level = str(annotations.get("openshift.io/sa.scc.mcs", "") or "").strip()
    if mcs_level:
        security_context["seLinuxOptions"] = {"level": mcs_level}

    return security_context


def _is_openshift_namespace(plan: ResolvedRunPlan) -> bool:
    annotations = _openshift_namespace_annotations(plan.deployment.namespace)
    return any(key.startswith("openshift.io/sa.scc.") for key in annotations)


def _uses_managed_hostpath_runtime(plan: ResolvedRunPlan) -> bool:
    return bool(plan.deployment.runtime.host_paths) and _is_openshift_namespace(plan)


def _validate_managed_hostpath_runtime(plan: ResolvedRunPlan, kubectl_cmd: str) -> None:
    if not _uses_managed_hostpath_runtime(plan):
        return

    annotations = _openshift_namespace_annotations(plan.deployment.namespace)
    required_annotations = (
        "openshift.io/sa.scc.uid-range",
        "openshift.io/sa.scc.supplemental-groups",
        "openshift.io/sa.scc.mcs",
    )
    missing_annotations = [
        key
        for key in required_annotations
        if not str(annotations.get(key) or "").strip()
    ]
    if missing_annotations:
        raise CommandError(
            "OpenShift namespace is missing required SCC annotations for managed "
            f"llm-d hostPath runtime: {', '.join(missing_annotations)}"
        )

    namespace = plan.deployment.namespace
    required_resources = (
        (
            [
                "get",
                "serviceaccount",
                _MANAGED_HOSTPATH_RUNTIME_SERVICE_ACCOUNT,
                "-n",
                namespace,
            ],
            f"serviceaccount/{_MANAGED_HOSTPATH_RUNTIME_SERVICE_ACCOUNT}",
        ),
        (
            ["get", "scc", _MANAGED_HOSTPATH_RUNTIME_SCC],
            f"scc/{_MANAGED_HOSTPATH_RUNTIME_SCC}",
        ),
        (
            ["get", "clusterrole", _MANAGED_HOSTPATH_RUNTIME_SCC],
            f"clusterrole/{_MANAGED_HOSTPATH_RUNTIME_SCC}",
        ),
        (
            [
                "get",
                "rolebinding",
                f"{_MANAGED_HOSTPATH_RUNTIME_SERVICE_ACCOUNT}-scc",
                "-n",
                namespace,
            ],
            f"rolebinding/{_MANAGED_HOSTPATH_RUNTIME_SERVICE_ACCOUNT}-scc",
        ),
    )
    for args, resource in required_resources:
        result = run_command([kubectl_cmd, *args], capture_output=True, check=False)
        if result.returncode != 0:
            raise CommandError(
                f"managed llm-d hostPath runtime requires {resource}; rerun "
                "`bflow bootstrap` for this cluster"
            )

    binding = run_json_command(
        [
            kubectl_cmd,
            "get",
            "rolebinding",
            f"{_MANAGED_HOSTPATH_RUNTIME_SERVICE_ACCOUNT}-scc",
            "-n",
            namespace,
            "-o",
            "json",
        ]
    )
    role_ref = binding.get("roleRef") or {}
    subjects = binding.get("subjects") or []
    expected_role = _MANAGED_HOSTPATH_RUNTIME_SCC
    has_expected_subject = any(
        isinstance(subject, dict)
        and subject.get("kind") == "ServiceAccount"
        and subject.get("name") == _MANAGED_HOSTPATH_RUNTIME_SERVICE_ACCOUNT
        and subject.get("namespace") == namespace
        for subject in subjects
    )
    if str(role_ref.get("name") or "") != expected_role or not has_expected_subject:
        raise CommandError(
            "managed llm-d hostPath runtime RoleBinding is invalid; rerun "
            "`bflow bootstrap` for this cluster"
        )


def _apply_runtime_pod_customizations(
    container: dict[str, Any], pod_spec: dict[str, Any], plan: ResolvedRunPlan
) -> None:
    runtime = plan.deployment.runtime
    volume_mounts = container.setdefault("volumeMounts", [])
    if not isinstance(volume_mounts, list):
        volume_mounts = []
        container["volumeMounts"] = volume_mounts
    volumes = pod_spec.setdefault("volumes", [])
    if not isinstance(volumes, list):
        volumes = []
        pod_spec["volumes"] = volumes

    managed_hostpath = _uses_managed_hostpath_runtime(plan)
    if managed_hostpath:
        pod_spec["serviceAccountName"] = _MANAGED_HOSTPATH_RUNTIME_SERVICE_ACCOUNT
        # The service account selects the SCC at admission time only. Neither vLLM
        # nor the runtime mount needs in-cluster API credentials.
        pod_spec["automountServiceAccountToken"] = False
    elif runtime.service_account_name:
        pod_spec["serviceAccountName"] = runtime.service_account_name
    security_context = dict(pod_spec.get("securityContext") or {})
    if managed_hostpath:
        for key, value in _openshift_runtime_security_context(plan).items():
            if key == "seLinuxOptions":
                se_linux_options = dict(security_context.get(key) or {})
                se_linux_options.setdefault("level", value["level"])
                security_context[key] = se_linux_options
                continue
            security_context.setdefault(key, value)
    if security_context:
        pod_spec["securityContext"] = security_context
    if runtime.image_pull_secrets:
        pod_spec["imagePullSecrets"] = list(runtime.image_pull_secrets)

    if runtime.shared_memory_size:
        _upsert_named_item(
            volume_mounts,
            {"name": "dshm", "mountPath": "/dev/shm"},
        )
        _upsert_named_item(
            volumes,
            {
                "name": "dshm",
                "emptyDir": {
                    "medium": "Memory",
                    "sizeLimit": runtime.shared_memory_size,
                },
            },
        )

    for host_path in runtime.host_paths:
        _upsert_named_item(
            volume_mounts,
            {
                "name": host_path.name,
                "mountPath": host_path.mount_path,
                "readOnly": host_path.read_only,
            },
        )
        _upsert_named_item(volumes, _host_path_volume(host_path))

    for pvc_mount in runtime.pvc_mounts:
        _upsert_named_item(
            volume_mounts,
            {
                "name": pvc_mount.name,
                "mountPath": pvc_mount.mount_path,
                "readOnly": pvc_mount.read_only,
            },
        )
        _upsert_named_item(volumes, _pvc_volume(pvc_mount))

    instrument_nsys(container, pod_spec, plan)


def _release_match_labels(release_name: str) -> dict[str, str]:
    return {
        _LLMD_INFERENCE_SERVING_LABEL: "true",
        _LLMD_MODEL_LABEL: release_name,
    }


def _recipe_release_match_labels(release_name: str) -> dict[str, str]:
    return {_BENCHFLOW_RELEASE_LABEL: release_name}


def _append_kustomize_resource(kustomization: dict[str, Any], resource: str) -> None:
    resources = kustomization.get("resources")
    if resources is None:
        resources = []
        kustomization["resources"] = resources
    if not isinstance(resources, list):
        raise CommandError(
            "expected llm-d modelserver kustomization resources to be a list"
        )
    if resource not in resources:
        resources.append(resource)


def _llmd_inference_pool_backend_group(repo_ref: str) -> str:
    # Temporary compatibility fix: llm-d v0.4.x inference-scheduling still
    # references the legacy x-k8s InferencePool API group, while newer refs such
    # as v0.6.0 route to the promoted inference.networking.k8s.io group.
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?", repo_ref.strip())
    if match is None:
        return "inference.networking.k8s.io"
    version = tuple(int(part) for part in match.groups())
    if version <= (0, 4, 0):
        return "inference.networking.x-k8s.io"
    return "inference.networking.k8s.io"


def _split_image_reference(image: str) -> tuple[str, str, str]:
    trimmed = image.strip()
    if not trimmed:
        raise CommandError("scheduler image override is empty")
    if "@" in trimmed:
        raise CommandError(
            "scheduler image override must use a tag, not a digest, because the "
            "llm-d guide expects separate hub/name/tag values"
        )
    last_slash = trimmed.rfind("/")
    last_colon = trimmed.rfind(":")
    if last_colon <= last_slash:
        raise CommandError(
            "scheduler image override must be a fully qualified image reference "
            "in the form <registry>/<path>/<name>:<tag>"
        )
    name_part = trimmed[:last_colon]
    tag = trimmed[last_colon + 1 :]
    hub, _, name = name_part.rpartition("/")
    if not hub or not name or not tag:
        raise CommandError(
            "scheduler image override must be a fully qualified image reference "
            "in the form <registry>/<path>/<name>:<tag>"
        )
    return hub, name, tag


def _image_reference_components(image: str) -> dict[str, str]:
    trimmed = image.strip()
    hub, name, tag = _split_image_reference(trimmed)
    name_part = trimmed.rsplit(":", 1)[0]
    registry, separator, repository = name_part.partition("/")
    if not separator:
        raise CommandError(
            "scheduler image override must be a fully qualified image reference "
            "in the form <registry>/<path>/<name>:<tag>"
        )
    if not registry or not repository or not tag:
        raise CommandError(
            "scheduler image override must be a fully qualified image reference "
            "in the form <registry>/<path>/<name>:<tag>"
        )
    return {
        "hub": hub,
        "name": name,
        "tag": tag,
        "registry": registry,
        "repository": repository,
    }


def _version_tuple(value: str) -> tuple[int, int, int] | None:
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?", value.strip())
    if match is None:
        return None
    return tuple(int(part) for part in match.groups())


def _validate_recipe_scheduler_image_compatibility(
    plan: ResolvedRunPlan, *, router_chart: bool
) -> None:
    if router_chart:
        return
    if plan.deployment.mode != "precise-prefix-cache":
        return
    if not plan.deployment.scheduler_image:
        return

    components = _image_reference_components(plan.deployment.scheduler_image)
    image_version = _version_tuple(components["tag"])
    if image_version is None or image_version < (0, 9, 0):
        return

    raise CommandError(
        "llm-d precise-prefix-cache with the legacy "
        "precise-prefix-cache-aware guide is not compatible with EPP image "
        f"{plan.deployment.scheduler_image}. The legacy guide renders the old "
        "UDS tokenizer plugin config, while EPP v0.9.0+ expects the newer "
        "router-chart config. Use an llm-d ref with guides/recipes/router for "
        "v0.9.0+, or remove the scheduler image override and use the EPP image "
        "from the v0.7.0 guide."
    )


def _patch_values(plan: ResolvedRunPlan, values_file: Path) -> dict[str, Any]:
    values = yaml.safe_load(values_file.read_text(encoding="utf-8")) or {}
    container = _ensure_container(values)
    decode = values.setdefault("decode", {})
    model_artifacts = values.setdefault("modelArtifacts", {})
    storage = plan.deployment.model_storage
    runtime = plan.deployment.runtime
    port = _port_from_values(values)

    model_artifacts["name"] = plan.model.name
    model_artifacts["uri"] = _model_uri(plan)
    model_artifacts["authSecretName"] = "huggingface-token"
    labels = model_artifacts.setdefault("labels", {})
    if not isinstance(labels, dict):
        labels = {}
        model_artifacts["labels"] = labels
    labels.update(_release_match_labels(plan.deployment.release_name))

    decode["replicas"] = runtime.replicas
    decode.setdefault("parallelism", {})
    decode["parallelism"]["tensor"] = runtime.tensor_parallelism
    node_selector = runtime_node_selector(plan)
    if node_selector:
        decode["nodeSelector"] = node_selector
    if runtime.affinity:
        decode["affinity"] = dict(runtime.affinity)
    topology_spread_constraints = runtime_topology_spread_constraints(plan)
    if topology_spread_constraints:
        decode["topologySpreadConstraints"] = topology_spread_constraints
    if runtime.tolerations:
        decode["tolerations"] = list(runtime.tolerations)

    env = container.setdefault("env", [])
    managed_env_names = {"CUDA_VISIBLE_DEVICES", *runtime.env.keys()}
    env = [entry for entry in env if entry.get("name") not in managed_env_names]
    env.append(
        {
            "name": "CUDA_VISIBLE_DEVICES",
            "value": _cuda_visible_devices(runtime.tensor_parallelism),
        }
    )
    for key, value in sorted(runtime.env.items()):
        env.append({"name": key, "value": value})
    container["env"] = env

    if runtime.image:
        container["image"] = runtime.image
    _apply_runtime_resources(
        container,
        plan,
        include_nvidia_gpu=_llmd_uses_nvidia_gpu(plan),
    )
    if plan.deployment.mode == "precise-prefix-cache":
        existing_args = list(container.get("args") or [])
        kv_events_config: dict[str, Any] | None = None
        preserved_args: list[str] = []
        index = 0
        while index < len(existing_args):
            item = str(existing_args[index])
            if item == "--kv-events-config" and index + 1 < len(existing_args):
                try:
                    kv_events_config = json.loads(str(existing_args[index + 1]))
                except json.JSONDecodeError:
                    kv_events_config = None
                index += 2
                continue
            preserved_args.append(item)
            index += 1

        if kv_events_config is None:
            kv_events_config = {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": (
                    "tcp://gaie-$(GAIE_RELEASE_NAME_POSTFIX)-epp."
                    "$(NAMESPACE).svc.cluster.local:5557"
                ),
                "topic": f"kv@$(POD_IP):{port}@{plan.model.name}",
            }
        else:
            kv_events_config["endpoint"] = (
                "tcp://gaie-$(GAIE_RELEASE_NAME_POSTFIX)-epp."
                "$(NAMESPACE).svc.cluster.local:5557"
            )
            kv_events_config["topic"] = f"kv@$(POD_IP):{port}@{plan.model.name}"

        args = [
            _model_mount_path(plan),
            "--port",
            str(port),
            "--tensor-parallel-size",
            str(runtime.tensor_parallelism),
            "--served-model-name",
            plan.model.name,
            *preserved_args,
            "--kv-events-config",
            json.dumps(kv_events_config, separators=(",", ":")),
            *runtime.vllm_args,
        ]
        container["modelCommand"] = "custom"
        container["command"] = ["vllm", "serve"]
        container["args"] = args
    else:
        container["modelCommand"] = "custom"
        container["command"] = ["vllm", "serve"]

        args = [
            _model_mount_path(plan),
            "--port",
            str(port),
            "--tensor-parallel-size",
            str(runtime.tensor_parallelism),
            "--served-model-name",
            plan.model.name,
            *runtime.vllm_args,
        ]
        container["args"] = args

    container.setdefault("volumeMounts", [])
    for volume_mount in container["volumeMounts"]:
        if volume_mount.get("name") == "models-storage":
            volume_mount["mountPath"] = storage.mount_path
            volume_mount["readOnly"] = True
    pod_spec = decode.setdefault("template", {}).setdefault("spec", {})
    _apply_runtime_pod_customizations(container, pod_spec, plan)
    _apply_vllm_tracing(container, plan, role="vllm-decode")

    values_file.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
    return values


def _llmd_custom_epp_config_context(plan: ResolvedRunPlan) -> dict[str, Any]:
    runtime = plan.deployment.runtime
    storage_offloading = _storage_offloading_config(plan) or {}
    return {
        "release_name": plan.deployment.release_name,
        "namespace": plan.deployment.namespace,
        "mode": plan.deployment.mode,
        "repo_ref": plan.deployment.repo_ref,
        "gateway": plan.deployment.gateway,
        "scheduler_image": plan.deployment.scheduler_image,
        "model_name": plan.model.name,
        "model_uri": _model_uri(plan),
        "model_mount_path": _model_mount_path(plan),
        "replicas": runtime.replicas,
        "tensor_parallelism": runtime.tensor_parallelism,
        "runtime_image": runtime.image,
        "runtime_env": runtime.env,
        "runtime_vllm_args": runtime.vllm_args,
        "runtime_node_selector": runtime_node_selector(plan),
        "runtime_affinity": runtime.affinity,
        "runtime_topology_spread_constraints": runtime_topology_spread_constraints(
            plan
        ),
        "runtime_tolerations": runtime.tolerations,
        "runtime_image_pull_secrets": runtime.image_pull_secrets,
        "runtime_resources": runtime.resources,
        "storage_offloading": storage_offloading,
    }


def _render_llmd_custom_epp_config(plan: ResolvedRunPlan) -> str:
    raw_config = plan.deployment.options.get("epp_config")
    if raw_config is None or str(raw_config).strip() == "":
        return ""
    if not isinstance(raw_config, str):
        raise CommandError(
            "deployment profile options.epp_config must be a YAML string"
        )

    rendered = render_jinja_text(
        raw_config, _llmd_custom_epp_config_context(plan)
    ).strip()
    try:
        parsed = yaml.safe_load(rendered)
    except yaml.YAMLError as exc:
        raise CommandError(
            "deployment profile options.epp_config must render valid YAML"
        ) from exc
    if not isinstance(parsed, dict):
        raise CommandError(
            "deployment profile options.epp_config must render to a YAML mapping"
        )
    if parsed.get("kind") != "EndpointPickerConfig":
        raise CommandError(
            "deployment profile options.epp_config must render an EndpointPickerConfig"
        )
    return rendered + "\n"


def _llmd_epp_verbosity(plan: ResolvedRunPlan) -> int | None:
    raw_value = plan.deployment.options.get("epp_verbosity")
    if raw_value is None or str(raw_value).strip() == "":
        return None
    if isinstance(raw_value, bool):
        raise CommandError(
            "deployment profile options.epp_verbosity must be an integer"
        )
    try:
        verbosity = int(str(raw_value).strip())
    except ValueError as exc:
        raise CommandError(
            "deployment profile options.epp_verbosity must be an integer"
        ) from exc
    if verbosity < 0:
        raise CommandError(
            "deployment profile options.epp_verbosity must be greater than or "
            "equal to 0"
        )
    return verbosity


def _llmd_epp_allow_experimental_plugins(plan: ResolvedRunPlan) -> bool:
    raw_value = plan.deployment.options.get("epp_allow_experimental_plugins")
    if raw_value is None:
        return False
    if not isinstance(raw_value, bool):
        raise CommandError(
            "deployment profile options.epp_allow_experimental_plugins must be a "
            "boolean"
        )
    return raw_value


def _patch_scheduler_values(
    plan: ResolvedRunPlan,
    values_file: Path,
    *,
    recipe_layout: bool,
    router_chart: bool = False,
    render_service_name: str | None = None,
) -> None:
    values = yaml.safe_load(values_file.read_text(encoding="utf-8")) or {}
    if router_chart:
        router = values.setdefault("router", {})
        epp = router.setdefault("epp", {})
        node = epp_node_name(plan)
        if node:
            required = (
                epp.setdefault("affinity", {})
                .setdefault("nodeAffinity", {})
                .setdefault("requiredDuringSchedulingIgnoredDuringExecution", {})
            )
            terms = required.setdefault("nodeSelectorTerms", [{}])
            for term in terms:
                term.setdefault("matchExpressions", []).append(
                    {
                        "key": "kubernetes.io/hostname",
                        "operator": "In",
                        "values": [node],
                    }
                )
        flags = epp.get("flags")
        if not isinstance(flags, dict):
            flags = {}
            epp["flags"] = flags
        # Current router releases enable pprof by default. Make exposure and
        # capture explicitly profile-owned for BenchFlow deployments.
        flags["enable-pprof"] = plan.metrics.epp_pprof is not None
        model_servers = router.setdefault("modelServers", {})
        match_labels = model_servers.setdefault("matchLabels", {})
        if not isinstance(match_labels, dict):
            match_labels = {}
            model_servers["matchLabels"] = match_labels
        match_labels.update(_recipe_release_match_labels(plan.deployment.release_name))

        epp_verbosity = _llmd_epp_verbosity(plan)
        if epp_verbosity is not None:
            flags = epp.get("flags")
            if not isinstance(flags, dict):
                flags = {}
                epp["flags"] = flags
            flags["v"] = epp_verbosity

        if _llmd_epp_allow_experimental_plugins(plan):
            flags = epp.get("flags")
            if not isinstance(flags, dict):
                flags = {}
                epp["flags"] = flags
            flags["allow-experimental-plugins"] = True

        tracing = router.setdefault("tracing", {})
        tracing["enabled"] = tracing_enabled(plan)
        if tracing_enabled(plan):
            tracing["otelExporterEndpoint"] = otlp_endpoint(plan)
            sampling = tracing.setdefault("sampling", {})
            sampling["sampler"] = "parentbased_traceidratio"
            sampling["samplerArg"] = str(tracing_spec(plan).sample_ratio)
            epp_env = [
                item
                for item in (epp.get("env") or [])
                if str(item.get("name") or "")
                not in {"OTEL_SERVICE_NAME", "OTEL_RESOURCE_ATTRIBUTES"}
            ]
            trace_env = tracing_environment(plan, "epp")
            epp_env.extend(
                [
                    {
                        "name": "OTEL_SERVICE_NAME",
                        "value": tracing_service_name(plan, "epp"),
                    },
                    {
                        "name": "OTEL_RESOURCE_ATTRIBUTES",
                        "value": trace_env["OTEL_RESOURCE_ATTRIBUTES"],
                    },
                ]
            )
            epp["env"] = epp_env

        custom_epp_config = _render_llmd_custom_epp_config(plan)
        if custom_epp_config:
            epp["pluginsConfigFile"] = _BENCHFLOW_EPP_CONFIG_FILE
            plugins_custom_config = epp.setdefault("pluginsCustomConfig", {})
            if not isinstance(plugins_custom_config, dict):
                plugins_custom_config = {}
                epp["pluginsCustomConfig"] = plugins_custom_config
            plugins_custom_config[_BENCHFLOW_EPP_CONFIG_FILE] = custom_epp_config
        elif plan.deployment.mode == "precise-prefix-cache":
            tokenizer = router.setdefault("tokenizer", {})
            tokenizer["modelName"] = plan.model.name
            plugins_config_name = str(epp.get("pluginsConfigFile") or "").strip()
            plugins_custom_config = epp.setdefault("pluginsCustomConfig", {})
            raw_plugins_config = str(
                plugins_custom_config.get(plugins_config_name) or ""
            )
            if raw_plugins_config:
                plugins_payload = yaml.safe_load(raw_plugins_config) or {}
                for plugin in plugins_payload.get("plugins", []) or []:
                    if str(plugin.get("type") or "") != "token-producer":
                        continue
                    parameters = plugin.setdefault("parameters", {})
                    parameters["modelName"] = plan.model.name
                    vllm = parameters.setdefault("vllm", {})
                    if not isinstance(vllm, dict):
                        vllm = {}
                        parameters["vllm"] = vllm
                    if render_service_name:
                        vllm.pop("endpointDiscovery", None)
                        vllm["url"] = f"http://{render_service_name}:8000"
                    else:
                        # The guide may default to a tokenizer pool that
                        # BenchFlow does not deploy. Render on the Ready pool
                        # members instead; their args retain --enable-scale-out.
                        vllm.pop("url", None)
                        vllm.setdefault("endpointDiscovery", {"attemptTimeout": "2s"})
                plugins_custom_config[plugins_config_name] = yaml.safe_dump(
                    plugins_payload, sort_keys=False
                )

        for env_entry in epp.get("env", []) or []:
            if str(env_entry.get("name") or "") != "HF_TOKEN":
                continue
            value_from = env_entry.get("valueFrom")
            if not isinstance(value_from, dict):
                continue
            secret_ref = value_from.get("secretKeyRef")
            if not isinstance(secret_ref, dict):
                continue
            secret_ref["name"] = "huggingface-token"
        _rewrite_huggingface_secret_refs(values)

        if plan.deployment.scheduler_image:
            image = epp.setdefault("image", {})
            components = _image_reference_components(plan.deployment.scheduler_image)
            image.update(
                {
                    "registry": components["registry"],
                    "repository": components["repository"],
                    "tag": components["tag"],
                }
            )
        values_file.write_text(
            yaml.safe_dump(values, sort_keys=False), encoding="utf-8"
        )
        return

    if epp_node_name(plan) or diagnostics_enabled(plan):
        raise CommandError(
            "EPP placement and request diagnostics require the llm-d router-chart recipe"
        )
    inference_extension = values.setdefault("inferenceExtension", {})
    if plan.metrics.epp_pprof is not None:
        flags = inference_extension.get("flags")
        if not isinstance(flags, dict):
            flags = {}
            inference_extension["flags"] = flags
        flags["enable-pprof"] = True
    monitoring = inference_extension.setdefault("monitoring", {})
    secret_name = f"{plan.deployment.release_name}-gateway-sa-metrics-reader-secret"

    # Older guide values used monitoring.secret.name, while the v1.2
    # inferencepool chart reads monitoring.prometheus.auth.secretName.
    secret = monitoring.setdefault("secret", {})
    secret["name"] = secret_name
    prometheus = monitoring.setdefault("prometheus", {})
    auth = prometheus.setdefault("auth", {})
    auth["secretName"] = secret_name
    for env_entry in inference_extension.get("env", []) or []:
        if str(env_entry.get("name") or "") == "HF_TOKEN" and isinstance(
            env_entry.get("valueFrom"), dict
        ):
            secret_ref = (env_entry.get("valueFrom", {}) or {}).get(
                "secretKeyRef", {}
            ) or {}
            secret_ref["name"] = "huggingface-token"
            env_entry["valueFrom"]["secretKeyRef"] = secret_ref
    _rewrite_huggingface_secret_refs(values)
    inference_pool = values.setdefault("inferencePool", {})
    model_servers = inference_pool.setdefault("modelServers", {})
    match_labels = model_servers.setdefault("matchLabels", {})
    if not isinstance(match_labels, dict):
        match_labels = {}
        model_servers["matchLabels"] = match_labels
    if recipe_layout:
        match_labels.update(_recipe_release_match_labels(plan.deployment.release_name))
    else:
        match_labels.update(_release_match_labels(plan.deployment.release_name))

    epp_verbosity = _llmd_epp_verbosity(plan)
    if epp_verbosity is not None:
        flags = inference_extension.get("flags")
        if not isinstance(flags, dict):
            flags = {}
            inference_extension["flags"] = flags
        flags["v"] = epp_verbosity

    custom_epp_config = _render_llmd_custom_epp_config(plan)
    if custom_epp_config:
        inference_extension["pluginsConfigFile"] = _BENCHFLOW_EPP_CONFIG_FILE
        plugins_custom_config = inference_extension.setdefault(
            "pluginsCustomConfig", {}
        )
        if not isinstance(plugins_custom_config, dict):
            plugins_custom_config = {}
            inference_extension["pluginsCustomConfig"] = plugins_custom_config
        plugins_custom_config[_BENCHFLOW_EPP_CONFIG_FILE] = custom_epp_config
    elif plan.deployment.mode == "precise-prefix-cache":
        plugins_config_name = str(
            inference_extension.get("pluginsConfigFile") or ""
        ).strip()
        plugins_custom_config = inference_extension.setdefault(
            "pluginsCustomConfig", {}
        )
        raw_plugins_config = str(plugins_custom_config.get(plugins_config_name) or "")
        if raw_plugins_config:
            plugins_payload = yaml.safe_load(raw_plugins_config) or {}
            for plugin in plugins_payload.get("plugins", []) or []:
                if str(plugin.get("type") or "") == "tokenizer":
                    parameters = plugin.setdefault("parameters", {})
                    parameters["modelName"] = plan.model.name
                if str(plugin.get("type") or "") == "precise-prefix-cache-scorer":
                    parameters = plugin.setdefault("parameters", {})
                    indexer_config = parameters.setdefault("indexerConfig", {})
                    tokenizers_pool = indexer_config.setdefault(
                        "tokenizersPoolConfig", {}
                    )
                    tokenizers_pool["modelName"] = plan.model.name
            plugins_custom_config[plugins_config_name] = yaml.safe_dump(
                plugins_payload, sort_keys=False
            )

    if plan.deployment.scheduler_image:
        image = inference_extension.setdefault("image", {})
        components = _image_reference_components(plan.deployment.scheduler_image)
        image.update(
            {
                "hub": components["hub"],
                "name": components["name"],
                "tag": components["tag"],
                "registry": components["registry"],
                "repository": components["repository"],
            }
        )
    values_file.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")


def _recipe_modelserver_container(values: dict[str, Any]) -> dict[str, Any]:
    spec = values.setdefault("spec", {})
    template = spec.setdefault("template", {})
    pod_spec = template.setdefault("spec", {})
    containers = pod_spec.setdefault("containers", [])
    if not containers:
        containers.append({"name": "modelserver"})
    return containers[0]


def _vllm_arg_tokens(args: list[Any], flag: str) -> list[str]:
    """Return one upstream vLLM option while preserving its original form."""
    for index, raw_item in enumerate(args):
        item = str(raw_item)
        if item == flag:
            if index + 1 < len(args) and not str(args[index + 1]).startswith("--"):
                return [item, str(args[index + 1])]
            return [item]
        if item.startswith(f"{flag}="):
            return [item]
    return []


def _vllm_json_arg(args: list[Any], flag: str) -> dict[str, Any] | None:
    tokens = _vllm_arg_tokens(args, flag)
    if len(tokens) == 2:
        raw_value = tokens[1]
    elif len(tokens) == 1 and tokens[0].startswith(f"{flag}="):
        raw_value = tokens[0].split("=", 1)[1]
    else:
        return None
    try:
        value = json.loads(raw_value)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _ensure_container_port(container: dict[str, Any], name: str, port: int) -> None:
    ports = container.setdefault("ports", [])
    for port_spec in ports:
        if str(port_spec.get("name") or "") == name:
            port_spec["containerPort"] = port
            port_spec["protocol"] = "TCP"
            return
    ports.append({"name": name, "containerPort": port, "protocol": "TCP"})


def _patch_inference_sim_modelserver(
    container: dict[str, Any], pod_spec: dict[str, Any], plan: ResolvedRunPlan
) -> None:
    """Replace vLLM-specific overlay settings with the compatible simulator."""
    runtime = plan.deployment.runtime
    container["command"] = []
    container["args"] = [
        "--model",
        plan.model.name,
        "--served-model-name",
        plan.model.name,
        "--port",
        "8000",
        *runtime.vllm_args,
    ]
    container["env"] = [
        {
            "name": "POD_NAME",
            "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}},
        },
        {
            "name": "POD_NAMESPACE",
            "valueFrom": {"fieldRef": {"fieldPath": "metadata.namespace"}},
        },
        {
            "name": "POD_IP",
            "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}},
        },
        *(
            {"name": name, "value": value}
            for name, value in sorted(runtime.env.items())
        ),
    ]
    container["image"] = runtime.image
    container.pop("securityContext", None)
    container["resources"] = {
        key: dict(values)
        for key, values in (
            ("requests", runtime.resources.requests),
            ("limits", runtime.resources.limits),
        )
        if values
    }
    container["volumeMounts"] = []
    pod_spec["volumes"] = []
    _ensure_container_port(container, "modelserver", 8000)

    container["startupProbe"] = {
        "httpGet": {"path": "/health/ready", "port": "modelserver"},
        "periodSeconds": 2,
        "timeoutSeconds": 2,
        "failureThreshold": 60,
    }
    container["readinessProbe"] = {
        "httpGet": {"path": "/health/ready", "port": "modelserver"},
        "periodSeconds": 2,
        "timeoutSeconds": 2,
        "failureThreshold": 3,
    }
    container["livenessProbe"] = {
        "httpGet": {"path": "/health", "port": "modelserver"},
        "periodSeconds": 10,
        "timeoutSeconds": 2,
        "failureThreshold": 3,
    }


def _rewrite_huggingface_secret_refs(value: Any) -> None:
    if isinstance(value, dict):
        secret_ref = value.get("secretKeyRef")
        if isinstance(secret_ref, dict) and str(secret_ref.get("name") or "") == (
            "llm-d-hf-token"
        ):
            secret_ref["name"] = "huggingface-token"
        for child in value.values():
            _rewrite_huggingface_secret_refs(child)
    elif isinstance(value, list):
        for child in value:
            _rewrite_huggingface_secret_refs(child)


def _patch_legacy_precise_tokenizer_secret(checkout_dir: Path) -> None:
    patch_path = (
        checkout_dir
        / "guides"
        / "precise-prefix-cache-aware"
        / "scheduler"
        / "patches"
        / "uds-tokenizer"
        / "patch-uds-sidecar.yaml"
    )
    if not patch_path.exists():
        return
    patch = yaml.safe_load(patch_path.read_text(encoding="utf-8"))
    if not isinstance(patch, dict):
        raise CommandError(f"expected llm-d tokenizer patch not found: {patch_path}")
    _rewrite_huggingface_secret_refs(patch)
    patch_path.write_text(yaml.safe_dump(patch, sort_keys=False), encoding="utf-8")


def _apply_recipe_storage_offloading(
    *,
    overlay_dir: Path,
    kustomization: dict[str, Any],
    patch: dict[str, Any],
    container: dict[str, Any],
    plan: ResolvedRunPlan,
    guide_name: str,
    config: dict[str, Any],
) -> None:
    storage_events_port = int(config["storage_events_port"])
    storage_type = str(config["type"])
    volume_mounts = container.setdefault("volumeMounts", [])
    if not any(
        str(volume_mount.get("name") or "") == _STORAGE_OFFLOADING_VOLUME_NAME
        for volume_mount in volume_mounts
    ):
        volume_mounts.append(
            {
                "name": _STORAGE_OFFLOADING_VOLUME_NAME,
                "mountPath": config["mount_path"],
                "readOnly": False,
            }
        )

    pod_spec = (
        patch.setdefault("spec", {}).setdefault("template", {}).setdefault("spec", {})
    )
    volumes = pod_spec.setdefault("volumes", [])
    if not any(
        str(volume.get("name") or "") == _STORAGE_OFFLOADING_VOLUME_NAME
        for volume in volumes
    ):
        if storage_type == STORAGE_OFFLOADING_TYPE_PVC:
            source = {"persistentVolumeClaim": {"claimName": config["pvc_name"]}}
        elif storage_type == STORAGE_OFFLOADING_TYPE_HOST_PATH:
            source = {
                "hostPath": {
                    "path": config["host_path"],
                    "type": config["host_path_type"],
                }
            }
        else:
            raise CommandError(f"unsupported storage_offloading type: {storage_type}")
        volumes.append({"name": _STORAGE_OFFLOADING_VOLUME_NAME, **source})

    _ensure_container_port(container, "storage-events", storage_events_port)

    service_path = overlay_dir / _STORAGE_OFFLOADING_SERVICE_FILE
    service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {
            "name": "storage-events",
            "labels": {
                "app.kubernetes.io/name": "benchflow",
                _BENCHFLOW_RELEASE_LABEL: plan.deployment.release_name,
            },
        },
        "spec": {
            "selector": {
                _BENCHFLOW_RELEASE_LABEL: plan.deployment.release_name,
                _BENCHFLOW_GUIDE_LABEL: guide_name,
            },
            "ports": [
                {
                    "name": "storage-events",
                    "port": storage_events_port,
                    "targetPort": "storage-events",
                    "protocol": "TCP",
                }
            ],
        },
    }
    service_path.write_text(yaml.safe_dump(service, sort_keys=False), encoding="utf-8")

    _append_kustomize_resource(kustomization, _STORAGE_OFFLOADING_SERVICE_FILE)


def _patch_recipe_modelserver_overlay(
    plan: ResolvedRunPlan, overlay_dir: Path, *, router_chart: bool
) -> None:
    guide_name = _llmd_recipe_guide_name(plan, router_chart=router_chart)
    kustomization_path = overlay_dir / "kustomization.yaml"
    patch_path = overlay_dir / "patch-vllm.yaml"
    storage = plan.deployment.model_storage
    storage_offloading = _storage_offloading_config(plan)

    kustomization = yaml.safe_load(kustomization_path.read_text(encoding="utf-8"))
    if not isinstance(kustomization, dict):
        raise CommandError(
            f"expected llm-d modelserver kustomization not found: {kustomization_path}"
        )
    kustomization["namePrefix"] = f"ms-{plan.deployment.release_name}-"
    labels = kustomization.setdefault("labels", [])
    if labels:
        label_entry = labels[0]
        if isinstance(label_entry, dict):
            pairs = label_entry.setdefault("pairs", {})
            if isinstance(pairs, dict):
                pairs.update(
                    {
                        _BENCHFLOW_GUIDE_LABEL: guide_name,
                        _LLMD_MODEL_LABEL: _llmd_model_label_value(plan),
                        _BENCHFLOW_RELEASE_LABEL: plan.deployment.release_name,
                    }
                )
            fields = label_entry.setdefault("fields", [])
            if isinstance(fields, list):
                service_field = {
                    "version": "v1",
                    "kind": "Service",
                    "path": "metadata/labels",
                    "create": True,
                }
                deployment_field = {
                    "version": "apps/v1",
                    "kind": "Deployment",
                    "path": "metadata/labels",
                    "create": True,
                }
                service_account_field = {
                    "version": "v1",
                    "kind": "ServiceAccount",
                    "path": "metadata/labels",
                    "create": True,
                }
                for field in (
                    service_field,
                    deployment_field,
                    service_account_field,
                ):
                    if field not in fields:
                        fields.append(field)
    patch = yaml.safe_load(patch_path.read_text(encoding="utf-8"))
    if not isinstance(patch, dict):
        raise CommandError(f"expected llm-d modelserver patch not found: {patch_path}")
    patch_metadata = patch.setdefault("metadata", {})
    patch_labels = patch_metadata.setdefault("labels", {})
    if not isinstance(patch_labels, dict):
        patch_labels = {}
        patch_metadata["labels"] = patch_labels
    patch_labels.update(
        {
            _BENCHFLOW_GUIDE_LABEL: guide_name,
            _LLMD_MODEL_LABEL: _llmd_model_label_value(plan),
            _BENCHFLOW_RELEASE_LABEL: plan.deployment.release_name,
        }
    )
    runtime = plan.deployment.runtime
    spec = patch.setdefault("spec", {})
    spec["replicas"] = runtime.replicas
    container = _recipe_modelserver_container(patch)
    upstream_args = list(container.get("args") or [])
    access_log_args = _vllm_arg_tokens(
        upstream_args, "--disable-access-log-for-endpoints"
    ) or ["--disable-access-log-for-endpoints=/health,/metrics,/v1/models"]
    args = [
        _model_mount_path(plan),
        *access_log_args,
        f"--tensor-parallel-size={runtime.tensor_parallelism}",
        "--served-model-name",
        plan.model.name,
    ]
    env: list[dict[str, Any]] = []
    if plan.deployment.mode == "precise-prefix-cache":
        env.extend(
            [
                {
                    "name": "NAMESPACE",
                    "valueFrom": {"fieldRef": {"fieldPath": "metadata.namespace"}},
                },
                {
                    "name": "POD_IP",
                    "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}},
                },
                {"name": "POD_PORT", "value": "8000"},
                {"name": "KV_EVENTS_ENDPOINT", "value": "tcp://*:5556"},
                {"name": "DO_NOT_TRACK", "value": "1"},
            ]
        )
        kv_events_config = _vllm_json_arg(upstream_args, "--kv-events-config") or {
            "enable_kv_cache_events": True,
            "publisher": "zmq",
            "endpoint": "$(KV_EVENTS_ENDPOINT)",
        }
        kv_events_config["topic"] = f"kv@$(POD_IP):$(POD_PORT)@{plan.model.name}"
        block_size_args = _vllm_arg_tokens(upstream_args, "--block-size") or [
            "--block-size=64"
        ]
        args.extend(
            [
                *_vllm_arg_tokens(upstream_args, "--enable-scale-out"),
                *block_size_args,
                "--kv-events-config",
                json.dumps(kv_events_config, separators=(",", ":")),
                *_vllm_arg_tokens(upstream_args, "--shutdown-timeout"),
            ]
        )

    managed_env_names = {"CUDA_VISIBLE_DEVICES", *runtime.env.keys()}
    if plan.deployment.mode == "precise-prefix-cache":
        managed_env_names.update(
            {"NAMESPACE", "POD_IP", "POD_PORT", "KV_EVENTS_ENDPOINT", "DO_NOT_TRACK"}
        )
    existing_env = [
        entry
        for entry in list(container.get("env") or [])
        if str(entry.get("name") or "") not in managed_env_names
    ]
    hf_token_rewritten = False
    for env_entry in existing_env:
        if str(env_entry.get("name") or "") != "HF_TOKEN":
            continue
        value_from = env_entry.get("valueFrom")
        if not isinstance(value_from, dict):
            continue
        secret_ref = value_from.get("secretKeyRef")
        if not isinstance(secret_ref, dict):
            continue
        secret_ref["name"] = "huggingface-token"
        hf_token_rewritten = True
    existing_env.append(
        {
            "name": "CUDA_VISIBLE_DEVICES",
            "value": _cuda_visible_devices(runtime.tensor_parallelism),
        }
    )
    existing_env.extend(
        {"name": key, "value": value} for key, value in sorted(runtime.env.items())
    )
    if not hf_token_rewritten:
        existing_env.append(
            {
                "name": "HF_TOKEN",
                "valueFrom": {
                    "secretKeyRef": {"name": "huggingface-token", "key": "HF_TOKEN"}
                },
            }
        )
    existing_env.extend(env)

    container["command"] = ["vllm", "serve"]
    container["args"] = args + list(runtime.vllm_args)
    container["env"] = existing_env
    _apply_vllm_tracing(container, plan, role="vllm-decode")
    if runtime.image:
        # Apply the image in the final modelserver patch: the guide's gpu-vllm
        # component otherwise overwrites Kustomize image replacements.
        container["image"] = runtime.image
    _apply_runtime_resources(
        container,
        plan,
        include_nvidia_gpu=_llmd_uses_nvidia_gpu(plan),
    )

    volume_mounts = container.setdefault("volumeMounts", [])
    if not any(
        str(volume_mount.get("name") or "") == "models-storage"
        for volume_mount in volume_mounts
    ):
        volume_mounts.append(
            {
                "name": "models-storage",
                "mountPath": storage.mount_path,
                "readOnly": True,
            }
        )

    volumes = (
        patch.setdefault("spec", {})
        .setdefault("template", {})
        .setdefault("spec", {})
        .setdefault("volumes", [])
    )
    if not any(str(volume.get("name") or "") == "models-storage" for volume in volumes):
        volumes.append(
            {
                "name": "models-storage",
                "persistentVolumeClaim": {"claimName": storage.pvc_name},
            }
        )

    pod_spec = (
        patch.setdefault("spec", {}).setdefault("template", {}).setdefault("spec", {})
    )
    if is_inference_sim_image(runtime.image):
        _patch_inference_sim_modelserver(container, pod_spec, plan)
    node_selector = runtime_node_selector(plan)
    if node_selector:
        pod_spec["nodeSelector"] = node_selector
    if runtime.affinity:
        pod_spec["affinity"] = dict(runtime.affinity)
    topology_spread_constraints = runtime_topology_spread_constraints(plan)
    if topology_spread_constraints:
        pod_spec["topologySpreadConstraints"] = topology_spread_constraints
    if runtime.tolerations:
        pod_spec["tolerations"] = list(runtime.tolerations)
    if runtime.image_pull_secrets:
        pod_spec["imagePullSecrets"] = list(runtime.image_pull_secrets)
    _apply_runtime_pod_customizations(container, pod_spec, plan)

    podmonitor_path = overlay_dir / _MODELSERVER_PODMONITOR_FILE
    podmonitor_path.write_text(
        yaml.safe_dump(
            _recipe_modelserver_podmonitor_manifest(plan, guide_name),
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    _append_kustomize_resource(kustomization, _MODELSERVER_PODMONITOR_FILE)

    if storage_offloading:
        _apply_recipe_storage_offloading(
            overlay_dir=overlay_dir,
            kustomization=kustomization,
            patch=patch,
            container=container,
            plan=plan,
            guide_name=guide_name,
            config=storage_offloading,
        )

    kustomization_path.write_text(
        yaml.safe_dump(kustomization, sort_keys=False), encoding="utf-8"
    )
    patch_path.write_text(yaml.safe_dump(patch, sort_keys=False), encoding="utf-8")


def _patch_recipe_gateway(plan: ResolvedRunPlan, gateway_dir: Path) -> None:
    gateway_name = _llmd_recipe_gateway_name(plan.deployment.release_name)
    release_labels = {
        "app.kubernetes.io/name": "benchflow",
        "benchflow.io/platform": "llm-d",
        _BENCHFLOW_RELEASE_LABEL: plan.deployment.release_name,
    }
    gateway_path = gateway_dir / "gateway.yaml"
    configmap_path = gateway_dir / "configmap.yaml"
    # In the upstream recipe gateway.yaml is a strategic-merge patch over
    # ../base/gateway.yaml. A patch cannot rename its target: Kustomize keeps
    # the base object's llm-d-inference-gateway name. Materialize the base
    # Gateway as a release-owned resource instead, so concurrent deployments
    # each create their own Gateway and generated Istio infrastructure.
    gateway_patch = yaml.safe_load(gateway_path.read_text(encoding="utf-8"))
    if not isinstance(gateway_patch, dict) or gateway_patch.get("kind") != "Gateway":
        raise CommandError(f"expected llm-d Gateway patch not found: {gateway_path}")

    base_gateway_path = gateway_dir.parent / "base" / "gateway.yaml"
    if not base_gateway_path.is_file():
        raise CommandError(
            f"expected llm-d base gateway manifest not found: {base_gateway_path}"
        )
    base_gateway = yaml.safe_load(base_gateway_path.read_text(encoding="utf-8"))
    if not isinstance(base_gateway, dict) or base_gateway.get("kind") != "Gateway":
        raise CommandError(
            f"expected llm-d Gateway manifest not found: {base_gateway_path}"
        )
    gateway = _merge_recipe_gateway_manifest(base_gateway, gateway_patch)
    gateway_path.write_text(yaml.safe_dump(gateway, sort_keys=False), encoding="utf-8")

    for path in (gateway_path, configmap_path):
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise CommandError(f"expected llm-d gateway manifest not found: {path}")
        kind = str(manifest.get("kind") or "")
        metadata = manifest.setdefault("metadata", {})
        if kind in {"Gateway", "ConfigMap"}:
            metadata["name"] = gateway_name
        manifest_labels = metadata.setdefault("labels", {})
        if not isinstance(manifest_labels, dict):
            manifest_labels = {}
            metadata["labels"] = manifest_labels
        manifest_labels.update(release_labels)
        if kind == "ConfigMap":
            # Keep Istio's infrastructure ConfigMap associated with the
            # release-owned Gateway as well as referencing it directly below.
            manifest_labels["app.kubernetes.io/gateway"] = gateway_name
        if kind == "Gateway":
            infrastructure = manifest.setdefault("spec", {}).setdefault(
                "infrastructure", {}
            )
            parameters_ref = infrastructure.setdefault("parametersRef", {})
            parameters_ref["name"] = gateway_name
            infrastructure_labels = infrastructure.setdefault("labels", {})
            if not isinstance(infrastructure_labels, dict):
                infrastructure_labels = {}
                infrastructure["labels"] = infrastructure_labels
            # The Gateway controller creates the Istio Deployment, Service, and
            # ServiceAccount. Propagate ownership to those generated resources
            # so deployment cleanup is release-scoped too.
            infrastructure_labels.update(release_labels)
        path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    kustomization_path = gateway_dir / "kustomization.yaml"
    kustomization = yaml.safe_load(kustomization_path.read_text(encoding="utf-8"))
    if not isinstance(kustomization, dict):
        raise CommandError(
            f"expected llm-d gateway kustomization not found: {kustomization_path}"
        )
    # Replace the upstream base-plus-patch composition with the fully rendered
    # release Gateway. Retain only the resources BenchFlow needs to apply.
    kustomization["resources"] = ["gateway.yaml", "configmap.yaml"]
    if diagnostics_enabled(plan):
        log_manifest_path = gateway_dir / "benchflow-access-logs.yaml"
        log_manifest_path.write_text(
            yaml.safe_dump(gateway_access_log_manifest(plan), sort_keys=False),
            encoding="utf-8",
        )
        kustomization["resources"].append(log_manifest_path.name)
    kustomization.pop("patches", None)
    kustomization_path.write_text(
        yaml.safe_dump(kustomization, sort_keys=False), encoding="utf-8"
    )


def _merge_recipe_gateway_manifest(
    base: dict[str, Any], overlay: dict[str, Any]
) -> dict[str, Any]:
    """Merge the recipe's Gateway patch into its base Gateway resource."""
    merged = dict(base)
    for key, value in overlay.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(value, dict):
            merged[key] = _merge_recipe_gateway_manifest(base_value, value)
        else:
            merged[key] = value
    return merged


def _runtime_vllm_arg_value(plan: ResolvedRunPlan, flag: str) -> str:
    args = list(plan.deployment.runtime.vllm_args or [])
    index = 0
    while index < len(args):
        item = str(args[index]).strip()
        if item.startswith(f"{flag}="):
            return item.split("=", 1)[1].strip()
        if item == flag and index + 1 < len(args):
            return str(args[index + 1]).strip()
        index += 1
    return ""


def _render_arg_present(args: list[str], flag: str) -> bool:
    return any(item == flag or item.startswith(f"{flag}=") for item in args)


def _append_render_arg_if_missing(args: list[str], flag: str, value: str) -> None:
    if value and not _render_arg_present(args, flag):
        args.append(f"{flag}={value}")


def _vllm_render_wrapper_script() -> str:
    # vLLM 0.23 `vllm launch render` builds VllmConfig without carrying the
    # parsed CacheConfig. Construct the same render server explicitly so CPU
    # render works for linear-attention/Mamba models whose cache config is
    # adjusted by the CPU platform.
    return r"""
import signal
import sys

import uvloop

from vllm import envs
from vllm.config import CacheConfig, VllmConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.openai.api_server import build_and_serve_renderer, setup_server
from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.utils.argparse_utils import FlexibleArgumentParser


async def main():
    parser = FlexibleArgumentParser()
    make_arg_parser(parser)
    args = parser.parse_args(sys.argv[1:])
    if getattr(args, "model_tag", None) is not None:
        args.model = args.model_tag
    validate_parsed_serve_args(args)

    def _interrupt_init(*_):
        raise KeyboardInterrupt("terminated")

    signal.signal(signal.SIGTERM, _interrupt_init)
    listen_address, sock = setup_server(args)

    engine_args = AsyncEngineArgs.from_cli_args(args)
    model_config = engine_args.create_model_config()
    model_config.quantization = None

    envs.VLLM_CPU_KVCACHE_SPACE = 0
    cache_config = CacheConfig(
        enable_prefix_caching=False,
        mamba_block_size=model_config.max_model_len,
    )
    vllm_config = VllmConfig(model_config=model_config, cache_config=cache_config)

    shutdown_task = await build_and_serve_renderer(
        vllm_config, listen_address, sock, args
    )
    try:
        await shutdown_task
    finally:
        sock.close()


uvloop.run(main())
""".strip()


def _upsert_env_value(env: list[Any], name: str, value: str) -> None:
    for entry in env:
        if isinstance(entry, dict) and str(entry.get("name") or "") == name:
            entry["value"] = value
            entry.pop("valueFrom", None)
            return
    env.append({"name": name, "value": value})


def _patch_recipe_render_overlay(plan: ResolvedRunPlan, render_dir: Path) -> None:
    """Patch the temporary upstream render-tokenizer overlay for BenchFlow releases.

    Some llm-d refs moved precise-prefix-cache tokenization from an EPP sidecar
    to a standalone render Service. Keep this support scoped to refs that ship
    guides/precise-prefix-cache-routing/render until the upstream layout settles.
    """
    deployment_path = render_dir / "deployment.yaml"
    service_path = render_dir / "service.yaml"
    kustomization_path = render_dir / "kustomization.yaml"
    if not deployment_path.exists() or not service_path.exists():
        raise CommandError(
            f"expected llm-d render overlay files not found under: {render_dir}"
        )
    if not kustomization_path.exists():
        raise CommandError(
            f"expected llm-d render kustomization not found: {kustomization_path}"
        )

    release_name = plan.deployment.release_name
    service_name = _llmd_recipe_render_service_name(release_name)
    storage = plan.deployment.model_storage
    model_mount_path = _model_mount_path(plan)
    render_labels = {
        "app.kubernetes.io/component": "vllm-render",
        "app.kubernetes.io/part-of": service_name,
        _BENCHFLOW_RELEASE_LABEL: release_name,
    }

    deployment = yaml.safe_load(deployment_path.read_text(encoding="utf-8")) or {}
    if not isinstance(deployment, dict):
        raise CommandError(
            f"expected llm-d render Deployment not found: {deployment_path}"
        )
    deployment.setdefault("metadata", {})["name"] = "render"
    deployment_metadata_labels = deployment.setdefault("metadata", {}).setdefault(
        "labels", {}
    )
    if isinstance(deployment_metadata_labels, dict):
        deployment_metadata_labels.update(render_labels)
    spec = deployment.setdefault("spec", {})
    spec["replicas"] = 3
    selector = spec.setdefault("selector", {}).setdefault("matchLabels", {})
    if not isinstance(selector, dict):
        selector = {}
        spec["selector"]["matchLabels"] = selector
    selector.clear()
    selector.update(render_labels)
    template = spec.setdefault("template", {})
    template_labels = template.setdefault("metadata", {}).setdefault("labels", {})
    if not isinstance(template_labels, dict):
        template_labels = {}
        template["metadata"]["labels"] = template_labels
    template_labels.clear()
    template_labels.update(render_labels)

    pod_spec = template.setdefault("spec", {})
    runtime = plan.deployment.runtime
    # The renderer mounts the same model PVC as the model servers. Keep it on
    # the selected runtime nodes so it does not land on an unrelated worker
    # with a different storage-plugin state.
    node_selector = runtime_node_selector(plan)
    if node_selector:
        pod_spec["nodeSelector"] = node_selector
    if runtime.affinity:
        pod_spec["affinity"] = dict(runtime.affinity)
    if runtime.tolerations:
        pod_spec["tolerations"] = list(runtime.tolerations)
    for container in pod_spec.get("containers", []) or []:
        if str(container.get("name") or "") != "vllm-render":
            continue
        args = list(container.get("args") or [])
        if args:
            # Use the model already downloaded to the shared PVC instead of
            # making every renderer resolve and download it from Hugging Face.
            args[0] = model_mount_path
        else:
            args = [model_mount_path, "--port=8000"]
        # EPP identifies requests by the configured Hugging Face model name,
        # while the renderer loads the same model from its PVC-local path.
        # Preserve the public model name so those requests resolve correctly.
        _append_render_arg_if_missing(args, "--served-model-name", plan.model.name)
        render_max_model_len = _runtime_vllm_arg_value(plan, "--max-model-len")
        _append_render_arg_if_missing(args, "--max-model-len", render_max_model_len)
        container["command"] = ["python", "-c", _vllm_render_wrapper_script()]
        container["args"] = args
        env = container.setdefault("env", [])
        if isinstance(env, list):
            _upsert_env_value(env, "HOME", "/tmp")
            _upsert_env_value(env, "XDG_CACHE_HOME", "/tmp/.cache")
            _upsert_env_value(env, "VLLM_CACHE_ROOT", "/tmp/.cache/vllm")
            for env_entry in env:
                if str(env_entry.get("name") or "") != "HF_TOKEN":
                    continue
                value_from = env_entry.get("valueFrom")
                if not isinstance(value_from, dict):
                    continue
                secret_ref = value_from.get("secretKeyRef")
                if isinstance(secret_ref, dict):
                    secret_ref["name"] = "huggingface-token"
        resources = container.setdefault("resources", {})
        if isinstance(resources, dict):
            limits = resources.get("limits")
            if isinstance(limits, dict):
                # Long-context tokenization is bursty; leave the renderer unconstrained
                # so high-concurrency precise routing does not turn into timeouts.
                limits.pop("cpu", None)
                limits.pop("memory", None)
                if not limits:
                    resources.pop("limits", None)
        volume_mounts = container.setdefault("volumeMounts", [])
        if not any(
            str(volume_mount.get("name") or "") == "models-storage"
            for volume_mount in volume_mounts
        ):
            volume_mounts.append(
                {
                    "name": "models-storage",
                    "mountPath": storage.mount_path,
                    "readOnly": True,
                }
            )
    volumes = pod_spec.setdefault("volumes", [])
    if not any(str(volume.get("name") or "") == "models-storage" for volume in volumes):
        volumes.append(
            {
                "name": "models-storage",
                "persistentVolumeClaim": {"claimName": storage.pvc_name},
            }
        )
    _rewrite_huggingface_secret_refs(deployment)

    service = yaml.safe_load(service_path.read_text(encoding="utf-8")) or {}
    if not isinstance(service, dict):
        raise CommandError(f"expected llm-d render Service not found: {service_path}")
    service.setdefault("metadata", {})["name"] = "render"
    service_metadata_labels = service.setdefault("metadata", {}).setdefault(
        "labels", {}
    )
    if isinstance(service_metadata_labels, dict):
        service_metadata_labels.update(render_labels)
    service_spec = service.setdefault("spec", {})
    service_selector = service_spec.setdefault("selector", {})
    if not isinstance(service_selector, dict):
        service_selector = {}
        service_spec["selector"] = service_selector
    service_selector.clear()
    service_selector.update(render_labels)

    deployment_path.write_text(
        yaml.safe_dump(deployment, sort_keys=False), encoding="utf-8"
    )
    service_path.write_text(yaml.safe_dump(service, sort_keys=False), encoding="utf-8")

    kustomization = yaml.safe_load(kustomization_path.read_text(encoding="utf-8")) or {}
    if not isinstance(kustomization, dict):
        raise CommandError(
            f"expected llm-d render kustomization not found: {kustomization_path}"
        )
    kustomization["namePrefix"] = f"{release_name}-"
    kustomization_path.write_text(
        yaml.safe_dump(kustomization, sort_keys=False), encoding="utf-8"
    )


def _apply_pipeline_labels(
    values: dict[str, Any],
    release_name: str,
    execution_name: str,
    *,
    execution_backend: str,
) -> None:
    if not execution_name:
        return
    decode = values.setdefault("decode", {})
    template = decode.setdefault("template", {})
    metadata = template.setdefault("metadata", {})
    labels = metadata.setdefault("labels", {})
    labels["benchflow.io/execution-run"] = execution_name
    labels["benchflow.io/execution-backend"] = execution_backend
    labels["benchflow/managed-by"] = "pipeline"
    labels["benchflow/release"] = release_name
    labels[_BENCHFLOW_RELEASE_LABEL] = release_name


def _capture_manifests(
    guide_dir: Path,
    manifests_dir: Path,
    namespace: str,
    env: dict[str, str],
    *,
    model_values_relpath: str,
) -> None:
    manifests_dir.mkdir(parents=True, exist_ok=True)
    rendered_dir = manifests_dir / "rendered"
    rendered_dir.mkdir(parents=True, exist_ok=True)
    rendered_path = rendered_dir / "manifests.yaml"
    values_path = guide_dir / Path(model_values_relpath)

    result = run_command(
        ["helmfile", "-e", env["HELMFILE_ENVIRONMENT"], "template", "-n", namespace],
        cwd=guide_dir,
        env=env,
        capture_output=True,
        check=False,
    )
    if result.returncode == 0 and result.stdout:
        rendered_path.write_text(result.stdout, encoding="utf-8")
    shutil.copy2(values_path, rendered_dir / "values.yaml")


def _capture_recipe_inputs(
    *,
    plan: ResolvedRunPlan,
    scheduler_values_file: Path,
    gateway_dir: Path | None,
    overlay_dir: Path,
    render_dir: Path | None,
    manifests_dir: Path,
    router_chart: bool,
) -> None:
    manifests_dir.mkdir(parents=True, exist_ok=True)
    rendered_dir = manifests_dir / "rendered"
    rendered_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(scheduler_values_file, rendered_dir / "scheduler.values.yaml")
    if not router_chart:
        (rendered_dir / "epp-podmonitor.yaml").write_text(
            yaml.safe_dump(
                _recipe_epp_podmonitor_manifest(plan, router_chart=router_chart),
                sort_keys=False,
            ),
            encoding="utf-8",
        )
    source_dirs = [(overlay_dir, "modelserver")]
    if render_dir is not None:
        source_dirs.append((render_dir, "render"))
    if gateway_dir is not None:
        source_dirs.insert(0, (gateway_dir, "gateway"))
    for source_dir, target_name in source_dirs:
        target_dir = rendered_dir / target_name
        target_dir.mkdir(parents=True, exist_ok=True)
        for path in source_dir.iterdir():
            if path.is_file():
                shutil.copy2(path, target_dir / path.name)


def _create_httproute(plan: ResolvedRunPlan, kubectl_cmd: str) -> None:
    inference_pool_backend_group = _llmd_inference_pool_backend_group(
        plan.deployment.repo_ref
    )
    route_rule: dict[str, Any] = {
        "backendRefs": [
            {
                "group": inference_pool_backend_group,
                "kind": "InferencePool",
                "name": f"gaie-{plan.deployment.release_name}",
                "port": 8000,
                "weight": 1,
            }
        ],
        "matches": [
            {
                "path": {
                    "type": "PathPrefix",
                    "value": "/",
                }
            }
        ],
    }
    route = {
        "apiVersion": "gateway.networking.k8s.io/v1",
        "kind": "HTTPRoute",
        "metadata": {
            "name": f"llm-d-{plan.deployment.release_name}",
            "namespace": plan.deployment.namespace,
            "labels": {
                "app.kubernetes.io/name": "benchflow",
                "benchflow.io/platform": "llm-d",
                "benchflow.io/release": plan.deployment.release_name,
            },
        },
        "spec": {
            "parentRefs": [
                {
                    "group": "gateway.networking.k8s.io",
                    "kind": "Gateway",
                    "name": _llmd_recipe_gateway_name(plan.deployment.release_name),
                }
            ],
            "rules": [route_rule],
        },
    }
    run_command(
        [kubectl_cmd, "apply", "-f", "-"],
        input_text=yaml.safe_dump(route, sort_keys=False),
    )


def _ensure_gaie_rbac(plan: ResolvedRunPlan, kubectl_cmd: str) -> None:
    namespace = plan.deployment.namespace
    release_name = plan.deployment.release_name
    resource_name = _gaie_rbac_name(release_name)
    service_account_name = _gaie_service_account_name(release_name)
    api_group = _llmd_inference_model_api_group(plan.deployment.repo_ref)
    document = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {
            "name": resource_name,
            "namespace": namespace,
            "labels": {
                "app.kubernetes.io/name": "benchflow",
                "benchflow.io/platform": "llm-d",
                "benchflow.io/release": release_name,
                "benchflow.io/managed-by": "benchflow",
            },
        },
        "rules": [
            {
                "apiGroups": [api_group],
                "resources": ["inferencemodelrewrites"],
                "verbs": ["get", "list", "watch"],
            }
        ],
    }
    binding = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "RoleBinding",
        "metadata": {
            "name": resource_name,
            "namespace": namespace,
            "labels": {
                "app.kubernetes.io/name": "benchflow",
                "benchflow.io/platform": "llm-d",
                "benchflow.io/release": release_name,
                "benchflow.io/managed-by": "benchflow",
            },
        },
        "subjects": [
            {
                "kind": "ServiceAccount",
                "name": service_account_name,
                "namespace": namespace,
            }
        ],
        "roleRef": {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "Role",
            "name": resource_name,
        },
    }
    step(f"Applying supplemental GAIE RBAC for {service_account_name}")
    run_command(
        [kubectl_cmd, "apply", "-f", "-"],
        input_text="---\n".join(
            [
                yaml.safe_dump(document, sort_keys=False),
                yaml.safe_dump(binding, sort_keys=False),
            ]
        ),
    )


def _ensure_epp_pprof_rbac(plan: ResolvedRunPlan, kubectl_cmd: str) -> None:
    if plan.metrics.epp_pprof is None:
        return
    namespace = plan.deployment.namespace
    resource_name = _epp_pprof_rbac_name(plan.deployment.release_name)
    labels = {
        "app.kubernetes.io/name": "benchflow",
        "benchflow.io/platform": "llm-d",
        "benchflow.io/release": plan.deployment.release_name,
        "benchflow.io/managed-by": "benchflow",
    }
    role = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "ClusterRole",
        "metadata": {"name": resource_name, "labels": labels},
        "rules": [
            {
                "nonResourceURLs": ["/debug/pprof", "/debug/pprof/*"],
                "verbs": ["get"],
            }
        ],
    }
    binding = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "ClusterRoleBinding",
        "metadata": {"name": resource_name, "labels": labels},
        "subjects": [
            {
                "kind": "ServiceAccount",
                "name": plan.service_account,
                "namespace": namespace,
            }
        ],
        "roleRef": {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "ClusterRole",
            "name": resource_name,
        },
    }
    step(f"Applying EPP pprof access for service account {plan.service_account}")
    run_command(
        [kubectl_cmd, "apply", "-f", "-"],
        input_text="---\n".join(
            [
                yaml.safe_dump(role, sort_keys=False),
                yaml.safe_dump(binding, sort_keys=False),
            ]
        ),
    )


def _patch_standalone_envoy_volume(
    plan: ResolvedRunPlan, kubectl_cmd: str, *, skip_if_missing: bool = False
) -> None:
    deployment_name = f"{_llmd_recipe_scheduler_release_name(plan)}-epp"
    configmap_name = _llmd_recipe_standalone_envoy_configmap_name(plan)
    patch = {
        "spec": {
            "template": {
                "spec": {
                    "volumes": [
                        {
                            "name": "config",
                            "configMap": {
                                "name": configmap_name,
                                "items": [{"key": "envoy.yaml", "path": "envoy.yaml"}],
                            },
                        }
                    ]
                }
            }
        }
    }
    step(f"Patching llm-d standalone Envoy volume to use ConfigMap {configmap_name}")
    result = run_command(
        [
            kubectl_cmd,
            "patch",
            "deployment",
            deployment_name,
            "-n",
            plan.deployment.namespace,
            "--type=strategic",
            "-p",
            json.dumps(patch, separators=(",", ":")),
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode == 0:
        return
    if skip_if_missing and "not found" in (result.stderr or "").lower():
        return
    raise CommandError(
        f"failed to patch llm-d standalone Envoy volume for {deployment_name}: "
        f"{(result.stderr or result.stdout or '').strip()}"
    )


def _pods_ready(
    namespace: str, selector: str, kubectl_cmd: str
) -> tuple[bool, int, int]:
    payload = run_json_command(
        [kubectl_cmd, "get", "pods", "-n", namespace, "-l", selector, "-o", "json"],
    )
    items = payload.get("items", [])
    total = len(items)
    ready = 0
    for item in items:
        statuses = item.get("status", {}).get("containerStatuses") or []
        if statuses and all(bool(status.get("ready")) for status in statuses):
            ready += 1
    return total > 0 and ready == total, ready, total


def _pods_ready_any(
    namespace: str, selectors: list[str], kubectl_cmd: str
) -> tuple[bool, int, int]:
    for selector in selectors:
        ready, ready_count, total = _pods_ready(namespace, selector, kubectl_cmd)
        if total > 0:
            return ready, ready_count, total
    return False, 0, 0


def _gateway_exists(
    namespace: str, release_name: str, kubectl_cmd: str, *, recipe_layout: bool
) -> bool:
    del recipe_layout
    result = run_command(
        [
            kubectl_cmd,
            "get",
            "gateway",
            _llmd_recipe_gateway_name(release_name),
            "-n",
            namespace,
            "-o",
            "name",
        ],
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


def _httproute_exists(
    namespace: str,
    release_name: str,
    kubectl_cmd: str,
    *,
    recipe_layout: bool,
    router_chart: bool,
) -> bool:
    route_name = f"gaie-{release_name}" if recipe_layout else f"llm-d-{release_name}"
    result = run_command(
        [
            kubectl_cmd,
            "get",
            "httproute",
            route_name,
            "-n",
            namespace,
            "-o",
            "name",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode == 0:
        return True

    if router_chart:
        result = run_command(
            [
                kubectl_cmd,
                "get",
                "httproute",
                "-n",
                namespace,
                "-l",
                "app.kubernetes.io/instance="
                f"{_llmd_recipe_scheduler_release_name_for(release_name)}",
                "-o",
                "name",
            ],
            capture_output=True,
            check=False,
        )
        return result.returncode == 0 and bool(str(result.stdout or "").strip())
    return False


def _verify_deployment(
    plan: ResolvedRunPlan,
    timeout_seconds: int,
    *,
    recipe_layout: bool,
    router_chart: bool = False,
    render_required: bool = False,
) -> None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    namespace = plan.deployment.namespace
    release_name = plan.deployment.release_name
    gateway_mode = str(plan.deployment.gateway or "").strip()
    standalone = recipe_layout and gateway_mode == "standalone"
    deadline = time.time() + timeout_seconds
    last_snapshot: tuple[int, int, int, bool, bool] | None = None

    step(
        f"Waiting for llm-d deployment {release_name} in namespace {namespace} to become ready"
    )

    while time.time() < deadline:
        epp_selectors = (
            _llmd_router_epp_selectors_for_release(
                namespace, release_name, gateway_mode, kubectl_cmd
            )
            if router_chart
            else [f"inferencepool=gaie-{release_name}-epp"]
        )
        epp_ready, epp_ready_count, epp_total = _pods_ready_any(
            namespace, epp_selectors, kubectl_cmd
        )
        if recipe_layout:
            guide_name = _llmd_recipe_guide_name(plan, router_chart=router_chart)
            model_selector = (
                f"{_BENCHFLOW_RELEASE_LABEL}={release_name},"
                f"{_BENCHFLOW_GUIDE_LABEL}={guide_name}"
            )
        else:
            model_selector = (
                f"{_LLMD_INFERENCE_SERVING_LABEL}=true,"
                f"{_LLMD_MODEL_LABEL}={release_name}"
            )
        ms_ready, ms_ready_count, ms_total = _pods_ready(
            namespace,
            model_selector,
            kubectl_cmd,
        )
        render_ready = True
        render_ready_count = 0
        render_total = 0
        if render_required:
            render_selector = (
                f"{_BENCHFLOW_RELEASE_LABEL}={release_name},"
                "app.kubernetes.io/component=vllm-render"
            )
            render_ready, render_ready_count, render_total = _pods_ready(
                namespace,
                render_selector,
                kubectl_cmd,
            )
        gateway_ready = standalone or _gateway_exists(
            namespace, release_name, kubectl_cmd, recipe_layout=recipe_layout
        )
        httproute_ready = standalone or _httproute_exists(
            namespace,
            release_name,
            kubectl_cmd,
            recipe_layout=recipe_layout,
            router_chart=router_chart,
        )
        snapshot = (
            epp_ready_count,
            ms_ready_count,
            render_ready_count,
            gateway_ready,
            httproute_ready,
        )

        if snapshot != last_snapshot:
            render_text = (
                f", render pods ready: {render_ready_count}/{render_total}"
                if render_required
                else ""
            )
            if standalone:
                detail(
                    f"EPP pods ready: {epp_ready_count}/{epp_total}, "
                    f"model-service pods ready: {ms_ready_count}/{ms_total}"
                    f"{render_text}"
                )
            else:
                httproute_text = (
                    f"httproute present: {'yes' if httproute_ready else 'no'}"
                )
                detail(
                    f"EPP pods ready: {epp_ready_count}/{epp_total}, "
                    f"model-service pods ready: {ms_ready_count}/{ms_total}, "
                    f"{render_text.lstrip(', ') + ', ' if render_required else ''}"
                    f"gateway present: {'yes' if gateway_ready else 'no'}, "
                    f"{httproute_text}"
                )
            last_snapshot = snapshot

        if (
            epp_ready
            and ms_ready
            and render_ready
            and gateway_ready
            and httproute_ready
        ):
            success(
                f"llm-d deployment {release_name} is ready "
                f"(EPP {epp_ready_count}/{epp_total}, model-service {ms_ready_count}/{ms_total})"
            )
            return
        time.sleep(10)

    raise CommandError(
        f"timed out waiting for llm-d deployment {release_name} to become ready"
    )


def deploy_llmd(
    plan: ResolvedRunPlan,
    *,
    workspace_dir: Path | None = None,
    manifests_dir: Path | None = None,
    execution_name: str = "",
    skip_if_exists: bool = True,
    verify: bool = True,
    verify_timeout_seconds: int = 1800,
) -> Path:
    require_command("helm")
    kubectl_cmd = require_any_command("oc", "kubectl")

    if skip_if_exists and _release_exists(
        plan.deployment.namespace, plan.deployment.release_name
    ):
        _ensure_gaie_rbac(plan, kubectl_cmd)
        _ensure_epp_pprof_rbac(plan, kubectl_cmd)
        if (
            str(plan.deployment.gateway or "").strip() == "standalone"
            and str(plan.deployment.repo_ref or "").strip() != "main"
        ):
            _patch_standalone_envoy_volume(plan, kubectl_cmd, skip_if_missing=True)
        success(
            "Skipping deploy; llm-d Helm release already exists for "
            f"{plan.deployment.release_name}"
        )
        return workspace_dir.resolve() if workspace_dir else Path.cwd()

    _validate_managed_hostpath_runtime(plan, kubectl_cmd)

    created_tempdir = workspace_dir is None
    checkout_root = (
        workspace_dir
        if workspace_dir is not None
        else Path(tempfile.mkdtemp(prefix="benchflow-llmd-"))
    )
    checkout_dir = checkout_root / "llm-d-repo"
    step(
        f"Cloning llm-d guide from {plan.deployment.repo_url} at {plan.deployment.repo_ref}"
    )
    repo_head = clone_repo(
        url=plan.deployment.repo_url,
        revision=plan.deployment.repo_ref,
        output_dir=checkout_dir,
        delete_existing=True,
    )
    _record_llmd_repo_head(plan, kubectl_cmd, repo_head)

    recipe_layout = _llmd_recipe_layout_available(checkout_dir)
    router_chart = _llmd_recipe_router_layout_available(checkout_dir)
    storage_offloading = _storage_offloading_config(plan)
    render_dir: Path | None = None
    if is_inference_sim_image(plan.deployment.runtime.image) and not recipe_layout:
        raise CommandError(
            "llm-d-inference-sim requires the llm-d recipe modelserver layout"
        )
    if recipe_layout:
        gateway_mode = str(plan.deployment.gateway or "").strip()
        if tracing_enabled(plan) and not router_chart:
            raise CommandError(
                "llm-d tracing requires the router-chart recipe layout shipped "
                "by llm-d v0.9.0 or newer"
            )
        if gateway_mode not in {"istio", "standalone"}:
            raise CommandError(
                "llm-d recipe layout currently supports gateway=istio or "
                f"gateway=standalone, got {plan.deployment.gateway}"
            )
        guide_name = _llmd_recipe_guide_name(plan, router_chart=router_chart)
        guide_dir = checkout_dir / "guides" / guide_name
        scheduler_values_file = _llmd_recipe_scheduler_values_path(
            checkout_dir, plan, router_chart=router_chart
        )
        gateway_dir = (
            None
            if gateway_mode == "standalone"
            else _llmd_recipe_gateway_dir(checkout_dir)
        )
        overlay_dir = _llmd_recipe_modelserver_overlay_dir(
            checkout_dir, plan, router_chart=router_chart
        )
        render_dir = _llmd_recipe_render_dir(
            checkout_dir, plan, router_chart=router_chart
        )
        render_service_name = (
            _llmd_recipe_render_service_name(plan.deployment.release_name)
            if render_dir is not None
            else None
        )
        if not scheduler_values_file.exists():
            raise CommandError(
                f"expected llm-d guide file not found: {scheduler_values_file}"
            )
        if gateway_dir is not None and not gateway_dir.exists():
            raise CommandError(
                f"expected llm-d gateway directory not found: {gateway_dir}"
            )
        if not overlay_dir.exists():
            raise CommandError(
                f"expected llm-d modelserver overlay not found: {overlay_dir}"
            )
        if plan.deployment.mode == "precise-prefix-cache":
            require_command("kustomize")
        _validate_recipe_scheduler_image_compatibility(plan, router_chart=router_chart)

        step(f"Patching llm-d recipe values for release {plan.deployment.release_name}")
        detail(f"Guide directory: {guide_dir}")
        _patch_scheduler_values(
            plan,
            scheduler_values_file,
            recipe_layout=True,
            router_chart=router_chart,
            render_service_name=render_service_name,
        )
        if gateway_dir is not None:
            _patch_recipe_gateway(plan, gateway_dir)
        if render_dir is not None:
            _patch_recipe_render_overlay(plan, render_dir)
        _patch_recipe_modelserver_overlay(plan, overlay_dir, router_chart=router_chart)
        _patch_pd_tracing_sources(guide_dir, plan)
        if storage_offloading:
            _ensure_storage_offloading_pvc(plan, kubectl_cmd, storage_offloading)

        env = {
            **os.environ,
            "HOME": "/tmp",
            "HELM_CACHE_HOME": "/tmp/.cache/helm",
            "HELM_CONFIG_HOME": "/tmp/.config/helm",
            "HELM_DATA_HOME": "/tmp/.local/share/helm",
            "HELM_PLUGINS": "/tmp/.local/share/helm/plugins",
            "RELEASE_NAME_POSTFIX": plan.deployment.release_name,
        }
        if router_chart:
            chart_ref, chart_version = _llmd_router_chart_settings(
                checkout_dir, gateway_mode
            )
            helm_args = [
                "helm",
                "install",
                _llmd_recipe_scheduler_release_name(plan),
                chart_ref,
                "-f",
                str(
                    checkout_dir / "guides" / "recipes" / "router" / "base.values.yaml"
                ),
                "-f",
                str(
                    checkout_dir
                    / "guides"
                    / "recipes"
                    / "router"
                    / "features"
                    / "monitoring.values.yaml"
                ),
                "-f",
                str(scheduler_values_file),
                "--set",
                f"provider.name={'none' if gateway_mode == 'standalone' else 'istio'}",
                "-n",
                plan.deployment.namespace,
                "--version",
                chart_version,
            ]
            if gateway_mode != "standalone":
                helm_args.extend(
                    [
                        "-f",
                        str(
                            checkout_dir
                            / "guides"
                            / "recipes"
                            / "router"
                            / "features"
                            / "httproute-flags.yaml"
                        ),
                        "--set",
                        _llmd_router_httproute_gateway_override(
                            plan.deployment.release_name
                        ),
                    ]
                )
        else:
            chart_name = (
                "standalone" if gateway_mode == "standalone" else "inferencepool"
            )
            helm_args = [
                "helm",
                "install",
                _llmd_recipe_scheduler_release_name(plan),
                "oci://registry.k8s.io/gateway-api-inference-extension/charts/"
                f"{chart_name}",
                "-f",
                str(
                    checkout_dir
                    / "guides"
                    / "recipes"
                    / "scheduler"
                    / "base.values.yaml"
                ),
                "-f",
                str(scheduler_values_file),
                "-n",
                plan.deployment.namespace,
                "--version",
                "v1.5.0",
            ]
            if gateway_mode != "standalone":
                helm_args.extend(
                    [
                        "-f",
                        str(
                            checkout_dir
                            / "guides"
                            / "recipes"
                            / "scheduler"
                            / "features"
                            / "httproute-flags.yaml"
                        ),
                        "--set",
                        "provider.name=istio",
                        "--set",
                        "experimentalHttpRoute.enabled=true",
                        "--set",
                        "experimentalHttpRoute.inferenceGatewayName="
                        + _llmd_recipe_gateway_name(plan.deployment.release_name),
                    ]
                )
            else:
                helm_args.extend(
                    [
                        "--set",
                        "inferenceExtension.sidecar.configMap.name="
                        f"{_llmd_recipe_standalone_envoy_configmap_name(plan)}",
                    ]
                )
        if plan.deployment.mode == "precise-prefix-cache" and not router_chart:
            _patch_legacy_precise_tokenizer_secret(checkout_dir)
            helm_args.extend(
                [
                    "--post-renderer",
                    str(
                        checkout_dir
                        / "guides"
                        / "precise-prefix-cache-aware"
                        / "scheduler"
                        / "patches"
                        / "uds-tokenizer"
                        / "post-renderer.sh"
                    ),
                ]
            )

        if manifests_dir is not None:
            step(f"Capturing rendered manifests in {manifests_dir}")
            _capture_recipe_inputs(
                plan=plan,
                scheduler_values_file=scheduler_values_file,
                gateway_dir=gateway_dir,
                overlay_dir=overlay_dir,
                render_dir=render_dir,
                manifests_dir=manifests_dir,
                router_chart=router_chart,
            )

        step(
            f"Installing llm-d recipe scheduler {helm_args[2]} "
            f"into namespace {plan.deployment.namespace}"
        )
        _apply_runtime_pvc_manifests(plan, kubectl_cmd)
        run_command(helm_args, cwd=guide_dir, env=env)
        _ensure_epp_pprof_rbac(plan, kubectl_cmd)
        _apply_recipe_epp_podmonitor(plan, kubectl_cmd, router_chart=router_chart)

        if gateway_mode == "standalone" and not router_chart:
            # The official standalone chart renders the Envoy ConfigMap name from
            # values, but v1.5.0 still hard-codes the mounted volume reference to
            # "envoy". Patch the Deployment so parallel BenchFlow releases do not
            # fight over one shared ConfigMap.
            _patch_standalone_envoy_volume(plan, kubectl_cmd)

        if gateway_dir is not None:
            step(
                "Applying release-scoped llm-d gateway resources for "
                f"{plan.deployment.release_name} from {gateway_dir}"
            )
            run_command(
                [
                    kubectl_cmd,
                    "apply",
                    "-n",
                    plan.deployment.namespace,
                    "-k",
                    str(gateway_dir),
                ]
            )
        if render_dir is not None:
            step(f"Applying llm-d render tokenizer overlay from {render_dir}")
            run_command(
                [
                    kubectl_cmd,
                    "apply",
                    "-n",
                    plan.deployment.namespace,
                    "-k",
                    str(render_dir),
                ]
            )
        step(f"Applying llm-d modelserver overlay from {overlay_dir}")
        run_command(
            [
                kubectl_cmd,
                "apply",
                "-n",
                plan.deployment.namespace,
                "-k",
                str(overlay_dir),
            ]
        )
        success(
            f"Applied llm-d recipe resources for {plan.deployment.release_name} "
            f"in namespace {plan.deployment.namespace}"
        )
    else:
        if storage_offloading:
            raise CommandError(
                "llm-d storage_offloading requires the upstream recipe layout"
            )
        guide_layout = _llmd_guide_layout(plan)
        guide_dir = checkout_dir / "guides" / guide_layout["guide_dirname"]
        values_file = guide_dir / Path(guide_layout["model_values_relpath"])
        scheduler_values_file = guide_dir / Path(
            guide_layout["scheduler_values_relpath"]
        )
        if not values_file.exists():
            raise CommandError(f"expected llm-d guide file not found: {values_file}")
        if not scheduler_values_file.exists():
            raise CommandError(
                f"expected llm-d guide file not found: {scheduler_values_file}"
            )
        require_command("helmfile")

        step(f"Patching llm-d guide values for release {plan.deployment.release_name}")
        detail(f"Guide directory: {guide_dir}")
        values = _patch_values(plan, values_file)
        _patch_scheduler_values(plan, scheduler_values_file, recipe_layout=False)
        _apply_pipeline_labels(
            values,
            plan.deployment.release_name,
            execution_name,
            execution_backend="tekton",
        )
        values_file.write_text(
            yaml.safe_dump(values, sort_keys=False), encoding="utf-8"
        )

        env = {
            **os.environ,
            "HOME": "/tmp",
            "HELM_CACHE_HOME": "/tmp/.cache/helm",
            "HELM_CONFIG_HOME": "/tmp/.config/helm",
            "HELM_DATA_HOME": "/tmp/.local/share/helm",
            "HELM_PLUGINS": "/tmp/.local/share/helm/plugins",
            "RELEASE_NAME_POSTFIX": plan.deployment.release_name,
            "HELMFILE_ENVIRONMENT": _environment_name(plan),
        }

        step("Initializing helmfile plugins")
        run_command(["helmfile", "init", "--force"], cwd=guide_dir, env=env)

        if manifests_dir is not None:
            step(f"Capturing rendered manifests in {manifests_dir}")
            _capture_manifests(
                guide_dir,
                manifests_dir,
                plan.deployment.namespace,
                env,
                model_values_relpath=guide_layout["model_values_relpath"],
            )

        step(
            f"Applying helmfile environment {env['HELMFILE_ENVIRONMENT']} "
            f"into namespace {plan.deployment.namespace}"
        )
        _apply_runtime_pvc_manifests(plan, kubectl_cmd)
        run_command(
            [
                "helmfile",
                "-e",
                env["HELMFILE_ENVIRONMENT"],
                "apply",
                "-n",
                plan.deployment.namespace,
                "--skip-deps=false",
                "--suppress-secrets",
            ],
            cwd=guide_dir,
            env=env,
        )
        _ensure_gaie_rbac(plan, kubectl_cmd)
        _ensure_epp_pprof_rbac(plan, kubectl_cmd)
        step(f"Applying HTTPRoute llm-d-{plan.deployment.release_name}")
        _create_httproute(plan, kubectl_cmd)
        success(
            f"Applied llm-d releases for {plan.deployment.release_name} in namespace "
            f"{plan.deployment.namespace}"
        )

    if verify:
        _verify_deployment(
            plan,
            verify_timeout_seconds,
            recipe_layout=recipe_layout,
            router_chart=router_chart,
            render_required=render_dir is not None,
        )

    if created_tempdir:
        return checkout_root
    return checkout_root.resolve()
