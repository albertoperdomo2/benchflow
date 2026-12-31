from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..assets import render_jinja_text
from ..cluster import (
    CommandError,
    require_any_command,
    run_command,
    run_json_command,
)
from ..llmd_layout import recipe_gateway_name as _llmd_recipe_gateway_name
from ..llmd_epp import resolve_llmd_epp_identity
from ..llmd_layout import LLMD_REVISION_ANNOTATION, router_release_name
from ..features.pods import patch_runtime_pod
from ..profiling.nsys import enabled as nsys_enabled
from ..serving_diagnostics import (
    diagnostics_enabled,
    epp_node_name,
    gateway_access_log_manifest,
)
from ..gpu_resources import gpu_count_per_replica
from ..contracts.deployment import DeploymentRequest, DeploymentSource
from ..contracts.models import (
    model_storage_relative_path,
    sanitize_name,
)
from ..placement import runtime_node_selector, runtime_topology_spread_constraints
from ..renderers.deployment import render_runtime_pvc_manifests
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
    container: dict[str, Any], plan: DeploymentSource, *, role: str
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


def _apply_pd_proxy_tracing(container: dict[str, Any], plan: DeploymentSource) -> None:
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


def _patch_pd_tracing_sources(guide_dir: Path, plan: DeploymentSource) -> None:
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
                patch_runtime_pod(container, pod_spec, plan)
                changed = True
        if changed:
            path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")


def _llmd_recipe_router_layout_available(checkout_dir: Path) -> bool:
    return (
        checkout_dir / "guides" / "recipes" / "router" / "base.values.yaml"
    ).exists()


def _llmd_recipe_guide_name(plan: DeploymentSource) -> str:
    mode = str(plan.deployment.mode or "").strip()
    if mode == "precise-prefix-cache":
        return "precise-prefix-cache-routing"
    return "optimized-baseline"


def _llmd_recipe_scheduler_values_path(
    checkout_dir: Path, plan: DeploymentSource
) -> Path:
    guide_name = _llmd_recipe_guide_name(plan)
    return checkout_dir / "guides" / guide_name / "router" / f"{guide_name}.values.yaml"


def _llmd_recipe_modelserver_overlay_dir(
    checkout_dir: Path, plan: DeploymentSource
) -> Path:
    guide_name = _llmd_recipe_guide_name(plan)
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


def _llmd_recipe_render_dir(checkout_dir: Path, plan: DeploymentSource) -> Path | None:
    if str(plan.deployment.mode or "").strip() != "precise-prefix-cache":
        return None
    render_dir = checkout_dir / "guides" / _llmd_recipe_guide_name(plan) / "render"
    if not render_dir.is_dir():
        return None  # Newer named refs can discover vLLM endpoints directly.
    if (render_dir / "deployment.yaml").is_file():
        raise CommandError(
            "The llm-d render overlay must use the model pods (v0.9.0 or newer)"
        )
    if (render_dir / "service.yaml").is_file():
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


def _llmd_recipe_modelserver_backend_dirs(plan: DeploymentSource) -> list[str]:
    if is_inference_sim_image(plan.deployment.runtime.image):
        return ["cpu/vllm"]
    tags = {} if isinstance(plan, DeploymentRequest) else plan.mlflow.tags
    accelerator = (
        str(tags.get("accelerator") or plan.deployment.options.get("accelerator") or "")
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


def _llmd_uses_nvidia_gpu(plan: DeploymentSource) -> bool:
    if is_inference_sim_image(plan.deployment.runtime.image):
        return False
    return any(
        backend.startswith("gpu/")
        for backend in _llmd_recipe_modelserver_backend_dirs(plan)
    )


def _llmd_model_label_value(plan: DeploymentSource) -> str:
    # Kubernetes label values must be DNS-like and cannot contain the raw model
    # identifier when it includes characters such as "/".
    return sanitize_name(plan.model.resolved_name(), max_length=63)


def _epp_pprof_rbac_name(release_name: str) -> str:
    suffix = hashlib.sha1(release_name.encode("utf-8")).hexdigest()[:10]
    return f"benchflow-epp-pprof-{suffix}"


def _model_uri(plan: DeploymentSource) -> str:
    storage = plan.deployment.model_storage
    return (
        f"pvc://{storage.pvc_name}/{model_storage_relative_path(storage, plan.model)}"
    )


def _model_mount_path(plan: DeploymentSource) -> str:
    storage = plan.deployment.model_storage
    return f"{storage.mount_path.rstrip('/')}/{model_storage_relative_path(storage, plan.model)}"


def _cuda_visible_devices(tp: int) -> str:
    if tp <= 1:
        return "0"
    return ",".join(str(index) for index in range(tp))


def _recipe_modelserver_podmonitor_manifest(
    plan: DeploymentSource, guide_name: str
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


def render_storage_offloading_pvc(
    plan: DeploymentSource, config: dict[str, Any]
) -> dict:
    pvc_name = config["pvc_name"]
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
    return manifest


def _apply_runtime_resources(
    container: dict[str, Any],
    plan: DeploymentSource,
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
        gpu_count = str(gpu_count_per_replica(plan.deployment.runtime))
        resources.setdefault("requests", {})["nvidia.com/gpu"] = gpu_count
        resources.setdefault("limits", {})["nvidia.com/gpu"] = gpu_count


def _openshift_range_start(raw: str) -> int | None:
    value = str(raw or "").strip().split("/", 1)[0]
    if not value:
        return None
    try:
        resolved = int(value)
    except ValueError:
        return None
    return resolved if resolved >= 0 else None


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


def _openshift_runtime_security_context(annotations: dict[str, str]) -> dict[str, Any]:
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


def _managed_hostpath_annotations(plan: DeploymentSource) -> dict[str, str]:
    if not plan.deployment.runtime.host_paths:
        return {}
    annotations = _openshift_namespace_annotations(plan.deployment.namespace)
    if any(key.startswith("openshift.io/sa.scc.") for key in annotations):
        return annotations
    return {}


def _validate_managed_hostpath_runtime(
    plan: DeploymentSource, kubectl_cmd: str
) -> None:
    annotations = _managed_hostpath_annotations(plan)
    if not annotations:
        return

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
    container: dict[str, Any], pod_spec: dict[str, Any], plan: DeploymentSource
) -> None:
    runtime = plan.deployment.runtime
    annotations = _managed_hostpath_annotations(plan)
    if annotations:
        pod_spec["serviceAccountName"] = _MANAGED_HOSTPATH_RUNTIME_SERVICE_ACCOUNT
        # The service account selects the SCC at admission time only. Neither vLLM
        # nor the runtime mount needs in-cluster API credentials.
        pod_spec["automountServiceAccountToken"] = False
    elif runtime.service_account_name:
        pod_spec["serviceAccountName"] = runtime.service_account_name
    security_context = dict(pod_spec.get("securityContext") or {})
    if annotations:
        for key, value in _openshift_runtime_security_context(annotations).items():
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

    patch_runtime_pod(container, pod_spec, plan)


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


def _chart_scheduler_image(image: str) -> str:
    """Give tag-only chart values a unique, local stand-in for an OCI digest."""
    if "@" not in image:
        return image
    from ..replay.images import check_reference, image_repository

    check_reference(image, pinned=True)
    return f"{image_repository(image)}:benchflow-pin-{image.rsplit(':', 1)[-1]}"


def _split_image_reference(image: str) -> tuple[str, str, str]:
    trimmed = image.strip()
    if not trimmed:
        raise CommandError("scheduler image override is empty")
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


def _llmd_custom_epp_config_context(plan: DeploymentSource) -> dict[str, Any]:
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


def _render_llmd_custom_epp_config(plan: DeploymentSource) -> str:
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


def _llmd_epp_verbosity(plan: DeploymentSource) -> int | None:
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


def _llmd_epp_allow_experimental_plugins(plan: DeploymentSource) -> bool:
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
    plan: DeploymentSource,
    values_file: Path,
    *,
    render_service_name: str | None = None,
) -> None:
    values = yaml.safe_load(values_file.read_text(encoding="utf-8")) or {}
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
        raw_plugins_config = str(plugins_custom_config.get(plugins_config_name) or "")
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
        secret_ref["name"] = plan.resources.hf_secret
    _rewrite_huggingface_secret_refs(values, plan.resources.hf_secret)

    if plan.deployment.scheduler_image:
        image = epp.setdefault("image", {})
        components = _image_reference_components(
            _chart_scheduler_image(plan.deployment.scheduler_image)
        )
        image.update(
            {
                "registry": components["registry"],
                "repository": components["repository"],
                "tag": components["tag"],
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
    container: dict[str, Any], pod_spec: dict[str, Any], plan: DeploymentSource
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


def _rewrite_huggingface_secret_refs(value: Any, secret: str) -> None:
    if isinstance(value, dict):
        secret_ref = value.get("secretKeyRef")
        if isinstance(secret_ref, dict) and str(secret_ref.get("name") or "") in {
            "llm-d-hf-token",
            "huggingface-token",
        }:
            secret_ref["name"] = secret
        for child in value.values():
            _rewrite_huggingface_secret_refs(child, secret)
    elif isinstance(value, list):
        for child in value:
            _rewrite_huggingface_secret_refs(child, secret)


def _apply_recipe_storage_offloading(
    *,
    overlay_dir: Path,
    kustomization: dict[str, Any],
    patch: dict[str, Any],
    container: dict[str, Any],
    plan: DeploymentSource,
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
    plan: DeploymentSource, overlay_dir: Path
) -> None:
    guide_name = _llmd_recipe_guide_name(plan)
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
        secret_ref["name"] = plan.resources.hf_secret
        hf_token_rewritten = True
    effective_env = {
        "CUDA_VISIBLE_DEVICES": _cuda_visible_devices(runtime.tensor_parallelism),
        **runtime.env,
    }
    existing_env.extend(
        {"name": key, "value": value} for key, value in sorted(effective_env.items())
    )
    if not hf_token_rewritten:
        existing_env.append(
            {
                "name": "HF_TOKEN",
                "valueFrom": {
                    "secretKeyRef": {
                        "name": plan.resources.hf_secret,
                        "key": "HF_TOKEN",
                    }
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


def _patch_recipe_gateway(plan: DeploymentSource, gateway_dir: Path) -> None:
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


def _patch_recipe_render_overlay(plan: DeploymentSource, render_dir: Path) -> None:
    service_path = render_dir / "service.yaml"
    service = yaml.safe_load(service_path.read_text())
    service["spec"]["selector"][_BENCHFLOW_RELEASE_LABEL] = plan.deployment.release_name
    service_path.write_text(yaml.safe_dump(service, sort_keys=False))
    path = render_dir / "kustomization.yaml"
    overlay = yaml.safe_load(path.read_text())
    overlay["namePrefix"] = f"{plan.deployment.release_name}-"
    path.write_text(yaml.safe_dump(overlay, sort_keys=False))


def render_epp_pprof_rbac(plan: DeploymentSource) -> list[dict]:
    if plan.metrics.epp_pprof is None:
        return []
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
                "name": plan.resources.target_service_account,
                "namespace": namespace,
            }
        ],
        "roleRef": {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "ClusterRole",
            "name": resource_name,
        },
    }
    return [role, binding]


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
        if (
            not item.get("metadata", {}).get("deletionTimestamp")
            and statuses
            and all(bool(status.get("ready")) for status in statuses)
        ):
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


def _gateway_exists(namespace: str, release_name: str, kubectl_cmd: str) -> bool:
    result = run_command(
        [
            kubectl_cmd,
            "get",
            "gateway",
            _llmd_recipe_gateway_name(release_name),
            "-n",
            namespace,
            "--ignore-not-found",
            "-o",
            "name",
        ],
        capture_output=True,
    )
    return bool(result.stdout.strip())


def _httproute_exists(
    namespace: str,
    release_name: str,
    kubectl_cmd: str,
) -> bool:
    route_name = router_release_name(release_name)
    result = run_command(
        [
            kubectl_cmd,
            "get",
            "httproute",
            route_name,
            "-n",
            namespace,
            "--ignore-not-found",
            "-o",
            "name",
        ],
        capture_output=True,
    )
    if result.stdout.strip():
        return True

    result = run_command(
        [
            kubectl_cmd,
            "get",
            "httproute",
            "-n",
            namespace,
            "-l",
            f"app.kubernetes.io/instance={router_release_name(release_name)}",
            "--ignore-not-found",
            "-o",
            "name",
        ],
        capture_output=True,
    )
    return bool(result.stdout.strip())


@dataclass(frozen=True)
class _Readiness:
    epp: tuple[bool, int, int]
    model: tuple[bool, int, int]
    gateway: bool
    route: bool

    @property
    def ready(self):
        return self.epp[0] and self.model[0] and self.gateway and self.route


def readiness(plan: DeploymentSource, kubectl: str) -> _Readiness:
    namespace, release = plan.deployment.namespace, plan.deployment.release_name
    standalone = plan.deployment.gateway == "standalone"
    model_selector = f"{_BENCHFLOW_RELEASE_LABEL}={release},{_BENCHFLOW_GUIDE_LABEL}={_llmd_recipe_guide_name(plan)}"
    selectors = _llmd_router_epp_selectors_for_release(
        namespace, release, plan.deployment.gateway, kubectl
    )
    return _Readiness(
        _pods_ready_any(namespace, selectors, kubectl),
        _pods_ready(namespace, model_selector, kubectl),
        standalone or _gateway_exists(namespace, release, kubectl),
        standalone or _httproute_exists(namespace, release, kubectl),
    )


def _verify_deployment(plan: DeploymentSource, timeout_seconds: int) -> None:
    kubectl = require_any_command("oc", "kubectl")
    namespace, release = plan.deployment.namespace, plan.deployment.release_name
    gateway = plan.deployment.gateway
    deadline = time.monotonic() + timeout_seconds
    last_snapshot = None
    step(f"Waiting for llm-d deployment {release} in namespace {namespace}")
    while time.monotonic() < deadline:
        snapshot = readiness(plan, kubectl)
        if snapshot != last_snapshot:
            detail(
                f"EPP {snapshot.epp[1]}/{snapshot.epp[2]} pods ready, model server {snapshot.model[1]}/{snapshot.model[2]} pods ready"
            )
            if gateway != "standalone":
                detail(
                    f"Gateway present: {snapshot.gateway}, HTTPRoute present: {snapshot.route}"
                )
            last_snapshot = snapshot
        if snapshot.ready:
            success(f"llm-d deployment {release} is ready")
            return
        time.sleep(10)
    raise CommandError(f"Timed out waiting for llm-d deployment {release}")


def render_llmd(plan: DeploymentSource, output: Path) -> list[dict]:
    """Build the release from a patched router-chart guide without contacting Kubernetes."""
    from ..llmd_layout import validate_repo_ref

    validate_repo_ref(plan.deployment.repo_ref)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bflow-llmd-guide-") as directory:
        return _build_llmd(plan, output, Path(directory) / "llm-d")


def _build_llmd(plan: DeploymentSource, output: Path, checkout: Path) -> list[dict]:
    revision = clone_repo(
        url=plan.deployment.repo_url,
        revision=plan.deployment.repo_ref,
        output_dir=checkout,
        delete_existing=True,
    )
    chart_path = None
    if replay := getattr(plan, "replay", None):
        from ..replay.llmd import chart_blob

        chart_path = chart_blob(replay.git)
    return _render_checkout(plan, output, checkout, revision, chart_path=chart_path)


def _render_checkout(
    plan: DeploymentSource,
    output: Path,
    checkout: Path,
    revision: str,
    *,
    chart_path: Path | None,
) -> list[dict]:
    (output / "llm-d-revision.txt").write_text(revision + "\n")
    if not _llmd_recipe_router_layout_available(checkout):
        raise CommandError(
            "llm-d deployment requires the v0.9.0 or newer router-chart recipe"
        )
    gateway = plan.deployment.gateway
    if gateway not in {"istio", "standalone"}:
        raise CommandError(f"Unsupported llm-d gateway {gateway!r}")
    guide = checkout / "guides" / _llmd_recipe_guide_name(plan)
    values = _llmd_recipe_scheduler_values_path(checkout, plan)
    model = _llmd_recipe_modelserver_overlay_dir(checkout, plan)
    renderer = _llmd_recipe_render_dir(checkout, plan)
    _patch_scheduler_values(
        plan,
        values,
        render_service_name=_llmd_recipe_render_service_name(
            plan.deployment.release_name
        )
        if renderer
        else None,
    )
    _patch_recipe_modelserver_overlay(plan, model)
    _patch_pd_tracing_sources(guide, plan)
    router = checkout / "guides/recipes/router"
    if chart_path is None:
        chart, version = _llmd_router_chart_settings(checkout, gateway)
        chart_args = [chart, "--version", version]
    else:
        chart_args = [str(chart_path.resolve())]
    argv = [
        "helm",
        "template",
        router_release_name(plan.deployment.release_name),
        *chart_args,
        "-n",
        plan.deployment.namespace,
        "-f",
        str(router / "base.values.yaml"),
        "-f",
        str(router / "features/monitoring.values.yaml"),
        "-f",
        str(values),
        "--set",
        f"provider.name={'none' if gateway == 'standalone' else 'istio'}",
    ]
    overlays = []
    if gateway == "istio":
        gateway_dir = _llmd_recipe_gateway_dir(checkout)
        _patch_recipe_gateway(plan, gateway_dir)
        overlays.append(gateway_dir)
        argv.extend(
            [
                "-f",
                str(router / "features/httproute-flags.yaml"),
                "--set",
                _llmd_router_httproute_gateway_override(plan.deployment.release_name),
            ]
        )
    if renderer:
        _patch_recipe_render_overlay(plan, renderer)
        overlays.append(renderer)
    overlays.append(model)
    if chart_path is not None:
        from ..replay.llmd import verify_local_overlays

        verify_local_overlays(checkout, overlays)
    docs = list(render_runtime_pvc_manifests(plan))
    config = _storage_offloading_config(plan)
    if config and config["type"] == STORAGE_OFFLOADING_TYPE_PVC:
        docs.append(render_storage_offloading_pvc(plan, config))
    for cmd in [argv, *(["kustomize", "build", str(path)] for path in overlays)]:
        result = run_command(cmd, cwd=guide, capture_output=True)
        docs.extend(
            doc
            for doc in yaml.safe_load_all(result.stdout)
            if doc
            and not (doc.get("metadata", {}).get("annotations") or {}).get(
                "helm.sh/hook"
            )
        )
    if "@" in (scheduler := plan.deployment.scheduler_image):
        from ..replay.images import image_fields

        chart_image = _chart_scheduler_image(scheduler)
        for obj, key in image_fields(docs):
            if obj[key] == chart_image:
                obj[key] = scheduler

    # Services stay with the release, including a retained deployment collected
    # later from another workspace. Stamp the revision actually used to render it.
    for doc in docs:
        if doc["kind"] == "Service":
            meta = doc["metadata"]
            meta.setdefault("labels", {})[_BENCHFLOW_RELEASE_LABEL] = (
                plan.deployment.release_name
            )
            meta.setdefault("annotations", {})[LLMD_REVISION_ANNOTATION] = revision
    return docs + render_epp_pprof_rbac(plan)
