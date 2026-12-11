from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import yaml

from .install import BootstrapContext
from .cluster import CommandError
from .ui import detail, step


DCGM_EXPORTER_SERVICE_TIMEOUT_SECONDS = 300


def apply_manifest_tree(ctx: BootstrapContext, root_dir: Path, label: str) -> None:
    step(f"Applying {label}")
    for manifest in sorted(root_dir.rglob("*.yaml")):
        detail(str(manifest.relative_to(root_dir)))
        ctx._oc(
            "apply",
            "-n",
            ctx.options.namespace,
            "-f",
            str(manifest),
            retry=True,
            description=f"applying {manifest.relative_to(root_dir)}",
            echo_output=True,
        )


def apply_workspace_pvcs(ctx: BootstrapContext) -> None:
    variables = {
        "MODELS_PVC": ctx.options.models_pvc,
        "RESULTS_PVC": ctx.options.results_pvc,
        "MODELS_STORAGE_ACCESS_MODE": ctx.options.models_storage_access_mode,
        "MODELS_STORAGE_CLASS": ctx.options.models_storage_class,
        "MODELS_STORAGE_SIZE": ctx.options.models_storage_size,
        "RESULTS_STORAGE_ACCESS_MODE": ctx.options.results_storage_access_mode,
        "RESULTS_STORAGE_CLASS": ctx.options.results_storage_class,
        "RESULTS_STORAGE_SIZE": ctx.options.results_storage_size,
    }
    documents = ctx._render_asset_documents("workspaces/pvcs.yaml", variables)
    for document in documents:
        name = str(document.get("metadata", {}).get("name") or "")
        purpose = document["metadata"]["labels"]["benchflow.io/purpose"]
        is_model = purpose == "model-cache"
        enabled = (
            ctx.options.install_models_storage
            if is_model
            else ctx.options.install_results_storage
        )
        if not enabled:
            continue
        storage = (
            ctx.options.models_storage_class
            if is_model
            else ctx.options.results_storage_class
        )

        def check_class():
            if storage:
                ctx.ensure_storage_class(storage, name)
            else:
                ctx.default_storage_class()

        document["metadata"]["namespace"] = ctx.options.namespace
        claim = ctx.create_if_missing(document, before_create=check_class)
        location = f"{ctx.options.namespace}/{name}"
        if (
            claim["metadata"].get("deletionTimestamp")
            or claim.get("status", {}).get("phase") == "Lost"
        ):
            raise CommandError(
                f"PVC {location} is terminating or lost. Select a usable claim."
            )
        if claim.get("spec", {}).get("volumeMode", "Filesystem") != "Filesystem":
            raise CommandError(
                f"PVC {location} must expose a filesystem for BenchFlow workloads"
            )


def apply_cluster_monitoring_rbac(ctx: BootstrapContext) -> None:
    step("Applying cluster monitoring RBAC")
    if not ctx._resource_exists("get", "clusterrole", "cluster-monitoring-view"):
        raise CommandError(
            "required ClusterRole not found: cluster-monitoring-view. "
            "This BenchFlow MVP expects OpenShift cluster monitoring to be available."
        )

    ctx._apply_asset_documents(
        "rbac/runner-cluster-monitoring-view.yaml",
        namespace=None,
        description="applying cluster monitoring RBAC",
        variables=ctx._base_asset_variables(),
    )


def apply_cluster_monitoring_config(ctx: BootstrapContext) -> None:
    step("Enabling user workload monitoring")
    if not ctx._resource_exists("get", "namespace", "openshift-monitoring"):
        raise CommandError(
            "required namespace not found: openshift-monitoring. "
            "BenchFlow expects OpenShift cluster monitoring to be available."
        )

    data: dict[str, str] = {}
    if ctx._resource_exists(
        "get",
        "configmap",
        "cluster-monitoring-config",
        "-n",
        "openshift-monitoring",
    ):
        configmap = ctx._oc_json(
            "get",
            "configmap",
            "cluster-monitoring-config",
            "-n",
            "openshift-monitoring",
            retry=True,
            description="reading cluster monitoring config",
        )
        data = dict(configmap.get("data") or {})

    config = yaml.safe_load(data.get("config.yaml") or "{}") or {}
    if not isinstance(config, dict):
        raise CommandError(
            "openshift-monitoring/cluster-monitoring-config data.config.yaml must be a YAML mapping"
        )

    if config.get("enableUserWorkload") is True:
        detail("User workload monitoring is already enabled")
    else:
        config["enableUserWorkload"] = True
        data["config.yaml"] = yaml.safe_dump(config, sort_keys=False)
        ctx._apply_documents(
            [
                {
                    "apiVersion": "v1",
                    "kind": "ConfigMap",
                    "metadata": {
                        "name": "cluster-monitoring-config",
                        "namespace": "openshift-monitoring",
                    },
                    "data": data,
                }
            ],
            namespace=None,
            description="enabling user workload monitoring",
        )


def _dcgm_exporter_metrics_enabled(cluster_policy: dict[str, Any]) -> bool:
    spec = cluster_policy.get("spec") or {}
    if not isinstance(spec, dict):
        return False
    dcgm = spec.get("dcgm") or {}
    dcgm_exporter = spec.get("dcgmExporter") or {}
    service_monitor = (
        dcgm_exporter.get("serviceMonitor") if isinstance(dcgm_exporter, dict) else {}
    ) or {}
    return (
        isinstance(dcgm, dict)
        and isinstance(dcgm_exporter, dict)
        and isinstance(service_monitor, dict)
        and dcgm.get("enabled") is True
        and dcgm_exporter.get("enabled") is True
        and service_monitor.get("enabled") is True
    )


def _ensure_dcgm_exporter_metrics_enabled(ctx: BootstrapContext) -> bool:
    if not ctx._resource_exists("get", "crd", "clusterpolicies.nvidia.com"):
        detail(
            "Skipping DCGM exporter configuration because ClusterPolicy CRD is unavailable"
        )
        return False
    if not ctx._resource_exists(
        "get", "clusterpolicy.nvidia.com", "gpu-cluster-policy"
    ):
        detail(
            "Skipping DCGM exporter configuration because ClusterPolicy/gpu-cluster-policy does not exist"
        )
        return False

    cluster_policy = ctx._oc_json(
        "get",
        "clusterpolicy.nvidia.com",
        "gpu-cluster-policy",
        retry=True,
        description="reading NVIDIA GPU ClusterPolicy",
    )
    if _dcgm_exporter_metrics_enabled(cluster_policy):
        detail(
            "DCGM exporter metrics are already enabled in the NVIDIA GPU ClusterPolicy"
        )
        return True

    step("Enabling DCGM exporter metrics in the NVIDIA GPU ClusterPolicy")
    patch = {
        "spec": {
            "dcgm": {"enabled": True},
            "dcgmExporter": {
                "enabled": True,
                "serviceMonitor": {"enabled": True},
            },
        }
    }
    ctx._oc(
        "patch",
        "clusterpolicy.nvidia.com",
        "gpu-cluster-policy",
        "--type=merge",
        "-p",
        json.dumps(patch),
        retry=True,
        description="enabling DCGM exporter metrics",
        echo_output=True,
    )
    return True


def _wait_for_dcgm_exporter_service(ctx: BootstrapContext) -> bool:
    deadline = time.time() + DCGM_EXPORTER_SERVICE_TIMEOUT_SECONDS
    while time.time() < deadline:
        if ctx._resource_exists(
            "get",
            "service",
            "nvidia-dcgm-exporter",
            "-n",
            ctx.gpu_operator_namespace,
        ):
            return True
        time.sleep(5)
    return False


def apply_gpu_metrics_monitoring(ctx: BootstrapContext) -> None:
    dcgm_exporter_expected = _ensure_dcgm_exporter_metrics_enabled(ctx)

    if not ctx._resource_exists("get", "crd", "servicemonitors.monitoring.coreos.com"):
        detail("Skipping DCGM ServiceMonitor because ServiceMonitor CRD is unavailable")
        return
    if not ctx._resource_exists("get", "namespace", ctx.gpu_operator_namespace):
        detail(
            f"Skipping DCGM ServiceMonitor because namespace {ctx.gpu_operator_namespace} does not exist"
        )
        return
    if not ctx._resource_exists(
        "get",
        "service",
        "nvidia-dcgm-exporter",
        "-n",
        ctx.gpu_operator_namespace,
    ):
        if dcgm_exporter_expected:
            detail(
                "Waiting for service/nvidia-dcgm-exporter after enabling DCGM exporter metrics"
            )
            if _wait_for_dcgm_exporter_service(ctx):
                detail("DCGM exporter service is present")
            else:
                detail(
                    "Skipping DCGM ServiceMonitor because service/nvidia-dcgm-exporter did not become available"
                )
                return
        else:
            detail(
                "Skipping DCGM ServiceMonitor because service/nvidia-dcgm-exporter does not exist"
            )
            return

    if not ctx._resource_exists(
        "get",
        "service",
        "nvidia-dcgm-exporter",
        "-n",
        ctx.gpu_operator_namespace,
    ):
        detail(
            "Skipping DCGM ServiceMonitor because service/nvidia-dcgm-exporter does not exist"
        )
        return

    step("Applying DCGM metrics ServiceMonitor")
    ctx._apply_asset_documents(
        "monitoring/nvidia-dcgm-exporter-servicemonitor.yaml",
        namespace=None,
        description="applying DCGM metrics ServiceMonitor",
        variables=ctx._base_asset_variables(),
    )


def apply_rook_ceph_metrics_monitoring(ctx: BootstrapContext) -> None:
    if not ctx._resource_exists("get", "crd", "servicemonitors.monitoring.coreos.com"):
        detail(
            "Skipping Rook-Ceph ServiceMonitor because ServiceMonitor CRD is unavailable"
        )
        return
    if not ctx._resource_exists("get", "namespace", "rook-ceph"):
        detail(
            "Skipping Rook-Ceph ServiceMonitor because namespace rook-ceph does not exist"
        )
        return
    if not ctx._resource_exists("get", "service", "rook-ceph-mgr", "-n", "rook-ceph"):
        detail(
            "Skipping Rook-Ceph ServiceMonitor because service/rook-ceph-mgr does not exist"
        )
        return

    step("Applying Rook-Ceph metrics ServiceMonitor")
    ctx._apply_asset_documents(
        "monitoring/rook-ceph-mgr-servicemonitor.yaml",
        namespace=None,
        description="applying Rook-Ceph metrics ServiceMonitor",
        variables=ctx._base_asset_variables(),
    )


def apply_runner_rbac(ctx: BootstrapContext) -> None:
    step("Applying runner RBAC")
    ctx._apply_asset_documents(
        "rbac/runner-namespaced.yaml",
        namespace=ctx.options.namespace,
        description="applying runner RBAC",
        variables=ctx._base_asset_variables(),
    )
    # The runner needs its grant before the first in-cluster Istio installation.
    ctx.ensure_namespace("istio-system")
    ctx._apply_asset_documents(
        "rbac/runner-istio-system.yaml",
        namespace=None,
        description="applying istio-system runner RBAC",
        variables=ctx._base_asset_variables(),
    )
    if ctx._resource_exists("get", "namespace", "openshift-ingress"):
        ctx._apply_asset_documents(
            "rbac/runner-gateway-filter.yaml",
            namespace=None,
            description="applying serving diagnostics RBAC",
            variables=ctx._base_asset_variables(),
        )
    if ctx._resource_exists("get", "namespace", "rook-ceph"):
        ctx._apply_asset_documents(
            "rbac/runner-rook-ceph-diagnostics.yaml",
            namespace=None,
            description="applying rook-ceph diagnostics RBAC",
            variables=ctx._base_asset_variables(),
        )
    else:
        detail(
            "Skipping rook-ceph diagnostics RBAC because namespace rook-ceph does not exist"
        )
    ctx._apply_asset_documents(
        "rbac/runner-cluster.yaml",
        namespace=None,
        description="applying runner cluster RBAC",
        variables=ctx._base_asset_variables(),
    )


def apply_hostpath_runtime_security(ctx: BootstrapContext) -> None:
    step("Applying managed hostPath runtime security")
    ctx._apply_asset_documents(
        "rbac/hostpath-runtime.yaml",
        namespace=None,
        description="applying managed hostPath runtime security",
        variables=ctx._base_asset_variables(),
    )


def apply_py_spy_security(ctx: BootstrapContext) -> None:
    ctx._apply_asset_documents(
        "rbac/py-spy-runtime.yaml",
        namespace=None,
        description="applying py-spy serving account and SCC",
        variables=ctx._base_asset_variables(),
    )
