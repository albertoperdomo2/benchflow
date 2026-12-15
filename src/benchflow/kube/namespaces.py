"""Namespace configuration written by onboarding and read during live plan resolution."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from ..cluster import require_any_command, run_command
from ..config.targets import default_cluster, default_namespace
from ..contracts.deployment import DeploymentRequest
from ..contracts.model_cache import (
    ModelCacheRequest,
    ModelWorkerResources,
    model_storage,
    workload_namespace,
)
from ..contracts.platform import PlatformTarget
from ..contracts.models import (
    ClusterTargetSpec,
    pvc_name,
    ExecutionSpec,
    ResolvedDeployment,
    NamespaceResources,
    ResolvedRunPlan,
    ValidationError,
    resource_name,
)

if TYPE_CHECKING:
    from ..platforms.request import PlatformRequest

_Plan = TypeVar(
    "_Plan",
    ResolvedRunPlan,
    DeploymentRequest,
    "PlatformRequest",
    PlatformTarget,
    ModelCacheRequest,
)

CONFIG_NAME = "benchflow-config"
TARGETS_NAME = "benchflow-targets"
NAMESPACES_NAME = "benchflow-namespaces"
TARGET_REGISTRATION_NAME = "benchflow-target-registration"
TARGET_REGISTRATION_NAMESPACE = "kube-public"


def config_data(namespace: str, name: str) -> dict[str, str] | None:
    binary = require_any_command("oc", "kubectl")
    result = run_command(
        [
            binary,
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
    if not result.stdout.strip():
        return None
    return json.loads(result.stdout).get("data") or {}


def current_namespace() -> str:
    """Read the caller's execution namespace without contacting the Kubernetes API."""
    pod_namespace = Path("/var/run/secrets/kubernetes.io/serviceaccount/namespace")
    if pod_namespace.is_file():
        return pod_namespace.read_text().strip() or "benchflow"
    if not (shutil.which("oc") or shutil.which("kubectl")):
        return "benchflow"
    binary = require_any_command("oc", "kubectl")
    result = run_command(
        [binary, "config", "view", "--minify", "-o", "jsonpath={..namespace}"],
        capture_output=True,
        check=False,
    )
    if result.returncode:
        return "benchflow"
    return result.stdout.strip() or "benchflow"


def configure_plan(
    plan: _Plan,
    *,
    config: dict[str, str] | None = None,
    configure_services: bool = True,
) -> _Plan:
    if plan.target_cluster.kubeconfig and not plan.target_cluster.kubeconfig_secret:
        # A local file selects credentials directly. Mutations check the target's
        # registration marker before treating it as unmanaged.
        return plan
    execution = plan.execution.namespace
    if config is None:
        if not (
            os.environ.get("KUBERNETES_SERVICE_HOST")
            or os.environ.get("KUBECONFIG")
            or (Path.home() / ".kube/config").is_file()
        ):
            return plan
        if not shutil.which("oc") and not shutil.which("kubectl"):
            return plan
        if not plan.execution._namespace_explicit:
            selected = current_namespace()
            if selected:
                config = config_data(selected, CONFIG_NAME)
                if config is not None:
                    execution = selected
        if config is None:
            config = config_data(execution, CONFIG_NAME)
    if not config:
        return plan
    name = (
        plan.target_cluster.name
        or plan.target_cluster.kubeconfig_secret
        or config.get("default-target", "local")
    )
    registration = config.get(f"target.{name}")
    if not registration:
        if plan.target_cluster.kubeconfig and not plan.target_cluster.kubeconfig_secret:
            return plan
        raise ValidationError(
            f"Target {name!r} is not onboarded in namespace {execution}"
        )
    target = json.loads(registration)
    execution_spec = replace(plan.execution, namespace=execution)
    target_spec = replace(
        plan.target_cluster,
        name=name,
        grafana_url=target.get("grafana_url", ""),
        coordination_namespace=resource_name(
            target["coordination_namespace"], "coordination_namespace"
        ),
        kubeconfig_secret=target.get("secret", ""),
        host_aliases=target.get("host_aliases") or plan.target_cluster.host_aliases,
    )
    workload = target["deployment_namespace"]
    if not isinstance(plan, PlatformTarget):
        namespace_settings = (
            plan if isinstance(plan, ModelCacheRequest) else plan.deployment
        )
        if namespace_settings._namespace_explicit:
            workload = workload_namespace(plan)
    binding = json.loads(config.get(f"workload.{name}.{workload}") or "{}")
    if not binding and workload != target["deployment_namespace"]:
        raise ValidationError(
            f"Target {name!r} is onboarded for {target['deployment_namespace']!r} in {execution}"
        )
    configured = json.loads(config.get("resources", "{}"))
    runner = binding.get("target_service_account") or configured.get(
        "target_service_account"
    )
    if isinstance(plan, PlatformTarget):
        return replace(
            plan,
            execution=execution_spec,
            target_cluster=target_spec,
            runner_namespace=resource_name(workload, "runner_namespace"),
            runner_service_account=resource_name(
                runner or plan.runner_service_account, "target_service_account"
            ),
        )
    storage = model_storage(plan)
    model_claim = (
        (binding.get("models_pvc") or config.get("models-pvc"))
        if storage.pvc_name == "models-storage"
        else None
    )
    storage = replace(
        storage, pvc_name=pvc_name(model_claim or storage.pvc_name, "models_pvc")
    )
    if isinstance(plan, ModelCacheRequest):
        return replace(
            plan,
            namespace=workload,
            storage=storage,
            execution=execution_spec,
            target_cluster=target_spec,
            resources=ModelWorkerResources(
                target_service_account=resource_name(
                    runner or plan.resources.target_service_account,
                    "target_service_account",
                ),
                hf_secret=resource_name(
                    configured.get("hf_secret") or plan.resources.hf_secret, "hf_secret"
                ),
            ),
        )
    resources = NamespaceResources.from_dict(configured)
    if binding:
        resources = replace(
            resources,
            target_results_pvc=binding["target_results_pvc"],
            target_service_account=binding["target_service_account"],
        )
    updates = {}
    if isinstance(plan.deployment, ResolvedDeployment):
        from ..plans import deployment_target

        updates["target"] = deployment_target(
            plan, namespace=workload, release_name=plan.deployment.release_name
        )
    deployment = replace(
        plan.deployment,
        namespace=workload,
        **updates,
        model_storage=storage,
    )
    if configure_services and deployment.options.get("lmcache") is not None:
        from ..lmcache import configure_lmcache

        deployment = configure_lmcache(
            deployment,
            model_name=plan.model.name,
            namespace=target["coordination_namespace"],
            previous_namespace=plan.target_cluster.coordination_namespace,
        )
    return replace(
        plan,
        deployment=deployment,
        resources=resources,
        execution=execution_spec,
        service_account=config.get("runner", plan.service_account),
        target_cluster=target_spec,
    )


def profile_target(
    namespace: str | None,
    cluster: str | None,
    target_kubeconfig: Path | None,
) -> tuple[ExecutionSpec, ClusterTargetSpec]:
    if cluster and target_kubeconfig:
        raise ValidationError("Choose either --cluster or --target-kubeconfig")
    namespace = namespace or default_namespace()
    if not target_kubeconfig:
        cluster = cluster or default_cluster()
    execution = ExecutionSpec(
        namespace=resource_name(namespace or "benchflow", "namespace"),
        _namespace_explicit=bool(namespace),
    )
    target = ClusterTargetSpec(
        name=resource_name(cluster, "cluster") if cluster else "",
        kubeconfig=str(target_kubeconfig.resolve()) if target_kubeconfig else "",
        coordination_namespace=execution.namespace,
    )
    return execution, target


def configure_profile_target(plan: _Plan, *, configure_services: bool = True) -> _Plan:
    cluster = plan.target_cluster.name
    plan = configure_plan(plan, configure_services=configure_services)
    if cluster and cluster != "local" and not plan.target_cluster.kubeconfig_secret:
        raise ValidationError(
            f"Target {cluster!r} is not registered in {plan.execution.namespace!r}"
        )
    return plan
