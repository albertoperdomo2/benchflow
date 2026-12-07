"""A durable request for target-wide platform work, independent of experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

from ..contracts.models import (
    ClusterTargetSpec,
    DeploymentProfileSpec,
    ExecutionSpec,
    Metadata,
    ModelSpec,
    NamespaceResources,
    TracingSpec,
    ValidationError,
    resource_name,
)
from ..kube.namespaces import configure_plan
from ..lmcache import configure_lmcache
from ..loaders import ProfileCatalog, load_deployment_profile


@dataclass(slots=True)
class PlatformDeployment(DeploymentProfileSpec):
    release_name: str = ""
    _namespace_explicit: bool = False


@dataclass(slots=True)
class PlatformMetrics:
    tracing: TracingSpec


@dataclass(slots=True)
class PlatformRequest:
    metadata: Metadata
    deployment: PlatformDeployment
    execution: ExecutionSpec
    target_cluster: ClusterTargetSpec
    resources: NamespaceResources
    service_account: str
    model: ModelSpec
    metrics: PlatformMetrics

    def to_dict(self):
        data = asdict(self)
        data["execution"].pop("_namespace_explicit")
        data["deployment"].pop("_namespace_explicit")
        return {
            "api_version": "benchflow.io/v1alpha1",
            "kind": "PlatformRequest",
            **data,
        }

    @classmethod
    def from_dict(cls, data):
        metadata = data["metadata"]
        spec = dict(data["deployment"])
        release = spec.pop("release_name")
        profile = load_deployment_profile(
            Path(metadata["name"]),
            raw={"kind": "DeploymentProfile", "metadata": metadata, "spec": spec},
        )
        return cls(
            metadata=profile.metadata,
            deployment=_deployment(profile, release, spec["namespace"]),
            execution=ExecutionSpec.from_dict(data["execution"]),
            target_cluster=ClusterTargetSpec(**data["target_cluster"]),
            resources=NamespaceResources.from_dict(data["resources"]),
            service_account=data["service_account"],
            model=ModelSpec(**data["model"]),
            metrics=PlatformMetrics(TracingSpec(**data["metrics"]["tracing"])),
        )


def _deployment(profile, release, namespace):
    spec = {
        field.name: getattr(profile.spec, field.name)
        for field in fields(DeploymentProfileSpec)
    }
    spec["namespace"] = profile.spec.namespace or namespace
    return PlatformDeployment(
        **spec, release_name=release, _namespace_explicit=bool(profile.spec.namespace)
    )


def request_for_profile(
    name: str,
    *,
    action: str,
    profiles_dir: Path | None,
    metrics_profile: str | None,
    model: str | None,
    namespace: str | None,
    cluster: str | None,
    target_kubeconfig: Path | None,
) -> PlatformRequest:
    if cluster and target_kubeconfig:
        raise ValidationError("Choose either --cluster or --target-kubeconfig")
    execution = ExecutionSpec(
        namespace=resource_name(namespace or "benchflow", "namespace"),
        _namespace_explicit=bool(namespace),
    )
    kinds = ("deployment", "metrics") if metrics_profile else ("deployment",)
    catalog = ProfileCatalog.load(profiles_dir, kinds=kinds)
    profile = catalog.require_deployment(name)
    deployment = _deployment(profile, name, execution.namespace)
    tracing = (
        catalog.require_metrics(metrics_profile).spec.tracing
        if metrics_profile
        else TracingSpec()
    )
    if action != "status" and deployment.platform == "vllm":
        raise ValidationError(
            "The direct vLLM platform has no shared prerequisites to manage. Use bflow deploy for its release."
        )
    if action == "setup":
        if deployment.options.get("lmcache") is not None and not model:
            raise ValidationError(
                "LMCache platform setup requires --model for the cache identity"
            )
        deployment = configure_lmcache(
            deployment, model_name=model or "", namespace=execution.namespace
        )
    target = ClusterTargetSpec(
        name=resource_name(cluster, "cluster") if cluster else "",
        kubeconfig=str(target_kubeconfig.resolve()) if target_kubeconfig else "",
        coordination_namespace=execution.namespace,
    )
    plan = configure_plan(
        PlatformRequest(
            metadata=profile.metadata,
            deployment=deployment,
            execution=execution,
            target_cluster=target,
            resources=NamespaceResources(),
            service_account="benchflow-runner",
            model=ModelSpec(name=model or ""),
            metrics=PlatformMetrics(tracing),
        ),
        configure_services=action == "setup",
    )
    if cluster and cluster != "local" and not plan.target_cluster.kubeconfig_secret:
        raise ValidationError(
            f"Target {cluster!r} is not registered in {plan.execution.namespace!r}"
        )
    return plan
