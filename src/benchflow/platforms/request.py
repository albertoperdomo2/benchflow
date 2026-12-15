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
)
from ..contracts.platform import PlatformTarget
from ..config.profiles import named_document
from ..kube.namespaces import configure_profile_target, profile_target
from ..lmcache import configure_lmcache
from ..loaders import load_deployment_profile, load_tracing_spec


@dataclass(slots=True)
class PlatformDeployment(DeploymentProfileSpec):
    release_name: str | None = None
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
    model: ModelSpec | None
    metrics: PlatformMetrics

    def to_dict(self):
        data = asdict(self)
        data["execution"].pop("_namespace_explicit")
        data["deployment"].pop("_namespace_explicit")
        if self.model is None:
            data.pop("model")
        if not self.deployment.release_name:
            data["deployment"].pop("release_name")
        return {
            "api_version": "benchflow.io/v1alpha1",
            "kind": "PlatformRequest",
            **data,
        }

    @classmethod
    def from_dict(cls, data):
        metadata = data["metadata"]
        spec = dict(data["deployment"])
        release = spec.pop("release_name", None)
        model = data.get("model") or {}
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
            model=ModelSpec(**model) if model.get("name") else None,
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


def request_for_target(
    *, namespace: str | None, cluster: str | None, target_kubeconfig: Path | None
) -> PlatformTarget:
    execution, target = profile_target(namespace, cluster, target_kubeconfig)
    return configure_profile_target(
        PlatformTarget(
            execution,
            target,
            execution.namespace,
            NamespaceResources().target_service_account,
        )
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
    model = model.strip() if model else None
    execution, target = profile_target(namespace, cluster, target_kubeconfig)
    document = named_document(name, "deployment", profiles_dir)
    profile = load_deployment_profile(document.path, raw=document.data)
    cache_owner = (
        profile.metadata.name
        if profile.spec.options.get("lmcache") is not None
        else None
    )
    deployment = _deployment(profile, cache_owner, execution.namespace)
    tracing = TracingSpec()
    if action == "setup" and metrics_profile:
        document = named_document(metrics_profile, "metrics", profiles_dir)
        tracing = load_tracing_spec(
            document.data["spec"].get("tracing"), "spec.tracing"
        )
    if action != "status" and deployment.platform == "vllm":
        raise ValidationError(
            "The direct vLLM platform has no shared prerequisites to manage. Use bflow deploy for its release."
        )
    if action == "setup" and cache_owner is not None:
        if not model:
            raise ValidationError(
                "LMCache platform setup requires --model for the cache identity"
            )
        deployment = configure_lmcache(
            deployment, model_name=model, namespace=execution.namespace
        )
    return configure_profile_target(
        PlatformRequest(
            metadata=profile.metadata,
            deployment=deployment,
            execution=execution,
            target_cluster=target,
            resources=NamespaceResources(),
            service_account="benchflow-runner",
            model=ModelSpec(name=model) if model else None,
            metrics=PlatformMetrics(tracing),
        ),
        configure_services=action == "setup",
    )
