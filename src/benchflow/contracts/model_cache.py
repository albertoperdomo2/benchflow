"""The model, claim and Kubernetes worker identity for an independent cache download."""

from dataclasses import dataclass, field
from typing import ClassVar

from .models import (
    ClusterTargetSpec,
    node_names,
    ExecutionSpec,
    Metadata,
    ModelSpec,
    ModelStorageSpec,
    resource_name,
)


@dataclass(slots=True)
class ModelWorkerResources:
    target_service_account: str = "benchflow-runner"
    hf_secret: str = "huggingface-token"


@dataclass(slots=True)
class ModelCacheRequest:
    metadata: Metadata
    model: ModelSpec
    storage: ModelStorageSpec
    namespace: str
    execution: ExecutionSpec
    target_cluster: ClusterTargetSpec
    resources: ModelWorkerResources = field(default_factory=ModelWorkerResources)
    excluded_helper_nodes: list[str] = field(default_factory=list)
    _namespace_explicit: bool = False
    ttl_seconds_after_finished: ClassVar[int] = 3600

    def to_dict(self) -> dict:
        return {
            "api_version": "benchflow.io/v1alpha1",
            "kind": "ModelCacheRequest",
            **(
                {"excluded_helper_nodes": self.excluded_helper_nodes}
                if self.excluded_helper_nodes
                else {}
            ),
            "metadata": {"name": self.metadata.name},
            "model": self.model.resolved_name(),
            "storage": {
                "pvc_name": self.storage.pvc_name,
                "cache_dir": self.storage.cache_dir,
                "model_subpath": self.storage.model_subpath,
            },
            "namespace": self.namespace,
            "execution": {"namespace": self.execution.namespace},
            "target_cluster": {
                key: value
                for key in ("name", "kubeconfig", "kubeconfig_secret")
                if (value := getattr(self.target_cluster, key))
            },
            "resources": {
                "hf_secret": self.resources.hf_secret,
                "target_service_account": self.resources.target_service_account,
            },
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "ModelCacheRequest":
        return cls(
            metadata=Metadata(
                name=resource_name(raw["metadata"]["name"], "metadata.name")
            ),
            model=ModelSpec(raw["model"]),
            storage=ModelStorageSpec.from_dict(raw["storage"]),
            namespace=resource_name(raw["namespace"], "namespace"),
            execution=ExecutionSpec.from_dict(raw["execution"]),
            target_cluster=ClusterTargetSpec(**raw["target_cluster"]),
            resources=ModelWorkerResources(
                **{
                    key: resource_name(value, key)
                    for key, value in raw["resources"].items()
                }
            ),
            excluded_helper_nodes=node_names(
                raw.get("excluded_helper_nodes", []), "excluded_helper_nodes"
            ),
            _namespace_explicit=True,
        )


def workload_namespace(source) -> str:
    return (
        source.namespace
        if isinstance(source, ModelCacheRequest)
        else source.deployment.namespace
    )


def model_storage(source) -> ModelStorageSpec:
    return (
        source.storage
        if isinstance(source, ModelCacheRequest)
        else source.deployment.model_storage
    )
