"""Portable deployment identities and sealed, deployment-only configuration."""

from dataclasses import asdict, dataclass, field


from .models import (
    ClusterTargetSpec,
    ExecutionSpec,
    Metadata,
    ModelSpec,
    NamespaceResources,
    ResolvedDeployment,
    ResolvedRunPlan,
    ServingInstrumentation,
)


@dataclass(slots=True)
class DeploymentRequest:
    """The configuration needed to own, recover and probe one serving release."""

    metadata: Metadata
    deployment_profile: str
    metrics_profile: str | None
    model: ModelSpec
    deployment: ResolvedDeployment
    execution: ExecutionSpec
    target_cluster: ClusterTargetSpec
    instrumentation: ServingInstrumentation
    service_account: str = "benchflow-runner"
    resources: NamespaceResources = field(default_factory=NamespaceResources)
    ttl_seconds_after_finished: int = 3600

    @property
    def metrics(self) -> ServingInstrumentation:
        return self.instrumentation

    def to_dict(self) -> dict:
        data = asdict(self)
        data["deployment"].pop("_namespace_explicit")
        data["execution"].pop("_namespace_explicit")
        data["execution"]["profiling"] = self.execution.profiling.to_dict()
        return {
            "api_version": "benchflow.io/v1alpha1",
            "kind": "DeploymentRequest",
            **data,
        }


DeploymentSource = ResolvedRunPlan | DeploymentRequest


def source_labels(plan: DeploymentSource) -> dict[str, str]:
    if isinstance(plan, DeploymentRequest):
        return {"benchflow.io/release": plan.deployment.release_name}
    return {"benchflow.io/experiment": plan.metadata.name}


@dataclass
class DeploymentRef:
    release: str
    namespace: str
    coordination_namespace: str
    deployment_namespace: str
    platform: str
    target: str
    setup_key: str
    plan_digest: str
    input_digest: str
    scope: str
    reservation: str = ""
    execution: str = ""
    phase: str = "Requested"
    resources: list[dict] = field(default_factory=list)
    node_leases: list[dict] = field(default_factory=list)
    dra_nodes: list[str] = field(default_factory=list)
    dra_cleanup_pending: bool = False
    manifest_digest: str = ""
    schema_version: int = 1
    # On a direct unmanaged target the owner is stored there, too. The file is
    # only a local connection hint; credentials never enter the reference.
    owner_kubeconfig: str = ""

    def to_dict(self):
        document = asdict(self)
        if not self.dra_nodes:
            document.pop("dra_nodes")
        if not self.dra_cleanup_pending:
            document.pop("dra_cleanup_pending")
        return document
