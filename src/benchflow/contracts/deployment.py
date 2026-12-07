"""Portable identity for a deployment. The owner ConfigMap stores the full plan."""

from dataclasses import asdict, dataclass, field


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
    manifest_digest: str = ""
    schema_version: int = 1
    # On a direct unmanaged target the owner is stored there, too. The file is
    # only a local connection hint; credentials never enter the reference.
    owner_kubeconfig: str = ""

    def to_dict(self):
        return asdict(self)
