"""Target, execution namespace and runner used for target-wide platform operations."""

from dataclasses import dataclass
import re

from .models import ClusterTargetSpec, ExecutionSpec, ValidationError, resource_name


@dataclass(slots=True)
class PlatformTarget:
    execution: ExecutionSpec
    target_cluster: ClusterTargetSpec
    runner_namespace: str
    runner_service_account: str
    expected_setup_digest: str | None = None

    def to_dict(self) -> dict:
        target = self.target_cluster
        return {
            "api_version": "benchflow.io/v1alpha1",
            "kind": "PlatformTarget",
            "execution": {
                "namespace": self.execution.namespace,
                "priority": self.execution.priority,
            },
            "target_cluster": {
                key: value
                for key in (
                    "coordination_namespace",
                    "name",
                    "kubeconfig",
                    "kubeconfig_secret",
                )
                if (value := getattr(target, key))
            },
            "runner_namespace": self.runner_namespace,
            "runner_service_account": self.runner_service_account,
            **(
                {"expected_setup_digest": self.expected_setup_digest}
                if self.expected_setup_digest
                else {}
            ),
        }

    @classmethod
    def from_dict(cls, data: dict):
        digest = data.get("expected_setup_digest")
        if digest is not None and (
            not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
        ):
            raise ValidationError("Invalid recorded platform setup digest")
        return cls(
            execution=ExecutionSpec.from_dict(data["execution"]),
            target_cluster=ClusterTargetSpec(**data["target_cluster"]),
            runner_namespace=resource_name(
                data["runner_namespace"], "runner_namespace"
            ),
            runner_service_account=resource_name(
                data["runner_service_account"], "runner_service_account"
            ),
            expected_setup_digest=digest,
        )
