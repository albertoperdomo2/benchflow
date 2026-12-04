"""Platform-selected artifact collectors for model runtime containers."""

from pathlib import Path
from typing import Protocol

from ..contracts import ResolvedRunPlan
from ..ui import detail


class ArtifactCollector(Protocol):
    def collect(
        self, plan: ResolvedRunPlan, kubectl: str, output: Path, pods: dict[str, str]
    ) -> dict: ...


class TorchProfiles:
    def collect(self, plan, kubectl, output, pods):
        from ..artifacts import _collect_profiling_artifacts

        profiling = plan.execution.profiling
        collected = {}
        if profiling.enabled and profiling.backend == "torch":
            for pod in sorted(pods):
                count = _collect_profiling_artifacts(
                    kubectl, plan.deployment.namespace, pod, output
                )
                if count:
                    collected[pod] = count
        return {
            "profiling_pods": list(collected),
            "profiling_files": sum(collected.values()),
        }


class RuntimeDirectories:
    def collect(self, plan, kubectl, output, pods):
        from ..artifacts import _collect_runtime_artifact_directory

        sources = []
        if pods:
            for source in plan.deployment.runtime.artifact_directories:
                collected = {}
                for pod, container in sorted(pods.items()):
                    if not container:
                        detail(
                            f"Could not identify the model runtime container in {pod} for {source.name!r}"
                        )
                        continue
                    count = _collect_runtime_artifact_directory(
                        kubectl,
                        plan.deployment.namespace,
                        pod,
                        container,
                        output,
                        source,
                    )
                    if count:
                        collected[pod] = count
                sources.append(
                    {
                        "name": source.name,
                        "path": source.path,
                        "pods": list(collected),
                        "files": sum(collected.values()),
                    }
                )
        return {"runtime_artifacts": sources}
