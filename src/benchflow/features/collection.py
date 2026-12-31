"""Platform-selected artifact collectors for model runtime containers."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .runtime_artifacts import (
    collect_profiling_artifacts,
    collect_runtime_artifact_directory,
)
from .storage_diagnostics import (
    collect_cephfs_diagnostics,
    collect_storage_offloading_dir_size,
)

from ..contracts import ResolvedRunPlan
from ..ui import detail


@dataclass(frozen=True)
class CollectionContext:
    plan: ResolvedRunPlan
    kubectl: str
    output: Path
    model_pods: dict[str, str]
    workload_nodes: set[str]
    cache_pods: list[tuple[str, str]]
    start: str
    end: str
    include_workload: bool


class ArtifactCollector(Protocol):
    def collect(self, context: CollectionContext) -> dict: ...


class TorchProfiles:
    def collect(self, context: CollectionContext) -> dict:
        profiling = context.plan.execution.profiling
        collected = {}
        if profiling.enabled and profiling.backend == "torch":
            for pod in sorted(context.model_pods):
                count = collect_profiling_artifacts(
                    context.kubectl,
                    context.plan.deployment.namespace,
                    pod,
                    context.output,
                )
                if count:
                    collected[pod] = count
        return {
            "profiling_pods": list(collected),
            "profiling_files": sum(collected.values()),
        }


class RuntimeDirectories:
    def collect(self, context: CollectionContext) -> dict:
        sources = []
        if context.model_pods:
            for source in context.plan.deployment.runtime.artifact_directories:
                collected = {}
                for pod, container in sorted(context.model_pods.items()):
                    if not container:
                        detail(
                            f"Could not identify the model runtime container in {pod} for {source.name!r}"
                        )
                        continue
                    count = collect_runtime_artifact_directory(
                        context.kubectl,
                        context.plan.deployment.namespace,
                        pod,
                        container,
                        context.output,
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


class StorageDiagnostics:
    def collect(self, context: CollectionContext) -> dict:
        from ..storage_offloading import storage_offloading_config

        plan = context.plan
        count = 0
        ceph = {"enabled": False}
        if context.include_workload:
            storage = storage_offloading_config(plan)
            if storage:
                count = sum(
                    bool(
                        collect_storage_offloading_dir_size(
                            context.kubectl,
                            plan.deployment.namespace,
                            pod,
                            context.output,
                            str(storage["directory_path"]),
                        )
                    )
                    for pod in context.model_pods
                )
            ceph = collect_cephfs_diagnostics(
                context.kubectl,
                plan,
                context.output,
                benchmark_start_time=context.start,
                benchmark_end_time=context.end,
                workload_nodes=context.workload_nodes,
            )
        return {"storage_offloading_logs": count, "cephfs_diagnostics": ceph}


class LMCacheMetrics:
    def collect(self, context: CollectionContext) -> dict:
        from ..cluster import run_command

        for namespace, pod in context.cache_pods:
            result = run_command(
                [
                    context.kubectl,
                    "exec",
                    "-n",
                    namespace,
                    pod,
                    "-c",
                    "lmcache-server",
                    "--",
                    "python3",
                    "-c",
                    "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8080/metrics', timeout=15).read().decode())",
                ],
                capture_output=True,
                check=False,
            )
            if result.returncode == 0:
                directory = context.output / "metrics" / "lmcache"
                directory.mkdir(parents=True, exist_ok=True)
                (directory / f"{pod}.prom").write_text(result.stdout, encoding="utf-8")
        return {}


class Traces:
    def collect(self, context: CollectionContext) -> dict:
        from ..tracing import collect_traces

        return {
            "tracing": collect_traces(
                context.plan,
                artifacts_dir=context.output,
                benchmark_start_time=context.start,
                benchmark_end_time=context.end,
            )
        }
