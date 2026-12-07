from __future__ import annotations

import json
import os
from importlib.metadata import PackageNotFoundError, version

import requests
from pathlib import Path

from ..artifacts import collect_artifacts, collect_execution_logs
from ..cluster import (
    CommandError,
    remaining_command_time,
    require_any_command,
    resolve_target_base_url,
    run_command,
)
from ..contracts import ResolvedRunPlan
from ..remote_jobs import remote_run_plan_json
from .run_bundle import prepare_bundle, record_step


def _grafana_base_url(namespace: str) -> str:
    kubectl = require_any_command("oc", "kubectl")
    for candidate in dict.fromkeys(
        (
            f"{namespace}-grafana",
            namespace,
            "benchflow",
            "grafana",
            "openshift-monitoring",
        )
    ):
        result = run_command(
            [kubectl, "get", "route", "-n", candidate, "-o", "json"],
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            for route in json.loads(result.stdout or "{}").get("items", []):
                if "grafana" in route.get("metadata", {}).get("name", ""):
                    host = route.get("spec", {}).get("host")
                    if host:
                        return f"https://{host}"
    return ""


def _capture_versions(plan: ResolvedRunPlan) -> dict[str, str]:
    versions = {}
    if plan.benchmark.tool == "guidellm":
        try:
            versions["guidellm_version"] = version("guidellm")
        except PackageNotFoundError:
            if value := os.environ.get("GUIDELLM_VERSION"):
                versions["guidellm_version"] = value
    try:
        base_url = resolve_target_base_url(
            plan.deployment.target, plan.deployment.namespace
        )
        response = requests.get(
            f"{base_url.rstrip('/')}/version",
            timeout=remaining_command_time(3),
            verify=False,
        )
        response.raise_for_status()
        value = response.json().get("version")
        if isinstance(value, str) and value:
            versions["vllm_version"] = value
    except (CommandError, requests.RequestException, ValueError, AttributeError):
        pass
    return versions


def collect_plan_artifacts(
    plan: ResolvedRunPlan,
    *,
    bundle: Path,
    execution_name: str = "",
    benchmark_start_time: str = "",
    benchmark_end_time: str = "",
) -> Path:
    from ..kube.executors import select_executor, TargetJobExecutor

    root = Path(bundle)
    manifest = prepare_bundle(plan, root)
    start = benchmark_start_time or manifest.measurement_window.get("start", "")
    end = benchmark_end_time or manifest.measurement_window.get("end", "")
    executor = select_executor(plan, target_api=True)

    def local(scoped):
        external = (
            scoped.deployment.target.discovery == "static" and not scoped.stages.deploy
        )
        collect_artifacts(
            scoped,
            artifacts_dir=root,
            execution_name=execution_name,
            include_workload=not external,
            include_manifests=not external,
            benchmark_start_time=start,
            benchmark_end_time=end,
        )
        path = root / "metadata.json"
        if path.is_file():
            metadata = json.loads(path.read_text())
            metadata.update(_capture_versions(scoped))
            try:
                url = scoped.target_cluster.grafana_url or _grafana_base_url(
                    scoped.deployment.namespace
                )
            except (CommandError, ValueError):
                url = ""
            if url:
                metadata["grafana"] = {
                    "base_url": url,
                    "namespace": scoped.deployment.namespace,
                    "release": scoped.deployment.target.scoped_release_name(
                        scoped.deployment.release_name
                    ),
                }
            path.write_text(json.dumps(metadata, indent=2))

    try:
        executor.run_bundle(
            plan,
            job_kind="artifacts",
            bundle=root,
            local=local,
            args=lambda remote: [
                "collect",
                "artifacts",
                "--run-plan-json",
                remote_run_plan_json(plan),
                "--bundle",
                str(remote),
                *(["--start", start] if start else []),
                *(["--end", end] if end else []),
            ],
            evidence=(
                "metadata.json",
                "logs",
                "manifests",
                "platform-state",
                "profiling",
                "runtime-artifacts",
                "metrics",
                "traces",
            ),
        )
        if execution_name and isinstance(executor, TargetJobExecutor):
            count = collect_execution_logs(
                plan, artifacts_dir=root, execution_name=execution_name
            )
            path = root / "metadata.json"
            metadata = json.loads(path.read_text())
            metadata.update(execution_name=execution_name, execution_pods=count)
            path.write_text(json.dumps(metadata, indent=2))
    except Exception as exc:
        record_step(
            plan, root, "collect-artifacts", "failed", outcome="failed", error=str(exc)
        )
        raise
    record_step(plan, root, "collect-artifacts", "succeeded")
    return root
