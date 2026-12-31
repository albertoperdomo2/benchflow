from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager, nullcontext

from ..accelerator import discover_plan_accelerator
from ..cluster import CommandError, require_any_command, run_json_command
from ..contracts.benchmark import NativeProcessWindow
from ..contracts.models import ResolvedRunPlan
from ..llmd_layout import LLMD_REVISION_ANNOTATION
from ..setup.rhoai import (
    discover_rhoai_mlflow_version,
    normalize_rhoai_platform_version,
)
from ..ui import warning


class BenchmarkRunFailed(CommandError):
    def __init__(
        self,
        message: str,
        *,
        start_time: str = "",
        end_time: str = "",
    ) -> None:
        super().__init__(message)
        self.start_time = start_time
        self.end_time = end_time


def load_process_window(
    on_launch: Callable[[], None] | None, native_process: NativeProcessWindow | None
) -> NativeProcessWindow | None:
    """Start run-wide captures when the first measured native process exists."""
    if on_launch is None:
        return native_process
    launched = False

    @contextmanager
    def window():
        nonlocal launched
        with (native_process or nullcontext)():
            if not launched:
                launched = True
                on_launch()
            yield

    return window


def benchmark_version_from_plan(plan: ResolvedRunPlan) -> str:
    explicit_version = str(plan.mlflow.version or "").strip()
    if explicit_version:
        return explicit_version
    if plan.deployment.platform == "llm-d":
        repo_ref = str(plan.deployment.repo_ref or "").strip()
        if repo_ref == "main":
            try:
                kubectl_cmd = require_any_command("oc", "kubectl")
                release = plan.deployment.target.scoped_release_name(
                    plan.deployment.release_name
                )
                services = run_json_command(
                    [
                        kubectl_cmd,
                        "get",
                        "services",
                        "-n",
                        plan.deployment.namespace,
                        "-l",
                        f"benchflow.io/release={release}",
                        "-o",
                        "json",
                    ]
                )
                revisions = {
                    value
                    for item in services.get("items", [])
                    if (
                        value := item.get("metadata", {})
                        .get("annotations", {})
                        .get(LLMD_REVISION_ANNOTATION)
                    )
                }
                if len(revisions) == 1:
                    return f"llm-d-main-{revisions.pop()[:7]}"
            except CommandError:
                pass
            return "llm-d-main"
        return f"llm-d-{repo_ref}"
    if plan.deployment.platform == "rhoai":
        kubeconfig = str(plan.target_cluster.kubeconfig or "").strip() or None
        try:
            return discover_rhoai_mlflow_version(kubeconfig=kubeconfig)
        except CommandError:
            pass
        return normalize_rhoai_platform_version(plan.deployment.platform_version)
    return f"{plan.deployment.platform}-{plan.deployment.mode}"


def resolved_accelerator(plan: ResolvedRunPlan) -> str:
    try:
        return discover_plan_accelerator(plan)
    except CommandError as exc:
        warning(
            "Could not auto-discover accelerator from the cluster; "
            f"falling back to unknown: {exc}"
        )
        return "unknown"
