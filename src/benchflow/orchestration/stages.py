"""Publish the enabled stages as Tekton task results."""

from pathlib import Path

from ..benchmarks.runners import benchmark_runner
from ..contracts import ResolvedRunPlan


def resolve_run_plan_stages(
    plan: ResolvedRunPlan,
    *,
    stage_download_path: Path,
    stage_deploy_path: Path,
    stage_wait_path: Path,
    stage_benchmark_path: Path,
    stage_collect_path: Path,
) -> None:
    if plan.stages.benchmark:
        benchmark_runner(plan.benchmark.tool)
    for path, enabled in (
        (
            stage_download_path,
            plan.stages.download
            or (getattr(plan, "replay", None) is not None and plan.stages.deploy),
        ),
        (stage_deploy_path, plan.stages.deploy),
        (stage_wait_path, plan.stages.deploy or plan.stages.benchmark),
        (stage_benchmark_path, plan.stages.benchmark),
        (stage_collect_path, plan.stages.collect),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(enabled).lower(), encoding="utf-8")
