from __future__ import annotations

from pathlib import Path

from ..contracts import ResolvedRunPlan, ValidationError
from ..metrics import (
    collect_metrics,
)
from ..remote_jobs import remote_run_plan_json
from .run_bundle import prepare_bundle, record_step


def collect_plan_metrics(
    plan: ResolvedRunPlan,
    *,
    bundle: Path,
    benchmark_start_time: str = "",
    benchmark_end_time: str = "",
) -> Path:
    from ..kube.executors import select_executor

    root = Path(bundle)
    manifest = prepare_bundle(plan, root)
    start = benchmark_start_time or manifest.measurement_window.get("start")
    end = benchmark_end_time or manifest.measurement_window.get("end")
    try:
        if not start or not end:
            raise ValidationError(
                "Metrics collection needs a measurement window in the bundle or --start and --end"
            )
        executor = select_executor(plan, target_api=True)
        executor.run_bundle(
            plan,
            job_kind="metrics",
            bundle=root,
            evidence=("metrics",),
            local=lambda scoped: collect_metrics(
                scoped,
                benchmark_start_time=start,
                benchmark_end_time=end,
                artifacts_dir=root,
            ),
            args=lambda remote: [
                "collect",
                "metrics",
                "--run-plan-json",
                remote_run_plan_json(plan),
                "--bundle",
                str(remote),
                "--start",
                start,
                "--end",
                end,
            ],
        )
    except Exception as exc:
        record_step(
            plan, root, "collect-metrics", "failed", outcome="failed", error=str(exc)
        )
        raise
    record_step(
        plan, root, "collect-metrics", "succeeded", window={"start": start, "end": end}
    )
    return root / "metrics"
