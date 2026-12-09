"""Generate independent HTML reports from the same saved bundle."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..bundle import record_report
from .run import report_run
from .tracing import generate_trace_distribution_report


@dataclass(frozen=True, slots=True)
class PostRunReports:
    benchmark: Path | None
    tracing: Path | None
    errors: tuple[str, ...]


def generate_post_run_reports(
    *,
    artifacts_dir: Path,
    output: Path | None = None,
    title: str | None = None,
    figures_dir: Path | None = None,
    profile: dict | None = None,
    profiles_dir: Path | None = None,
) -> PostRunReports:
    errors = []
    benchmark = tracing = None
    try:
        benchmark = report_run(
            artifacts_dir,
            output or artifacts_dir / "reports/run.html",
            title=title,
            profile=profile,
            profiles_dir=profiles_dir,
            **({"figures_dir": figures_dir} if figures_dir is not None else {}),
        )
    except Exception as exc:
        errors.append(str(exc))
    try:
        tracing = generate_trace_distribution_report(artifacts_dir=artifacts_dir)
        if tracing is not None:
            record_report(artifacts_dir, tracing)
    except Exception as exc:
        errors.append(f"Tracing report: {exc}")
    return PostRunReports(benchmark, tracing, tuple(errors))
