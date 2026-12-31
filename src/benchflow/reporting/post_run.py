"""Generate independent HTML reports from the same saved bundle."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..benchmarks.metrics import metric_history_path, read_metric_history
from ..benchmarks.registry import TOOLS
from ..bundle import load_bundle, record_report
from ..bundle.manifest import trace_directory
from ..bundle.profiling import py_spy_directory
from ..contracts import ValidationError
from .run import report_run
from .tracing import generate_trace_distribution_report


@dataclass(frozen=True, slots=True)
class PostRunReports:
    benchmark: Path | None
    tracing: Path | None
    errors: tuple[str, ...]
    profiling: Path | None = None


def _has_benchmark_input(root, manifest):
    tool = TOOLS.get(manifest.tool)
    native = manifest.evidence.get("benchmark")
    if tool and native:
        location = root / native
        if tool.reader.files(location):
            return True
        if (
            tool.report_kind == "aiperf"
            and manifest.outcome in {"failed", "cancelled", "killed"}
            and (location / "profile_export.jsonl").is_file()
        ):
            return True
    return (
        metric_history_path(root, manifest).is_file()
        and next(read_metric_history(root, manifest), None) is not None
    )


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
    benchmark = tracing = profiling = None
    capture = traces = None
    diagnostics_only = False
    try:
        manifest = (
            load_bundle(artifacts_dir)
            if (artifacts_dir / "bundle.json").is_file()
            else None
        )
        evidence = manifest.evidence if manifest else {}
        capture = py_spy_directory(artifacts_dir, evidence)
        traces = trace_directory(artifacts_dir, evidence)
        if (capture or traces) and figures_dir is None and profile is None:
            manifest = manifest or load_bundle(artifacts_dir)
            diagnostics_only = not _has_benchmark_input(artifacts_dir, manifest) and (
                capture is not None or "benchmark" not in manifest.evidence
            )
        if not diagnostics_only:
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
    if capture:
        try:
            from ..profiling.py_spy_report import write_run_report

            path = (
                output
                if diagnostics_only and output is not None
                else artifacts_dir / "reports/py-spy.html"
            )
            if benchmark and path.resolve() == benchmark.resolve():
                raise ValidationError(
                    "The benchmark and py-spy reports require different output paths"
                )
            profiling = record_report(
                artifacts_dir,
                write_run_report(
                    capture, path, title=title if diagnostics_only else None
                ),
            )
        except Exception as exc:
            errors.append(f"py-spy report: {exc}")
    try:
        if traces and diagnostics_only and not capture:
            tracing = generate_trace_distribution_report(
                artifacts_dir=artifacts_dir, output_file=output, title=title
            )
            if tracing is None:
                raise ValidationError(
                    "The trace export has no collected numeric spans to plot"
                )
        else:
            default_trace = artifacts_dir / "reports/trace_distribution_report.html"
            if traces and any(
                other and other.resolve() == default_trace.resolve()
                for other in (benchmark, profiling)
            ):
                raise ValidationError(
                    "Choose a separate output file for the benchmark or profiling report"
                )
            tracing = generate_trace_distribution_report(artifacts_dir=artifacts_dir)
        if tracing is not None:
            record_report(artifacts_dir, tracing)
    except Exception as exc:
        errors.append(f"Tracing report: {exc}")
    return PostRunReports(benchmark, tracing, tuple(errors), profiling)
