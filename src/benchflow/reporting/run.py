from __future__ import annotations

from pathlib import Path

from ..benchmarks.metrics import metric_history_path
from ..benchmarks.registry import TOOLS
from ..bundle import load_bundle, record_report
from ..bundle.profiling import diagnostic_backend
from ..contracts import ValidationError
from .output import check_html_output


def _native_measurements(reader, paths: tuple[Path, ...], *, partial: bool) -> bool:
    for path in paths:
        try:
            if next(reader.samples(path, 0, partial=partial), None) is not None:
                return True
        except ValidationError:
            if not partial:
                raise
    return False


def report_run(
    bundle: Path,
    output: Path,
    *,
    title: str | None = None,
    columns: int = 3,
    metrics_yaml_path: Path | None = None,
    profile: dict | None = None,
    profiles_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> Path:
    """Write a standalone HTML report using only evidence in the bundle."""
    check_html_output(output)
    manifest = load_bundle(bundle)
    location = manifest.evidence.get("benchmark")
    benchmark = bundle / location if location else None
    tool = TOOLS.get(manifest.tool)
    kind = tool.report_kind if tool else None
    if diagnostic := diagnostic_backend(manifest):
        title = f"{title or (tool.label if tool else manifest.tool)} — {diagnostic} diagnostic"
    if profile is not None and kind != "aiperf":
        raise ValidationError(
            "Single-run panel profiles apply to AIPerf and AgentX results"
        )
    partial = manifest.outcome in {"failed", "cancelled", "killed"}
    files = tool.reader.files(benchmark) if benchmark is not None and tool else ()
    if figures_dir is not None and (kind != "guidellm" or not files):
        raise ValidationError(
            "Static figures require native GuideLLM benchmark results"
        )
    archived = metric_history_path(bundle, manifest).is_file()
    native = bool(files)
    if native and archived and kind in {"guidellm", "aiperf"}:
        native = _native_measurements(tool.reader, files, partial=partial)
    partial_requests = bool(
        partial and benchmark and (benchmark / "profile_export.jsonl").is_file()
    )
    if kind == "aiperf" and (native or partial_requests):
        from .aiperf import generate_run_report as render_aiperf_report

        result = render_aiperf_report(
            artifacts_dir=bundle,
            output_dir=None,
            output_file=output,
            metrics_yaml_path=metrics_yaml_path,
            profile=profile,
            profiles_dir=profiles_dir,
            benchmark_path=benchmark,
            manifest=manifest,
            title=title,
        )
    elif kind == "history" or (archived and not native):
        from collections import defaultdict
        from html import escape

        from ..benchmarks.metrics import read_metric_history
        from ..plotting import REPORT_COLOR_PALETTE
        from .html import render_report_html
        from .measurements import metric_figure

        measurements = defaultdict(list)
        for sample in read_metric_history(bundle, manifest):
            measurements[sample.key].append(sample)
        if (
            kind == "history"
            and not measurements
            and manifest.outcome
            not in {
                "failed",
                "cancelled",
                "killed",
            }
        ):
            raise ValidationError(
                "No Inference Perf lifecycle measurements in the bundle"
            )
        label = manifest.version_label or bundle.name
        figures = [
            metric_figure(key, [(label, REPORT_COLOR_PALETTE[0], archived, samples)])
            for key, samples in sorted(measurements.items())
        ]
        details = [
            escape(str(value))
            for value in (manifest.model, manifest.outcome, manifest.error_summary)
            if value
        ]
        if not figures:
            details.append("No benchmark measurements were recorded.")
        render_report_html(
            title=title or f"{tool.label if tool else manifest.tool} run report",
            subtitle_lines=details,
            figures=figures,
            output_path=output,
        )
        result = output
    else:
        if kind not in {"guidellm", "aiperf"} and manifest.outcome not in {
            "failed",
            "cancelled",
            "killed",
        }:
            raise ValidationError(
                f"Single-run reports do not support {manifest.tool!r}"
            )

        from .guide_run import generate_run_report as render_measurements

        result = render_measurements(
            artifacts_dir=bundle,
            output_file=output,
            columns=columns,
            manifest=manifest,
            title=title,
            figures_dir=figures_dir,
        )
    if figures_dir is not None:
        if not native:
            raise ValidationError("Static figures require native GuideLLM measurements")
        record_report(bundle, figures_dir / "figures.pdf")
    return record_report(bundle, result)
