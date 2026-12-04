from __future__ import annotations

from pathlib import Path

from ..benchmarks.readers import AIPERF_READER, get_result_reader
from ..bundle import load_bundle, record_report
from ..contracts import ValidationError
from .output import check_html_output


def report_run(
    bundle: Path,
    output: Path,
    *,
    title: str | None = None,
    columns: int = 3,
    metrics_yaml_path: Path | None = None,
) -> Path:
    """Write a standalone HTML report using only evidence in the bundle."""
    check_html_output(output)
    manifest = load_bundle(bundle)
    location = manifest.evidence.get("benchmark")
    benchmark = bundle / location if location else None
    if (
        get_result_reader(manifest.tool) is AIPERF_READER
        and benchmark is not None
        and (
            AIPERF_READER.files(benchmark)
            or (
                manifest.outcome in {"failed", "cancelled", "killed"}
                and (benchmark / "profile_export.jsonl").is_file()
            )
        )
    ):
        from .aiperf import generate_run_report as render_aiperf_report

        result = render_aiperf_report(
            artifacts_dir=bundle,
            output_dir=None,
            output_file=output,
            metrics_yaml_path=metrics_yaml_path,
            benchmark_path=benchmark,
            manifest=manifest,
            title=title,
        )
    elif manifest.tool == "inference-perf":
        from collections import defaultdict
        from html import escape

        from ..benchmarks.metrics import METRIC_HISTORY_PATH, read_metric_history
        from ..plotting import REPORT_COLOR_PALETTE
        from .html import render_report_html
        from .measurements import metric_figure

        measurements = defaultdict(list)
        for sample in read_metric_history(bundle, manifest):
            measurements[sample.key].append(sample)
        if not measurements and manifest.outcome not in {
            "failed",
            "cancelled",
            "killed",
        }:
            raise ValidationError(
                "No Inference Perf lifecycle measurements in the bundle"
            )
        label = manifest.version_label or bundle.name
        archived = (bundle / METRIC_HISTORY_PATH).is_file()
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
            details.append("No lifecycle measurements were recorded.")
        render_report_html(
            title=title or "Inference Perf run report",
            subtitle_lines=details,
            figures=figures,
            output_path=output,
        )
        result = output
    else:
        if manifest.tool not in {
            "guidellm",
            "aiperf",
            "agentx",
        } and manifest.outcome not in {"failed", "cancelled"}:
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
        )
    return record_report(bundle, result)
