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
        from ..benchmark.aiperf import generate_run_report as render_aiperf_report

        result = render_aiperf_report(
            artifacts_dir=bundle,
            output_dir=None,
            output_file=output,
            metrics_yaml_path=metrics_yaml_path,
            benchmark_path=benchmark,
            manifest=manifest,
            title=title,
        )
    else:
        if manifest.tool not in {
            "guidellm",
            "aiperf",
            "agentx",
        } and manifest.outcome not in {"failed", "cancelled"}:
            raise ValidationError(
                f"Single-run reports do not support {manifest.tool!r}"
            )

        from ..benchmark.run_report import generate_run_report as render_measurements

        result = render_measurements(
            artifacts_dir=bundle,
            output_file=output,
            columns=columns,
            manifest=manifest,
            title=title,
        )
    return record_report(bundle, result)
