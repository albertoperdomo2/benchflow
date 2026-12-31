from __future__ import annotations

from pathlib import Path

from ..contracts.benchmark import BenchmarkSource, NativeProcessWindow
from .common import BenchmarkRunFailed, benchmark_version_from_plan


def run_benchmark(
    *,
    plan: BenchmarkSource,
    target: str,
    output_dir: Path,
    on_load_generator_launch=None,
    on_measurement_start=None,
    native_process: NativeProcessWindow | None = None,
) -> None:
    from ..benchmarks.runners import benchmark_runner

    from ..replay.native_inputs import native_inputs

    with native_inputs(plan) as prepared:
        benchmark_runner(prepared.benchmark.tool).run(
            prepared,
            target,
            output_dir,
            on_load_generator_launch,
            on_measurement_start,
            **({"native_process": native_process} if native_process else {}),
        )


def generate_run_report(
    *,
    artifacts_dir: Path,
    output_dir: Path | None = None,
    output_file: Path | None = None,
    columns: int = 3,
    metrics_yaml_path: Path | None = None,
) -> Path:
    from ..reporting import report_run

    output = output_file or (
        (output_dir or artifacts_dir / "reports") / "full_run_artifacts_report.html"
    )
    return report_run(
        artifacts_dir, output, columns=columns, metrics_yaml_path=metrics_yaml_path
    )


__all__ = [
    "BenchmarkRunFailed",
    "benchmark_version_from_plan",
    "generate_run_report",
    "run_benchmark",
]
