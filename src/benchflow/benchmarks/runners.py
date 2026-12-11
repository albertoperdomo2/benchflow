"""Files-only benchmark execution. Backends own their native CLI and file formats."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

from ..contracts import ValidationError
from ..contracts.benchmark import BenchmarkSource, NativeProcessWindow


class BenchmarkRunner(ABC):
    @abstractmethod
    def run(
        self,
        plan: BenchmarkSource,
        endpoint: str,
        output: Path,
        on_load_start: Callable[[], None] | None,
        on_measurement_start: Callable[[], None] | None,
        native_process: NativeProcessWindow | None = None,
    ) -> None:
        """Write native output and raise if the load generator or validation fails."""


class GuideLLMRunner(BenchmarkRunner):
    def run(
        self,
        plan,
        endpoint,
        output,
        on_load_start,
        on_measurement_start,
        native_process=None,
    ):
        from ..benchmark.guidellm import run_benchmark

        run_benchmark(
            plan=plan,
            target=endpoint,
            output_dir=output,
            on_load_generator_launch=on_load_start,
            on_measurement_start=on_measurement_start,
            **({"native_process": native_process} if native_process else {}),
        )


class AIPerfRunner(BenchmarkRunner):
    def run(
        self,
        plan,
        endpoint,
        output,
        on_load_start,
        on_measurement_start,
        native_process=None,
    ):
        from ..benchmark.aiperf import run_benchmark

        run_benchmark(
            plan=plan,
            target=endpoint,
            output_dir=output,
            on_load_generator_launch=on_load_start,
            on_measurement_start=on_measurement_start,
            **({"native_process": native_process} if native_process else {}),
        )


class InferencePerfRunner(BenchmarkRunner):
    def run(
        self,
        plan,
        endpoint,
        output,
        on_load_start,
        on_measurement_start,
        native_process=None,
    ):
        from ..benchmark.inference_perf import run_benchmark

        run_benchmark(
            plan=plan,
            target=endpoint,
            output_dir=output,
            on_load_generator_launch=on_load_start,
            on_measurement_start=on_measurement_start,
        )


def benchmark_runner(tool: str) -> BenchmarkRunner:
    from .registry import TOOLS

    entry = TOOLS.get(tool)
    if entry is None or entry.runner is None:
        raise ValidationError(f"Unsupported benchmark runner: {tool}")
    return entry.runner
