"""Files-only benchmark execution. Backends own their native CLI and file formats."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

from ..contracts import ResolvedRunPlan, ValidationError


class BenchmarkRunner(ABC):
    @abstractmethod
    def run(
        self,
        plan: ResolvedRunPlan,
        endpoint: str,
        output: Path,
        on_load_start: Callable[[], None] | None,
        on_measurement_start: Callable[[], None] | None,
    ) -> None:
        """Write native output and raise if the load generator or validation fails."""


class GuideLLMRunner(BenchmarkRunner):
    def run(self, plan, endpoint, output, on_load_start, on_measurement_start):
        from ..benchmark.guidellm import run_benchmark

        run_benchmark(
            plan=plan,
            target=endpoint,
            output_dir=output,
            on_load_generator_launch=on_load_start,
            on_measurement_start=on_measurement_start,
        )


class AIPerfRunner(BenchmarkRunner):
    def run(self, plan, endpoint, output, on_load_start, on_measurement_start):
        from ..benchmark.aiperf import run_benchmark

        run_benchmark(
            plan=plan,
            target=endpoint,
            output_dir=output,
            on_load_generator_launch=on_load_start,
            on_measurement_start=on_measurement_start,
        )


class InferencePerfRunner(BenchmarkRunner):
    def run(self, plan, endpoint, output, on_load_start, on_measurement_start):
        from ..benchmark.inference_perf import run_benchmark

        run_benchmark(
            plan=plan,
            target=endpoint,
            output_dir=output,
            on_load_generator_launch=on_load_start,
            on_measurement_start=on_measurement_start,
        )


_AIPERF = AIPerfRunner()
_RUNNERS = {
    "guidellm": GuideLLMRunner(),
    "aiperf": _AIPERF,
    "agentx": _AIPERF,
    "inference-perf": InferencePerfRunner(),
}


def benchmark_runner(tool: str) -> BenchmarkRunner:
    try:
        return _RUNNERS[tool]
    except KeyError as exc:
        raise ValidationError(f"Unsupported benchmark runner: {tool}") from exc
