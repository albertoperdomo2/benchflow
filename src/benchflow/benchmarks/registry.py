"""In-tree capabilities for each benchmark format, including import-only formats."""

from dataclasses import dataclass

from ..contracts import ValidationError
from .workloads import SealedWorkload, aiperf, guidellm, inference_perf

from .readers import AIPERF_READER, FORGE_READER, GUIDELLM_READER, INFERENCE_PERF_READER
from .readers.base import ResultReader
from .runners import AIPerfRunner, BenchmarkRunner, GuideLLMRunner, InferencePerfRunner


@dataclass(frozen=True, slots=True)
class BenchmarkTool:
    label: str
    reader: ResultReader
    runner: BenchmarkRunner | None
    report_kind: str
    workload: SealedWorkload | None = None


_aiperf_runner = AIPerfRunner()
TOOLS = {
    "guidellm": BenchmarkTool(
        "GuideLLM", GUIDELLM_READER, GuideLLMRunner(), "guidellm", guidellm
    ),
    "aiperf": BenchmarkTool("AIPerf", AIPERF_READER, _aiperf_runner, "aiperf", aiperf),
    "agentx": BenchmarkTool("AgentX", AIPERF_READER, _aiperf_runner, "aiperf", aiperf),
    "inference-perf": BenchmarkTool(
        "Inference Perf",
        INFERENCE_PERF_READER,
        InferencePerfRunner(),
        "history",
        inference_perf,
    ),
    "forge": BenchmarkTool("Forge", FORGE_READER, None, "forge"),
}


def sealed_workload(tool: str) -> SealedWorkload:
    entry = TOOLS.get(tool)
    if entry is None or entry.workload is None:
        raise ValidationError(f"No sealed workload adapter for {tool!r}")
    return entry.workload
