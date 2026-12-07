"""In-tree capabilities for each benchmark format, including import-only formats."""

from dataclasses import dataclass

from .readers import AIPERF_READER, FORGE_READER, GUIDELLM_READER, INFERENCE_PERF_READER
from .readers.base import ResultReader
from .runners import AIPerfRunner, BenchmarkRunner, GuideLLMRunner, InferencePerfRunner


@dataclass(frozen=True, slots=True)
class BenchmarkTool:
    label: str
    reader: ResultReader
    runner: BenchmarkRunner | None
    report_kind: str


_aiperf_runner = AIPerfRunner()
TOOLS = {
    "guidellm": BenchmarkTool(
        "GuideLLM", GUIDELLM_READER, GuideLLMRunner(), "guidellm"
    ),
    "aiperf": BenchmarkTool("AIPerf", AIPERF_READER, _aiperf_runner, "aiperf"),
    "agentx": BenchmarkTool("AgentX", AIPERF_READER, _aiperf_runner, "aiperf"),
    "inference-perf": BenchmarkTool(
        "Inference Perf", INFERENCE_PERF_READER, InferencePerfRunner(), "history"
    ),
    "forge": BenchmarkTool("Forge", FORGE_READER, None, "forge"),
}
