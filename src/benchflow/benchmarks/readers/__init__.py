"""Native benchmark result readers shared by import, reporting and publication."""

from .aiperf import AIPerfReader
from .base import MetricSample, ResultReader
from .guidellm import GuideLLMReader

from .forge import ForgeResultReader
from .inference_perf import InferencePerfReader

FORGE_READER = ForgeResultReader()
INFERENCE_PERF_READER = InferencePerfReader()
GUIDELLM_READER = GuideLLMReader()
AIPERF_READER = AIPerfReader()


def get_result_reader(tool: str) -> ResultReader | None:
    from ..registry import TOOLS

    entry = TOOLS.get(tool)
    return entry.reader if entry else None


__all__ = [
    "FORGE_READER",
    "ForgeResultReader",
    "INFERENCE_PERF_READER",
    "InferencePerfReader",
    "AIPERF_READER",
    "GUIDELLM_READER",
    "AIPerfReader",
    "GuideLLMReader",
    "MetricSample",
    "ResultReader",
    "get_result_reader",
]
