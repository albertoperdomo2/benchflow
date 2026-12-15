"""Inputs shared by managed and endpoint-only benchmark execution."""

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass

from .endpoint import endpoint_base_url
from .models import (
    BenchmarkProfile,
    BenchmarkProfileSpec,
    ModelSpec,
    ResolvedRunPlan,
    ValidationError,
)


NativeProcessWindow = Callable[[], AbstractContextManager[None]]


@dataclass(frozen=True, slots=True)
class EndpointBenchmark:
    endpoint: str
    model: ModelSpec
    profile: BenchmarkProfile

    def __post_init__(self) -> None:
        object.__setattr__(self, "endpoint", endpoint_base_url(self.endpoint))
        if not self.model.resolved_name().strip():
            raise ValidationError("An endpoint benchmark requires a nonempty --model")
        if self.benchmark.guidellm.replay:
            raise ValidationError(
                "GuideLLM replay requires a deployment reference or RunPlan to verify the reserved physical GPUs"
            )

    @property
    def benchmark(self) -> BenchmarkProfileSpec:
        return self.profile.spec

    def to_dict(self) -> dict:
        return {"kind": "EndpointBenchmark", **asdict(self)}


BenchmarkSource = ResolvedRunPlan | EndpointBenchmark


def benchmark_endpoint(source: BenchmarkSource) -> str:
    if isinstance(source, EndpointBenchmark):
        return source.endpoint
    return source.deployment.target.base_url
