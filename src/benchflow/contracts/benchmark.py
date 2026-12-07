"""Inputs shared by managed and endpoint-only benchmark execution."""

from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

from .models import (
    BenchmarkProfile,
    BenchmarkProfileSpec,
    ModelSpec,
    ResolvedRunPlan,
    ValidationError,
)


@dataclass(frozen=True, slots=True)
class EndpointBenchmark:
    endpoint: str
    model: ModelSpec
    profile: BenchmarkProfile

    def __post_init__(self) -> None:
        try:
            url = urlsplit(self.endpoint)
            valid = (
                url.scheme in {"http", "https"}
                and url.hostname
                and not any(c.isspace() for c in self.endpoint)
            )
            # Parsing the port here also rejects an invalid or out-of-range value.
            _ = url.port
        except ValueError:
            valid = False
        if not valid:
            raise ValidationError(
                "An endpoint benchmark requires an absolute HTTP or HTTPS --target-url"
            )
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
