"""Metric names recorded by the Inference Perf lifecycle report."""

from typing import Any
from pathlib import Path

from ...json_io import read_object
from ...contracts import ValidationError
from .base import MetricSample, ResultReader


def _nested_number(payload: dict[str, Any], *path: str) -> float | None:
    current: Any = payload
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    try:
        return float(current)
    except (TypeError, ValueError):
        return None


def inference_perf_metrics(summary: dict[str, Any]):
    metric_paths = {
        "inference_perf.successful_requests": ("successes", "count"),
        "inference_perf.failed_requests": ("failures", "count"),
        "inference_perf.requests_per_second": (
            "successes",
            "throughput",
            "requests_per_sec",
        ),
        "inference_perf.input_tokens_per_second": (
            "successes",
            "throughput",
            "input_tokens_per_sec",
        ),
        "inference_perf.output_tokens_per_second": (
            "successes",
            "throughput",
            "output_tokens_per_sec",
        ),
        "inference_perf.total_tokens_per_second": (
            "successes",
            "throughput",
            "total_tokens_per_sec",
        ),
        "inference_perf.request_latency_seconds_p95": (
            "successes",
            "latency",
            "request_latency",
            "p95",
        ),
        "inference_perf.ttft_seconds_p95": (
            "successes",
            "latency",
            "time_to_first_token",
            "p95",
        ),
        "inference_perf.itl_seconds_p95": (
            "successes",
            "latency",
            "inter_token_latency",
            "p95",
        ),
    }
    for name, path in metric_paths.items():
        value = _nested_number(summary, *path)
        if value is not None:
            yield name, value


class InferencePerfReader(ResultReader):
    filenames = ("summary_lifecycle_metrics.json",)

    def files(self, source: Path, *, allow_custom_name: bool = False):
        reports = source / "reports"
        return (
            super().files(source)
            or super().files(reports)
            or (
                super().files(source, allow_custom_name=True)
                if allow_custom_name
                else ()
            )
        )

    def read(self, path: Path) -> dict:
        summary = read_object(path)
        if not any(
            isinstance(summary.get(phase), dict) for phase in ("successes", "failures")
        ):
            raise ValidationError(
                f"Expected an Inference Perf lifecycle summary in {path}"
            )
        return summary

    def samples(self, path: Path, timestamp: int):
        for key, value in inference_perf_metrics(self.read(path)):
            yield MetricSample(key, value, 0, timestamp)
