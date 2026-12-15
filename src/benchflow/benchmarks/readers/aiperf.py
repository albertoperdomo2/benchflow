from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ...contracts import ValidationError
from ...json_io import read_object
from .base import MetricSample, ResultReader


def _nested_metric_value(
    summary: dict[str, Any], key: str, field: str = "avg"
) -> float | None:
    value = summary.get(key)
    if isinstance(value, dict):
        metric = value.get(field)
        if metric is None:
            return None
        try:
            return float(metric)
        except (TypeError, ValueError):
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def aiperf_summary_metrics(summary: dict[str, Any]) -> dict[str, float]:
    metrics = {}
    metric_map = {
        "throughput/request_throughput": ("request_throughput", "avg"),
        "tokens/output_token_throughput": ("output_token_throughput", "avg"),
        "tokens/total_token_throughput": ("total_token_throughput", "avg"),
        "latency/request_latency_ms": ("request_latency", "avg"),
        "latency/request_latency_p95_ms": ("request_latency", "p95"),
        "ttft/time_to_first_token_ms": ("time_to_first_token", "avg"),
        "ttft/time_to_first_token_p95_ms": ("time_to_first_token", "p95"),
        "itl/inter_token_latency_ms": ("inter_token_latency", "avg"),
        "itl/inter_token_latency_p95_ms": ("inter_token_latency", "p95"),
    }
    for mlflow_name, (summary_key, field_name) in metric_map.items():
        value = _nested_metric_value(summary, summary_key, field_name)
        if value is not None:
            metrics[mlflow_name] = value

    for counter_key in (
        "request_count",
        "error_request_count",
        "total_output_tokens",
        "total_token_throughput",
    ):
        value = _nested_metric_value(summary, counter_key)
        if value is not None:
            metrics[counter_key] = value
    return metrics


class AIPerfReader(ResultReader):
    filenames = ("profile_export_aiperf.json",)

    def read(self, path: Path) -> dict:
        payload = read_object(path)
        if not aiperf_summary_metrics(payload):
            raise ValidationError(f"No AIPerf summary metrics found in {path}")
        return payload

    def samples(
        self, path: Path, timestamp: int, *, partial: bool = False
    ) -> Iterator[MetricSample]:
        for key, value in aiperf_summary_metrics(self.read(path)).items():
            yield MetricSample(key, value, 0, timestamp)
