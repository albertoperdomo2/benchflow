from __future__ import annotations

import ast
import json

import logging
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..load_axis import native_load
from ...contracts import ValidationError
from ...json_io import read_object
from .base import MetricSample, ResultReader

logger = logging.getLogger(__name__)

_MLFLOW_METRIC_SECTIONS: dict[str, set[str]] = {
    "requests": {
        "total_requests",
        "successful_requests",
        "failed_requests",
        "error_rate",
        "request_concurrency_mean",
    },
    "throughput": {
        "throughput_requests_per_sec",
        "throughput_output_tokens_per_sec",
        "total_tokens_per_second",
        "total_input_tokens",
        "total_output_tokens",
        "total_tokens",
    },
    "e2e_latency": {
        "latency_mean_sec",
        "latency_median_sec",
        "latency_p50_sec",
        "latency_p90_sec",
        "latency_p95_sec",
        "latency_p99_sec",
    },
    "ttft": {
        "ttft_mean_ms",
        "ttft_median_ms",
        "ttft_p95_ms",
        "ttft_p99_ms",
    },
    "tpot": {
        "tpot_mean_ms",
        "tpot_median_ms",
        "tpot_p95_ms",
        "tpot_p99_ms",
    },
    "itl": {
        "itl_mean_ms",
        "itl_median_ms",
        "itl_p95_ms",
        "itl_p99_ms",
    },
}


def _mlflow_metric_name(metric_name: str) -> str:
    for section, names in _MLFLOW_METRIC_SECTIONS.items():
        if metric_name in names:
            return f"{section}/{metric_name}"
    return metric_name


def _metrics_for_mlflow(metrics: dict[str, Any]) -> dict[str, Any]:
    return {_mlflow_metric_name(key): value for key, value in metrics.items()}


def _get_nested(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Safely get a nested value from a dictionary."""
    for key in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(key, default)
    return d


def _mlflow_step_from_value(value: Any) -> int | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(numeric) or numeric < 0:
        return None

    if numeric.is_integer():
        return int(numeric)

    rounded = max(1, int(math.ceil(numeric)))
    logger.warning(
        "MLflow metric steps must be integers; rounded load value %s to step %s",
        value,
        rounded,
    )
    return rounded


def extract_metrics_from_benchmark(benchmark: dict[str, Any]) -> dict[str, Any]:
    metrics = {}
    try:
        all_metrics = benchmark.get("metrics")
        all_metrics = all_metrics if isinstance(all_metrics, dict) else {}
        scheduler_metrics = _get_nested(benchmark, "scheduler_metrics", "requests_made")
        run_stats = _get_nested(benchmark, "run_stats", "requests_made")

        # Older GuideLLM releases kept request totals under run_stats. A
        # partial run may only have one of the recorded counters.
        request_counts = {}
        for recorded in (
            all_metrics.get("request_totals"),
            run_stats,
            scheduler_metrics,
        ):
            if isinstance(recorded, dict):
                request_counts.update(
                    {k: v for k, v in recorded.items() if v is not None}
                )
        metric_map = {
            "total_requests": request_counts.get("total"),
            "successful_requests": request_counts.get("successful"),
            "failed_requests": request_counts.get("errored"),
            "throughput_requests_per_sec": _get_nested(
                all_metrics, "requests_per_second", "total", "mean"
            ),
            "total_tokens_per_second": _get_nested(
                all_metrics, "tokens_per_second", "total", "mean"
            ),
            "throughput_output_tokens_per_sec": _get_nested(
                all_metrics, "output_tokens_per_second", "total", "mean"
            ),
            "request_concurrency_mean": _get_nested(
                all_metrics, "request_concurrency", "total", "mean"
            ),
            "latency_mean_sec": _get_nested(
                all_metrics, "request_latency", "total", "mean"
            ),
            "latency_median_sec": _get_nested(
                all_metrics, "request_latency", "total", "median"
            ),
            "latency_p50_sec": _get_nested(
                all_metrics, "request_latency", "total", "percentiles", "p50"
            ),
            "latency_p90_sec": _get_nested(
                all_metrics, "request_latency", "total", "percentiles", "p90"
            ),
            "latency_p95_sec": _get_nested(
                all_metrics, "request_latency", "total", "percentiles", "p95"
            ),
            "latency_p99_sec": _get_nested(
                all_metrics, "request_latency", "total", "percentiles", "p99"
            ),
            "ttft_mean_ms": _get_nested(
                all_metrics, "time_to_first_token_ms", "total", "mean"
            ),
            "ttft_median_ms": _get_nested(
                all_metrics, "time_to_first_token_ms", "total", "median"
            ),
            "ttft_p95_ms": _get_nested(
                all_metrics,
                "time_to_first_token_ms",
                "total",
                "percentiles",
                "p95",
            ),
            "ttft_p99_ms": _get_nested(
                all_metrics,
                "time_to_first_token_ms",
                "total",
                "percentiles",
                "p99",
            ),
            "itl_mean_ms": _get_nested(
                all_metrics, "inter_token_latency_ms", "total", "mean"
            ),
            "itl_median_ms": _get_nested(
                all_metrics, "inter_token_latency_ms", "total", "median"
            ),
            "itl_p95_ms": _get_nested(
                all_metrics,
                "inter_token_latency_ms",
                "total",
                "percentiles",
                "p95",
            ),
            "itl_p99_ms": _get_nested(
                all_metrics,
                "inter_token_latency_ms",
                "total",
                "percentiles",
                "p99",
            ),
            "tpot_mean_ms": _get_nested(
                all_metrics, "time_per_output_token_ms", "total", "mean"
            ),
            "tpot_median_ms": _get_nested(
                all_metrics, "time_per_output_token_ms", "total", "median"
            ),
            "tpot_p95_ms": _get_nested(
                all_metrics,
                "time_per_output_token_ms",
                "total",
                "percentiles",
                "p95",
            ),
            "tpot_p99_ms": _get_nested(
                all_metrics,
                "time_per_output_token_ms",
                "total",
                "percentiles",
                "p99",
            ),
            "total_input_tokens": _get_nested(
                all_metrics, "prompt_token_count", "total", "total_sum"
            ),
            "total_output_tokens": _get_nested(
                all_metrics, "output_token_count", "total", "total_sum"
            ),
        }

        # A partial export may leave a structured or null measurement among
        # otherwise complete counters. Keep the numeric measurements independently.
        metrics = {}
        for key, value in metric_map.items():
            if value is None or isinstance(value, bool):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(number):
                metrics[key] = number

        if metrics.get("total_requests", 0) > 0 and "failed_requests" in metrics:
            metrics["error_rate"] = (
                metrics["failed_requests"] / metrics["total_requests"]
            )
        if "total_input_tokens" in metrics and "total_output_tokens" in metrics:
            metrics["total_tokens"] = (
                metrics["total_input_tokens"] + metrics["total_output_tokens"]
            )

        logger.info(f"Extracted {len(metrics)} metrics from benchmark object")
        return metrics

    except Exception as e:
        logger.error(
            f"Error extracting metrics from benchmark object: {e}", exc_info=True
        )
        return {}


class GuideLLMReader(ResultReader):
    filenames = ("benchmark_output.json", "benchmarks.json")
    split_pattern = "benchmark_output_rate_*.json"

    def read(self, path: Path, *, partial: bool = False) -> dict:
        payload = read_object(path)
        if not isinstance(payload.get("benchmarks"), list):
            raise ValidationError(
                f"GuideLLM results require a benchmarks array in {path}"
            )
        if not partial and any(
            not isinstance(bench, dict) for bench in payload["benchmarks"]
        ):
            raise ValidationError(f"Invalid GuideLLM benchmark entry in {path}")
        args = payload.get("args")
        if isinstance(args, dict):
            for entry in payload["benchmarks"]:
                if isinstance(entry, dict):
                    settings = entry.get("args")
                    entry["args"] = (
                        {**args, **settings} if isinstance(settings, dict) else args
                    )
        return payload

    def _points(self, path: Path, partial: bool):
        for index, benchmark in enumerate(
            self.read(path, partial=partial)["benchmarks"]
        ):
            if not isinstance(benchmark, dict):
                logger.warning(
                    "Skipping malformed GuideLLM benchmark %s in %s", index, path
                )
                continue
            metrics = extract_metrics_from_benchmark(benchmark)
            if metrics:
                label, coordinate = native_load(benchmark, index, path)
                metrics[label] = coordinate
                yield benchmark, label, coordinate, _metrics_for_mlflow(metrics)

    def measurements(self, path: Path, *, partial: bool = False):
        """Raw metric keys, values and coordinates, suitable for local plots."""
        for _, label, coordinate, metrics in self._points(path, partial):
            yield label, coordinate, metrics

    def samples(
        self, path: Path, timestamp: int, *, partial: bool = False
    ) -> Iterator[MetricSample]:
        for benchmark, _, load, metrics in self._points(path, partial):
            step = _mlflow_step_from_value(load)
            end = benchmark.get("end_time")
            measured_at = (
                int(end * 1000)
                if type(end) in (float, int) and 0 < end < 2**63 / 1000
                else timestamp
            )
            for key, value in metrics.items():
                yield MetricSample(key, float(value), step, measured_at)


def _coerce_data_profile_value(raw: Any) -> Any:
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return cleaned
        try:
            return int(cleaned)
        except ValueError:
            try:
                return float(cleaned)
            except ValueError:
                return cleaned
    return raw


def parse_request_profile(requests_data: Any) -> dict[str, Any]:
    """Parse request data into a generic data-profile dictionary."""
    data_str = ""
    parsed_dict: dict[str, Any] = {}

    if isinstance(requests_data, str):
        # Try to evaluate as a Python literal first (handles "['...']" format)
        try:
            evaluated_data = ast.literal_eval(requests_data)
            if isinstance(evaluated_data, list) and evaluated_data:
                data_str = evaluated_data[0]
            elif isinstance(evaluated_data, str):
                data_str = evaluated_data
            elif isinstance(evaluated_data, dict):
                parsed_dict = {
                    str(key).strip(): _coerce_data_profile_value(value)
                    for key, value in evaluated_data.items()
                    if str(key).strip()
                }
        except (ValueError, SyntaxError):
            try:
                decoded_json = json.loads(requests_data)
            except json.JSONDecodeError:
                data_str = requests_data
            else:
                if isinstance(decoded_json, dict):
                    parsed_dict = {
                        str(key).strip(): _coerce_data_profile_value(value)
                        for key, value in decoded_json.items()
                        if str(key).strip()
                    }
                elif isinstance(decoded_json, list) and decoded_json:
                    data_str = str(decoded_json[0])
                elif isinstance(decoded_json, str):
                    data_str = decoded_json
    elif isinstance(requests_data, list) and requests_data:
        data_str = requests_data[0]
    elif isinstance(requests_data, dict):
        parsed_dict = {
            str(key).strip(): _coerce_data_profile_value(value)
            for key, value in requests_data.items()
            if str(key).strip()
        }

    if parsed_dict:
        return parsed_dict

    parsed: dict[str, Any] = {}
    if not data_str:
        return parsed

    for part in data_str.split(","):
        if "=" not in part:
            continue
        key, value = part.strip().split("=", 1)
        key = key.strip()
        if not key:
            continue
        parsed[key] = _coerce_data_profile_value(value)

    return parsed


def _parse_request_data(requests_data: Any) -> dict[str, int]:
    """Parse request data to extract prompt and output tokens."""
    profile = parse_request_profile(requests_data)
    prompt_tokens = profile.get("prompt_tokens", 0)
    output_tokens = profile.get("output_tokens", 0)
    try:
        prompt_tokens = int(prompt_tokens)
    except (TypeError, ValueError):
        prompt_tokens = 0
    try:
        output_tokens = int(output_tokens)
    except (TypeError, ValueError):
        output_tokens = 0
    return {"prompt_tokens": prompt_tokens, "output_tokens": output_tokens}
