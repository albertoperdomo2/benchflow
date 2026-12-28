"""Read headline measurements at each offered load, named alike for every tool."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ..benchmarks.metrics import metric_history_path, read_metric_history
from ..benchmarks.readers import GUIDELLM_READER
from ..benchmarks.registry import TOOLS
from ..benchmarks.load_axis import coerce_load_number
from .sources import ComparisonRun

LOAD_AXES = ("concurrency", "request_rate", "max_concurrency", "load_step")

# Result name: recorded metric and the factor that converts it to the named unit.
_HEADLINES: dict[str, tuple[tuple[str, float], ...]] = {
    "requests_per_second": (
        ("throughput/throughput_requests_per_sec", 1),
        ("throughput/request_throughput", 1),
        ("inference_perf.requests_per_second", 1),
    ),
    "output_tokens_per_second": (
        ("throughput/throughput_output_tokens_per_sec", 1),
        ("tokens/output_token_throughput", 1),
        ("inference_perf.output_tokens_per_second", 1),
    ),
    "total_tokens_per_second": (
        ("throughput/total_tokens_per_second", 1),
        ("tokens/total_token_throughput", 1),
        ("inference_perf.total_tokens_per_second", 1),
    ),
    "ttft_mean_ms": (("ttft/ttft_mean_ms", 1), ("ttft/time_to_first_token_ms", 1)),
    "ttft_p95_ms": (
        ("ttft/ttft_p95_ms", 1),
        ("ttft/time_to_first_token_p95_ms", 1),
        ("inference_perf.ttft_seconds_p95", 1000),
    ),
    "itl_mean_ms": (("itl/itl_mean_ms", 1), ("itl/inter_token_latency_ms", 1)),
    "itl_p95_ms": (
        ("itl/itl_p95_ms", 1),
        ("itl/inter_token_latency_p95_ms", 1),
        ("inference_perf.itl_seconds_p95", 1000),
    ),
    "request_latency_mean_ms": (
        ("e2e_latency/latency_mean_sec", 1000),
        ("latency/request_latency_ms", 1),
    ),
    "request_latency_p95_ms": (
        ("e2e_latency/latency_p95_sec", 1000),
        ("latency/request_latency_p95_ms", 1),
        ("inference_perf.request_latency_seconds_p95", 1000),
    ),
    "requests_successful": (
        ("requests/successful_requests", 1),
        ("request_count", 1),
        ("inference_perf.successful_requests", 1),
    ),
    "requests_failed": (
        ("requests/failed_requests", 1),
        ("error_request_count", 1),
        ("inference_perf.failed_requests", 1),
    ),
}


@dataclass(frozen=True)
class LoadPoint:
    """Measurements at one offered load. An empty load means it was not recorded."""

    load: dict[str, float | str]
    metrics: dict[str, float]

    @property
    def key(self) -> tuple:
        return tuple(sorted(self.load.items()))

    def to_dict(self) -> dict:
        return {"load": self.load, "metrics": self.metrics}


def _headlines(recorded: dict[str, float]) -> dict[str, float]:
    metrics = {}
    for name, sources in _HEADLINES.items():
        for key, factor in sources:
            if key in recorded:
                metrics[name] = float(f"{recorded[key] * factor:.6g}")
                break
    return metrics


def _recorded_points(run: ComparisonRun) -> Iterator[tuple[dict, dict[str, float]]]:
    location = run.evidence("benchmark")
    native_guidellm = run.manifest.tool == "guidellm" and location is not None
    if native_guidellm and not metric_history_path(run.root, run.manifest).is_file():
        # The native coordinate keeps a fractional rate that a metric step rounds.
        for path in GUIDELLM_READER.files(location):
            for axis, load, values in GUIDELLM_READER.measurements(
                path, partial=run.partial
            ):
                yield {axis: load}, values
        return
    groups: dict[tuple, dict[str, float]] = {}
    for sample in read_metric_history(run.root, run.manifest):
        test, key = "", sample.key
        if key.startswith("forge/"):
            _, test, key = key.split("/", 2)
        groups.setdefault((test, sample.step, sample.timestamp), {})[key] = sample.value
    for (test, _, _), values in groups.items():
        load: dict[str, float | str] = {"forge_test": test} if test else {}
        axis = next((axis for axis in LOAD_AXES if axis in values), None)
        yield {**load, **({axis: values[axis]} if axis else {})}, values


def _configured_load(run: ComparisonRun) -> dict[str, float | str]:
    """Read an AIPerf load from the recorded settings. Its results omit it."""
    tool = TOOLS.get(run.manifest.tool)
    if tool is None or tool.report_kind != "aiperf":
        return {}
    settings = {
        axis: coerce_load_number(run.manifest.params.get(axis))
        for axis in ("concurrency", "request_rate")
    }
    return {axis: value for axis, value in settings.items() if value is not None}


def load_points(run: ComparisonRun) -> list[LoadPoint]:
    """Return the measured points in load order."""
    configured = _configured_load(run)
    points = [
        LoadPoint(load or configured, metrics)
        for load, values in _recorded_points(run)
        if (metrics := _headlines(values))
    ]
    return sorted(
        points, key=lambda point: [(k, str(type(v)), v) for k, v in point.key]
    )
