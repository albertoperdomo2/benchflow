from __future__ import annotations

from math import isfinite
from pathlib import Path
from typing import Any

BENCHMARK_INDEX_KEY = "_benchflow_benchmark_index"
INDEX_AXIS = "Benchmark index"
PHYSICAL_AXES = ("Concurrency", "RPS")


def _get_nested(data: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if not isinstance(data, dict):
            return default
        data = data.get(key, default)
    return data


def _axis_value(values: Any, benchmark_index: int) -> Any:
    if not isinstance(values, list):
        return values
    if len(values) == 1:
        return values[0]
    if benchmark_index < len(values):
        return values[benchmark_index]
    return values[0] if values else None


def _benchmark_index(benchmark_run: dict[str, Any], fallback: int) -> int:
    raw_index = benchmark_run.get(BENCHMARK_INDEX_KEY, fallback)
    try:
        return int(raw_index)
    except (TypeError, ValueError):
        return fallback


def native_load(
    benchmark: dict[str, Any],
    index: int,
    path: Path | None = None,
) -> tuple[str, float]:
    """Return the physical sweep coordinate; the index identifies unlabelled points."""
    index = _benchmark_index(benchmark, index)
    config = benchmark.get("config") or {}
    args = benchmark.get("args") or {}
    strategy = (
        config.get("strategy")
        or _get_nested(benchmark, "scheduler", "strategy")
        or args.get("strategy")
    )
    profile = config.get("profile") or args.get("profile")
    sections = [
        section for section in (strategy, profile, args) if isinstance(section, dict)
    ]
    strategy_type = str(
        _get_nested(strategy, "type_")
        or _get_nested(profile, "type_")
        or (profile if isinstance(profile, str) else "")
    ).lower()
    fields = [
        ("streams", "concurrency"),
        ("rate", "request_rate"),
        ("max_concurrency", "max_concurrency"),
    ]
    if strategy_type == "throughput":
        fields = [fields[2], fields[0], fields[1]]
    for section in sections:
        for field, axis in fields:
            value = coerce_load_number(_axis_value(section.get(field), index))
            if value is not None and isfinite(value) and value >= 0:
                if field == "rate" and strategy_type in {"concurrent", "concurrency"}:
                    return "concurrency", value
                return axis, value
    # The BenchFlow replay runner names a separate result after its configured concurrency.
    if path and path.stem.startswith("benchmark_output_rate_"):
        value = coerce_load_number(path.stem.removeprefix("benchmark_output_rate_"))
        if value is not None and isfinite(value) and value >= 0:
            return "concurrency", value
    return "load_step", float(index)


def extract_intended_load(benchmark_run: dict[str, Any], benchmark_index: int) -> float:
    return native_load(benchmark_run, benchmark_index)[1]


def coerce_load_number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def benchmark_load_sort_key(
    benchmark_run: dict[str, Any], benchmark_index: int
) -> tuple[int, float, str, int]:
    load_value = extract_intended_load(benchmark_run, benchmark_index)
    numeric_load = coerce_load_number(load_value)
    if numeric_load is not None:
        return (0, numeric_load, "", benchmark_index)
    return (1, float("inf"), str(load_value), benchmark_index)


def is_rate_based_benchmark(benchmark_run: dict[str, Any]) -> bool:
    return native_load(benchmark_run, 0)[0] == "request_rate"


def labeled_load(
    benchmark: dict, index: int, path: Path | None = None
) -> tuple[str, float]:
    axis, value = native_load(benchmark, index, path)
    label = {"request_rate": "RPS", "load_step": INDEX_AXIS}.get(axis, "Concurrency")
    return label, value


def benchmark_axis_label(benchmark_run: dict[str, Any], benchmark_index: int) -> str:
    return labeled_load(benchmark_run, benchmark_index)[0]


def format_load_value(value: Any) -> str:
    numeric_value = coerce_load_number(value)
    if numeric_value is None:
        return str(value)
    if numeric_value.is_integer():
        return str(int(numeric_value))
    return f"{numeric_value:g}"
