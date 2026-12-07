"""GuideLLM measurements shared by the HTML and static report renderers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..benchmarks.load_axis import (
    BENCHMARK_INDEX_KEY,
    benchmark_axis_label,
    benchmark_load_sort_key,
    coerce_load_number,
    extract_intended_load,
    format_load_value,
)


def load_benchmarks(path: Path) -> list[dict]:
    with path.open() as handle:
        payload = json.load(handle)

    benchmarks = payload["benchmarks"]
    indexed_benchmarks = []
    for index, item in enumerate(benchmarks):
        if not isinstance(item, dict):
            continue
        item.setdefault(BENCHMARK_INDEX_KEY, index)
        indexed_benchmarks.append((index, item))
    indexed_benchmarks.sort(key=lambda item: benchmark_load_sort_key(item[1], item[0]))
    return [item for _, item in indexed_benchmarks]


def _number(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _ratio(value: float, denominator: float) -> float:
    return value / denominator if denominator > 0 else np.nan


def get_percentile(metric_blob: dict, percentile_name: str) -> float:
    total = metric_blob.get("total") or {}
    return _number((total.get("percentiles") or {}).get(percentile_name))


def get_mean(metric_blob: dict) -> float:
    return _number((metric_blob.get("total") or {}).get("mean"))


def parse_thresholds(raw: str) -> list[float]:
    values = [float(token.strip()) for token in raw.split(",") if token.strip()]
    return sorted(values)


def percentile(values: list[float], pct: float) -> float:
    observed = np.asarray(values, dtype=float)
    observed = observed[np.isfinite(observed)]
    return float(np.percentile(observed, pct)) if observed.size else np.nan


def ccdf(values: list[float]) -> tuple[np.ndarray, np.ndarray]:
    observed = np.asarray(values, dtype=float)
    ordered = np.sort(observed[np.isfinite(observed)])
    exceedance = np.arange(len(ordered), 0, -1) / len(ordered)
    return ordered, exceedance


def request_timing_arrays(requests: list[dict]) -> dict[str, list[float]]:
    queue_wait_s = []
    ttft_s = []
    decode_s = []
    effective_prefill_toksps = []
    effective_decode_toksps = []

    for request in requests:
        timings = (request.get("info") or {}).get("timings") or {}
        queued = timings.get("queued")
        dequeued = timings.get("dequeued")
        request_start = timings.get("request_start")
        first_token = timings.get("first_token_iteration")
        last_token = timings.get("last_token_iteration")
        prompt_tokens = request.get("prompt_tokens")
        output_tokens = request.get("output_tokens")

        if queued is not None and dequeued is not None and dequeued >= queued:
            queue_wait_s.append(float(dequeued - queued))

        if (
            request_start is not None
            and first_token is not None
            and first_token >= request_start
        ):
            ttft_duration = float(first_token - request_start)
            ttft_s.append(ttft_duration)
            if prompt_tokens is not None and ttft_duration > 0:
                effective_prefill_toksps.append(float(prompt_tokens) / ttft_duration)

        if (
            first_token is not None
            and last_token is not None
            and last_token >= first_token
        ):
            decode_duration = float(last_token - first_token)
            decode_s.append(decode_duration)
            decode_tokens = None
            if output_tokens is not None:
                decode_tokens = max(float(output_tokens) - 1.0, 1.0)
            if decode_tokens is not None and decode_duration > 0:
                effective_decode_toksps.append(decode_tokens / decode_duration)

    return {
        "queue_wait_s": queue_wait_s,
        "ttft_s": ttft_s,
        "decode_s": decode_s,
        "effective_prefill_toksps": effective_prefill_toksps,
        "effective_decode_toksps": effective_decode_toksps,
    }


def pearson_correlation(x_values: list[float], y_values: list[float]) -> float:
    if len(x_values) < 2 or len(y_values) < 2:
        return float("nan")

    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    observed = np.isfinite(x) & np.isfinite(y)
    x, y = x[observed], y[observed]
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")

    return float(np.corrcoef(x, y)[0, 1])


def goodput_rps(
    requests: list[dict],
    duration_seconds: float,
    ttft_threshold_ms: float,
    itl_threshold_ms: float,
) -> float:
    if duration_seconds <= 0:
        return float("nan")

    good_requests = 0
    for request in requests:
        ttft = request.get("time_to_first_token_ms")
        itl = request.get("inter_token_latency_ms")
        if ttft is None or itl is None:
            continue
        if ttft <= ttft_threshold_ms and itl <= itl_threshold_ms:
            good_requests += 1

    return good_requests / duration_seconds


def goodput_output_toksps(
    requests: list[dict],
    duration_seconds: float,
    ttft_threshold_ms: float,
    itl_threshold_ms: float,
) -> float:
    if duration_seconds <= 0:
        return float("nan")

    good_output_tokens = 0.0
    for request in requests:
        ttft = request.get("time_to_first_token_ms")
        itl = request.get("inter_token_latency_ms")
        output_tokens = request.get("output_tokens")
        if ttft is None or itl is None or output_tokens is None:
            continue
        if ttft <= ttft_threshold_ms and itl <= itl_threshold_ms:
            good_output_tokens += float(output_tokens)

    return good_output_tokens / duration_seconds


def summarize_benchmarks(
    benchmarks: list[dict],
    strict_slo: tuple[float, float],
    relaxed_slo: tuple[float, float],
    gpu_count: float | None = None,
) -> list[dict]:
    rows = []

    for benchmark_index, benchmark in enumerate(benchmarks):
        metrics = benchmark.get("metrics") or {}
        totals = metrics.get("request_totals") or {}
        breakdown = benchmark.get("requests") or {}
        requests = breakdown.get("successful") or []
        incomplete_requests = breakdown.get("incomplete") or []
        load_value = extract_intended_load(benchmark, benchmark_index)
        concurrency = coerce_load_number(load_value)
        if concurrency is None:
            concurrency = float(benchmark_index + 1)
        load_axis = benchmark_axis_label(benchmark, benchmark_index)
        duration = _number(benchmark.get("duration"))
        total_requests = _number(totals.get("total"))
        successful = _number(totals.get("successful"))
        incomplete = _number(totals.get("incomplete"))
        errored = _number(totals.get("errored"))
        concurrency_per_gpu = concurrency / gpu_count if gpu_count else np.nan

        ttft = metrics.get("time_to_first_token_ms") or {}
        itl = metrics.get("inter_token_latency_ms") or {}
        successful_timings = request_timing_arrays(requests)
        strict_goodput_rps_value = goodput_rps(requests, duration, *strict_slo)
        relaxed_goodput_rps_value = goodput_rps(requests, duration, *relaxed_slo)
        strict_goodput_output_toksps_value = goodput_output_toksps(
            requests, duration, *strict_slo
        )
        relaxed_goodput_output_toksps_value = goodput_output_toksps(
            requests, duration, *relaxed_slo
        )

        measured_rps = get_mean(metrics.get("requests_per_second") or {})
        output_rate = metrics.get("output_tokens_per_second") or {}
        output_tok_per_sec = get_mean(output_rate)
        total_tok_per_sec = get_mean(metrics.get("tokens_per_second") or {})
        prompt_tok_mean = get_mean(metrics.get("prompt_token_count") or {})
        successful_prompt_toksps = prompt_tok_mean * measured_rps
        mean_output_tokens = get_mean(metrics.get("output_token_count") or {})
        completed_tokens = sum(
            request.get("output_tokens") or 0 for request in requests
        )
        incomplete_tokens = sum(
            request.get("output_tokens") or 0 for request in incomplete_requests
        )
        incomplete_progress = [
            request["output_tokens"] / mean_output_tokens
            for request in incomplete_requests
            if request.get("output_tokens") is not None and mean_output_tokens > 0
        ]

        rows.append(
            {
                "benchmark": benchmark,
                "concurrency": concurrency,
                "load_axis": load_axis,
                "load_label": format_load_value(concurrency),
                "duration": duration,
                "requests": requests,
                "incomplete_requests": incomplete_requests,
                "successful": successful,
                "incomplete": incomplete,
                "errored": errored,
                "total": total_requests,
                "success_rate": _ratio(successful, total_requests),
                "incomplete_rate": _ratio(incomplete, total_requests),
                "errored_rate": _ratio(errored, total_requests),
                "raw_success_rps": measured_rps,
                "concurrency_per_gpu": concurrency_per_gpu,
                "raw_success_rps_per_gpu": measured_rps / gpu_count
                if gpu_count
                else np.nan,
                "successful_prompt_toksps": successful_prompt_toksps,
                "successful_prompt_toksps_per_gpu": (
                    successful_prompt_toksps / gpu_count if gpu_count else np.nan
                ),
                "successful_output_toksps": output_tok_per_sec,
                "successful_output_toksps_per_gpu": (
                    output_tok_per_sec / gpu_count if gpu_count else np.nan
                ),
                "successful_total_toksps": total_tok_per_sec,
                "successful_total_toksps_per_gpu": (
                    total_tok_per_sec / gpu_count if gpu_count else np.nan
                ),
                "incomplete_output_toksps": _ratio(incomplete_tokens, duration),
                "incomplete_total_toksps": (
                    sum(
                        request["total_tokens"]
                        for request in incomplete_requests
                        if request.get("total_tokens") is not None
                    )
                    / duration
                    if duration
                    else 0.0
                ),
                "strict_goodput_rps": strict_goodput_rps_value,
                "relaxed_goodput_rps": relaxed_goodput_rps_value,
                "strict_goodput_rps_per_gpu": (
                    strict_goodput_rps_value / gpu_count if gpu_count else np.nan
                ),
                "relaxed_goodput_rps_per_gpu": (
                    relaxed_goodput_rps_value / gpu_count if gpu_count else np.nan
                ),
                "strict_goodput_output_toksps": strict_goodput_output_toksps_value,
                "relaxed_goodput_output_toksps": relaxed_goodput_output_toksps_value,
                "strict_goodput_output_toksps_per_gpu": (
                    strict_goodput_output_toksps_value / gpu_count
                    if gpu_count
                    else np.nan
                ),
                "relaxed_goodput_output_toksps_per_gpu": (
                    relaxed_goodput_output_toksps_value / gpu_count
                    if gpu_count
                    else np.nan
                ),
                "ttft_p50_ms": get_percentile(ttft, "p50"),
                "ttft_p95_ms": get_percentile(ttft, "p95"),
                "ttft_p99_ms": get_percentile(ttft, "p99"),
                "itl_p95_ms": get_percentile(itl, "p95"),
                "itl_p99_ms": get_percentile(itl, "p99"),
                "output_toks_per_second_p50": get_percentile(output_rate, "p50"),
                "output_toks_per_second_p05": get_percentile(output_rate, "p05"),
                "ttft_tail_p95_p50": _ratio(
                    get_percentile(ttft, "p95"), get_percentile(ttft, "p50")
                ),
                "ttft_tail_p99_p50": _ratio(
                    get_percentile(ttft, "p99"), get_percentile(ttft, "p50")
                ),
                "itl_tail_p95_p50": _ratio(
                    get_percentile(itl, "p95"), get_percentile(itl, "p50")
                ),
                "itl_tail_p99_p50": _ratio(
                    get_percentile(itl, "p99"), get_percentile(itl, "p50")
                ),
                "ttft_tpot_corr": pearson_correlation(
                    [request.get("time_to_first_token_ms") for request in requests],
                    [request.get("time_per_output_token_ms") for request in requests],
                ),
                "queue_wait_p50_s": percentile(successful_timings["queue_wait_s"], 50),
                "queue_wait_p95_s": percentile(successful_timings["queue_wait_s"], 95),
                "decode_duration_p50_s": percentile(successful_timings["decode_s"], 50),
                "decode_duration_p95_s": percentile(successful_timings["decode_s"], 95),
                "effective_prefill_toksps_p50": percentile(
                    successful_timings["effective_prefill_toksps"], 50
                ),
                "effective_decode_toksps_p50": percentile(
                    successful_timings["effective_decode_toksps"], 50
                ),
                "useful_output_fraction": _ratio(
                    completed_tokens, completed_tokens + incomplete_tokens
                ),
                "incomplete_progress_mean": (
                    float(np.mean(incomplete_progress))
                    if incomplete_progress
                    else np.nan
                ),
                "incomplete_progress_p50": percentile(incomplete_progress, 50),
                "queued_time_avg_s": _number(
                    (benchmark.get("scheduler_metrics") or {}).get("queued_time_avg")
                ),
                "request_targeted_start_delay_avg_s": _number(
                    (benchmark.get("scheduler_metrics") or {}).get(
                        "request_targeted_start_delay_avg"
                    )
                ),
            }
        )

    return rows


def actual_concurrency_percentiles(
    rows: list[dict],
    min_samples: int = 20,
) -> list[dict]:
    samples: list[tuple[int, float]] = []

    for row in rows:
        timed_requests = []
        for request in row["requests"]:
            start_time = request.get("request_start_time")
            end_time = request.get("request_end_time")
            ttft_ms = request.get("time_to_first_token_ms")
            if start_time is None or end_time is None or ttft_ms is None:
                continue
            if end_time < start_time:
                continue
            timed_requests.append((float(start_time), float(end_time), float(ttft_ms)))

        if not timed_requests:
            continue

        start_times = np.sort(
            np.asarray([start for start, _, _ in timed_requests], dtype=float)
        )
        end_times = np.sort(
            np.asarray([end for _, end, _ in timed_requests], dtype=float)
        )

        for start_time, _, ttft_ms in timed_requests:
            actual_concurrency = int(
                np.searchsorted(start_times, start_time, side="right")
                - np.searchsorted(end_times, start_time, side="right")
            )
            samples.append((actual_concurrency, ttft_ms))

    if not samples:
        return []

    max_actual = max(actual for actual, _ in samples)
    bins: list[tuple[int, int]] = []
    lower = 1
    upper = 1
    while lower <= max_actual:
        bins.append((lower, min(upper, max_actual)))
        if lower == 1:
            lower, upper = 2, 3
        else:
            lower *= 2
            upper = lower * 2 - 1

    summaries = []
    for lower, upper in bins:
        ttft_values = [
            ttft_ms for actual, ttft_ms in samples if lower <= actual <= upper
        ]
        if len(ttft_values) < min_samples:
            continue
        x_value = float(lower) if lower == upper else float(np.sqrt(lower * upper))
        label = str(lower) if lower == upper else f"{lower}-{upper}"
        summaries.append(
            {
                "x": x_value,
                "label": label,
                "count": len(ttft_values),
                "ttft_p50_ms": percentile(ttft_values, 50),
                "ttft_p95_ms": percentile(ttft_values, 95),
                "ttft_p99_ms": percentile(ttft_values, 99),
            }
        )

    return summaries


def select_ccdf_levels(concurrency_levels: list[int]) -> list[int]:
    preferred = [concurrency_levels[0], 100, 300, concurrency_levels[-1]]
    selected = []
    seen = set()

    for target in preferred:
        chosen = min(concurrency_levels, key=lambda value: (abs(value - target), value))
        if chosen not in seen:
            selected.append(chosen)
            seen.add(chosen)

    return selected


def temporal_bins(benchmark: dict, bin_count: int) -> dict[str, np.ndarray]:
    requests = (benchmark.get("requests") or {}).get("successful") or []
    start_time = float(benchmark["start_time"])
    end_time = float(benchmark["end_time"])

    boundaries = np.linspace(start_time, end_time, bin_count + 1)
    centers = (boundaries[:-1] + boundaries[1:]) / 2.0

    ttft_p95 = np.full(bin_count, np.nan)
    tpot_p95 = np.full(bin_count, np.nan)
    completion_rps = np.zeros(bin_count)

    for index in range(bin_count):
        begin = boundaries[index]
        finish = boundaries[index + 1]
        window = [
            request
            for request in requests
            if request.get("request_end_time") is not None
            and begin <= request["request_end_time"] < finish
        ]
        if not window:
            continue

        ttft_values = [request.get("time_to_first_token_ms") for request in window]
        tpot_values = [request.get("time_per_output_token_ms") for request in window]

        ttft_p95[index] = percentile(ttft_values, 95)
        tpot_p95[index] = percentile(tpot_values, 95)
        completion_rps[index] = len(window) / max(finish - begin, 1e-9)

    progress_percent = (centers - start_time) / max(end_time - start_time, 1e-9) * 100.0
    return {
        "progress_percent": progress_percent,
        "ttft_p95_ms": ttft_p95,
        "tpot_p95_ms": tpot_p95,
        "completion_rps": completion_rps,
    }


def pareto_frontier(rows: list[dict]) -> list[dict]:
    ordered = sorted(
        rows, key=lambda row: (row["ttft_p95_ms"], -row["raw_success_rps"])
    )
    frontier = []
    best_goodput = float("-inf")

    for row in ordered:
        if row["raw_success_rps"] > best_goodput:
            frontier.append(row)
            best_goodput = row["raw_success_rps"]

    return frontier


def compute_slo_sweep(
    rows: list[dict],
    ttft_thresholds: list[float],
    itl_thresholds: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    max_goodput = np.zeros((len(ttft_thresholds), len(itl_thresholds)))
    best_concurrency = np.zeros((len(ttft_thresholds), len(itl_thresholds)))

    for ttft_index, ttft_threshold in enumerate(ttft_thresholds):
        for itl_index, itl_threshold in enumerate(itl_thresholds):
            best_row = None
            best_value = float("-inf")
            for row in rows:
                value = goodput_rps(
                    row["requests"],
                    row["duration"],
                    ttft_threshold,
                    itl_threshold,
                )
                if value > best_value + 1e-12:
                    best_value = value
                    best_row = row
                elif abs(value - best_value) <= 1e-12 and best_row is not None:
                    if row["concurrency"] < best_row["concurrency"]:
                        best_row = row

            max_goodput[ttft_index, itl_index] = best_value
            best_concurrency[ttft_index, itl_index] = (
                best_row["concurrency"] if best_row else np.nan
            )

    return max_goodput, best_concurrency
