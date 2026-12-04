"""Plot a recorded metric at its original steps and timestamps."""
from html import escape

import plotly.graph_objects as go
from ..benchmarks.readers import MetricSample


_UNITS = {
    "inference_perf.successful_requests": "Requests",
    "inference_perf.failed_requests": "Requests",
    "inference_perf.requests_per_second": "Requests/s",
    "inference_perf.input_tokens_per_second": "Tokens/s",
    "inference_perf.output_tokens_per_second": "Tokens/s",
    "inference_perf.total_tokens_per_second": "Tokens/s",
    "inference_perf.request_latency_seconds_p95": "Seconds",
    "inference_perf.ttft_seconds_p95": "Seconds",
    "inference_perf.itl_seconds_p95": "Seconds",
    "concurrency": "Requests",
    "max_concurrency": "Requests",
    "requests/request_concurrency_mean": "Requests",
    "request_rate": "Requests/s",
    "throughput/throughput_requests_per_sec": "Requests/s",
    "throughput/request_throughput": "Requests/s",
    "throughput/throughput_output_tokens_per_sec": "Tokens/s",
    "throughput/total_tokens_per_second": "Tokens/s",
    "tokens/output_token_throughput": "Tokens/s",
    "tokens/total_token_throughput": "Tokens/s",
    "total_token_throughput": "Tokens/s",
    "requests/error_rate": "Fraction of requests",
    "requests/total_requests": "Requests",
    "requests/successful_requests": "Requests",
    "requests/failed_requests": "Requests",
    "request_count": "Requests",
    "error_request_count": "Requests",
    "throughput/total_input_tokens": "Tokens",
    "throughput/total_output_tokens": "Tokens",
    "throughput/total_tokens": "Tokens",
    "total_output_tokens": "Tokens",
}


def _unit(key: str) -> str:
    if key.startswith(
        ("ttft/", "tpot/", "itl/", "latency/", "e2e_latency/")
    ) and key.endswith("_ms"):
        return "Milliseconds"
    if key.startswith("e2e_latency/latency_") and key.endswith("_sec"):
        return "Seconds"
    return _UNITS.get(key, "Recorded value")


def metric_figure(
    key: str, series: list[tuple[str, str, bool, list[MetricSample]]]
) -> go.Figure:
    figure = go.Figure()
    for label, color, archived, samples in series:
        samples.sort(key=lambda point: (point.step, point.timestamp))
        figure.add_scatter(
            name=escape(label),
            mode="markers",
            marker={"color": color, "size": 9},
            x=[point.step for point in samples],
            y=[point.value for point in samples],
            customdata=[point.timestamp for point in samples] if archived else None,
            hovertemplate="Step %{x}<br>Value %{y}"
            + ("<br>Timestamp %{customdata} ms" if archived else "")
            + "<extra>%{fullData.name}</extra>",
        )
    figure.update_layout(
        title=escape(key),
        template="plotly_white",
        height=370,
        xaxis_title="Recorded metric step",
        yaxis_title=_unit(key),
        showlegend=True,
    )
    return figure


