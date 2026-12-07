"""Request and session comparison panels from AIPerf and AgentX artifacts."""

from html import escape
from math import ceil

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..benchmarks.readers import AIPERF_READER
from ..benchmarks.readers.aiperf import _nested_metric_value
from ..plotting import REPORT_COLOR_PALETTE
from .aiperf import (
    _full_label_for_run,
    _render_session_profile_table,
    read_run_evidence,
)
from .sources import ComparisonRun

# title, native summary field, statistic, displayed unit
_REQUEST = (
    ("Successful requests", "request_count", "avg", "requests"),
    ("Error Request Count", "error_request_count", "avg", "requests"),
    ("Request Throughput", "request_throughput", "avg", "requests/s"),
    ("Output Token Throughput", "output_token_throughput", "avg", "tokens/s"),
    ("Total Token Throughput", "total_token_throughput", "avg", "tokens/s"),
    ("TTFT P50", "time_to_first_token", "p50", "ms"),
    ("TTFT P95", "time_to_first_token", "p95", "ms"),
    ("ITL P50", "inter_token_latency", "p50", "ms"),
    ("ITL P95", "inter_token_latency", "p95", "ms"),
    ("Request Latency P50", "request_latency", "p50", "ms"),
    ("Request Latency P95", "request_latency", "p95", "ms"),
    ("Input Sequence Length Avg", "input_sequence_length", "avg", "tokens"),
    ("Output Sequence Length Avg", "output_sequence_length", "avg", "tokens"),
    (
        "Prefill Throughput Per User Avg",
        "prefill_throughput_per_user",
        "avg",
        "tokens/s/user",
    ),
    (
        "Output Token Throughput Per User Avg",
        "output_token_throughput_per_user",
        "avg",
        "tokens/s/user",
    ),
    ("Time to Second Token P95", "time_to_second_token", "p95", "ms"),
)
_SESSIONS = (
    ("Sessions Sent", "sessions_sent", "avg", "sessions"),
    ("Sessions Completed", "sessions_completed", "avg", "sessions"),
    ("Session Completion", "session_completion_ratio", "avg", "%"),
    (
        "Sessions Completed At Send Stop",
        "sessions_completed_at_send_stop",
        "avg",
        "sessions",
    ),
    ("Sessions Cancelled", "sessions_cancelled", "avg", "sessions"),
    ("Branches Spawned", "branches_spawned", "avg", "branches"),
    ("Branches Completed", "branches_completed", "avg", "branches"),
    ("Branches Errored", "branches_errored", "avg", "branches"),
)


def _values(runs, definitions, group):
    observed = []
    for title, field, stat, unit in definitions:
        values = [_nested_metric_value(run[group], field, stat) for run in runs]
        if unit == "%":
            values = [None if value is None else 100 * value for value in values]
        if any(value is not None for value in values):
            observed.append((title, unit, values))
    return observed


def _figure(title, panels, runs):
    rows = ceil(len(panels) / 2)
    fig = make_subplots(
        rows=rows,
        cols=2,
        subplot_titles=[panel[0] for panel in panels],
        vertical_spacing=min(0.10, 0.4 / rows),
    )
    seen = set()
    for i, (_, unit, values) in enumerate(panels):
        row, col = i // 2 + 1, i % 2 + 1
        for run, value in zip(runs, values, strict=True):
            if value is None:
                continue
            label = escape(run["version"])
            fig.add_trace(
                go.Bar(
                    x=[label],
                    y=[value],
                    name=label,
                    legendgroup=label,
                    showlegend=label not in seen,
                    marker_color=run["color"],
                    customdata=[escape(_full_label_for_run(run))],
                    hovertemplate="%{customdata}<br>%{y} " + unit + "<extra></extra>",
                ),
                row=row,
                col=col,
            )
            seen.add(label)
        fig.update_yaxes(title_text=unit, row=row, col=col)
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=330 * rows + 90,
        barmode="group",
        legend={"orientation": "h"},
    )
    return fig


def _table(title, headers, rows):
    head = "".join(f"<th>{escape(header)}</th>" for header in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return (
        f'<section class="benchflow-report-table-section"><h2>{escape(title)}</h2>'
        f'<div class="benchflow-report-table-shell"><table class="benchflow-report-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div></section>"
    )


def _baseline_table(panels, runs, baseline):
    headers = ["Run", *(f"{title} ({unit})" for title, unit, _ in panels)]
    baseline_index = next(
        (i for i, run in enumerate(runs) if run["version"] == baseline), None
    )
    if baseline_index is None or not panels:
        return ""
    rows = []
    for i, run in enumerate(runs):
        cells = [run["version"]]
        for _, _, values in panels:
            current, reference = values[i], values[baseline_index]
            display = "—" if current is None else f"{current:,.4g}"
            if (
                i != baseline_index
                and current is not None
                and reference not in (0, None)
            ):
                display += f" (Δ {(current / reference - 1) * 100:+.2f}%)"
            cells.append(display)
        rows.append(cells)
    return _table(f"Baseline comparison · {baseline}", headers, rows)


def _data_profile_table(runs):
    specs = [
        (f"{abbr} {stat}", field, stat, "tokens")
        for abbr, field in (
            ("ISL", "input_sequence_length"),
            ("OSL", "output_sequence_length"),
        )
        for stat in ("avg", "std", "p50", "p95", "max")
    ]
    specs += [
        ("Total ISL", "total_isl", "avg", "tokens"),
        ("Total OSL", "total_osl", "avg", "tokens"),
    ]
    panels = _values(runs, specs, "summary")
    if not panels:
        return ""
    panels = (
        _values(runs, [("Requests", "request_count", "avg", "requests")], "summary")
        + panels
    )
    return _table(
        "Trace Data Profile",
        ["Run", *(f"{title} ({unit})" for title, unit, _ in panels)],
        [
            [
                run["version"],
                *["—" if p[2][i] is None else f"{p[2][i]:,.4g}" for p in panels],
            ]
            for i, run in enumerate(runs)
        ],
    )


def _request_distributions(runs):
    figures = []
    for field, title in (
        ("time_to_first_token", "TTFT distribution"),
        ("inter_token_latency", "ITL distribution"),
        ("request_latency", "Request latency distribution"),
    ):
        figure = go.Figure()
        for run in runs:
            values = run["distributions"].get(field)
            if values:
                figure.add_box(
                    y=values, name=escape(run["version"]), marker_color=run["color"]
                )
        if figure.data:
            figure.update_layout(
                title=title, yaxis_title="Milliseconds", template="plotly_white"
            )
            figures.append(figure)
    return figures


def comparison_content(inputs: list[ComparisonRun], baseline: str):
    runs = []
    for index, source in enumerate(inputs):
        path = source.evidence("benchmark")
        if not path or not (
            AIPERF_READER.files(path)
            or (source.partial and (path / "profile_export.jsonl").is_file())
        ):
            continue
        summary, analysis, _ = read_run_evidence(
            source.root, path, partial=source.partial, logs_path=source.evidence("logs")
        )
        m = source.manifest
        runs.append(
            {
                "version": source.label,
                "summary": summary,
                "session_metrics": analysis["session_metrics"],
                "distributions": analysis["distributions"],
                "accelerator": m.accelerator or "unknown",
                "tp": m.tp or "—",
                "replicas": m.replicas or "—",
                "pp": m.params.get("pp") or m.tags.get("pipeline_parallelism") or "—",
                "color": REPORT_COLOR_PALETTE[index % len(REPORT_COLOR_PALETTE)],
            }
        )
    if not runs:
        return [], []
    requests = _values(runs, _REQUEST, "summary")
    sessions = _values(runs, _SESSIONS, "session_metrics")
    figures = [
        _figure(title, panels, runs)
        for title, panels in (
            ("Request level metrics", requests),
            ("Session level metrics", sessions),
        )
        if panels
    ]
    figures.extend(_request_distributions(runs))
    tables = [
        _baseline_table(requests, runs, baseline),
        _data_profile_table(runs),
        _render_session_profile_table(runs),
    ]
    return figures, [table for table in tables if table]
