"""GuideLLM benchmark charts for a local single-run report."""

from __future__ import annotations

from collections.abc import Callable
from textwrap import fill

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..plotting import REPORT_COLORS as COLORS
from ..reporting.guidellm import (
    actual_concurrency_percentiles,
    ccdf,
    compute_slo_sweep,
    pareto_frontier,
    select_ccdf_levels,
    temporal_bins,
)
from ..benchmarks.load_axis import INDEX_AXIS, PHYSICAL_AXES, format_load_value


PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": [
        "lasso2d",
        "select2d",
        "autoScale2d",
    ],
}

FIGURE_HEIGHT = 610
FIGURE_WIDTH = 640
SUBTITLE_WRAP = 52


def title_text(title: str, subtitle: str) -> str:
    wrapped = "<br>".join(fill(subtitle, width=SUBTITLE_WRAP).splitlines())
    return (
        f"{title}"
        f"<br><span style='font-size:10px;color:{COLORS['gray']}'>{wrapped}</span>"
    )


def row_load_label(row: dict) -> str:
    return str(row.get("load_label") or format_load_value(row["concurrency"]))


def load_axis_label(rows: list[dict]) -> str:
    labels = {
        str(row.get("load_axis") or "Concurrency").strip() or "Concurrency"
        for row in rows
    }
    return labels.pop() if len(labels) == 1 else "Load"


def target_load_axis_title(rows: list[dict], *, per_gpu: bool = False) -> str:
    axis_label = load_axis_label(rows)
    if axis_label == "RPS":
        return "Target RPS per GPU" if per_gpu else "Target RPS"
    if axis_label == "Concurrency":
        return "Target concurrency per GPU" if per_gpu else "Target concurrency"
    return axis_label


def load_hover_label(rows: list[dict]) -> str:
    axis_label = load_axis_label(rows)
    return "Load point" if axis_label == "Load" else axis_label


def apply_layout(
    fig: go.Figure,
    *,
    title: str,
    subtitle: str,
    height: int = FIGURE_HEIGHT,
    legend_x: float = 0.02,
    legend_y: float = 0.98,
) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"family": "Arial, DejaVu Sans, sans-serif", "size": 12},
        title={
            "text": title_text(title, subtitle),
            "x": 0.5,
            "xanchor": "center",
            "y": 0.985,
            "yanchor": "top",
            "font": {"size": 18},
            "automargin": True,
        },
        height=height,
        width=FIGURE_WIDTH,
        margin={"l": 70, "r": 40, "t": 175, "b": 85},
        legend={
            "bgcolor": "rgba(255,255,255,0.85)",
            "bordercolor": "black",
            "borderwidth": 1,
            "font": {"size": 10},
            "x": legend_x,
            "y": legend_y,
        },
        hovermode="closest",
    )
    fig.update_xaxes(
        side="bottom",
        title_standoff=18,
        automargin=True,
    )
    fig.update_yaxes(
        title_standoff=14,
        automargin=True,
    )
    return fig


def apply_load_axis(fig: go.Figure, rows: list[dict], coordinates: np.ndarray) -> None:
    # Index zero and a configured zero load must remain visible.
    positive_physical = load_axis_label(rows) in PHYSICAL_AXES and np.all(
        coordinates > 0
    )
    fig.update_xaxes(
        type="log" if positive_physical else "linear",
        tickmode="array",
        tickvals=list(coordinates),
        ticktext=[format_load_value(value) for value in coordinates],
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
        zeroline=False,
    )


def discrete_colorscale(colors: list[str]) -> list[list[float | str]]:
    if len(colors) == 1:
        return [[0.0, colors[0]], [1.0, colors[0]]]
    scale = []
    steps = len(colors)
    for index, color in enumerate(colors):
        start = index / steps
        end = (index + 1) / steps
        scale.append([start, color])
        scale.append([end, color])
    return scale


def build_completion_breakdown(rows: list[dict]) -> go.Figure:
    concurrency = [row_load_label(row) for row in rows]
    hover_label = load_hover_label(rows)
    success_pct = [row["success_rate"] * 100.0 for row in rows]
    incomplete_pct = [row["incomplete_rate"] * 100.0 for row in rows]
    errored_pct = [row["errored_rate"] * 100.0 for row in rows]

    fig = go.Figure()
    fig.add_bar(
        x=concurrency,
        y=success_pct,
        name="Successful",
        marker_color=COLORS["blue"],
        customdata=[[row["successful"], row["total"]] for row in rows],
        hovertemplate=f"{hover_label}=%{{x}}<br>Successful=%{{y:.2f}}%<br>Count=%{{customdata[0]}}/%{{customdata[1]}}<extra></extra>",
    )
    fig.add_bar(
        x=concurrency,
        y=incomplete_pct,
        name="Incomplete",
        marker_color=COLORS["orange"],
        customdata=[[row["incomplete"], row["total"]] for row in rows],
        hovertemplate=f"{hover_label}=%{{x}}<br>Incomplete=%{{y:.2f}}%<br>Count=%{{customdata[0]}}/%{{customdata[1]}}<extra></extra>",
    )
    if any(value > 0 for value in errored_pct):
        fig.add_bar(
            x=concurrency,
            y=errored_pct,
            name="Errored",
            marker_color=COLORS["red"],
            customdata=[[row["errored"], row["total"]] for row in rows],
            hovertemplate=f"{hover_label}=%{{x}}<br>Errored=%{{y:.2f}}%<br>Count=%{{customdata[0]}}/%{{customdata[1]}}<extra></extra>",
        )

    fig.update_layout(barmode="stack")
    fig.update_yaxes(
        title_text="Request share (%)",
        range=[0, 105],
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    fig.update_xaxes(title_text=target_load_axis_title(rows))
    return apply_layout(
        fig,
        title="(a) Completion Breakdown",
        subtitle="Higher successful share is better; rising incomplete share indicates the system is accepting work it cannot retire in time.",
        legend_x=0.01,
        legend_y=0.02,
    )


def build_tail_amplification(rows: list[dict]) -> go.Figure:
    concurrency = np.asarray([row["concurrency"] for row in rows], dtype=float)
    hover_label = load_hover_label(rows)
    fig = go.Figure()
    series = [
        ("TTFT p95/p50", "ttft_tail_p95_p50", COLORS["blue"], "solid", "circle"),
        ("TTFT p99/p50", "ttft_tail_p99_p50", COLORS["orange"], "dash", "circle"),
        ("ITL p95/p50", "itl_tail_p95_p50", COLORS["green"], "solid", "square"),
        ("ITL p99/p50", "itl_tail_p99_p50", COLORS["red"], "dash", "square"),
    ]
    for name, key, color, dash, symbol in series:
        fig.add_scatter(
            x=concurrency,
            y=[row[key] for row in rows],
            mode="lines+markers",
            name=name,
            line={"color": color, "width": 2, "dash": dash},
            marker={"symbol": symbol, "size": 8},
            hovertemplate=f"{hover_label}=%{{x}}<br>{name}=%{{y:.2f}}<extra></extra>",
        )
    apply_load_axis(fig, rows, concurrency)
    fig.update_xaxes(title_text=target_load_axis_title(rows))
    fig.update_yaxes(
        title_text="Tail amplification ratio (pXX/p50)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(b) Tail Amplification",
        subtitle="Computed as p95/p50 and p99/p50 for TTFT and ITL. Ratios closer to 1 are better; rising TTFT ratios indicate startup or prefill instability under load.",
    )


def build_ttft_tpot_coupling(rows: list[dict]) -> go.Figure:
    concurrency = np.asarray([row["concurrency"] for row in rows], dtype=float)
    hover_label = load_hover_label(rows)
    fig = go.Figure()
    fig.add_scatter(
        x=concurrency,
        y=[row["ttft_tpot_corr"] for row in rows],
        mode="lines+markers",
        line={"color": COLORS["purple"], "width": 2},
        marker={"size": 8},
        hovertemplate=f"{hover_label}=%{{x}}<br>Correlation=%{{y:.3f}}<extra></extra>",
        name="Correlation",
        showlegend=False,
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color=COLORS["gray"], line_width=1)
    apply_load_axis(fig, rows, concurrency)
    fig.update_xaxes(title_text=target_load_axis_title(rows))
    fig.update_yaxes(
        title_text="Correlation: TTFT vs TPOT",
        range=[-0.1, 1.0],
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(c) TTFT/TPOT Coupling",
        subtitle="Lower is better; higher coupling means requests that start badly also stream badly, a stronger sign of full-system saturation.",
    )


def build_ttft_ccdf(rows: list[dict]) -> go.Figure:
    levels = select_ccdf_levels([row["concurrency"] for row in rows])
    row_by_concurrency = {row["concurrency"]: row for row in rows}
    colors = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"]]
    symbols = ["circle", "square", "triangle-up", "triangle-down"]
    level_prefix = {"Concurrency": "C", INDEX_AXIS: "#"}.get(
        load_axis_label(rows), "RPS"
    )

    fig = go.Figure()
    for level, color, symbol in zip(levels, colors, symbols):
        ttft_values = [
            request.get("time_to_first_token_ms")
            for request in row_by_concurrency[level]["requests"]
        ]
        x_values, y_values = ccdf(ttft_values)
        fig.add_scatter(
            x=x_values,
            y=y_values,
            mode="lines+markers",
            line={"color": color, "width": 2, "shape": "hv"},
            marker={"symbol": symbol, "size": 6},
            name=f"{level_prefix}={format_load_value(level)}",
            hovertemplate="TTFT=%{x:.1f} ms<br>P(TTFT > x)=%{y:.4f}<extra></extra>",
        )

    fig.update_xaxes(
        type="log", title_text="TTFT (ms)", showgrid=True, gridcolor="rgba(0,0,0,0.08)"
    )
    fig.update_yaxes(
        type="log",
        title_text="P(TTFT > x)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(d) TTFT Tail Distribution",
        subtitle="Curves farther left and dropping faster are better; this exposes heavy TTFT tails that boxplots tend to hide.",
    )


def build_ttft_box_distribution(rows: list[dict]) -> go.Figure:
    categories = []
    ttft_values = []
    for row in rows:
        label = row_load_label(row)
        values = [request.get("time_to_first_token_ms") for request in row["requests"]]
        categories.extend([label] * len(values))
        ttft_values.extend(values)
    category_order = [row_load_label(row) for row in rows]
    hover_label = load_hover_label(rows)

    fig = go.Figure()
    fig.add_box(
        x=categories,
        y=ttft_values,
        name="Distribution",
        boxpoints=False,
        line={"color": COLORS["blue"]},
        fillcolor="rgba(50,116,161,0.45)",
        hovertemplate=f"{hover_label}=%{{x}}<br>TTFT=%{{y:.1f}} ms<extra></extra>",
    )
    fig.add_scatter(
        x=category_order,
        y=[row["ttft_p50_ms"] for row in rows],
        mode="lines+markers",
        line={"color": COLORS["green"], "width": 2},
        marker={"size": 8},
        name="p50",
        hovertemplate=f"{hover_label}=%{{x}}<br>TTFT p50=%{{y:.1f}} ms<extra></extra>",
    )
    fig.add_scatter(
        x=category_order,
        y=[row["ttft_p95_ms"] for row in rows],
        mode="lines+markers",
        line={"color": COLORS["orange"], "width": 2, "dash": "dash"},
        marker={"size": 8},
        name="p95",
        hovertemplate=f"{hover_label}=%{{x}}<br>TTFT p95=%{{y:.1f}} ms<extra></extra>",
    )
    fig.update_xaxes(
        title_text=load_axis_label(rows),
        categoryorder="array",
        categoryarray=category_order,
    )
    fig.update_yaxes(
        type="log", title_text="TTFT (ms)", showgrid=True, gridcolor="rgba(0,0,0,0.08)"
    )
    return apply_layout(
        fig,
        title="(e) TTFT Box Distribution",
        subtitle="Lower and tighter is better; the boxes summarize spread while the p50 and p95 overlays show center and tail movement.",
    )


def build_throughput_latency_frontier(rows: list[dict]) -> go.Figure:
    frontier = pareto_frontier(rows)
    hover_label = load_hover_label(rows)
    fig = go.Figure()
    fig.add_scatter(
        x=[row["ttft_p95_ms"] for row in rows],
        y=[row["raw_success_rps"] for row in rows],
        mode="markers+text",
        text=[row_load_label(row) for row in rows],
        textposition="top center",
        marker={
            "size": 10,
            "color": COLORS["blue"],
            "line": {"color": "black", "width": 0.5},
            "opacity": 0.8,
        },
        name="Tested points",
        hovertemplate=f"{hover_label}=%{{text}}<br>TTFT p95=%{{x:.1f}} ms<br>Total req/s=%{{y:.3f}}<extra></extra>",
    )
    fig.add_scatter(
        x=[row["ttft_p95_ms"] for row in frontier],
        y=[row["raw_success_rps"] for row in frontier],
        mode="lines",
        line={"color": COLORS["orange"], "width": 2, "dash": "dash"},
        name="Pareto frontier",
        hoverinfo="skip",
    )
    fig.update_xaxes(
        type="log",
        title_text="TTFT p95 (ms)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    fig.update_yaxes(
        title_text="Total request throughput (req/s)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(f) Throughput/Latency Frontier",
        subtitle="Up-left is better; frontier points are not dominated by another tested load point on both throughput and tail latency.",
    )


def build_temporal_stability(rows: list[dict], bin_count: int) -> go.Figure:
    highest_row = max(rows, key=lambda row: row["concurrency"])
    temporal = temporal_bins(highest_row["benchmark"], bin_count)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(
        x=temporal["progress_percent"],
        y=temporal["ttft_p95_ms"],
        mode="lines+markers",
        line={"color": COLORS["blue"], "width": 2},
        marker={"size": 8},
        name="TTFT p95",
        hovertemplate="Progress=%{x:.1f}%<br>TTFT p95=%{y:.1f} ms<extra></extra>",
        secondary_y=False,
    )
    fig.add_scatter(
        x=temporal["progress_percent"],
        y=temporal["tpot_p95_ms"],
        mode="lines+markers",
        line={"color": COLORS["orange"], "width": 2},
        marker={"size": 8, "symbol": "square"},
        name="TPOT p95",
        hovertemplate="Progress=%{x:.1f}%<br>TPOT p95=%{y:.1f} ms<extra></extra>",
        secondary_y=True,
    )
    fig.update_xaxes(
        title_text="Run progress (%)", showgrid=True, gridcolor="rgba(0,0,0,0.08)"
    )
    fig.update_yaxes(
        title_text="TTFT p95 (ms)",
        type="log",
        secondary_y=False,
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
        color=COLORS["blue"],
    )
    fig.update_yaxes(
        title_text="TPOT p95 (ms)",
        secondary_y=True,
        showgrid=False,
        color=COLORS["orange"],
    )
    return apply_layout(
        fig,
        title="(g) Temporal Stability",
        subtitle="Faster settling and lower tails are better; early spikes imply startup transients, persistent elevation implies steady-state stress.",
    )


def build_request_throughput(rows: list[dict]) -> go.Figure:
    concurrency = np.asarray([row["concurrency"] for row in rows], dtype=float)
    hover_label = load_hover_label(rows)
    fig = go.Figure()
    fig.add_scatter(
        x=concurrency,
        y=[row["raw_success_rps"] for row in rows],
        mode="lines+markers",
        line={"color": COLORS["blue"], "width": 2},
        marker={"size": 8},
        name="Total req/s",
        hovertemplate=f"{hover_label}=%{{x}}<br>Total req/s=%{{y:.3f}}<extra></extra>",
        showlegend=False,
    )
    apply_load_axis(fig, rows, concurrency)
    fig.update_xaxes(title_text=target_load_axis_title(rows))
    fig.update_yaxes(
        title_text="Total request throughput (req/s)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(h) Request Throughput",
        subtitle="Higher is better for service capacity, but it must be read together with latency and completion integrity.",
    )


def build_delivered_token_throughput(rows: list[dict]) -> go.Figure:
    concurrency = np.asarray([row["concurrency"] for row in rows], dtype=float)
    hover_label = load_hover_label(rows)
    fig = go.Figure()
    series = [
        (
            "Prompt",
            [row["successful_prompt_toksps"] / 1000.0 for row in rows],
            COLORS["green"],
            "circle",
        ),
        (
            "Output",
            [row["successful_output_toksps"] / 1000.0 for row in rows],
            COLORS["orange"],
            "square",
        ),
        (
            "Total",
            [row["successful_total_toksps"] / 1000.0 for row in rows],
            COLORS["blue"],
            "triangle-up",
        ),
    ]
    for name, values, color, symbol in series:
        fig.add_scatter(
            x=concurrency,
            y=values,
            mode="lines+markers",
            line={"color": color, "width": 2},
            marker={"size": 8, "symbol": symbol},
            name=name,
            hovertemplate=f"{hover_label}=%{{x}}<br>{name}=%{{y:.3f}} k tok/s<extra></extra>",
        )
    apply_load_axis(fig, rows, concurrency)
    fig.update_xaxes(title_text=target_load_axis_title(rows))
    fig.update_yaxes(
        title_text="Delivered token throughput (k tok/s)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(i) Delivered Token Throughput",
        subtitle="Higher is better; comparing prompt and output tok/s helps separate prefill-side and decode-side capacity.",
    )


def build_scaling_efficiency(rows: list[dict]) -> go.Figure | None:
    if load_axis_label(rows) not in PHYSICAL_AXES:
        return None
    rows = sorted(
        (row for row in rows if row["concurrency"] > 0),
        key=lambda row: row["concurrency"],
    )
    if len({row["concurrency"] for row in rows}) < 2:
        return None
    baseline = rows[0]
    hover_label = load_hover_label(rows)
    coordinates = np.asarray([row["concurrency"] for row in rows])
    fig = go.Figure()
    for key, name, color, symbol in (
        ("raw_success_rps", "Req/s", COLORS["gray"], "circle"),
        ("successful_output_toksps", "Output tok/s", COLORS["orange"], "square"),
    ):
        if not (
            np.isfinite(baseline[key])
            and baseline[key] > 0
            and any(
                row["concurrency"] > baseline["concurrency"] and np.isfinite(row[key])
                for row in rows
            )
        ):
            continue
        fig.add_scatter(
            x=coordinates,
            y=[
                row[key]
                * baseline["concurrency"]
                / (baseline[key] * row["concurrency"])
                for row in rows
            ],
            mode="lines+markers",
            line={"color": color, "width": 2},
            marker={"size": 8, "symbol": symbol},
            name=name,
            hovertemplate=f"{hover_label}=%{{x}}<br>{name} efficiency=%{{y:.3f}}<extra></extra>",
        )
    if not fig.data:
        return None
    fig.add_hline(y=1.0, line_dash="dash", line_color=COLORS["gray"], line_width=1)
    apply_load_axis(fig, rows, coordinates)
    fig.update_xaxes(title_text=target_load_axis_title(rows))
    fig.update_yaxes(
        title_text="Scaling efficiency = observed / linear baseline",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(j) Scaling Efficiency",
        subtitle=f"Throughput relative to linear scaling from {hover_label}={row_load_label(baseline)}. A value of 1 matches linear scaling.",
    )


def build_per_request_decode_rate(rows: list[dict]) -> go.Figure:
    concurrency = np.asarray([row["concurrency"] for row in rows], dtype=float)
    hover_label = load_hover_label(rows)
    fig = go.Figure()
    fig.add_scatter(
        x=concurrency,
        y=[row["output_toks_per_second_p50"] for row in rows],
        mode="lines+markers",
        line={"color": COLORS["blue"], "width": 2},
        marker={"size": 8},
        name="p50",
        hovertemplate=f"{hover_label}=%{{x}}<br>p50=%{{y:.2f}} output tok/s<extra></extra>",
    )
    fig.add_scatter(
        x=concurrency,
        y=[row["output_toks_per_second_p05"] for row in rows],
        mode="lines+markers",
        line={"color": COLORS["red"], "width": 2},
        marker={"size": 8, "symbol": "square"},
        name="p05",
        hovertemplate=f"{hover_label}=%{{x}}<br>p05=%{{y:.2f}} output tok/s<extra></extra>",
    )
    apply_load_axis(fig, rows, concurrency)
    fig.update_xaxes(title_text=target_load_axis_title(rows))
    fig.update_yaxes(
        title_text="Per-request decode rate (output tok/s)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(k) Per-Request Decode Rate",
        subtitle="Higher is better; the lower tail highlights user-visible slow streaming even when aggregate throughput still looks healthy.",
    )


def build_max_goodput_sweep(
    rows: list[dict], ttft_thresholds: list[float], itl_thresholds: list[float]
) -> go.Figure:
    max_goodput, _ = compute_slo_sweep(rows, ttft_thresholds, itl_thresholds)
    fig = go.Figure(
        data=go.Heatmap(
            z=max_goodput,
            x=itl_thresholds,
            y=ttft_thresholds,
            colorscale="Blues",
            colorbar={"title": "Max goodput (req/s)"},
            hovertemplate="TTFT threshold=%{y:.0f} ms<br>ITL threshold=%{x:.0f} ms<br>Max goodput=%{z:.3f} req/s<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="ITL threshold (ms)", tickangle=45, showgrid=False)
    fig.update_yaxes(title_text="TTFT threshold (ms)", showgrid=False)
    return apply_layout(
        fig,
        title="(l) Max Goodput by Candidate SLO",
        subtitle="Each cell is max SLO-goodput in req/s over all tested loads for that TTFT and ITL threshold pair. Brighter is better.",
    )


def build_best_concurrency_sweep(
    rows: list[dict], ttft_thresholds: list[float], itl_thresholds: list[float]
) -> go.Figure:
    _, best_concurrency = compute_slo_sweep(rows, ttft_thresholds, itl_thresholds)
    unique_concurrency = sorted({float(row["concurrency"]) for row in rows})
    axis_label = load_axis_label(rows)
    best_axis_title = (
        "Best RPS" if axis_label == "RPS" else f"Best {axis_label.lower()}"
    )
    palette = [
        COLORS["blue"],
        COLORS["orange"],
        COLORS["green"],
        COLORS["red"],
        COLORS["purple"],
        COLORS["brown"],
        COLORS["pink"],
    ][: len(unique_concurrency)]
    colorscale = discrete_colorscale(palette)

    fig = go.Figure(
        data=go.Heatmap(
            z=best_concurrency,
            x=itl_thresholds,
            y=ttft_thresholds,
            zmin=min(unique_concurrency) - 0.5,
            zmax=max(unique_concurrency) + 0.5,
            colorscale=colorscale,
            colorbar={
                "title": axis_label,
                "tickmode": "array",
                "tickvals": unique_concurrency,
                "ticktext": [format_load_value(value) for value in unique_concurrency],
            },
            hovertemplate=f"TTFT threshold=%{{y:.0f}} ms<br>ITL threshold=%{{x:.0f}} ms<br>{best_axis_title}=%{{z:g}}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="ITL threshold (ms)", tickangle=45, showgrid=False)
    fig.update_yaxes(title_text="TTFT threshold (ms)", showgrid=False)
    return apply_layout(
        fig,
        title=f"(m) {best_axis_title} by SLO",
        subtitle=f"Each cell shows which tested {axis_label.lower()} maximizes goodput for that candidate SLO; it turns a latency target into an operating point.",
    )


def build_scheduler_queue_wait(rows: list[dict]) -> go.Figure:
    concurrency = np.asarray([row["concurrency"] for row in rows], dtype=float)
    hover_label = load_hover_label(rows)
    fig = go.Figure()
    fig.add_scatter(
        x=concurrency,
        y=[row["queue_wait_p50_s"] for row in rows],
        mode="lines+markers",
        line={"color": COLORS["blue"], "width": 2},
        marker={"size": 8},
        name="p50",
        hovertemplate=f"{hover_label}=%{{x}}<br>Queue wait p50=%{{y:.4f}} s<extra></extra>",
    )
    fig.add_scatter(
        x=concurrency,
        y=[row["queue_wait_p95_s"] for row in rows],
        mode="lines+markers",
        line={"color": COLORS["red"], "width": 2},
        marker={"size": 8, "symbol": "square"},
        name="p95",
        hovertemplate=f"{hover_label}=%{{x}}<br>Queue wait p95=%{{y:.4f}} s<extra></extra>",
    )
    apply_load_axis(fig, rows, concurrency)
    fig.update_xaxes(title_text=target_load_axis_title(rows))
    fig.update_yaxes(
        type="log",
        title_text="Scheduler queue wait (s)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(n) Scheduler Queue Wait",
        subtitle="Lower is better; this isolates waiting before request execution and can reveal admission or scheduler pressure before model execution degrades.",
    )


def build_effective_prefill_decode_rate(rows: list[dict]) -> go.Figure:
    concurrency = np.asarray([row["concurrency"] for row in rows], dtype=float)
    hover_label = load_hover_label(rows)
    fig = go.Figure()
    fig.add_scatter(
        x=concurrency,
        y=[row["effective_prefill_toksps_p50"] / 1000.0 for row in rows],
        mode="lines+markers",
        line={"color": COLORS["green"], "width": 2},
        marker={"size": 8},
        name="Prefill tok/s p50",
        hovertemplate=f"{hover_label}=%{{x}}<br>Prefill p50=%{{y:.3f}} k tok/s<extra></extra>",
    )
    fig.add_scatter(
        x=concurrency,
        y=[row["effective_decode_toksps_p50"] / 1000.0 for row in rows],
        mode="lines+markers",
        line={"color": COLORS["orange"], "width": 2},
        marker={"size": 8, "symbol": "square"},
        name="Decode tok/s p50",
        hovertemplate=f"{hover_label}=%{{x}}<br>Decode p50=%{{y:.3f}} k tok/s<extra></extra>",
    )
    apply_load_axis(fig, rows, concurrency)
    fig.update_xaxes(title_text=target_load_axis_title(rows))
    fig.update_yaxes(
        title_text="Effective stage throughput (k tok/s)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(o) Effective Prefill/Decode Rate",
        subtitle="Computed as prompt_tokens / TTFT for prefill and output_tokens / decode_duration for decode. Higher is better; divergence shows which stage loses efficiency first.",
    )


def build_useful_vs_wasted_output(rows: list[dict]) -> go.Figure:
    concurrency = [row_load_label(row) for row in rows]
    hover_label = load_hover_label(rows)
    useful = [row["successful_output_toksps"] / 1000.0 for row in rows]
    wasted = [row["incomplete_output_toksps"] / 1000.0 for row in rows]
    fig = go.Figure()
    fig.add_bar(
        x=concurrency,
        y=useful,
        name="Useful output tok/s",
        marker_color=COLORS["blue"],
        hovertemplate=f"{hover_label}=%{{x}}<br>Useful output=%{{y:.3f}} k tok/s<extra></extra>",
    )
    fig.add_bar(
        x=concurrency,
        y=wasted,
        name="Wasted partial output tok/s",
        marker_color=COLORS["orange"],
        hovertemplate=f"{hover_label}=%{{x}}<br>Wasted output=%{{y:.3f}} k tok/s<extra></extra>",
    )
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text=target_load_axis_title(rows))
    fig.update_yaxes(
        title_text="Output token throughput (k tok/s)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(p) Useful vs Wasted Output Work",
        subtitle="Blue is useful completed generation and orange is work spent on cancelled requests; higher blue share and lower orange waste are better.",
    )


def build_cancelled_request_progress(rows: list[dict]) -> go.Figure:
    concurrency = np.asarray([row["concurrency"] for row in rows], dtype=float)
    hover_label = load_hover_label(rows)
    fig = go.Figure()
    fig.add_scatter(
        x=concurrency,
        y=[row["incomplete_progress_mean"] * 100.0 for row in rows],
        mode="lines+markers",
        line={"color": COLORS["blue"], "width": 2},
        marker={"size": 8},
        name="Mean",
        hovertemplate=f"{hover_label}=%{{x}}<br>Mean progress=%{{y:.1f}}%<extra></extra>",
    )
    fig.add_scatter(
        x=concurrency,
        y=[row["incomplete_progress_p50"] * 100.0 for row in rows],
        mode="lines+markers",
        line={"color": COLORS["orange"], "width": 2},
        marker={"size": 8, "symbol": "square"},
        name="p50",
        hovertemplate=f"{hover_label}=%{{x}}<br>p50 progress=%{{y:.1f}}%<extra></extra>",
    )
    apply_load_axis(fig, rows, concurrency)
    fig.update_xaxes(title_text=target_load_axis_title(rows))
    fig.update_yaxes(
        title_text="Cancelled progress (% of target output)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(q) Cancelled Request Progress",
        subtitle="Lower is better from a waste perspective; high values mean cancellations happen late after substantial decode work has already been spent.",
    )


def build_token_throughput_per_gpu(rows: list[dict]) -> go.Figure:
    physical = load_axis_label(rows) in PHYSICAL_AXES
    coordinates = np.asarray(
        [row["concurrency_per_gpu" if physical else "concurrency"] for row in rows]
    )
    x_title = target_load_axis_title(rows, per_gpu=physical)
    fig = go.Figure()
    series = [
        (
            "Prompt",
            [row["successful_prompt_toksps_per_gpu"] / 1000.0 for row in rows],
            COLORS["green"],
            "circle",
        ),
        (
            "Output",
            [row["successful_output_toksps_per_gpu"] / 1000.0 for row in rows],
            COLORS["orange"],
            "square",
        ),
        (
            "Total",
            [row["successful_total_toksps_per_gpu"] / 1000.0 for row in rows],
            COLORS["blue"],
            "triangle-up",
        ),
    ]
    for name, values, color, symbol in series:
        fig.add_scatter(
            x=coordinates,
            y=values,
            mode="lines+markers",
            line={"color": color, "width": 2},
            marker={"size": 8, "symbol": symbol},
            name=name,
            hovertemplate=f"{x_title}=%{{x:g}}<br>{name}=%{{y:.3f}} k tok/s/GPU<extra></extra>",
        )
    apply_load_axis(fig, rows, coordinates)
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(
        title_text="Delivered token throughput (k tok/s/GPU)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(r) Token Throughput per GPU",
        subtitle=f"Computed as delivered prompt, output, and total tok/s divided by GPU count; x is {x_title.lower()}. Higher is better.",
    )


def build_throughput_efficiency_per_gpu(rows: list[dict]) -> go.Figure:
    axis_label = load_axis_label(rows)
    axis_label_lower = axis_label.lower()
    hover_label = load_hover_label(rows)
    interactivity = [
        row["successful_output_toksps"] / row["concurrency"] for row in rows
    ]
    throughput_per_gpu = [row["successful_output_toksps_per_gpu"] for row in rows]
    fig = go.Figure()
    fig.add_scatter(
        x=interactivity,
        y=throughput_per_gpu,
        mode="lines+markers+text",
        line={"color": COLORS["gray"], "width": 1.5, "dash": "dash"},
        marker={
            "size": 9,
            "color": COLORS["orange"],
            "line": {"color": "black", "width": 0.6},
        },
        text=[row_load_label(row) for row in rows],
        textposition="top center",
        name="Load point",
        hovertemplate=(
            f"{hover_label}=%{{text}}<br>"
            f"Interactivity=%{{x:.2f}} output tok/s/{axis_label_lower}<br>"
            "Output throughput=%{y:.2f} tok/s/GPU<extra></extra>"
        ),
    )
    fig.update_xaxes(
        title_text=f"Interactivity (output tok/s per target {axis_label_lower})",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    fig.update_yaxes(
        title_text="Output token throughput (tok/s/GPU)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(s) Throughput Efficiency per GPU",
        subtitle=f"Computed as x = total output tok/s / target {axis_label_lower} and y = total output tok/s / GPU count. Up-right is better.",
    )


def build_ttft_vs_actual_concurrency(rows: list[dict]) -> go.Figure:
    summary = actual_concurrency_percentiles(rows)
    x_values = [entry["x"] for entry in summary]
    tick_text = [entry["label"] for entry in summary]
    fig = go.Figure()
    fig.add_scatter(
        x=x_values,
        y=[entry["ttft_p50_ms"] for entry in summary],
        mode="lines+markers",
        line={"color": COLORS["green"], "width": 2},
        marker={"size": 8},
        name="p50",
        hovertemplate="Observed concurrency=%{x:g}<br>TTFT p50=%{y:.1f} ms<extra></extra>",
    )
    fig.add_scatter(
        x=x_values,
        y=[entry["ttft_p95_ms"] for entry in summary],
        mode="lines+markers",
        line={"color": COLORS["orange"], "width": 2},
        marker={"size": 8, "symbol": "square"},
        name="p95",
        hovertemplate="Observed concurrency=%{x:g}<br>TTFT p95=%{y:.1f} ms<extra></extra>",
    )
    fig.add_scatter(
        x=x_values,
        y=[entry["ttft_p99_ms"] for entry in summary],
        mode="lines+markers",
        line={"color": COLORS["red"], "width": 2},
        marker={"size": 8, "symbol": "triangle-up"},
        name="p99",
        hovertemplate="Observed concurrency=%{x:g}<br>TTFT p99=%{y:.1f} ms<extra></extra>",
    )
    fig.update_xaxes(
        type="log",
        title_text="Observed in-flight requests",
        tickmode="array",
        tickvals=x_values,
        ticktext=tick_text,
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
        zeroline=False,
    )
    fig.update_yaxes(
        type="log", title_text="TTFT (ms)", showgrid=True, gridcolor="rgba(0,0,0,0.08)"
    )
    return apply_layout(
        fig,
        title="(t) TTFT vs Actual Concurrency",
        subtitle="Lower and flatter are better; actual concurrency is derived from overlapping request lifetimes, which exposes saturation more directly than target load.",
    )


def build_delay_decomposition(rows: list[dict]) -> go.Figure:
    concurrency = np.asarray([row["concurrency"] for row in rows], dtype=float)
    hover_label = load_hover_label(rows)
    fig = go.Figure()
    series = [
        (
            "Queue wait p50",
            [row["queue_wait_p50_s"] for row in rows],
            COLORS["blue"],
            "solid",
            "circle",
        ),
        (
            "TTFT p50",
            [row["ttft_p50_ms"] / 1000.0 for row in rows],
            COLORS["green"],
            "solid",
            "circle",
        ),
        (
            "Decode p50",
            [row["decode_duration_p50_s"] for row in rows],
            COLORS["orange"],
            "solid",
            "circle",
        ),
        (
            "Queue wait p95",
            [row["queue_wait_p95_s"] for row in rows],
            COLORS["blue"],
            "dash",
            "square",
        ),
        (
            "TTFT p95",
            [row["ttft_p95_ms"] / 1000.0 for row in rows],
            COLORS["green"],
            "dash",
            "square",
        ),
        (
            "Decode p95",
            [row["decode_duration_p95_s"] for row in rows],
            COLORS["orange"],
            "dash",
            "square",
        ),
    ]
    for name, values, color, dash, symbol in series:
        fig.add_scatter(
            x=concurrency,
            y=values,
            mode="lines+markers",
            line={"color": color, "width": 2, "dash": dash},
            marker={"symbol": symbol, "size": 8},
            name=name,
            hovertemplate=f"{hover_label}=%{{x}}<br>{name}=%{{y:.4f}} s<extra></extra>",
        )
    apply_load_axis(fig, rows, concurrency)
    fig.update_xaxes(title_text=target_load_axis_title(rows))
    fig.update_yaxes(
        type="log",
        title_text="Latency component (s)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
    )
    return apply_layout(
        fig,
        title="(u) Delay Decomposition",
        subtitle="Lower is better; the first component to rise identifies whether scheduler wait, first-token latency, or decode duration is the limiting stage.",
    )


def build_figures(
    rows: list[dict],
    ttft_thresholds: list[float],
    itl_thresholds: list[float],
    bin_count: int,
    *,
    include_per_gpu: bool = True,
) -> list[tuple[str, go.Figure]]:
    figures: list[tuple[str, go.Figure]] = []

    def add(
        name: str, build: Callable[..., go.Figure], observed: list[dict], *args
    ) -> None:
        if observed:
            figures.append((name, build(observed, *args)))

    def with_measurements(*keys: str) -> list[dict]:
        return [row for row in rows if any(np.isfinite(row[key]) for key in keys)]

    ttft_samples = [
        row
        for row in rows
        if any(
            (request.get("time_to_first_token_ms") or 0) > 0
            for request in row["requests"]
        )
    ]
    timed_samples = [
        row
        for row in ttft_samples
        if isinstance(row["benchmark"].get("start_time"), (int, float))
        and isinstance(row["benchmark"].get("end_time"), (int, float))
        and any(
            request.get("request_end_time") is not None for request in row["requests"]
        )
    ]
    # A sampled trace can describe latency distributions. Counts over the entire
    # measurement window (goodput or observed concurrency) need every request.
    complete_samples = [
        row for row in ttft_samples if len(row["requests"]) == row["successful"]
    ]
    slo_samples = [
        row
        for row in complete_samples
        if row["duration"] > 0
        and all(
            request.get("time_to_first_token_ms") is not None
            and request.get("inter_token_latency_ms") is not None
            for request in row["requests"]
        )
    ]
    output_rates = with_measurements("successful_output_toksps")
    token_rates = with_measurements(
        "successful_output_toksps",
        "successful_total_toksps",
        "successful_prompt_toksps",
    )
    add("completion_breakdown", build_completion_breakdown, with_measurements("total"))
    add(
        "tail_amplification",
        build_tail_amplification,
        with_measurements("ttft_tail_p95_p50", "itl_tail_p95_p50"),
    )
    add(
        "ttft_tpot_coupling",
        build_ttft_tpot_coupling,
        with_measurements("ttft_tpot_corr"),
    )
    add("ttft_ccdf", build_ttft_ccdf, ttft_samples)
    add(
        "ttft_boxplot",
        build_ttft_box_distribution,
        [row for row in rows if row["ttft_p50_ms"] > 0 or row["ttft_p95_ms"] > 0],
    )
    add(
        "throughput_latency_frontier",
        build_throughput_latency_frontier,
        [
            row
            for row in rows
            if row["ttft_p95_ms"] > 0 and np.isfinite(row["raw_success_rps"])
        ],
    )
    add("temporal_stability", build_temporal_stability, timed_samples, bin_count)
    add(
        "request_throughput",
        build_request_throughput,
        with_measurements("raw_success_rps"),
    )
    add("delivered_token_throughput", build_delivered_token_throughput, token_rates)
    sweep = with_measurements("raw_success_rps", "successful_output_toksps")
    if (figure := build_scaling_efficiency(sweep)) is not None:
        figures.append(("scaling_efficiency", figure))
    add(
        "per_request_decode_rate",
        build_per_request_decode_rate,
        with_measurements("output_toks_per_second_p50", "output_toks_per_second_p05"),
    )
    add(
        "max_goodput_sweep",
        build_max_goodput_sweep,
        slo_samples,
        ttft_thresholds,
        itl_thresholds,
    )
    add(
        "best_concurrency_sweep",
        build_best_concurrency_sweep,
        slo_samples,
        ttft_thresholds,
        itl_thresholds,
    )
    add(
        "scheduler_queue_wait",
        build_scheduler_queue_wait,
        with_measurements("queue_wait_p50_s"),
    )
    add(
        "effective_prefill_decode_rate",
        build_effective_prefill_decode_rate,
        with_measurements(
            "effective_prefill_toksps_p50", "effective_decode_toksps_p50"
        ),
    )
    add(
        "useful_vs_wasted_output",
        build_useful_vs_wasted_output,
        [
            row
            for row in rows
            if len(row["requests"]) == row["successful"]
            and len(row["incomplete_requests"]) == row["incomplete"]
        ],
    )
    add(
        "cancelled_request_progress",
        build_cancelled_request_progress,
        with_measurements("incomplete_progress_mean"),
    )
    if include_per_gpu:
        add("token_throughput_per_gpu", build_token_throughput_per_gpu, token_rates)
        add(
            "throughput_efficiency_per_gpu",
            build_throughput_efficiency_per_gpu,
            [
                row
                for row in output_rates
                if row["load_axis"] in PHYSICAL_AXES and row["concurrency"] > 0
            ],
        )
    add(
        "ttft_vs_actual_concurrency",
        build_ttft_vs_actual_concurrency,
        [
            row
            for row in complete_samples
            if row["errored"] == row["incomplete"] == 0
            and all(
                request.get("request_start_time") is not None
                and request.get("request_end_time") is not None
                for request in row["requests"]
            )
        ],
    )
    add(
        "delay_decomposition",
        build_delay_decomposition,
        with_measurements("queue_wait_p50_s", "decode_duration_p50_s"),
    )
    return figures
