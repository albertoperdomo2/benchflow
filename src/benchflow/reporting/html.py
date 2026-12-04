"""Shared Plotly document, typography and panels for offline HTML reports."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from ..plotting import REPORT_COLOR_PALETTE

_PLOTLY_CONFIG = {"displaylogo": False, "responsive": True}


_COLORS = {
    "black": "#222222",
    "gray": "#6f6f6f",
    "grid": "#e8e8e8",
    "paper": "white",
    "blue": REPORT_COLOR_PALETTE[0],
    "orange": REPORT_COLOR_PALETTE[1],
    "green": REPORT_COLOR_PALETTE[2],
    "red": REPORT_COLOR_PALETTE[3],
    "purple": REPORT_COLOR_PALETTE[4],
}


_HEADER_WIDTH = 1440


_REPORT_FONT = "Arial, Helvetica, sans-serif"


_TITLE_FONT = "Times New Roman, Georgia, serif"


def _apply_axis_style(figure: go.Figure) -> None:
    figure.update_xaxes(
        showgrid=True,
        gridcolor=_COLORS["grid"],
        zeroline=False,
        showline=True,
        linewidth=1,
        linecolor=_COLORS["black"],
        mirror=True,
        title_font={"size": 14},
        tickfont={"size": 12},
    )
    figure.update_yaxes(
        showgrid=True,
        gridcolor=_COLORS["grid"],
        zeroline=False,
        showline=True,
        linewidth=1,
        linecolor=_COLORS["black"],
        mirror=True,
        title_font={"size": 14},
        tickfont={"size": 12},
    )


def _report_table_css() -> str:
    return """
    .benchflow-report-table-section {
      width: 100%;
      margin: 24px 0 48px;
    }
    .benchflow-report-table-details {
      background: white;
    }
    .benchflow-report-table-details summary {
      padding: 10px 12px;
      font-size: 20px;
      font-weight: 700;
      cursor: pointer;
      list-style-position: inside;
    }
    .benchflow-report-table-details[open] summary {
      border-bottom: none;
    }
    .benchflow-report-table-section p {
      margin: 12px 0 14px;
      font-size: 12px;
      text-align: center;
    }
    .benchflow-report-table-shell {
      overflow-x: auto;
      padding: 0 10px 10px;
    }
    .benchflow-report-table {
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
      font-size: 11px;
      background: white;
    }
    .benchflow-report-table th,
    .benchflow-report-table td {
      border: 1px solid #1f2a44;
      padding: 6px 7px;
      vertical-align: top;
    }
    .benchflow-report-table thead th {
      background: #f4f6f8;
      font-weight: 700;
      text-align: left;
    }
    .benchflow-report-table th:first-child,
    .benchflow-report-table td:first-child {
      word-break: break-word;
      white-space: normal;
    }
    .benchflow-report-table tbody td {
      text-align: right;
    }
    .benchflow-report-table tbody td:first-child,
    .benchflow-report-table tbody th {
      text-align: left;
    }
    .benchflow-report-table tbody tr:nth-child(even) td {
      background: #fafbfc;
    }
    .benchflow-report-unit {
      color: #6f6f6f;
      font-size: 10px;
      font-weight: 500;
    }
    .benchflow-report-value {
      display: block;
      font-weight: 600;
    }
    .benchflow-report-delta {
      display: block;
      margin-top: 2px;
      font-size: 10px;
      font-weight: 700;
    }
    .benchflow-report-delta-positive {
      color: #0f7b43;
    }
    .benchflow-report-delta-negative {
      color: #b42318;
    }
    .benchflow-report-delta-neutral,
    .benchflow-report-delta-baseline {
      color: #6f6f6f;
    }
    .metric-panel {
      width: 1440px;
      margin: 28px 0 42px;
      background: white;
    }
    .metric-panel h2 {
      margin: 0 0 4px;
      color: #222222;
      font-family: Arial, Helvetica, sans-serif;
      font-size: 24px;
      font-weight: 700;
      line-height: 1.2;
    }
    .metric-description {
      margin: 0 0 12px;
      color: #222222;
      font-family: Arial, Helvetica, sans-serif;
      font-size: 15px;
      line-height: 1.35;
    }
    .metric-legend {
      display: flex;
      flex-wrap: wrap;
      align-items: flex-start;
      gap: 8px 18px;
      margin: 8px 0 14px;
      padding: 0;
      color: #222222;
      font-family: Arial, Helvetica, sans-serif;
      font-size: 12px;
      line-height: 1.25;
    }
    .metric-legend-item {
      display: inline-flex;
      align-items: center;
      min-width: 0;
      max-width: 460px;
      overflow-wrap: anywhere;
      word-break: break-word;
      border: 0;
      background: transparent;
      padding: 0;
      color: inherit;
      font: inherit;
      text-align: left;
      cursor: pointer;
    }
    .metric-legend-item.is-muted {
      opacity: 0.38;
    }
    .metric-legend-item:focus-visible {
      outline: 2px solid #1f77b4;
      outline-offset: 3px;
    }
    .metric-legend-line {
      display: inline-block;
      flex: 0 0 auto;
      width: 42px;
      height: 3px;
      margin-right: 8px;
      border-radius: 999px;
    }
"""


def _subtitle_text(lines: list[str]) -> str:
    return "<br>".join(
        f"<span style='font-size:13px;color:{_COLORS['gray']}'>{line}</span>"
        for line in lines
    )


def _build_header_figure(*, title: str, subtitle_lines: list[str]) -> go.Figure:
    figure = go.Figure()
    height = max(120, 80 + len(subtitle_lines) * 18)
    figure.update_layout(
        width=_HEADER_WIDTH,
        height=height,
        paper_bgcolor=_COLORS["paper"],
        plot_bgcolor=_COLORS["paper"],
        margin={"l": 8, "r": 8, "t": 8, "b": 8},
        xaxis={"visible": False},
        yaxis={"visible": False},
        showlegend=False,
        annotations=[
            {
                "xref": "paper",
                "yref": "paper",
                "x": 0.0,
                "y": 0.8,
                "xanchor": "left",
                "yanchor": "middle",
                "showarrow": False,
                "align": "left",
                "text": html.escape(title),
                "font": {
                    "family": _TITLE_FONT,
                    "size": 28,
                    "color": _COLORS["black"],
                },
            },
            {
                "xref": "paper",
                "yref": "paper",
                "x": 0.0,
                "y": 0.32,
                "xanchor": "left",
                "yanchor": "middle",
                "showarrow": False,
                "align": "left",
                "text": _subtitle_text(subtitle_lines),
                "font": {
                    "family": _REPORT_FONT,
                    "size": 13,
                    "color": _COLORS["gray"],
                },
            },
        ],
    )
    return figure


def render_report_html(
    *,
    title: str,
    subtitle_lines: list[str],
    figures: list[go.Figure],
    raw_sections: list[str] | None = None,
    output_path: Path,
) -> None:
    parts = [
        "<!DOCTYPE html>",
        "<html>",
        "<head>",
        "<meta charset='utf-8'>",
        f"<title>{html.escape(title)}</title>",
        f"<script type='text/javascript'>{get_plotlyjs()}</script>",
        "<style>",
        _report_table_css(),
        "</style>",
        "</head>",
        "<body style='background: white; margin: 12px;'>",
        "<div style='overflow-x: auto;'>",
        "<table cellspacing='12' cellpadding='0' style='border-collapse: separate;'>",
    ]
    header_html = _build_header_figure(
        title=title,
        subtitle_lines=subtitle_lines,
    ).to_html(
        include_plotlyjs=False,
        full_html=False,
        config=_PLOTLY_CONFIG,
    )
    parts.append(f"<tr><td style='vertical-align: top;'>{header_html}</td></tr>")
    for figure in figures:
        parts.append("<tr>")
        parts.append(
            "<td style='vertical-align: top;'>"
            + figure.to_html(
                include_plotlyjs=False,
                full_html=False,
                config=_PLOTLY_CONFIG,
            )
            + "</td>"
        )
        parts.append("</tr>")
    for section in raw_sections or []:
        if not section:
            continue
        parts.append("<tr>")
        parts.append(
            f"<td style='vertical-align: top; width: {_HEADER_WIDTH}px;'>{section}</td>"
        )
        parts.append("</tr>")
    parts.extend(["</table>", "</div>", "</body>", "</html>"])
    output_path.write_text("\n".join(parts), encoding="utf-8")


def _comparison_metric_panel_trace_specs(panel: Any) -> list[tuple[Any, str]]:
    return [
        (trace, REPORT_COLOR_PALETTE[index % len(REPORT_COLOR_PALETTE)])
        for index, trace in enumerate(list(getattr(panel, "traces", []) or []))
    ]


def _metric_panel_legend_script(section_id: str) -> str:
    section_id_json = json.dumps(section_id)
    return f"""
<script type="text/javascript">
(() => {{
  const section = document.getElementById({section_id_json});
  if (!section || section.dataset.legendBound === "true") {{
    return;
  }}
  section.dataset.legendBound = "true";
  const graph = section.querySelector(".plotly-graph-div");
  if (!graph || !window.Plotly) {{
    return;
  }}
  const hiddenTraces = new Set();
  const setTraceVisible = (traceIndex, visible) => {{
    window.Plotly.restyle(
      graph,
      {{ visible: [visible ? true : "legendonly"] }},
      [traceIndex]
    );
  }};
  section.querySelectorAll(".metric-legend-item[data-trace-index]").forEach((item) => {{
    item.addEventListener("click", () => {{
      const traceIndex = Number(item.dataset.traceIndex);
      if (!Number.isInteger(traceIndex)) {{
        return;
      }}
      const hidden = hiddenTraces.has(traceIndex);
      if (hidden) {{
        hiddenTraces.delete(traceIndex);
        item.classList.remove("is-muted");
        item.setAttribute("aria-pressed", "false");
        setTraceVisible(traceIndex, true);
      }} else {{
        hiddenTraces.add(traceIndex);
        item.classList.add("is-muted");
        item.setAttribute("aria-pressed", "true");
        setTraceVisible(traceIndex, false);
      }}
    }});
  }});
}})();
</script>
"""


def render_metric_panel(panel: Any, panel_index: int) -> str:
    figure = go.Figure()
    trace_specs = _comparison_metric_panel_trace_specs(panel)
    if not trace_specs:
        figure.add_annotation(
            text="No archived series found for this metric",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"size": 13, "color": _COLORS["gray"]},
        )
    for trace, color in trace_specs:
        figure.add_trace(
            go.Scatter(
                x=list(getattr(trace, "x", []) or []),
                y=list(getattr(trace, "y", []) or []),
                mode="lines",
                name=str(getattr(trace, "name", "series")),
                line={"color": color, "width": 2},
                showlegend=False,
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "Run progress: %{x:.2f} min<br>"
                    "%{y:.4g}<extra></extra>"
                ),
            )
        )
    for reference_line in list(getattr(panel, "reference_lines", []) or []):
        line_label = str(getattr(reference_line, "label", "") or "")
        hline_kwargs: dict[str, Any] = {}
        if line_label:
            hline_kwargs = {
                "annotation_text": line_label,
                "annotation_position": "top left",
                "annotation_font_size": 10,
                "annotation_font_color": str(
                    getattr(reference_line, "color", "#64748b") or "#64748b"
                ),
            }
        figure.add_hline(
            y=float(getattr(reference_line, "y")),
            line_dash=str(getattr(reference_line, "dash", "dash") or "dash"),
            line_color=str(getattr(reference_line, "color", "#64748b") or "#64748b"),
            **hline_kwargs,
        )

    title = str(getattr(panel, "title", "") or "Metric")
    description = str(getattr(panel, "description", "") or "")
    figure.update_layout(
        width=_HEADER_WIDTH,
        height=430,
        paper_bgcolor=_COLORS["paper"],
        plot_bgcolor=_COLORS["paper"],
        font={"family": _REPORT_FONT, "size": 12, "color": _COLORS["black"]},
        margin=dict(l=75, r=35, t=20, b=65),
        xaxis=dict(title="Run progress (min)"),
        yaxis=dict(title=str(getattr(panel, "yaxis_title", "") or "Value")),
    )
    _apply_axis_style(figure)
    legend_items = []
    for trace_index, (trace, color) in enumerate(trace_specs):
        name = html.escape(str(getattr(trace, "name", "series")))
        legend_title = html.escape(f"Toggle {str(getattr(trace, 'name', 'series'))}")
        legend_items.append(
            "<button class='metric-legend-item' type='button' "
            f"data-trace-index='{trace_index}' aria-pressed='false' "
            f"title='{legend_title}'>"
            f"<span class='metric-legend-line' style='background:{color}'></span>"
            f"<span>{name}</span>"
            "</button>"
        )
    legend_html = (
        "<div class='metric-legend'>" + "\n".join(legend_items) + "</div>"
        if legend_items
        else ""
    )
    description_html = (
        f"<div class='metric-description'>{html.escape(description)}</div>"
        if description
        else ""
    )
    plot_html = figure.to_html(
        include_plotlyjs=False,
        full_html=False,
        config=_PLOTLY_CONFIG,
    )
    section_id = f"aiperf-metric-panel-{panel_index}"
    return (
        f"<section id='{section_id}' class='metric-panel'>"
        f"<h2>{html.escape(title)}</h2>"
        f"{description_html}"
        f"{legend_html}"
        f"{plot_html}"
        f"{_metric_panel_legend_script(section_id) if legend_items else ''}"
        "</section>"
    )
