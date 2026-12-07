"""Shared Plotly document, typography and panels for offline HTML reports."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from ..assets import asset_text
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


def html_document(
    title: str,
    body: str,
    *,
    stylesheet: str | None = None,
    include_plotlyjs: bool = True,
) -> str:
    """Wrap rendered report sections in a portable offline document."""
    css = asset_text("reporting/report.css")
    if stylesheet:
        css += "\n" + asset_text(f"reporting/{stylesheet}.css")
    plotly = f"<script>{get_plotlyjs()}</script>" if include_plotlyjs else ""
    return (
        "<!DOCTYPE html>\n<html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{html.escape(title)}</title><style>{css}</style>{plotly}"
        f"</head><body>{body}</body></html>"
    )


def figure_grid(
    header: go.Figure,
    figures: list[go.Figure],
    *,
    columns: int = 1,
    notices: tuple[str, ...] = (),
    sections: list[str] | None = None,
    config: dict | None = None,
) -> str:
    """Render a chart grid and optional full-width tables or diagnostic panels."""

    def chart(figure):
        return figure.to_html(
            full_html=False, include_plotlyjs=False, config=config or _PLOTLY_CONFIG
        )

    def full_row(content):
        return f"<tr><td colspan='{columns}'>{content}</td></tr>"

    rows = [full_row(chart(header))]
    rows.extend(full_row(html.escape(note)) for note in notices)
    for start in range(0, len(figures), columns):
        cells = [f"<td>{chart(fig)}</td>" for fig in figures[start : start + columns]]
        rows.append(
            "<tr>" + "".join(cells) + "<td></td>" * (columns - len(cells)) + "</tr>"
        )
    rows.extend(full_row(section) for section in sections or () if section)
    return (
        "<div class='report-shell'><table class='report-table'>"
        + "\n".join(rows)
        + "</table></div>"
    )


def render_report_html(
    *,
    title: str,
    subtitle_lines: list[str],
    figures: list[go.Figure],
    raw_sections: list[str] | None = None,
    output_path: Path,
) -> None:
    header = _build_header_figure(title=title, subtitle_lines=subtitle_lines)
    body = figure_grid(header, figures, sections=raw_sections)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_document(title, body), encoding="utf-8")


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
