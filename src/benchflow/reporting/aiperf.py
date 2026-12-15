from __future__ import annotations

import json


import html

import re


from pathlib import Path

from typing import TYPE_CHECKING, Any

from urllib.parse import urlparse

import plotly.graph_objects as go


from ..reporting.html import (
    _COLORS,
    _HEADER_WIDTH,
    _REPORT_FONT,
    _apply_axis_style,
    render_metric_panel as _render_comparison_metric_panel_section,
    render_report_html as _render_report_html,
)

from ..config.profiles import AIPERF_REPORT_PROFILE, named_document


from ..benchmarks.readers.aiperf import _nested_metric_value

from ..benchmarks.readers import AIPERF_READER

from ..contracts.models import ValidationError


from ..reporting.metric_profiles import (
    build_metric_panels,
    find_metrics_artifacts_dir,
    load_report_metrics_spec,
    parse_report_metrics_spec,
)

if TYPE_CHECKING:
    from ..contracts import BundleManifest

_PUBLIC_DATASET_LABELS = {
    "semianalysis_cc_traces_weka_with_subagents": (
        "semianalysisai/cc-traces-weka-with-subagents-052726"
    ),
}

_AIPERF_PROFILING_SENDING_COMPLETE_RE = re.compile(
    r"Phase profiling sending complete .*?sessions: sent=(?P<sent>[\d,]+), completed=(?P<completed>[\d,]+)"
)

_AIPERF_PROFILING_COMPLETE_RE = re.compile(
    r"Phase profiling complete .*?sessions: completed=(?P<completed>[\d,]+), cancelled=(?P<cancelled>[\d,]+)"
)

_AIPERF_BRANCH_STATS_RE = re.compile(
    r"BranchOrchestrator stats: .*?\bspawned=(?P<spawned>[\d,]+)\b.*?\bcompleted=(?P<completed>[\d,]+)\b.*?\berrored=(?P<errored>[\d,]+)\b"
)


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_int(raw: str) -> float | None:
    cleaned = str(raw or "").replace(",", "").strip()
    if not cleaned:
        return None
    try:
        return float(int(cleaned))
    except ValueError:
        return None


def _load_aiperf_log_session_metrics(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}

    sessions_sent: float | None = None
    sessions_completed_at_send_stop: float | None = None
    sessions_completed: float | None = None
    sessions_cancelled: float | None = None
    branches_spawned: float | None = None
    branches_completed: float | None = None
    branches_errored: float | None = None

    for line in path.read_text(encoding="utf-8").splitlines():
        match = _AIPERF_PROFILING_SENDING_COMPLETE_RE.search(line)
        if match:
            sessions_sent = _parse_int(match.group("sent"))
            sessions_completed_at_send_stop = _parse_int(match.group("completed"))
            continue
        match = _AIPERF_PROFILING_COMPLETE_RE.search(line)
        if match:
            sessions_completed = _parse_int(match.group("completed"))
            sessions_cancelled = _parse_int(match.group("cancelled"))
            continue
        match = _AIPERF_BRANCH_STATS_RE.search(line)
        if match:
            branches_spawned = _parse_int(match.group("spawned"))
            branches_completed = _parse_int(match.group("completed"))
            branches_errored = _parse_int(match.group("errored"))

    session_metrics: dict[str, Any] = {}
    if sessions_sent is not None:
        session_metrics["session_definition"] = (
            "AIPerf orchestrator session counts from aiperf.log Phase profiling "
            "summary lines."
        )
        session_metrics["sessions_sent"] = {"unit": "sessions", "avg": sessions_sent}
    if sessions_completed is not None:
        session_metrics["sessions_completed"] = {
            "unit": "sessions",
            "avg": sessions_completed,
        }
    if sessions_cancelled is not None:
        session_metrics["sessions_cancelled"] = {
            "unit": "sessions",
            "avg": sessions_cancelled,
        }
    if (
        sessions_sent is not None
        and sessions_completed is not None
        and sessions_sent > 0
    ):
        session_metrics["session_completion_ratio"] = {
            "unit": "ratio",
            "avg": sessions_completed / sessions_sent,
        }
    if sessions_completed_at_send_stop is not None:
        session_metrics["sessions_completed_at_send_stop"] = {
            "unit": "sessions",
            "avg": sessions_completed_at_send_stop,
        }
    if branches_spawned is not None:
        session_metrics["branches_spawned"] = {
            "unit": "branches",
            "avg": branches_spawned,
        }
    if branches_completed is not None:
        session_metrics["branches_completed"] = {
            "unit": "branches",
            "avg": branches_completed,
        }
    if branches_errored is not None:
        session_metrics["branches_errored"] = {
            "unit": "branches",
            "avg": branches_errored,
        }
    return session_metrics


def _load_jsonl_analysis(path: Path, *, partial: bool = False) -> dict[str, Any]:
    distributions: dict[str, list[float]] = {
        "request_latency": [],
        "time_to_first_token": [],
        "inter_token_latency": [],
    }
    if not path.exists():
        return {"distributions": distributions}

    skipped = 0
    with path.open("rb") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError("expected an object")
            except ValueError as exc:
                if not partial:
                    raise ValidationError(
                        f"Invalid record in {path.name} at line {line_number}: {exc}"
                    ) from exc
                skipped += 1
                continue
            metrics = payload.get("metrics") or {}
            for name in list(distributions):
                value = (metrics.get(name) or {}).get("value")
                if isinstance(value, (int, float)):
                    distributions[name].append(float(value))
    return {"distributions": distributions, "skipped": skipped}


def _load_aiperf_session_analysis(
    *,
    jsonl_path: Path | None = None,
    log_path: Path | None = None,
    partial: bool = False,
) -> dict[str, Any]:
    jsonl_analysis = (
        _load_jsonl_analysis(jsonl_path, partial=partial)
        if jsonl_path is not None
        else {"distributions": {}}
    )
    session_metrics = (
        _load_aiperf_log_session_metrics(log_path) if log_path is not None else {}
    )
    return {
        "distributions": jsonl_analysis.get("distributions") or {},
        "session_metrics": session_metrics,
        "skipped": jsonl_analysis.get("skipped", 0),
    }


def _resolve_output_path(
    *,
    default_filename: str,
    output_dir: Path | None,
    output_file: Path | None,
    default_dir: Path | None = None,
) -> Path:
    if output_file is not None:
        path = output_file.resolve()
    elif output_dir is not None:
        path = (output_dir / default_filename).resolve()
    elif default_dir is not None:
        path = (default_dir / default_filename).resolve()
    else:
        path = Path(default_filename).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _full_label_for_run(run_payload: dict[str, Any]) -> str:
    parts = [str(run_payload.get("version") or "Run")]
    for key, prefix in (
        ("accelerator", ""),
        ("tp", "tp="),
        ("pp", "pp="),
        ("replicas", "r="),
    ):
        value = run_payload.get(key)
        if value is not None and str(value).strip() not in {"", "unknown", "—"}:
            parts.append(f"{prefix}{value}")
    return " | ".join(parts)


def _session_identity(manifest: BundleManifest | None, label: str) -> dict:
    if manifest is None:
        return {"version": label}
    return {
        "version": label,
        "accelerator": manifest.accelerator or manifest.tags.get("accelerator"),
        "tp": manifest.tp,
        "pp": manifest.params.get("pp") or manifest.tags.get("pipeline_parallelism"),
        "replicas": manifest.replicas,
    }


def _comparison_model_name(runs_data: list[dict[str, Any]]) -> str:
    if not runs_data:
        return "unknown"
    input_config = runs_data[0].get("summary", {}).get("input_config", {}) or {}
    models = input_config.get("models") or {}
    model_items = models.get("items") if isinstance(models, dict) else None
    if isinstance(model_items, list):
        for model_item in model_items:
            if not isinstance(model_item, dict):
                continue
            model_name = str(model_item.get("name") or "").strip()
            if model_name:
                return model_name
    endpoint = input_config.get("endpoint", {}) or {}
    model_names = endpoint.get("model_names") or []
    if isinstance(model_names, list) and model_names:
        return str(model_names[0]).strip() or "unknown"
    return str(runs_data[0].get("model") or "unknown").strip() or "unknown"


def _comparison_dataset_label(runs_data: list[dict[str, Any]]) -> str:
    if not runs_data:
        return "unknown"
    input_config = runs_data[0].get("summary", {}).get("input_config", {}) or {}
    datasets = input_config.get("datasets") or []
    if isinstance(datasets, list):
        for dataset in datasets:
            if not isinstance(dataset, dict):
                continue
            hf_weka_dataset = str(dataset.get("hf_weka_dataset") or "").strip()
            if hf_weka_dataset:
                return hf_weka_dataset
            dataset_id = str(dataset.get("dataset") or "").strip()
            if dataset_id:
                return _PUBLIC_DATASET_LABELS.get(dataset_id, dataset_id)
    input_section = input_config.get("input", {}) or {}
    hf_weka_dataset = str(input_section.get("hf_weka_dataset") or "").strip()
    if hf_weka_dataset:
        return hf_weka_dataset
    public_dataset = str(input_section.get("public_dataset") or "").strip()
    detected_loader = str(input_section.get("detected_loader") or "").strip()
    for dataset_id in (public_dataset, detected_loader):
        if not dataset_id:
            continue
        return _PUBLIC_DATASET_LABELS.get(dataset_id, dataset_id)
    dataset_file = str(input_section.get("file") or "").strip()
    dataset_type = str(input_section.get("custom_dataset_type") or "").strip()
    dataset_name = Path(dataset_file).name if dataset_file else ""
    if dataset_name and dataset_type:
        return f"{dataset_name} ({dataset_type})"
    if dataset_name:
        return dataset_name
    if dataset_type:
        return dataset_type
    hf_weka_dataset = str(runs_data[0].get("hf_weka_dataset") or "").strip()
    if hf_weka_dataset:
        return hf_weka_dataset
    public_dataset = str(runs_data[0].get("public_dataset") or "").strip()
    if public_dataset:
        return _PUBLIC_DATASET_LABELS.get(public_dataset, public_dataset)
    dataset_url = str(runs_data[0].get("dataset_url") or "").strip()
    if dataset_url:
        return Path(urlparse(dataset_url).path).name or dataset_url
    return "unknown"


def _session_metric_value(
    session_metrics: dict[str, Any], metric_name: str, stat_name: str = "avg"
) -> float | None:
    metric = session_metrics.get(metric_name)
    if not isinstance(metric, dict):
        return None
    return _as_float(metric.get(stat_name))


def _has_session_metrics(run_data: dict[str, Any]) -> bool:
    session_metrics = run_data.get("session_metrics")
    return bool(
        isinstance(session_metrics, dict)
        and (
            session_metrics.get("sessions_sent")
            or session_metrics.get("sessions_completed")
        )
    )


def _format_number(value: float | None, *, precision: int = 0) -> str:
    if value is None:
        return "—"
    if precision <= 0:
        return f"{value:,.0f}"
    return f"{value:,.{precision}f}"


def _render_session_profile_table(runs_data: list[dict[str, Any]]) -> str:
    available_runs = [
        run_data for run_data in runs_data if _has_session_metrics(run_data)
    ]
    if not available_runs:
        return ""
    headers = [
        "Run",
        "Sent",
        "Completed",
        "Completion %",
        "Branches",
        "Completed @ Send Stop",
        "Cancelled",
        "Branches Completed",
        "Branches Errored",
    ]
    metric_column_width = (100 - 30) / (len(headers) - 1)
    colgroup = (
        "<colgroup>"
        "<col style='width: 30%;'>"
        + "".join(
            f"<col style='width: {metric_column_width:.3f}%;'>" for _ in headers[1:]
        )
        + "</colgroup>"
    )
    header_cells = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    table_rows: list[str] = []
    for run_data in runs_data:
        session_metrics = run_data.get("session_metrics") or {}
        values = [
            _full_label_for_run(run_data),
            _format_number(_session_metric_value(session_metrics, "sessions_sent")),
            _format_number(
                _session_metric_value(session_metrics, "sessions_completed")
            ),
            _format_number(
                (
                    (
                        _session_metric_value(
                            session_metrics, "session_completion_ratio"
                        )
                        or 0.0
                    )
                    * 100.0
                    if _session_metric_value(
                        session_metrics, "session_completion_ratio"
                    )
                    is not None
                    else None
                ),
                precision=1,
            ),
            _format_number(_session_metric_value(session_metrics, "branches_spawned")),
            _format_number(
                _session_metric_value(
                    session_metrics, "sessions_completed_at_send_stop"
                )
            ),
            _format_number(
                _session_metric_value(session_metrics, "sessions_cancelled")
            ),
            _format_number(
                _session_metric_value(session_metrics, "branches_completed")
            ),
            _format_number(_session_metric_value(session_metrics, "branches_errored")),
        ]
        value_cells = "".join(f"<td>{html.escape(value)}</td>" for value in values[1:])
        table_rows.append(f"<tr><td>{html.escape(values[0])}</td>{value_cells}</tr>")

    first_session_metrics = available_runs[0].get("session_metrics") or {}
    definition = html.escape(
        str(
            first_session_metrics.get("session_definition")
            or "AIPerf orchestrator session counts from aiperf.log."
        )
    )
    return f"""
<section class="benchflow-report-table-section">
  <details class="benchflow-report-table-details" open>
    <summary>AIPerf Session Profile</summary>
    <p>{definition}</p>
    <div class="benchflow-report-table-shell">
      <table class="benchflow-report-table">
        {colgroup}
        <thead>
          <tr>{header_cells}</tr>
        </thead>
        <tbody>
          {"".join(table_rows)}
        </tbody>
      </table>
    </div>
  </details>
</section>
"""


def _summary_table_figure(summary: dict[str, Any]) -> go.Figure:
    rows = [
        ("Request throughput", _nested_metric_value(summary, "request_throughput")),
        (
            "Output token throughput",
            _nested_metric_value(summary, "output_token_throughput"),
        ),
        (
            "Total token throughput",
            _nested_metric_value(summary, "total_token_throughput"),
        ),
        ("TTFT avg", _nested_metric_value(summary, "time_to_first_token")),
        ("TTFT p95", _nested_metric_value(summary, "time_to_first_token", "p95")),
        ("ITL avg", _nested_metric_value(summary, "inter_token_latency")),
        ("ITL p95", _nested_metric_value(summary, "inter_token_latency", "p95")),
        ("Latency p95", _nested_metric_value(summary, "request_latency", "p95")),
    ]
    labels = [item[0] for item in rows]
    values = ["—" if item[1] is None else f"{item[1]:.2f}" for item in rows]
    figure = go.Figure(
        data=[
            go.Table(
                header={
                    "values": ["Metric", "Value"],
                    "fill_color": _COLORS["blue"],
                    "font": {
                        "color": "white",
                        "size": 13,
                        "family": _REPORT_FONT,
                    },
                    "align": "left",
                    "height": 34,
                },
                cells={
                    "values": [labels, values],
                    "fill_color": [["#f7f7f7", "white"] * 4, ["#f7f7f7", "white"] * 4],
                    "font": {
                        "color": _COLORS["black"],
                        "size": 12,
                        "family": _REPORT_FONT,
                    },
                    "align": "left",
                    "height": 30,
                },
            )
        ]
    )
    figure.update_layout(
        width=_HEADER_WIDTH,
        height=360,
        paper_bgcolor=_COLORS["paper"],
        margin=dict(l=20, r=20, t=25, b=10),
    )
    return figure


def read_run_evidence(
    artifacts_dir: Path,
    benchmark_path: Path | None,
    *,
    partial: bool,
    logs_path: Path | None = None,
) -> tuple[dict, dict, list[str]]:
    notes = []
    benchmark_path = benchmark_path or artifacts_dir
    benchmark_dir = (
        benchmark_path.parent if benchmark_path.is_file() else benchmark_path
    )
    summary_path = next(
        (
            candidate
            for candidate in (
                benchmark_path
                if benchmark_path.is_file()
                else benchmark_dir / "profile_export_aiperf.json",
                artifacts_dir / "profile_export_aiperf.json",
                artifacts_dir / "benchmark" / "profile_export_aiperf.json",
                artifacts_dir / "results" / "profile_export_aiperf.json",
            )
            if candidate.exists()
        ),
        None,
    )
    try:
        if summary_path is None:
            raise ValidationError(
                f"Could not find AIPerf summary under {artifacts_dir}"
            )
        summary = AIPERF_READER.read(summary_path)
    except ValidationError as exc:
        if not partial:
            raise
        notes.append(str(exc))
        summary = {}
    jsonl_path = next(
        (
            candidate
            for candidate in (
                benchmark_dir / "profile_export.jsonl",
                artifacts_dir / "profile_export.jsonl",
                artifacts_dir / "benchmark" / "profile_export.jsonl",
            )
            if candidate.exists()
        ),
        None,
    )
    log_path = next(
        (
            candidate
            for candidate in (
                *(
                    [logs_path if logs_path.is_file() else logs_path / "aiperf.log"]
                    if logs_path
                    else []
                ),
                benchmark_dir / "logs" / "aiperf.log",
                artifacts_dir / "benchmark" / "logs" / "aiperf.log",
                artifacts_dir / "results" / "logs" / "aiperf.log",
                artifacts_dir / "logs" / "aiperf.log",
                artifacts_dir / "aiperf.log",
            )
            if candidate.exists()
        ),
        None,
    )
    session_analysis = _load_aiperf_session_analysis(
        jsonl_path=jsonl_path,
        log_path=log_path,
        partial=partial,
    )
    return summary, session_analysis, notes


def generate_run_report(
    *,
    artifacts_dir: Path,
    output_dir: Path | None,
    output_file: Path | None,
    metrics_yaml_path: Path | None = None,
    profile: dict | None = None,
    profiles_dir: Path | None = None,
    benchmark_path: Path | None = None,
    manifest: BundleManifest | None = None,
    title: str | None = None,
) -> Path:
    partial = manifest is not None and manifest.outcome in {
        "failed",
        "cancelled",
        "killed",
    }
    summary, session_analysis, notes = read_run_evidence(
        artifacts_dir,
        benchmark_path,
        partial=partial,
        logs_path=(
            artifacts_dir / manifest.evidence["logs"]
            if manifest and "logs" in manifest.evidence
            else None
        ),
    )
    distributions = session_analysis["distributions"]
    session_metrics = session_analysis["session_metrics"]
    metrics_dir = (
        artifacts_dir / manifest.evidence["metrics"]
        if manifest and "metrics" in manifest.evidence
        else find_metrics_artifacts_dir(artifacts_dir)
    )
    metric_panels = []
    if metrics_dir is not None:
        if metrics_yaml_path is not None:
            panel_spec = load_report_metrics_spec(
                metrics_yaml_path, profiles_dir=profiles_dir
            )
        else:
            if profile is None:
                profile = named_document(
                    AIPERF_REPORT_PROFILE, "report-metrics", profiles_dir
                ).data["spec"]
            panel_spec = parse_report_metrics_spec(profile)
        metric_panels = [
            panel
            for panel in build_metric_panels(
                panel_spec,
                [("", metrics_dir, manifest.measurement_window if manifest else None)],
            )
            if panel.traces
        ]

    figures = [_summary_table_figure(summary)] if summary else []
    for metric_name, distribution_title in (
        ("time_to_first_token", "TTFT Distribution"),
        ("inter_token_latency", "ITL Distribution"),
        ("request_latency", "Request Latency Distribution"),
    ):
        values = list(distributions.get(metric_name) or [])
        if not values:
            continue
        figure = go.Figure(
            data=[
                go.Histogram(
                    x=values,
                    marker_color=_COLORS["blue"],
                    marker_line={"color": _COLORS["blue"], "width": 1},
                )
            ]
        )
        figure.update_layout(
            title=distribution_title,
            width=_HEADER_WIDTH,
            height=460,
            paper_bgcolor=_COLORS["paper"],
            plot_bgcolor=_COLORS["paper"],
            font={"family": _REPORT_FONT, "size": 12, "color": _COLORS["black"]},
            margin=dict(l=75, r=35, t=80, b=60),
            xaxis=dict(title="ms"),
            yaxis=dict(title="count"),
            bargap=0.08,
            showlegend=False,
        )
        _apply_axis_style(figure)
        figures.append(figure)

    output_path = _resolve_output_path(
        default_filename="full_run_artifacts_report.html",
        output_dir=output_dir,
        output_file=output_file,
        default_dir=artifacts_dir / "reports",
    )
    model = (manifest.model if manifest else None) or _comparison_model_name(
        [
            {
                "summary": summary,
                "model": (summary.get("input_config") or {}).get("model"),
            }
        ]
    )
    subtitle = [f"Model: {html.escape(model)}"]
    request_count = _nested_metric_value(summary, "request_count")
    if request_count is not None:
        subtitle.append(f"Requests: {request_count:g}")
    if manifest and manifest.outcome:
        subtitle.append(f"Run outcome: {html.escape(manifest.outcome)}")
    if manifest and manifest.error_summary:
        subtitle.append(html.escape(manifest.error_summary))
    if session_analysis["skipped"]:
        notes.append(
            f"Skipped {session_analysis['skipped']} unreadable AIPerf request records."
        )
    subtitle.extend(html.escape(note) for note in notes)
    if not figures and not metric_panels and not session_metrics:
        subtitle.append("No benchmark or system measurements were available to plot.")
    _render_report_html(
        title=title or "BenchFlow AIPerf Run Report",
        subtitle_lines=subtitle,
        figures=figures,
        raw_sections=[
            _render_session_profile_table(
                [
                    {
                        **_session_identity(
                            manifest,
                            (manifest.version_label if manifest else None)
                            or artifacts_dir.name,
                        ),
                        "summary": summary,
                        "session_metrics": session_metrics,
                    }
                ]
            ),
            *(
                _render_comparison_metric_panel_section(panel, panel_index)
                for panel_index, panel in enumerate(metric_panels, start=1)
            ),
        ],
        output_path=output_path,
    )
    return output_path
