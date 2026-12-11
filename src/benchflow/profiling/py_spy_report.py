"""Validate process coverage and summarize py-spy speedscope samples."""

from __future__ import annotations

import csv
import html
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..json_io import read_object


def _local_file(directory: Path, name: str) -> Path:
    path = directory / name
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError(f"py-spy evidence points outside its directory: {name}")
    return path


def summarize_capture(directory: Path) -> dict:
    """Read native samples without changing source evidence."""
    metadata = read_object(_local_file(directory, "capture.json"))
    if metadata.get("status") != "complete":
        raise ValueError(metadata.get("error") or "py-spy capture did not complete")
    capture = read_object(_local_file(directory, "capture.speedscope.json"))
    frames = capture.get("shared", {}).get("frames", [])
    weights_by_pid = Counter()
    samples_by_pid = Counter()
    inclusive = defaultdict(Counter)
    own = defaultdict(Counter)
    for profile in capture.get("profiles", []):
        match = re.match(r"Process (\d+) Thread ", profile.get("name", ""))
        if (
            not match
            or profile.get("type") != "sampled"
            or profile.get("unit") != "seconds"
        ):
            raise ValueError("unexpected py-spy subprocess speedscope profile")
        pid = int(match.group(1))
        samples = profile.get("samples", [])
        weights = profile.get("weights", [])
        if len(samples) != len(weights):
            raise ValueError("speedscope samples and weights do not match")
        for stack, weight in zip(samples, weights, strict=True):
            if not stack:
                continue
            if (
                type(weight) not in (int, float)
                or not math.isfinite(weight)
                or weight <= 0
            ):
                raise ValueError("invalid speedscope sample weight")
            if any(
                isinstance(i, bool)
                or not isinstance(i, int)
                or i < 0
                or i >= len(frames)
                for i in stack
            ):
                raise ValueError("invalid speedscope frame index")
            samples_by_pid[pid] += 1
            weights_by_pid[pid] += weight
            for index in set(stack):
                inclusive[pid][index] += weight
            own[pid][stack[-1]] += weight
    required = set(metadata.get("required_pids", []))
    if not required or not samples_by_pid or required - set(samples_by_pid):
        raise ValueError(
            f"missing Python samples for required processes: {sorted(required - set(samples_by_pid))}"
        )
    process_info = {p["pid"]: p for p in metadata.get("processes", [])}
    processes = []
    for pid in sorted(samples_by_pid):
        functions = []
        for index, value in inclusive[pid].most_common():
            frame = frames[index]
            function = {
                "function": frame.get("name", "unknown"),
                "file": frame.get("file", ""),
                "line": frame.get("line"),
                "inclusive_sample_weight_seconds": value,
                "self_sample_weight_seconds": own[pid][index],
                "inclusive_percent": 100 * value / weights_by_pid[pid],
                "self_percent": 100 * own[pid][index] / weights_by_pid[pid],
            }
            functions.append(function)
        processes.append(
            {
                **process_info.get(pid, {"pid": pid, "role": "python"}),
                "samples": samples_by_pid[pid],
                "sample_weight_seconds": weights_by_pid[pid],
                "functions": functions,
            }
        )
    summary = {
        "status": "complete",
        "python_version": metadata.get("python_version"),
        "started_at": metadata.get("started_at"),
        "stopped_at": metadata.get("stopped_at"),
        "include_idle": True,
        "nonblocking": True,
        "native_stacks": False,
        "interpretation": "Python stack residency across all threads, including idle threads; sample weights are not CPU time or milliseconds per request.",
        "processes": processes,
    }
    log_path = _local_file(directory, "record.log")
    if log_path.exists():
        match = re.search(r"Samples:\s*(\d+)\s+Errors:\s*(\d+)", log_path.read_text())
        if match:
            summary["reported_samples"] = int(match.group(1))
            summary["sampling_errors"] = int(match.group(2))
    return summary


def _process_tables(summary: dict) -> str:
    sections = []
    details = [
        f"{label} {html.escape(str(summary[field]))}"
        for field, label in (
            ("python_version", "Python"),
            ("started_at", "Started"),
            ("stopped_at", "Stopped"),
            ("reported_samples", "Reported samples"),
            ("sampling_errors", "Sampling errors"),
        )
        if summary.get(field) is not None
    ]
    if details:
        sections.append(f"<p>{' · '.join(details)}</p>")
    for process in summary["processes"]:
        rows = []
        for fn in sorted(
            process["functions"], key=lambda f: f["self_percent"], reverse=True
        )[:25]:
            cells = (
                fn["function"],
                f"{fn['file']}:{fn['line']}",
                f"{fn['self_percent']:.2f}",
                f"{fn['inclusive_percent']:.2f}",
            )
            rows.append(
                "<tr>"
                + "".join(f"<td>{html.escape(str(v))}</td>" for v in cells)
                + "</tr>"
            )
        role = html.escape(str(process.get("role", "python")))
        pid = html.escape(str(process["pid"]))
        samples = html.escape(str(process["samples"]))
        sections.append(
            f"<h3>PID {pid} — {role}</h3><p>{samples} thread samples.</p>"
            "<table class='benchflow-report-table'><thead><tr>"
            "<th>Python function</th><th>Location</th><th>Self (%)</th><th>Inclusive (%)</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        )
    return "".join(sections)


def _document(title: str, sections: list[str], *, native: bool = False) -> str:
    from ..reporting.html import html_document

    introduction = (
        "<p>This diagnostic capture measures Python stack residency across threads, including idle threads. "
        "Sample weights are not CPU time or milliseconds per request.</p>"
    )
    if native:
        introduction += (
            "<p>Open <a href='capture.speedscope.json'>capture.speedscope.json</a> in Speedscope for the full stacks. "
            "<a href='functions.csv'>functions.csv</a> contains all functions.</p>"
        )
    return html_document(
        title,
        f"<main><h1>{html.escape(title)}</h1>{introduction}{''.join(sections)}</main>",
        include_plotlyjs=False,
    )


def analyze_capture(directory: Path) -> dict:
    """Validate a finished capture and write the per-pod products beside its raw files."""
    summary = summarize_capture(directory)
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    rows = (
        {"pid": process["pid"], "role": process.get("role", "python"), **function}
        for process in summary["processes"]
        for function in process["functions"]
    )
    first = next(rows)
    with (directory / "functions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    page = _document("Python process profiles", [_process_tables(summary)], native=True)
    (directory / "index.html").write_text(page, encoding="utf-8")
    return summary


def write_run_report(
    directory: Path, output: Path, *, title: str | None = None
) -> Path:
    """Regenerate the HTML for every recorded pod using only archived evidence."""
    from ..reporting.output import check_html_output

    check_html_output(output)
    aggregate = _local_file(directory, "summary.json")
    run = read_object(aggregate) if aggregate.is_file() else {}
    records = {
        record["pod"]: record for record in run.get("captures", []) if record.get("pod")
    }
    sections = []
    timing = [
        f"{label} {html.escape(str(run[key]))}{unit}"
        for key, label, unit in (
            ("rate", "Rate", " Hz"),
            ("duration_seconds", "Duration", " s"),
            ("start_delay_seconds", "Start delay", " s"),
        )
        if run.get(key) is not None
    ]
    if timing:
        sections.append(f"<p>{' · '.join(timing)}</p>")
    if run.get("status"):
        status = html.escape(str(run["status"]))
        reason = html.escape(str(run.get("error") or ""))
        sections.append(f"<p>Capture status: {status}. {reason}</p>")
    pods = {p.name: p for p in directory.iterdir() if p.is_dir()}
    for name in sorted(pods.keys() | records.keys()):
        sections.append(f"<h2>{html.escape(name)}</h2>")
        record = records.get(name, {})
        if record.get("error"):
            sections.append(f"<p>{html.escape(str(record['error']))}</p>")
        pod = pods.get(name)
        if pod is None:
            sections.append("<p>No per-pod evidence was recovered.</p>")
            continue
        if not pod.resolve().is_relative_to(directory.resolve()):
            raise ValueError(
                f"py-spy pod evidence points outside the capture directory: {name}"
            )
        try:
            if (
                _local_file(pod, "capture.speedscope.json").is_file()
                and _local_file(pod, "capture.json").is_file()
            ):
                summary = summarize_capture(pod)
            elif _local_file(pod, "summary.json").is_file():
                summary = read_object(pod / "summary.json")
            else:
                sections.append("<p>No Python samples were recovered for this pod.</p>")
                continue
            sections.append(_process_tables(summary))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            sections.append(f"<p>Incomplete capture: {html.escape(str(exc))}</p>")
    if not sections:
        raise ValueError("No py-spy capture or session summary in the bundle")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        _document(title or "Python process profiles", sections), encoding="utf-8"
    )
    return output
