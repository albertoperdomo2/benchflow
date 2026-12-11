"""Validate process coverage and summarize py-spy speedscope samples."""

from __future__ import annotations

import csv
import html
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


def analyze_capture(directory: Path) -> dict:
    metadata = json.loads((directory / "capture.json").read_text())
    if metadata.get("status") != "complete":
        raise ValueError(metadata.get("error") or "py-spy capture did not complete")
    capture = json.loads((directory / "capture.speedscope.json").read_text())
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
                not isinstance(weight, (int, float))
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
    rows = []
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
            rows.append(
                {
                    "pid": pid,
                    "role": process_info.get(pid, {}).get("role", "python"),
                    **function,
                }
            )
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
    log_path = directory / "record.log"
    if log_path.exists():
        match = re.search(r"Samples:\s*(\d+)\s+Errors:\s*(\d+)", log_path.read_text())
        if match:
            summary["reported_samples"] = int(match.group(1))
            summary["sampling_errors"] = int(match.group(2))
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (directory / "functions.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sections = []
    for process in processes:
        body = "".join(
            "<tr>"
            + "".join(
                f"<td>{html.escape(str(value))}</td>"
                for value in (
                    function["function"],
                    f"{function['file']}:{function['line']}",
                    f"{function['self_percent']:.2f}",
                    f"{function['inclusive_percent']:.2f}",
                )
            )
            + "</tr>"
            for function in sorted(
                process["functions"], key=lambda f: f["self_percent"], reverse=True
            )[:25]
        )
        sections.append(
            f"<h2>PID {process['pid']} — {html.escape(process.get('role', 'python'))}</h2>"
            f"<p>{process['samples']} thread samples.</p>"
            "<table><thead><tr><th>Python function</th><th>Location</th><th>Self (%)</th><th>Inclusive (%)</th></tr></thead>"
            f"<tbody>{body}</tbody></table>"
        )
    (directory / "index.html").write_text(
        "<!doctype html><html><meta charset='utf-8'><title>Python process profiles</title>"
        "<style>body{font:16px sans-serif;max-width:1200px;margin:2em auto}td,th{padding:.5em;border:1px solid #ddd;text-align:left}table{border-collapse:collapse}</style>"
        "<h1>Python process profiles</h1><p>Diagnostic capture; do not use this run as a performance comparison.</p>"
        f"<p>{html.escape(summary['interpretation'])}</p>"
        "<p>Open capture.speedscope.json in Speedscope for full stacks. functions.csv includes all functions.</p>"
        + "".join(sections)
        + "</html>"
    )
    return summary
