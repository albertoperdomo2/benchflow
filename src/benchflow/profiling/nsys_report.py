"""Read Nsight's SQLite export without requiring Nsight on the BenchFlow image."""

from __future__ import annotations

import csv
import html
import sqlite3
from pathlib import Path
from typing import Any


def _csv(path: Path, cursor: sqlite3.Cursor) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([column[0] for column in cursor.description])
        writer.writerows(cursor)


def analyze_capture(directory: Path, *, expected_gpus: int) -> dict[str, Any]:
    report, database = directory / "capture.nsys-rep", directory / "capture.sqlite"
    if not report.is_file() or not report.stat().st_size or not database.is_file():
        raise ValueError("missing Nsight report or SQLite export")
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        kernel = "CUPTI_ACTIVITY_KIND_KERNEL"
        if kernel not in tables:
            raise ValueError(
                "Nsight captured no CUDA kernel table; check CUPTI/driver permissions"
            )
        columns = {row[1] for row in db.execute(f'PRAGMA table_info("{kernel}")')}
        if not {"globalPid", "deviceId", "start", "end"}.issubset(columns):
            raise ValueError(
                "unsupported Nsight kernel schema: cannot verify worker/GPU coverage"
            )
        coverage = list(
            db.execute(
                f"SELECT globalPid, deviceId, COUNT(*), SUM(end-start) FROM {kernel} GROUP BY globalPid, deviceId"
            )
        )
        devices = {row[1] for row in coverage}
        processes = {row[0] for row in coverage}
        _csv(
            directory / "worker-coverage.csv",
            db.execute(
                f"SELECT globalPid AS process_id, deviceId AS device_id, COUNT(*) AS kernel_count, SUM(end-start) AS summed_kernel_ns FROM {kernel} GROUP BY globalPid, deviceId"
            ),
        )
        if len(devices) < expected_gpus or len(processes) < expected_gpus:
            raise ValueError(
                f"incomplete CUDA coverage: {len(devices)} GPUs/{len(processes)} worker processes; expected at least {expected_gpus} of each"
            )
        missing = []
        exports = {
            "kernels": (kernel, "demangledName"),
            "cuda-api": ("CUPTI_ACTIVITY_KIND_RUNTIME", "nameId"),
            "driver-api": ("CUPTI_ACTIVITY_KIND_DRIVER", "nameId"),
            "os-runtime": ("OSRT_API", "nameId"),
        }
        for output, (table, name_column) in exports.items():
            if table not in tables:
                missing.append(output)
                continue
            names = {row[1] for row in db.execute(f'PRAGMA table_info("{table}")')}
            if not {name_column, "start", "end"}.issubset(names):
                missing.append(output)
                continue
            label = f"CAST(events.{name_column} AS TEXT)"
            join = ""
            if "StringIds" in tables:
                label = f"COALESCE(strings.value, CAST(events.{name_column} AS TEXT))"
                join = f"LEFT JOIN StringIds strings ON events.{name_column}=strings.id"
            _csv(
                directory / f"{output}.csv",
                db.execute(
                    f"SELECT {label} AS name, COUNT(*) AS calls, SUM(events.end-events.start) AS total_ns, "
                    f"AVG(events.end-events.start) AS mean_ns, MIN(events.end-events.start) AS min_ns, MAX(events.end-events.start) AS max_ns "
                    f"FROM {table} events {join} GROUP BY events.{name_column} ORDER BY total_ns DESC"
                ),
            )
        copy_table = "CUPTI_ACTIVITY_KIND_MEMCPY"
        copies = []
        if copy_table in tables:
            copies = list(
                db.execute(
                    f"SELECT copyKind, deviceId, COUNT(*), SUM(bytes), SUM(end-start) FROM {copy_table} GROUP BY copyKind, deviceId"
                )
            )
            _csv(
                directory / "copies.csv",
                db.execute(
                    f"SELECT copyKind AS cupti_copy_kind, deviceId AS device_id, COUNT(*) AS copies, "
                    f"SUM(bytes) AS bytes, SUM(end-start) AS summed_copy_ns FROM {copy_table} GROUP BY copyKind, deviceId"
                ),
            )
        else:
            missing.append("memory-copies")
        # Preserve native NVTX (including NCCL annotations when emitted) and
        # diagnostics without claiming that every runtime exports those events.
        for table, filename in (
            ("NVTX_EVENTS", "nvtx-events.csv"),
            ("DIAGNOSTIC_EVENTS", "diagnostics.csv"),
            ("TARGET_INFO_GPU", "gpus.csv"),
        ):
            if table in tables:
                _csv(directory / filename, db.execute(f"SELECT * FROM {table}"))
            else:
                missing.append(table)
        if "StringIds" in tables:
            _csv(directory / "strings.csv", db.execute("SELECT * FROM StringIds"))
        return {
            "status": "complete",
            "observed_gpus": len(devices),
            "observed_worker_processes": len(processes),
            "kernel_count": sum(row[2] for row in coverage),
            "summed_kernel_ns": sum(row[3] for row in coverage),
            "copy_bytes": sum(row[3] for row in copies)
            if copy_table in tables
            else None,
            "host_to_device_bytes": sum(row[3] for row in copies if row[0] == 1)
            if copy_table in tables
            else None,
            "device_to_host_bytes": sum(row[3] for row in copies if row[0] == 2)
            if copy_table in tables
            else None,
            "missing_event_families": missing,
            "sqlite_tables": sorted(tables),
        }


def write_report(output: Path, summary: dict[str, Any]) -> None:
    rows = []
    for capture in summary["captures"]:
        name = f"{capture['pod']}/{capture['container']}"
        link = html.escape(f"{name}/capture.nsys-rep", quote=True)
        rows.append(
            f'<tr><td><a href="{link}">{html.escape(name)}</a></td>'
            + "".join(
                f"<td>{html.escape(str(capture.get(key, 'N/A')))}</td>"
                for key in (
                    "node",
                    "status",
                    "observed_gpus",
                    "observed_worker_processes",
                    "kernel_count",
                    "copy_bytes",
                    "error",
                )
            )
            + "</tr>"
        )
    output.joinpath("index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>BenchFlow Nsight Systems</title>'
        "<style>body{font:15px system-ui;margin:2em}table{border-collapse:collapse}td,th{padding:.5em;border:1px solid #ccc}</style>"
        f"<h1>Nsight Systems: {html.escape(summary['status'])}</h1>"
        f"<p>{html.escape(str(summary.get('error') or ''))}</p>"
        "<p>Diagnostic run. Open each .nsys-rep in NVIDIA Nsight Systems for correlated "
        "CUDA kernels, API calls, memory transfers, NVTX/NCCL annotations and OS runtime timelines. "
        "SQLite exports retain native events; CSV files provide kernel/API summaries, copies and worker coverage.</p>"
        "<p>CPU stack sampling and context-switch tracing are disabled. "
        "Summed kernel/copy durations overlap across streams and GPUs; they are not wall-clock utilization. "
        "Missing event families are listed in summary.json. These runs are not performance baselines.</p>"
        "<table><tr><th>Capture</th><th>Node</th><th>Status</th><th>GPUs</th><th>Workers</th>"
        "<th>Kernels</th><th>Copy bytes</th><th>Error</th></tr>"
        + "".join(rows)
        + "</table>"
    )
