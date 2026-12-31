import csv
import json

import pytest
from click.testing import CliRunner

from benchflow.bundle import load_bundle
from benchflow.cli import cli
from benchflow.contracts import ValidationError
from benchflow.profiling.py_spy_report import analyze_capture
from benchflow.reporting.comparison import report_compare
from benchflow.reporting.metrics import report_metrics


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def write_capture(pod, *, missing_worker=False):
    write_json(
        pod / "capture.json",
        {
            "status": "complete",
            "required_pids": [1, 21],
            "processes": [{"pid": 1, "role": "api"}, {"pid": 21, "role": "worker"}],
        },
    )
    write_json(
        pod / "capture.speedscope.json",
        {
            "shared": {
                "frames": [
                    {"name": "<hot>", "file": "worker.py", "line": 20},
                    {"name": "fill", "file": "worker.py", "line": 30},
                ]
            },
            "profiles": [
                {
                    "name": f"Process {pid} Thread 1",
                    "type": "sampled",
                    "unit": "seconds",
                    "samples": [[0, 0, 1], [0]],
                    "weights": [0.03, 0.01],
                }
                for pid in ([1] if missing_worker else [1, 21])
            ],
        },
    )
    (pod / "record.log").write_text("Samples: 4 Errors: 2")


def guide(root):
    root.mkdir(exist_ok=True)
    write_json(
        root / "benchmark/benchmarks.json",
        {
            "benchmarks": [
                {
                    "config": {"strategy": {"rate": 2}},
                    "metrics": {"output_tokens_per_second": {"total": {"mean": 30}}},
                }
            ]
        },
    )
    return root


def test_native_summary_coverage_weights_and_escaped_portable_html(tmp_path):
    write_capture(tmp_path)
    summary = analyze_capture(tmp_path)
    assert [p["pid"] for p in summary["processes"]] == [1, 21]
    assert (summary["reported_samples"], summary["sampling_errors"]) == (4, 2)
    assert "not CPU time" in summary["interpretation"]
    assert summary["processes"][0]["sample_weight_seconds"] == pytest.approx(0.04)
    with (tmp_path / "functions.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    hot = next(row for row in rows if row["pid"] == "21" and row["function"] == "<hot>")
    assert hot["role"] == "worker"
    assert float(hot["inclusive_percent"]) == pytest.approx(100)
    assert float(hot["self_percent"]) == pytest.approx(25)
    html = (tmp_path / "index.html").read_text()
    assert "benchflow-report-table" in html and "&lt;hot&gt;" in html
    assert "PID 21" in html and "75.00" in html
    assert "<hot>" not in html and "<script" not in html

    write_capture(tmp_path, missing_worker=True)
    with pytest.raises(ValueError, match="missing Python samples.*21"):
        analyze_capture(tmp_path)
    broken = json.loads((tmp_path / "capture.speedscope.json").read_text())
    broken["profiles"] = []
    write_json(tmp_path / "capture.speedscope.json", broken)
    with pytest.raises(ValueError, match="missing Python samples"):
        analyze_capture(tmp_path)


def test_report_run_reads_raw_diagnostics_only_and_preserves_partial_pods(tmp_path):
    root = tmp_path / "run"
    captures = root / "profiling/py-spy"
    pod = captures / "serving-1"
    write_capture(pod)
    write_json(
        captures / "summary.json",
        {
            "backend": "py-spy",
            "status": "failed",
            "captures": [
                {"pod": "serving-1", "status": "complete"},
                {"pod": "serving-2", "error": "<instrumentation failed>"},
            ],
        },
    )
    output = tmp_path / "profile.html"
    result = CliRunner().invoke(cli, ["report", "run", str(root), "-o", str(output)])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == str(output)
    page = output.read_text()
    assert all(
        value in page
        for value in (
            "serving-1",
            "PID 21",
            "serving-2",
            "Capture status: failed",
            "&lt;instrumentation failed&gt;",
            "No per-pod evidence",
        )
    )
    assert not (pod / "summary.json").exists()


def test_report_run_includes_benchmark_and_relocated_python_evidence(tmp_path):
    root = guide(tmp_path / "run")
    captures = root / "other/py-spy"
    pod = captures / "serving"
    write_capture(pod)
    analyze_capture(pod)
    (pod / "capture.speedscope.json").unlink()
    write_json(
        root / "bundle.json",
        {
            "schema_version": 1,
            "tool": "guidellm",
            "producer": "test",
            "evidence": {"benchmark": "benchmark", "profiling": "other"},
        },
    )
    result = CliRunner().invoke(cli, ["report", "run", str(root)])
    assert result.exit_code == 0, result.output
    assert set(result.output.splitlines()) == {
        str(root / "reports" / name) for name in ("run.html", "py-spy.html")
    }
    assert "PID 21" in (root / "reports/py-spy.html").read_text()
    assert "py-spy diagnostic" in (root / "reports/run.html").read_text()
    assert load_bundle(root).evidence["reports"] == "reports"
    assert load_bundle(root).tags["profiling_diagnostic"] == "true"


@pytest.mark.parametrize("source", ["legacy-plan", "manifest-tags", "raw-evidence"])
def test_profiled_runs_are_excluded_from_all_comparisons(tmp_path, source):
    subject = guide(tmp_path / "subject")
    if source == "legacy-plan":
        write_json(
            subject / "metadata/run-plan.json",
            {
                "execution": {"profiling": {"enabled": True, "backend": "py-spy"}},
            },
        )
    elif source == "manifest-tags":
        write_json(
            subject / "bundle.json",
            {
                "schema_version": 1,
                "producer": "mlflow",
                "tool": "guidellm",
                "evidence": {"benchmark": "benchmark"},
                "tags": {"profiling_backend": "py-spy"},
            },
        )
    else:
        write_capture(subject / "benchmark/profiling/py-spy/pod")
    control = guide(tmp_path / "control")
    for report in (report_compare, report_metrics):
        with pytest.raises(ValidationError, match="diagnostic only.*py-spy"):
            report((subject, control), tmp_path / "performance.html")
        assert not (tmp_path / "performance.html").exists()


def test_disabled_profiler_backend_remains_comparable(tmp_path):
    subject = guide(tmp_path / "subject")
    write_json(
        subject / "metadata/run-plan.json",
        {
            "execution": {"profiling": {"enabled": False, "backend": "py-spy"}},
        },
    )
    write_json(
        subject / "bundle.json",
        {
            "schema_version": 1,
            "producer": "benchflow",
            "tool": "guidellm",
            "evidence": {"benchmark": "benchmark", "metadata": "metadata"},
            "tags": {"profiling_backend": "py-spy"},
        },
    )
    (subject / "benchmark/profiling/py-spy").mkdir(parents=True)
    assert load_bundle(subject).tags["profiling_diagnostic"] == "false"
    result = report_compare(
        (subject, guide(tmp_path / "control")), tmp_path / "comparison.html"
    )
    assert result.is_file()
