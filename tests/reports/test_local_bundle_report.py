import json
from pathlib import Path

import pytest

from benchflow.benchmark import generate_run_report
from benchflow.bundle import import_results
from benchflow.contracts import ValidationError
from benchflow.reporting import report_run


def _write(path: Path, payload: dict | list) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _guide_output() -> dict:
    # Non-streaming GuideLLM runs can have zero TTFT percentiles, aggregate
    # throughput and no individual request records or scheduler details.
    return {
        "config": {"spec": {"backend": {"model": "standalone-model"}}},
        "benchmarks": [
            {
                "config": {"strategy": {"type_": "poisson", "rate": 4}},
                "metrics": {
                    "requests_per_second": {"total": {"mean": 3.5}},
                    "output_tokens_per_second": {"total": {"mean": 8000}},
                    "time_to_first_token_ms": {
                        "total": {"percentiles": {"p50": 0, "p95": 0, "p99": 0}}
                    },
                    "request_totals": {
                        "total": 10,
                        "successful": 8,
                        "incomplete": 2,
                        "errored": 0,
                    },
                },
            }
        ],
    }


def _manifest(root: Path, tool: str, evidence: dict, **fields: object) -> None:
    _write(
        root / "bundle.json",
        {
            "schema_version": 1,
            "producer": "external",
            "tool": tool,
            "evidence": evidence,
            **fields,
        },
    )


def test_imported_raw_guidellm_plots_available_measurements(tmp_path: Path) -> None:
    raw = _write(tmp_path / "benchmarks.json", _guide_output())
    bundle = import_results(raw, tmp_path / "bundle", tool="guidellm")
    output = tmp_path / "report" / "guide.html"

    assert report_run(bundle, output) == output
    html = output.read_text()
    assert "<title>standalone-model</title>" in html
    assert "Request Throughput" in html
    assert "Delivered Token Throughput" in html
    assert "Token Throughput per GPU" not in html
    assert "Max Goodput by Candidate SLO" not in html


@pytest.mark.parametrize("explicit_count", [None, 8])
def test_per_gpu_plots_use_the_recorded_hardware(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_count: int | None
) -> None:
    from benchflow.reporting import guide_run as run_report

    location = "custom/load-sweep" if explicit_count else "results"
    _write(tmp_path / location / "benchmark_output.json", _guide_output())
    _write(tmp_path / "metadata.json", {"tp": 2, "replicas": 2})
    if explicit_count:
        _manifest(
            tmp_path, "guidellm", {"benchmark": location}, gpu_count=explicit_count
        )
    observed = {}
    render = run_report._render_run_report_html

    def capture(**kwargs):
        for figure in kwargs["figures"]:
            if "Token Throughput per GPU" in figure.layout.title.text:
                trace = next(trace for trace in figure.data if trace.name == "Output")
                observed["load"] = list(trace.x)
                observed["output"] = list(trace.y)
        render(**kwargs)

    monkeypatch.setattr(run_report, "_render_run_report_html", capture)
    # The existing toolbox/pipeline entry point uses the same local reader.
    output = generate_run_report(artifacts_dir=tmp_path)
    assert output == tmp_path / "reports" / "full_run_artifacts_report.html"
    assert output.is_file()
    if explicit_count:
        assert (
            json.loads((tmp_path / "bundle.json").read_text())["evidence"]["reports"]
            == "reports"
        )
    else:
        assert not (tmp_path / "bundle.json").exists()
    count = explicit_count or 4
    assert observed == {"load": [4 / count], "output": [8 / count]}


def test_failed_run_with_only_collected_metrics(tmp_path: Path) -> None:
    _write(
        tmp_path / "telemetry/raw/prefix_cache_hit_rate.json",
        [{"timestamp": 1100, "value": 0.4}, {"timestamp": 1160, "value": 0.6}],
    )
    _manifest(
        tmp_path,
        "guidellm",
        {"metrics": "telemetry"},
        outcome="failed",
        error_summary="worker <terminated>",
    )

    html = report_run(tmp_path, tmp_path / "out.html", title="Run <42>").read_text()

    assert "<title>Run &lt;42&gt;</title>" in html
    assert "Run outcome: failed" in html
    assert "worker &lt;terminated&gt;" in html
    assert "Prefix cache hit ratio" in html
    assert "Request Throughput" not in html


def test_failed_run_with_no_measurements(tmp_path: Path) -> None:
    _manifest(tmp_path, "forge", {}, outcome="cancelled")
    html = report_run(tmp_path, tmp_path / "out.html").read_text()
    assert "Run outcome: cancelled" in html
    assert "No benchmark or system measurements" in html


def test_report_cannot_overwrite_the_bundle_manifest(tmp_path: Path) -> None:
    _manifest(tmp_path, "guidellm", {}, outcome="cancelled")
    original = (tmp_path / "bundle.json").read_bytes()
    with pytest.raises(ValidationError, match="HTML"):
        report_run(tmp_path, tmp_path / "bundle.json")
    assert (tmp_path / "bundle.json").read_bytes() == original


@pytest.mark.parametrize("recorded_count", [1, 150])
def test_slo_goodput_requires_full_request_coverage(
    tmp_path: Path, recorded_count: int
) -> None:
    data = _guide_output()
    benchmark = data["benchmarks"][0]
    benchmark["duration"] = 10
    benchmark["metrics"]["request_totals"].update(
        total=recorded_count, successful=recorded_count, incomplete=0
    )
    benchmark["requests"] = {
        "successful": [{"time_to_first_token_ms": 14, "inter_token_latency_ms": 4}]
    }
    _write(tmp_path / "benchmark/benchmarks.json", data)

    html = report_run(tmp_path, tmp_path / "out.html").read_text()

    assert "TTFT Tail Distribution" in html
    assert ("Max Goodput by Candidate SLO" in html) == (recorded_count == 1)


def test_partial_split_preserves_complete_load_points(tmp_path: Path) -> None:
    evidence = {"benchmark": "loads"}
    _write(tmp_path / "loads/benchmark_output_rate_1.json", _guide_output())
    damaged = tmp_path / "loads/benchmark_output_rate_2.json"
    damaged.write_text('{"benchmarks": [')
    _manifest(tmp_path, "guidellm", evidence, outcome="failed")

    html = report_run(tmp_path, tmp_path / "failed.html").read_text()
    assert "Delivered Token Throughput" in html
    assert "Invalid JSON" in html and damaged.name in html

    _manifest(tmp_path, "guidellm", evidence)
    with pytest.raises(ValidationError, match="Invalid JSON"):
        report_run(tmp_path, tmp_path / "out.html")


@pytest.mark.parametrize("tool", ["aiperf", "agentx"])
def test_aiperf_summary_uses_custom_evidence_location(
    tmp_path: Path, tool: str
) -> None:
    summary = _write(
        tmp_path / "evidence/run.json",
        {
            "input_config": {"model": "trace-model"},
            "request_count": 4,
            "request_throughput": {"avg": 4.0},
        },
    )
    _manifest(tmp_path, tool, {"benchmark": summary.relative_to(tmp_path).as_posix()})

    html = report_run(
        tmp_path, tmp_path / "report.html", title="Trace <review>"
    ).read_text()
    assert "<title>Trace &lt;review&gt;</title>" in html
    assert "trace-model" in html


def test_failed_aiperf_run_retains_completed_request_records(tmp_path: Path) -> None:
    directory = tmp_path / "benchmark"
    directory.mkdir()
    (directory / "profile_export_aiperf.json").write_text('{"request_count":')
    (directory / "profile_export.jsonl").write_text(
        '{"metrics": {"request_latency": {"value": 2.5}}}\n{"metrics":'
    )
    _manifest(tmp_path, "aiperf", {"benchmark": "benchmark"}, outcome="failed")

    html = report_run(tmp_path, tmp_path / "out.html").read_text()

    assert "Run outcome: failed" in html
    assert "Skipped 1 unreadable AIPerf request records" in html
    assert "Request Latency Distribution" in html
