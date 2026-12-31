import json
import socket
from pathlib import Path

import pytest

from benchflow.bundle import BundleManifest, import_results, write_manifest
from benchflow.contracts import ValidationError
from benchflow.reporting.comparison import report_compare


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A local comparison attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", unexpected)


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _archived(root, tool, rows, **metadata):
    _write(
        root / "metadata/mlflow-metrics.json",
        [
            {"key": key, "step": step, "value": value, "timestamp": timestamp}
            for key, step, value, timestamp in rows
        ],
    )
    write_manifest(
        root,
        BundleManifest(
            producer="external",
            tool=tool,
            evidence={"metadata": "metadata"},
            **metadata,
        ),
    )
    return root


@pytest.fixture
def charts(monkeypatch):
    from benchflow.reporting import html as report_html

    result = {}
    render = report_html.render_report_html

    def capture(**kwargs):
        result.update({fig.layout.title.text: fig for fig in kwargs["figures"]})
        render(**kwargs)

    monkeypatch.setattr(report_html, "render_report_html", capture)
    return result


def test_archived_samples_keep_steps_timestamps_units_and_distinct_runs(
    tmp_path, charts
):
    key = "ttft/ttft_p95_ms"
    first = _archived(
        tmp_path / "left",
        "guidellm",
        [
            (key, 32, 0.0, 130),
            (key, 4, 2.5, 120),
            (key, 4, 2.8, 122),
            ("custom/result", 19, -4.5, 129),
        ],
        version_label="release",
        model="model-a",
    )
    second = _archived(
        tmp_path / "right",
        "guidellm",
        [
            (key, 8, 90, 101),
        ],
        version_label="release",
        model="model-a",
    )
    output = tmp_path / "new" / "compare.html"

    assert report_compare((first, second), output) == output
    assert "<title>GuideLLM metric comparison</title>" in output.read_text()
    assert "<script src=" not in output.read_text()
    latency = charts[key]
    assert latency.layout.yaxis.title.text == "Milliseconds"
    assert latency.layout.xaxis.title.text == "Recorded metric step"
    a, b = latency.data
    assert [a.name, b.name] == ["release (left)", "release (right)"]
    assert list(a.x) == [4, 4, 32]
    assert list(a.y) == [2.5, 2.8, 0]
    assert list(a.customdata) == [120, 122, 130]
    assert list(b.x) == [8] and list(b.y) == [90]
    assert a.mode == b.mode == "markers"
    assert len(charts["custom/result"].data) == 1
    assert charts["custom/result"].layout.yaxis.title.text == "Recorded value"


def _guide(path, *, model="m", tokens=40):
    data = {
        "args": {
            "backend_kwargs": {"model": model},
            "data": [f"prompt_tokens={tokens}"],
        },
        "benchmarks": [
            {
                "config": {"strategy": {"rate": rate}},
                "metrics": {"request_latency": {"total": {"mean": rate / 4}}},
            }
            for rate in (2, 8)
        ],
    }
    return _write(path / "benchmark" / "benchmarks.json", data).parent.parent


def test_raw_guidellm_recovers_native_steps_and_validates_native_workload(
    tmp_path, charts
):
    a, b = _guide(tmp_path / "a"), _guide(tmp_path / "b")
    output = tmp_path / "comparison.html"
    report_compare((a, b), output)
    latency = charts["e2e_latency/latency_mean_sec"]
    assert list(latency.data[0].x) == [2, 8]
    assert list(latency.data[0].y) == [0.5, 2]
    assert latency.data[0].customdata is None
    assert latency.layout.yaxis.title.text == "Seconds"
    assert "ttft/ttft_mean_ms" not in charts
    with pytest.raises(ValidationError, match="prompt_tokens"):
        report_compare((a, _guide(b, tokens=80)), output)
    with pytest.raises(ValidationError, match="Model mismatch"):
        report_compare((a, _guide(b, model="other")), output)


@pytest.mark.parametrize("tool", ["aiperf", "agentx"])
def test_raw_aiperf_and_agentx_use_measured_metrics_and_native_dataset(
    tmp_path, charts, tool
):
    def bundle(name, dataset):
        path = _write(
            tmp_path / name / "profile_export_aiperf.json",
            {
                "request_count": 8,
                "request_throughput": {"avg": 0.5},
                "request_latency": {"p95": 0},
                "input_config": {
                    "input": {"public_dataset": dataset},
                    "endpoint": {"model_names": ["example"]},
                },
            },
        )
        return import_results(path, tmp_path / "bundles" / name, tool=tool)

    a, b = bundle("before", "trace-a"), bundle("after", "trace-a")
    report_compare((a, b), tmp_path / "comparison.html")
    latency = charts["latency/request_latency_p95_ms"]
    assert [[*trace.x] for trace in latency.data] == [[0], [0]]
    assert [[*trace.y] for trace in latency.data] == [[0], [0]]
    assert "latency/request_latency_ms" not in charts
    assert (
        charts["throughput/request_throughput"].layout.yaxis.title.text == "Requests/s"
    )
    with pytest.raises(ValidationError, match="dataset"):
        report_compare((a, bundle("different", "trace-b")), tmp_path / "other.html")


def test_rejects_mixed_tools_missing_measurements_and_invalid_output(tmp_path):
    a = _archived(tmp_path / "a", "guidellm", [("concurrency", 8, 8, 1)])
    b = _archived(tmp_path / "b", "guidellm", [])
    output = tmp_path / "out.html"
    with pytest.raises(ValidationError, match="No recorded benchmark measurements"):
        report_compare((a, b), output)
    other = _archived(tmp_path / "c", "aiperf", [("request_count", 0, 20, 1)])
    with pytest.raises(ValidationError, match="one benchmark tool"):
        report_compare((a, other), output)
    unsupported = _archived(tmp_path / "d", "custom-load-generator", [])
    with pytest.raises(ValidationError, match="custom-load-generator"):
        report_compare((unsupported,), output)
    with pytest.raises(ValidationError, match="at least two"):
        report_compare((a,), output)
    with pytest.raises(ValidationError, match="distinct bundle"):
        report_compare((a, a), output)
    with pytest.raises(ValidationError, match="only to Forge"):
        report_compare((a, b), output, forge_workload="w")
    valid = _archived(tmp_path / "e", "guidellm", [("concurrency", 1, 1, 2)])
    with pytest.raises(ValidationError, match="HTML output"):
        report_compare((a, valid), a / "bundle.json")
    assert not output.exists()


def test_archived_workload_and_partial_raw_evidence(tmp_path, charts):
    a = _archived(
        tmp_path / "a", "guidellm", [("load_step", 0, 0, 1)], outcome="failed"
    )
    b = _archived(tmp_path / "b", "guidellm", [("load_step", 0, 2, 1)])
    broken = a / "benchmark" / "benchmarks.json"
    broken.parent.mkdir()
    broken.write_text("{", encoding="utf-8")
    for root in (a, b):
        _write(
            root / "metadata/run-plan.json",
            {
                "model": {"name": "m"},
                "benchmark": {"guidellm": {"args": {"data": {"prompt_tokens": 64}}}},
            },
        )
    report_compare((a, b), tmp_path / "out.html")
    assert list(charts["load_step"].data[0].y) == [0]
    _write(
        b / "metadata/run-plan.json",
        {
            "model": {"name": "m"},
            "benchmark": {"guidellm": {"args": {"data": {"prompt_tokens": 128}}}},
        },
    )
    with pytest.raises(ValidationError, match="prompt_tokens"):
        report_compare((a, b), tmp_path / "other.html")


def test_no_shared_benchmark_measurements(tmp_path):
    a = _archived(tmp_path / "a", "agentx", [("request_count", 0, 8, 1)])
    b = _archived(tmp_path / "b", "agentx", [("custom/result", 0, 20, 1)])
    with pytest.raises(
        ValidationError, match="no recorded benchmark metrics in common"
    ):
        report_compare((a, b), tmp_path / "out.html")


def _forge(root: Path, workload: str) -> Path:
    test = root / "01__test" / "001__llmd__baseline"
    _write(
        test / "__test_labels__.yaml",
        {
            "labels": {
                "guidellm_loadshape": workload,
                "deployment_profile": "standalone",
                "model_name": "example",
            }
        },
    )
    _write(
        test / "config.yaml",
        {
            "workloads": {
                "benchmarks": {
                    workload: {
                        "args": {"data": {"prompt_tokens": 40, "output_tokens": 8}}
                    }
                }
            }
        },
    )
    capture = test / "001__capture_llmisvc_state" / "namespace.pods.status"
    capture.parent.mkdir()
    capture.write_text("app-0 Running worker-gpu-h100-1")
    _write(
        test / "002__run_guidellm_benchmark" / "benchmarks.json",
        {
            "benchmarks": [
                {
                    "config": {
                        "run_id": root.name,
                        "strategy": {"type_": "concurrent", "streams": 2},
                    },
                    "metrics": {
                        "output_tokens_per_second": {"total": {"mean": 20}},
                        "requests_per_second": {"total": {"mean": 1.5}},
                    },
                }
            ]
        },
    )
    return root


def test_local_forge_uses_existing_workload_report_offline(tmp_path, monkeypatch):
    import boto3

    def unexpected(*args, **kwargs):
        pytest.fail("Forge initialized AWS for a local comparison")

    monkeypatch.setattr(boto3, "Session", unexpected)
    a, b = (
        _forge(tmp_path / "release-a", "short"),
        _forge(tmp_path / "release-b", "short"),
    )
    output = tmp_path / "report" / "forge.html"
    assert report_compare((a, b), output, forge_workload="short") == output
    html = output.read_text()
    assert "release-a" in html and "release-b" in html
    with pytest.raises(ValidationError, match="No Forge tests found"):
        report_compare((a,), output, forge_workload="absent")


def _native_guide(root, output_scale, **topology):
    fixture = {
        "args": {"backend_kwargs": {"model": "demo"}},
        "benchmarks": [
            {
                "scheduler": {"strategy": {"type_": "poisson", "rate": rate}},
                "metrics": {
                    "output_tokens_per_second": {
                        "total": {"mean": output_scale * throughput}
                    },
                    "tokens_per_second": {
                        "total": {"mean": output_scale * throughput * 2}
                    },
                    "time_to_first_token_ms": {
                        "total": {
                            "median": 20,
                            "count": 2,
                            "percentiles": {"p01": 5, "p90": 25, "p99": 30},
                        }
                    },
                    "request_latency": {
                        "total": {"median": 1.5, "percentiles": {"p90": 2, "p99": 3}}
                    },
                    "request_totals": {
                        "total": 10,
                        "successful": 8,
                        "incomplete": 2,
                        "errored": 0,
                    },
                },
                "requests": {
                    "successful": [
                        {"time_to_first_token_ms": 10},
                        {"time_to_first_token_ms": 30},
                    ]
                },
            }
            for rate, throughput in [(0.25, 100), (0.75, 120)]
        ],
    }
    _write(root / "native/benchmarks.json", fixture)
    write_manifest(
        root,
        BundleManifest(
            producer="external",
            tool="guidellm",
            model="demo",
            evidence={"benchmark": "native"},
            version_label=root.name,
            **topology,
        ),
    )
    return root


def _data_on(figure, axis_title):
    return [
        trace
        for trace in figure.data
        if figure.layout["yaxis" + (trace.yaxis or "y")[1:]].title.text == axis_title
    ]


def test_guidellm_native_comparison_preserves_fractional_load_and_rich_panels(
    tmp_path, charts
):
    a = _native_guide(tmp_path / "stable", 1, gpu_count=4)
    b = _native_guide(tmp_path / "candidate", 2, gpu_count=4)
    unknown = _native_guide(tmp_path / "unknown", 1)
    output = report_compare(
        (a, b, unknown), tmp_path / "comparison.html", baseline="candidate"
    )
    rich = next(
        fig for fig in charts.values() if any(trace.type == "box" for trace in fig.data)
    )
    annotation_text = [a.text for a in rich.layout.annotations]
    assert any("TTFT Spread" in text for text in annotation_text)
    assert any("Throughput Efficiency by GPU" in text for text in annotation_text)
    assert any("Completion" in text for text in annotation_text)
    latency_spread = _data_on(rich, "P99/P50 Ratio")
    assert len(latency_spread) == 3 and list(latency_spread[0].y) == [1.5, 1.5]
    boxes = [trace for trace in rich.data if trace.type == "box"]
    assert len(boxes) == 3
    assert list(boxes[0].x) == ["0.25", "0.25", "0.75", "0.75"]
    assert list(boxes[0].y) == [10, 30, 10, 30]
    completed = _data_on(rich, "Request share (%)")
    assert len(completed) == 9
    assert [*completed[0].y] == [80, 80]
    assert [*completed[1].y] == [20, 20]
    assert [*completed[2].y] == [0, 0]
    efficiency = [trace for trace in rich.data if trace.yaxis == "y2"]
    assert len(efficiency) == 2
    for trace in efficiency:
        assert list(trace.y) == ([50, 60] if "candidate" in trace.name else [25, 30])
    detail = charts["throughput/throughput_output_tokens_per_sec"]
    assert detail.layout.xaxis.title.text == "Target request rate (requests/s)"
    assert all(list(trace.x) == [0.25, 0.75] for trace in detail.data)
    page = output.read_text()
    assert "Raw Comparison Table" in page and "baseline version candidate" in page
    assert "Δ -50.0%" in page and "Δ nan%" not in page


@pytest.mark.parametrize("tool", ["aiperf", "agentx"])
def test_aiperf_native_panels_session_deltas_and_selected_telemetry(
    tmp_path, charts, monkeypatch, tool
):
    from benchflow.reporting import html

    bundles = []
    for name, value in (("current", 15), ("previous", 10)):
        root = tmp_path / name
        _write(
            root / "native/profile_export_aiperf.json",
            {
                "request_count": 4,
                "error_request_count": 0,
                "request_throughput": {"avg": value},
                "time_to_first_token": {"p50": value, "p95": value + 3},
                "input_sequence_length": {"avg": 64, "p95": 68},
                "output_sequence_length": {"avg": 16},
                "prefill_throughput_per_user": {"avg": 23},
                "output_token_throughput_per_user": {"avg": 13},
            },
        )
        log = root / "archived-logs/aiperf.log"
        log.parent.mkdir()
        log.write_text(
            "Phase profiling sending complete test sessions: sent=4, completed=1\n"
            "Phase profiling complete test sessions: completed=2, cancelled=2\n"
            "BranchOrchestrator stats: test spawned=6 completed=4 errored=2\n"
        )
        _write(
            root / "collected/raw/hit_ratio.json",
            [
                {"timestamp": t, "value": v, "series": "worker"}
                for t, v in ((1000, 0.5), (1060, 0.75))
            ],
        )
        write_manifest(
            root,
            BundleManifest(
                producer="external",
                tool=tool,
                evidence={
                    "benchmark": "native",
                    "metrics": "collected",
                    "logs": "archived-logs",
                },
            ),
        )
        bundles.append(root)
    panels = []
    original = html.render_metric_panel

    def capture(panel, index):
        panels.append(panel)
        return original(panel, index)

    monkeypatch.setattr(html, "render_metric_panel", capture)
    output = report_compare(
        tuple(bundles),
        tmp_path / "comparison.html",
        baseline="previous",
        profile={
            "metrics": [
                {
                    "metric": "hit_ratio",
                    "title": "Cache hit ratio",
                    "yaxis": "Percent",
                    "reference_lines": [{"y": 60, "label": "Target"}],
                }
            ]
        },
    )
    requests = charts["Request level metrics"]
    annotations = [a.text for a in requests.layout.annotations]
    assert "TTFT P50" in annotations and "Input Sequence Length Avg" in annotations
    assert [list(t.y) for t in _data_on(requests, "ms")[:2]] == [[15], [10]]
    assert [list(t.y) for t in _data_on(requests, "tokens/s/user")] == [
        [23],
        [23],
        [13],
        [13],
    ]
    sessions = charts["Session level metrics"]
    assert [list(t.y) for t in _data_on(sessions, "%")] == [[50], [50]]
    assert [list(t.y) for t in _data_on(sessions, "branches")] == [
        [6],
        [6],
        [4],
        [4],
        [2],
        [2],
    ]
    page = output.read_text()
    assert "Baseline comparison · previous" in page and "Δ +50.00%" in page
    assert "Trace Data Profile" in page and "AIPerf Session Profile" in page
    assert "Cache hit ratio" in page and "Target" in page
    assert len(panels) == 1
    assert len(panels[0].traces) == 2 and panels[0].yaxis_title == "Percent"
    assert all(trace.x == [0, 1] and trace.y == [50, 75] for trace in panels[0].traces)


@pytest.mark.parametrize("tool", ["guidellm", "aiperf", "agentx", "inference-perf"])
def test_history_only_single_run_loads_declared_metadata(tmp_path, charts, tool):
    from benchflow.reporting.run import report_run

    key = "latency/request_latency_p95_ms"
    _write(
        tmp_path / "restored/evidence/mlflow-metrics.json",
        [{"key": key, "value": 20.5, "step": 3, "timestamp": 12345}],
    )
    write_manifest(
        tmp_path,
        BundleManifest(
            producer="external", tool=tool, evidence={"metadata": "restored/evidence"}
        ),
    )
    html = report_run(tmp_path, tmp_path / "history.html").read_text()
    chart = charts[key]
    assert list(chart.data[0].x) == [3] and list(chart.data[0].customdata) == [12345]
    assert (
        list(chart.data[0].y) == [20.5]
        and chart.layout.yaxis.title.text == "Milliseconds"
    )
    assert "No benchmark measurements" not in html


def test_forge_parent_and_relocated_benchmark_use_recorded_version_labels(
    tmp_path, charts
):
    parent = tmp_path / "collection"
    a = _forge(parent / "work-a", "short")
    b = _forge(parent / "work-b", "short")
    for root, label in ((a, "published-A"), (b, "published-B")):
        stage = root / "captured"
        stage.mkdir()
        (root / "01__test").rename(stage / "01__test")
        write_manifest(
            root,
            BundleManifest(
                producer="external",
                tool="forge",
                evidence={"benchmark": "captured"},
                version_label=label,
                tags={"benchflow_tag": "rc2"},
            ),
        )
    output = report_compare((parent,), tmp_path / "named.html", baseline="published-B")
    html = output.read_text()
    assert "published-A" in html and "published-B" in html
    assert "baseline version published-B-standalone-rc2" in html and "TP=—" in html
    raw = tmp_path / "raw"
    _forge(raw / "release-a", "short")
    _forge(raw / "release-b", "short")
    html = report_compare(
        (raw,),
        tmp_path / "parent.html",
        forge_workload="short",
        baseline=str(raw / "release-b"),
    ).read_text()
    assert "release-a" in html and "baseline version release-b-standalone" in html


def test_repeated_forge_deployments_retain_separate_test_identities(tmp_path, charts):
    import shutil

    root = _forge(tmp_path / "release", "short")
    test = root / "01__test/001__llmd__baseline"
    shutil.copytree(test, test.with_name("002__llmd__repeat"))
    output = report_compare(
        (root,),
        tmp_path / "comparison.html",
        baseline="release-standalone (002__llmd__repeat)",
    )
    page = output.read_text()
    assert "release-standalone (001__llmd__baseline)" in page
    assert "baseline version release-standalone (002__llmd__repeat)" in page


def test_partial_history_fallback_and_incompatible_axes(tmp_path, charts):
    from benchflow.reporting.run import report_run

    native = _native_guide(tmp_path / "native", 1)
    partial = _archived(
        tmp_path / "failed",
        "guidellm",
        [("throughput/throughput_output_tokens_per_sec", 2, 3.5, 2222)],
    )
    payload = _write(partial / "raw/benchmarks.json", {"benchmarks": []})
    write_manifest(
        partial,
        BundleManifest(
            producer="external",
            tool="guidellm",
            model="demo",
            outcome="failed",
            evidence={"benchmark": "raw", "metadata": "metadata"},
        ),
    )
    assert "3.5" in report_run(partial, tmp_path / "empty-native.html").read_text()
    assert list(
        charts["throughput/throughput_output_tokens_per_sec"].data[0].customdata
    ) == [2222]
    payload.write_text("{", encoding="utf-8")
    page = report_compare((native, partial), tmp_path / "combined.html").read_text()
    assert "Raw Comparison Table" in page
    assert list(
        charts["throughput/throughput_output_tokens_per_sec · Recorded metric step"]
        .data[0]
        .customdata
    ) == [2222]
    other = _native_guide(tmp_path / "concurrent", 1)
    artifact = other / "native/benchmarks.json"
    data = json.loads(artifact.read_text())
    for i, point in enumerate(data["benchmarks"], 1):
        point["scheduler"]["strategy"] = {"streams": i, "type_": "concurrent"}
    _write(artifact, data)
    with pytest.raises(ValidationError, match="request rate and concurrency"):
        report_compare((native, other), tmp_path / "mixed.html")


def test_interrupted_aiperf_comparison_uses_individual_requests(tmp_path, charts):
    runs = []
    for name in ("before", "after"):
        root = tmp_path / name
        path = _write(
            root / "native/profile_export.jsonl",
            {"metrics": {"request_latency": {"value": 24.5}}},
        )
        with path.open("a", encoding="utf-8") as file:
            file.write("\n{")
        write_manifest(
            root,
            BundleManifest(
                producer="external",
                tool="aiperf",
                outcome="failed",
                evidence={"benchmark": "native"},
            ),
        )
        runs.append(root)
    page = report_compare(tuple(runs), tmp_path / "partial.html").read_text()
    chart = charts["Request latency distribution"]
    assert [(trace.name, list(trace.y)) for trace in chart.data] == [
        ("before", [24.5]),
        ("after", [24.5]),
    ]
    assert (
        chart.layout.yaxis.title.text == "Milliseconds"
        and "before outcome failed" in page
    )


def test_baseline_accepts_input_paths_even_when_directory_names_repeat(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    a = _archived(
        tmp_path / "local" / "run",
        "guidellm",
        [("request_count", 0, 10, 120)],
        version_label="local version",
    )
    b = _archived(
        tmp_path / "download" / "run",
        "guidellm",
        [("request_count", 0, 20, 240)],
        version_label="published version",
    )
    for selector, label in (
        (str(b), "published version"),
        ("local/run", "local version"),
    ):
        report = report_compare((a, b), tmp_path / "report.html", baseline=selector)
        assert f"Baseline {label}" in report.read_text()
    with pytest.raises(ValidationError, match="Choose one baseline"):
        report_compare((a, b), tmp_path / "report.html", baseline="run")


def test_historical_dashboard_csv_adds_filtered_rps_baseline_to_cli(tmp_path, charts):
    from click.testing import CliRunner
    from benchflow.cli import cli

    native = _native_guide(tmp_path / "current", 1, gpu_count=4)
    baseline = tmp_path / "historical.csv"
    baseline.write_text(
        "model,version,load axis,intended concurrency,output_tok/sec,gpu_count\n"
        "demo,archived,RPS,0.25,50,4\ndemo,archived,RPS,0.75,60,4\n"
        "different,wrong-workload,RPS,0.25,9999,4\n"
    )
    other = tmp_path / "previous.csv"
    other.write_text(
        "model,version,load axis,intended concurrency,output_tok/sec,gpu_count\n"
        "demo,previous,RPS,0.25,75,4\n"
    )
    output = tmp_path / "combined.html"
    result = CliRunner().invoke(
        cli,
        [
            "report",
            "compare",
            str(native),
            "--additional-csv",
            str(baseline),
            "--additional-csv",
            str(other),
            "--baseline",
            "archived",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    page = output.read_text()
    assert (
        "baseline version archived" in page
        and "Δ +100.0%" in page
        and "wrong-workload" not in page
    )
    rich = next(
        fig for fig in charts.values() if any(trace.type == "box" for trace in fig.data)
    )
    traces = {
        trace.name.split(" | ")[1]: trace
        for trace in rich.data
        if trace.yaxis == "y" and trace.name != "Total throughput"
    }
    assert set(traces) == {"archived", "previous", "current"}
    assert list(traces["archived"].x) == [0.25, 0.75] and list(
        traces["archived"].y
    ) == [50, 60]
    with pytest.raises(ValidationError, match="Choose one baseline"):
        report_compare((native,), output, additional_csv=(baseline,), baseline="absent")


def test_historical_forge_csv_scopes_workload_and_retains_concurrency_units(
    tmp_path, charts
):
    raw = _forge(tmp_path / "release", "short")
    csv = tmp_path / "dashboard.csv"
    csv.write_text(
        "model,version,intended concurrency,prompt toks,output toks,output_tok/sec,accelerator\n"
        "example,previous,2,40,8,15,H100\nexample,other-shape,2,400,80,900,H100\n"
    )
    output = report_compare(
        (raw,), tmp_path / "forge.html", additional_csv=(csv,), baseline="previous"
    )
    page = output.read_text()
    assert (
        "baseline version previous" in page
        and "other-shape" not in page
        and "Δ +33.3%" in page
    )
    csv.write_text(
        "model,version,intended concurrency,output_tok/sec\nexample,previous,2,70\n"
    )
    with pytest.raises(ValidationError, match="lacks columns"):
        report_compare((raw,), output, additional_csv=(csv,))
    a = _archived(tmp_path / "agent", "aiperf", [("request_count", 0, 10, 140)])
    with pytest.raises(ValidationError, match="only to GuideLLM and Forge"):
        report_compare((a,), output, additional_csv=(csv,))


def test_ordinal_comparison_keeps_valid_per_gpu_rates_and_archived_indices(
    tmp_path, charts
):
    root = _native_guide(tmp_path / "indices", 1, gpu_count=4, outcome="failed")
    path = root / "native/benchmarks.json"
    data = json.loads(path.read_text())
    for point in data["benchmarks"]:
        del point["scheduler"]
    data["benchmarks"].insert(1, None)
    _write(path, data)
    other = _native_guide(tmp_path / "replicate", 1, gpu_count=4, outcome="failed")
    _write(other / "native/benchmarks.json", data)
    page = report_compare((root, other), tmp_path / "ordinal.html").read_text()
    assert "Baseline deltas require recorded physical loads" in page
    assert "Δ +0.0%" not in page
    rich = next(
        fig for fig in charts.values() if any(trace.type == "box" for trace in fig.data)
    )
    assert list(_data_on(rich, "Token throughput (tok/s)")[0].x) == [0, 2]
    annotations = [a.text for a in rich.layout.annotations]
    assert not any("Throughput Efficiency by GPU" in text for text in annotations)
    assert any(
        "Token Throughput per GPU vs End-to-End Latency" in text for text in annotations
    )
    assert list(charts["throughput/throughput_output_tokens_per_sec"].data[0].x) == [
        0,
        2,
    ]


def test_profile_and_dashboard_share_the_recorded_clock_for_each_bundle(
    tmp_path, monkeypatch
):
    from datetime import datetime, timezone
    from benchflow.reporting import html, metrics

    roots = []
    for i, source in enumerate(("archive", "manifest")):
        start = 1000.25 + 600 * i
        stamp = datetime.fromtimestamp(start, timezone.utc).isoformat()
        end = datetime.fromtimestamp(start + 180, timezone.utc).isoformat()
        root = tmp_path / source
        archive = root / "custom/telemetry"
        _write(archive / "metrics_summary.json", {})
        if source == "archive":
            _write(archive / "archive_index.json", {"benchmark_start_time": stamp})
        for name, offsets in (("early", [-60, 0.5]), ("late", [30, 60])):
            _write(
                archive / f"raw/{name}.json",
                [{"timestamp": start + t, "value": t} for t in offsets],
            )
        write_manifest(
            root,
            BundleManifest(
                producer="external",
                tool="guidellm",
                evidence={"metrics": "custom/telemetry"},
                measurement_window={"start": stamp, "end": end}
                if source == "manifest"
                else {},
            ),
        )
        roots.append(root)
    profile = {
        "metrics": [{"metric": name, "title": name} for name in ("early", "late")]
    }
    panels = []
    monkeypatch.setattr(
        html, "render_metric_panel", lambda panel, _: panels.append(panel) or ""
    )
    metrics.report_metrics(tuple(roots), tmp_path / "profile.html", profile=profile)
    dashboard = []
    render = metrics._build_timeseries_figure

    def capture(panel, *, run_data):
        figure = render(panel, run_data=run_data)
        dashboard.append(figure)
        return figure

    monkeypatch.setattr(metrics, "_build_timeseries_figure", capture)
    metrics.report_metrics(tuple(roots), tmp_path / "dashboard.html")
    assert len(panels) == len(dashboard) == 2
    for panel, figure, offsets in zip(
        panels, dashboard, [[-1, 0.5 / 60], [0.5, 1]], strict=True
    ):
        assert len(panel.traces) == len(figure.data) == 2
        for trace in [*panel.traces, *figure.data]:
            assert list(trace.x) == pytest.approx(offsets)


def test_profile_without_recorded_start_uses_one_origin_for_staggered_metrics(tmp_path):
    from benchflow.reporting.metric_profiles import (
        build_metric_panels,
        parse_report_metrics_spec,
    )

    spec = parse_report_metrics_spec(
        {"metrics": [{"metric": "early"}, {"metric": "late"}]}
    )
    _write(tmp_path / "raw/early.json", [{"timestamp": 60.5, "value": 1}])
    _write(tmp_path / "raw/late.json", [{"timestamp": 120.5, "value": 2}])
    early, late = build_metric_panels(spec, [("test", tmp_path, None)])
    assert early.traces[0].x == [0] and late.traces[0].x == [1]
