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
