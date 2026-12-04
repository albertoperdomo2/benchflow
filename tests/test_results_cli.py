import json
import re
from pathlib import Path

from click.testing import CliRunner

from benchflow.cli import cli, main


def _bflow(*args):
    result = CliRunner().invoke(cli, [str(arg) for arg in args], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.stdout.strip()


def _series(path: Path):
    html = path.read_text()
    return [
        json.JSONDecoder().raw_decode(html[match.end() :])[0]
        for match in re.finditer(r'Plotly\.newPlot\(\s*"[^"]+"\s*,\s*', html)
    ]


def test_local_cli_round_trip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "absent"))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.delenv("MLFLOW_WORKSPACE", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/tracking.db")
    raw = tmp_path / "benchmarks.json"
    raw.write_text(
        json.dumps(
            {
                "benchmarks": [
                    {
                        "config": {"strategy": {"type_": "poisson", "rate": 4}},
                        "metrics": {
                            "requests_per_second": {"total": {"mean": 3.5}},
                            "output_tokens_per_second": {"total": {"mean": 8000}},
                        },
                    }
                ],
            }
        )
    )
    bundle = tmp_path / "original"
    _bflow("bundle", "init", raw, "--tool", "guidellm", "--model", "demo", "-o", bundle)
    assert json.loads(_bflow("bundle", "validate", bundle))["model"] == "demo"
    _bflow("report", "run", bundle)
    original = bundle / "reports" / "run.html"
    plots = _series(original)
    assert plots
    assert main(["report", "run", str(bundle), "-o", str(bundle / "bundle.json")]) == 1
    assert json.loads((bundle / "bundle.json").read_text())["model"] == "demo"

    run_id = _bflow("mlflow", "publish", bundle, "--experiment", "offline")
    assert re.fullmatch(r"[a-f0-9]{32}", run_id)
    assert _bflow("mlflow", "publish", bundle, "--experiment", "offline") == run_id
    restored = tmp_path / "restored"
    restored.mkdir()
    _bflow("mlflow", "download", run_id, "-o", restored)
    assert (restored / "benchmark" / raw.name).read_bytes() == raw.read_bytes()
    assert (restored / "reports" / "run.html").read_bytes() == original.read_bytes()
    _bflow("report", "run", restored, "-o", tmp_path / "regenerated.html")
    assert _series(tmp_path / "regenerated.html") == plots
    _bflow("report", "compare", bundle, restored, "-o", tmp_path / "compare.html")
    assert any(len(figure) == 2 for figure in _series(tmp_path / "compare.html"))


def test_metrics_command_plots_samples_from_a_local_archive(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    metrics = tmp_path / "metrics"
    (metrics / "raw").mkdir(parents=True)
    query = '{__name__=~"(vllm|kserve_vllm):prompt_tokens_total", namespace="work", pod=~".*demo.*"}'
    (metrics / "metrics_summary.json").write_text(
        json.dumps({"queries": {"prompt_tokens": {"query": query}}})
    )
    (metrics / "archive_index.json").write_text(
        json.dumps({"namespace": "work", "release_name": "demo"})
    )
    times = ["2026-01-01T00:00:00Z", "2026-01-01T00:00:15Z"]
    (metrics / "raw" / "prompt_tokens.json").write_text(
        json.dumps(
            [
                {
                    "series": "demo-0",
                    "labels": {"pod": "demo-0"},
                    "time": t,
                    "timestamp": ts,
                    "value": v,
                }
                for t, ts, v in zip(times, [1767225600, 1767225615], [0, 123])
            ]
        )
    )
    output = tmp_path / "metrics.html"
    _bflow("report", "metrics", tmp_path, "-o", output)
    traces = [
        trace
        for figure in _series(output)
        for trace in figure
        if trace.get("name") == "demo-0"
    ]
    assert any(trace["x"] == times and trace["y"] == [0, 123] for trace in traces)
