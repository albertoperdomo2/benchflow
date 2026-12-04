from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from mlflow import MlflowClient

from benchflow.benchmarks.metrics import read_metric_history
from benchflow.bundle import load_bundle
from benchflow.contracts import ValidationError
from benchflow.mlflow import download_bundle, publish_bundle
from benchflow.mlflow import exchange
from benchflow.mlflow.artifacts import _run_artifact_sizes
from benchflow.reporting import report_run


@pytest.fixture
def store(tmp_path, monkeypatch):
    # MLflow's SQLite backend uses a working-directory-relative default artifact
    # location. Isolate that too, even if the user's shell points at a real server.
    monkeypatch.chdir(tmp_path)
    for name in (
        "MLFLOW_WORKSPACE",
        "MLFLOW_WORKSPACE_STORE_URI",
        "MLFLOW_TRACKING_URI",
    ):
        monkeypatch.delenv(name, raising=False)
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    client = MlflowClient(tracking_uri=uri)
    exp = client.create_experiment(
        "test", artifact_location=(tmp_path / "objects").as_uri()
    )
    return uri, client, exp


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "source"
    bench = root / "benchmark"
    bench.mkdir(parents=True)
    (bench / "benchmark_output.json").write_text(
        json.dumps(
            {
                "benchmarks": [
                    {
                        "config": {"strategy": {"streams": [value]}},
                        "metrics": {
                            "output_tokens_per_second": {"total": {"mean": 20 * value}}
                        },
                    }
                    for value in (1, 4)
                ]
            }
        )
    )
    (root / "bundle.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "producer": "external",
                "tool": "guidellm",
                "evidence": {"benchmark": "benchmark"},
                "model": "demo",
                "outcome": "failed",
                "params": {"precision": "bf16"},
                "tags": {"owner": "example"},
                "measurement_window": {
                    "start": "2025-01-02T03:04:05Z",
                    "end": "2025-01-02T03:04:15Z",
                },
                "grafana": {
                    "base_url": "https://grafana.example",
                    "namespace": "testing",
                    "release": "demo",
                },
            }
        )
    )
    (bench / "server.log").write_text("benchmark console")
    (root / "logs").mkdir()
    (root / "logs" / "server.log").write_text("cluster console")
    (root / "reports").mkdir()
    (root / "reports" / "run.html").write_text("report")
    return root


def test_publish_download_preserves_layout_metrics_and_outcome(store, bundle, tmp_path):
    uri, client, exp = store
    run_id = publish_bundle(bundle, tracking_uri=uri, experiment="test")
    run = client.get_run(run_id)
    assert run.info.status == "FAILED"
    assert run.info.end_time - run.info.start_time == 10000
    assert run.data.params["precision"] == "bf16"
    assert run.data.tags["owner"] == "example"
    assert "var-namespace=testing" in run.data.tags["grafana_url"]
    assert (
        run.data.tags["benchflow.publication_id"]
        == json.loads((bundle / "publish.json").read_text())["publication_id"]
    )
    key = "throughput/throughput_output_tokens_per_sec"
    assert [(r.step, r.value) for r in client.get_metric_history(run_id, key)] == [
        (1, 20),
        (4, 80),
    ]
    sizes = _run_artifact_sizes(client, run_id)
    assert "results/benchmark_output.json" in sizes and "publish.json" not in sizes

    with patch.object(
        exchange,
        "create_mlflow_client",
        side_effect=AssertionError("unexpected MLflow call"),
    ):
        assert publish_bundle(bundle, tracking_uri=uri, experiment="test") == run_id
    assert len(client.search_runs([exp])) == 1
    dest = tmp_path / "download"
    dest.mkdir()
    assert download_bundle(run_id, dest, tracking_uri=uri) == dest
    for name in (
        "benchmark/benchmark_output.json",
        "benchmark/server.log",
        "logs/server.log",
        "reports/run.html",
    ):
        assert (dest / name).read_bytes() == (bundle / name).read_bytes()
    restored = load_bundle(dest)
    assert restored.outcome == "failed"
    assert restored.params["precision"] == "bf16"
    points = [r for r in read_metric_history(dest, restored) if r.key == key]
    assert [(r.step, r.value, r.timestamp) for r in points] == [
        (1, 20, run.info.end_time),
        (4, 80, run.info.end_time),
    ]
    with pytest.raises(ValidationError, match="another MLflow"):
        publish_bundle(bundle, tracking_uri=uri, experiment="different")
    with pytest.raises(ValidationError, match="new or empty"):
        download_bundle(run_id, dest, tracking_uri=uri)


def test_lost_create_response_reuses_durable_id(store, bundle, monkeypatch):
    uri, client, exp = store
    create_run = client.create_run
    monkeypatch.setattr(exchange, "create_mlflow_client", lambda *_: client)

    def lose_response(*args, **kwargs):
        assert (
            json.loads((bundle / "publish.json").read_text())["publication_id"]
            == kwargs["tags"][exchange.PUBLICATION_TAG]
        )
        create_run(*args, **kwargs)
        raise ConnectionError("lost create response")

    with patch.object(client, "create_run", side_effect=lose_response):
        with pytest.raises(ConnectionError, match="lost create"):
            publish_bundle(bundle, tracking_uri=uri, experiment="test")
    assert "run_id" not in json.loads((bundle / "publish.json").read_text())
    run_id = publish_bundle(bundle, tracking_uri=uri, experiment="test")
    assert [r.info.run_id for r in client.search_runs([exp])] == [run_id]


def test_retry_resumes_files_and_ambiguous_metric_batch(store, bundle, monkeypatch):
    uri, client, exp = store
    monkeypatch.setattr(exchange, "create_mlflow_client", lambda *_: client)
    upload = client.log_artifact
    uploaded = []

    def fail_upload(rid, local, artifact_path=None):
        if uploaded:
            raise RuntimeError("interrupted upload")
        upload(rid, local, artifact_path)
        uploaded.append((artifact_path, Path(local).name))

    with patch.object(client, "log_artifact", side_effect=fail_upload):
        with pytest.raises(RuntimeError, match="interrupted upload"):
            publish_bundle(bundle, tracking_uri=uri, experiment="test")
    first = uploaded[0]

    def count_upload(rid, local, artifact_path=None):
        assert (artifact_path, Path(local).name) != first
        upload(rid, local, artifact_path)

    batch = client.log_batch

    def lose_metric_response(*args, **kwargs):
        batch(*args, **kwargs)
        raise RuntimeError("lost metric response")

    with (
        patch.object(client, "log_artifact", side_effect=count_upload),
        patch.object(client, "log_batch", side_effect=lose_metric_response),
    ):
        with pytest.raises(RuntimeError, match="lost metric"):
            publish_bundle(bundle, tracking_uri=uri, experiment="test")
    run_id = publish_bundle(bundle, tracking_uri=uri, experiment="test")
    assert len(client.search_runs([exp])) == 1
    for key in client.get_run(run_id).data.metrics:
        assert len(client.get_metric_history(run_id, key)) == 2


def test_historical_tree_and_metric_history(store, bundle, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "mlflow.tracking._tracking_service.client.GET_METRIC_HISTORY_MAX_RESULTS", 1
    )
    uri, client, exp = store
    rid = client.create_run(exp, tags={"benchmark_tool": "guidellm"}).info.run_id
    client.log_artifact(
        rid,
        str(bundle / "benchmark" / "benchmark_output.json"),
        artifact_path="results",
    )
    client.log_artifact(
        rid, str(bundle / "benchmark" / "server.log"), artifact_path="logs"
    )
    client.log_artifact(
        rid, str(bundle / "reports" / "run.html"), artifact_path="reports"
    )
    client.log_metric(rid, "custom", 2.5, timestamp=1100, step=1)
    client.log_metric(rid, "custom", 7, timestamp=2100, step=2)
    client.log_param(rid, "model", "historical-model")
    client.set_terminated(rid, status="KILLED")
    root = download_bundle(rid, tmp_path / "old", tracking_uri=uri)
    assert (root / "benchmark" / "server.log").exists()
    assert (root / "reports" / "run.html").exists()
    manifest = load_bundle(root)
    assert manifest.tool == "guidellm" and manifest.model == "historical-model"
    assert manifest.outcome == "cancelled"
    report = report_run(root, tmp_path / "historical.html")
    assert "Delivered Token Throughput" in report.read_text()
    rid2 = publish_bundle(root, tracking_uri=uri, experiment="test")
    assert rid2 != rid and client.get_run(rid2).info.status == "KILLED"
    assert set(client.get_run(rid2).data.metrics) == {"custom"}
    assert [
        (x.timestamp, x.value, x.step)
        for x in client.get_metric_history(rid2, "custom")
    ] == [(1100, 2.5, 1), (2100, 7, 2)]


def test_unsafe_bundle_and_artifact_paths_are_rejected(
    store, bundle, tmp_path, monkeypatch
):
    uri, client, exp = store
    outside = tmp_path / "private.txt"
    outside.write_text("outside")
    (bundle / "benchmark" / "link").symlink_to(outside)
    with pytest.raises(ValidationError, match="symlink"):
        publish_bundle(bundle, tracking_uri=uri, experiment="test")
    assert not client.search_runs([exp])
    rid = client.create_run(exp).info.run_id

    class InvalidEntry:
        path = "../outside"
        is_dir = True

    monkeypatch.setattr(exchange, "create_mlflow_client", lambda *_: client)
    monkeypatch.setattr(client, "list_artifacts", lambda *_: [InvalidEntry()])
    output = tmp_path / "download"
    with pytest.raises(ValidationError, match="Invalid MLflow artifact"):
        download_bundle(rid, output, tracking_uri=uri)
    assert not output.exists()


def test_concurrent_publications_share_identity(store, bundle):
    from concurrent.futures import ThreadPoolExecutor

    uri, client, exp = store
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(publish_bundle, bundle, tracking_uri=uri, experiment="test")
            for _ in range(2)
        ]
        run_ids = {future.result(timeout=30) for future in futures}
    assert run_ids == {run.info.run_id for run in client.search_runs([exp])}
    assert len(run_ids) == 1


def test_partial_results_remain_available_and_empty_evidence_round_trips(
    store, bundle, tmp_path
):
    uri, client, _ = store
    broken = bundle / "benchmark" / "benchmark_output.json"
    broken.write_bytes(b'{"benchmarks": [')
    (bundle / "metrics").mkdir()
    rid = publish_bundle(bundle, tracking_uri=uri, experiment="test")
    assert client.get_run(rid).info.status == "FAILED"
    recovered = download_bundle(rid, tmp_path / "incomplete", tracking_uri=uri)
    assert (recovered / "benchmark" / broken.name).read_bytes() == broken.read_bytes()
    assert load_bundle(recovered).evidence["metrics"] == "metrics"
    assert (recovered / "metrics").is_dir()


def test_aiperf_metric_series_and_destinations(store, tmp_path):
    uri, client, _ = store
    root = tmp_path / "source"
    benchmark = root / "benchmark"
    benchmark.mkdir(parents=True)
    (root / "bundle.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "producer": "external",
                "tool": "agentx",
                "evidence": {"benchmark": "benchmark"},
            }
        )
    )
    (benchmark / "profile_export_aiperf.json").write_text(
        json.dumps(
            {
                "request_count": 8,
                "time_to_first_token": {"avg": 12, "p95": 17},
            }
        )
    )
    rid = publish_bundle(root, tracking_uri=uri, experiment="test")
    assert client.get_run(rid).data.metrics["ttft/time_to_first_token_p95_ms"] == 17
    assert "benchmark/profile_export_aiperf.json" in _run_artifact_sizes(client, rid)
    recovered = download_bundle(rid, tmp_path / "recover", tracking_uri=uri)
    assert load_bundle(recovered).tool == "agentx"


def test_unknown_request_or_token_counters_remain_absent(tmp_path):
    from benchflow.contracts import BundleManifest

    bench = tmp_path / "benchmark"
    bench.mkdir()
    manifest = BundleManifest(
        producer="external", tool="guidellm", evidence={"benchmark": "benchmark"}
    )

    def metrics_with(counts, **token_counts):
        metrics = {
            key: {"total": {"total_sum": value}} for key, value in token_counts.items()
        }
        metrics["request_totals"] = counts
        raw = {"benchmarks": [{"metrics": metrics}]}
        (bench / "benchmarks.json").write_text(json.dumps(raw))
        return {row.key: row.value for row in read_metric_history(tmp_path, manifest)}

    partial = metrics_with({"total": 20}, prompt_token_count=32)
    assert partial["requests/total_requests"] == 20
    assert partial["throughput/total_input_tokens"] == 32
    assert "requests/error_rate" not in partial
    assert "throughput/total_tokens" not in partial
    observed = metrics_with(
        {"total": 20, "errored": 0}, prompt_token_count=0, output_token_count=0
    )
    assert observed["requests/error_rate"] == observed["throughput/total_tokens"] == 0
    complete = metrics_with(
        {"total": 20, "errored": 5}, prompt_token_count=32, output_token_count=12
    )
    assert complete["requests/error_rate"] == 0.25
    assert complete["throughput/total_tokens"] == 44


def test_download_running_status_cannot_be_published_as_finished(store, tmp_path):
    uri, client, exp = store
    rid = client.create_run(exp, tags={"benchmark_tool": "guidellm"}).info.run_id
    client.log_metric(rid, "observed", 4, timestamp=123, step=1)
    downloaded = download_bundle(rid, tmp_path / "live-snapshot", tracking_uri=uri)
    restored = load_bundle(downloaded)
    assert restored.outcome == "running"
    assert list(read_metric_history(downloaded, restored))[0].value == 4
    with pytest.raises(ValidationError, match="running"):
        publish_bundle(downloaded, tracking_uri=uri, experiment="test")


def test_unclassified_historical_runs_keep_evidence_and_status(store, tmp_path):
    uri, client, exp = store
    for name in ("notes-only", "attachments-only", "tags-only"):
        rid = client.create_run(exp, tags={"purpose": name}).info.run_id
        if name != "tags-only":
            log = tmp_path / "events.log"
            log.write_text("stopped by operator")
            directory = "logs/model" if name == "notes-only" else "attachments"
            client.log_artifact(rid, str(log), artifact_path=directory)
        client.set_terminated(rid, status="KILLED")
        destination = download_bundle(rid, tmp_path / name, tracking_uri=uri)
        manifest = load_bundle(destination)
        assert manifest.tool == "unknown" and manifest.outcome == "cancelled"
        assert manifest.tags["purpose"] == name
        if name != "tags-only":
            assert (
                destination / directory / "events.log"
            ).read_text() == "stopped by operator"
            assert directory.split("/")[0] in manifest.evidence


def test_prewarmup_keeps_historical_paths_and_downloads_once(store, bundle, tmp_path):
    uri, client, _ = store
    for name in ("pre_warmup_output.json", "pre_warmup_output_console.log"):
        (bundle / "benchmark" / name).write_text("{}")
    run_id = publish_bundle(bundle, tracking_uri=uri, experiment="test")
    paths = _run_artifact_sizes(client, run_id)
    assert {
        "warmup/pre_warmup_output.json",
        "warmup/pre_warmup_output_console.log",
        "results/pre_warmup_output.json",
        "logs/pre_warmup_output_console.log",
    } <= set(paths)
    out = download_bundle(run_id, tmp_path / "out", tracking_uri=uri)
    assert not (out / "warmup").exists()
    assert (out / "benchmark/pre_warmup_output.json").read_text() == "{}"
