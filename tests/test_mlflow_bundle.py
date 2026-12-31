from __future__ import annotations

import json
from dataclasses import replace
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
    rid = client.create_run(
        exp, tags={"benchmark_tool": "guidellm"}, start_time=1000
    ).info.run_id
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
    client.set_terminated(rid, status="KILLED", end_time=3000)
    root = download_bundle(rid, tmp_path / "old", tracking_uri=uri)
    assert (root / "benchmark" / "server.log").exists()
    assert (root / "reports" / "run.html").exists()
    manifest = load_bundle(root)
    assert manifest.tool == "guidellm" and manifest.model == "historical-model"
    assert manifest.outcome == "cancelled"
    assert manifest.measurement_window == {}
    assert manifest.mlflow_lifecycle == {"start_time_ms": 1000, "end_time_ms": 3000}
    report = report_run(root, tmp_path / "historical.html")
    assert "Delivered Token Throughput" in report.read_text()
    rid2 = publish_bundle(root, tracking_uri=uri, experiment="test")
    republished = client.get_run(rid2)
    assert rid2 != rid and republished.info.status == "KILLED"
    assert (republished.info.start_time, republished.info.end_time) == (1000, 3000)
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


def test_old_snapshot_cannot_reverse_a_published_finalizer_status(store, bundle):
    uri, client, _ = store
    path = bundle / "bundle.json"
    original = json.loads(path.read_text())
    original.update(outcome="succeeded", steps={"finalize": "succeeded"})
    path.write_text(json.dumps(original))
    run_id = publish_bundle(bundle, tracking_uri=uri, experiment="test")
    receipt = (bundle / "publish.json").read_bytes()
    path.write_text(
        json.dumps({**original, "outcome": "failed", "error_summary": "TaskRun failed"})
    )
    with patch.object(
        exchange,
        "create_mlflow_client",
        side_effect=AssertionError("unexpected MLflow call"),
    ):
        with pytest.raises(ValidationError, match="finalized MLflow status FINISHED"):
            publish_bundle(bundle, tracking_uri=uri, experiment="test")
    assert (bundle / "publish.json").read_bytes() == receipt
    assert client.get_run(run_id).info.status == "FINISHED"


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


def test_a_refused_destination_does_not_claim_the_bundle(store, bundle, monkeypatch):
    uri, client, _ = store
    monkeypatch.setenv("MLFLOW_WORKSPACE", "team")
    with pytest.raises(ValidationError, match="requires an HTTP"):
        publish_bundle(bundle, tracking_uri=uri, experiment="test")
    assert not (bundle / "publish.json").exists()
    monkeypatch.delenv("MLFLOW_WORKSPACE")
    run_id = publish_bundle(bundle, tracking_uri=uri, experiment="test")
    assert client.get_run(run_id).info.status == "FAILED"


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


def test_collection_only_publication_has_no_benchmark_provenance(store, tmp_path):
    from benchflow.bundle.collection import collect_into_bundle

    uri, client, _ = store
    root = tmp_path / "pod-snapshot"

    def snapshot(staging, _window):
        (staging / "logs").mkdir()
        (staging / "logs/serving.log").write_text("ready")

    collect_into_bundle(
        root,
        "collect-artifacts",
        inputs={"selector": "app=serve"},
        evidence=("logs",),
        collect=snapshot,
    )
    run_id = publish_bundle(root, tracking_uri=uri, experiment="test")
    data = client.get_run(run_id).data
    assert data.tags["benchflow.bundle_kind"] == "collection"
    assert "benchmark_tool" not in data.params and "benchmark_tool" not in data.tags
    assert "benchflow.plan.deployment_profile" not in data.tags
    restored = download_bundle(run_id, tmp_path / "restored-snapshot", tracking_uri=uri)
    assert load_bundle(restored).tool == "unknown"
    assert (restored / "logs/serving.log").read_text() == "ready"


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


@pytest.mark.parametrize(
    ("tool", "summary", "payload"),
    [
        ("aiperf", "profile_export_aiperf.json", {"request_count": 4}),
        ("agentx", "profile_export_aiperf.json", {"request_count": 4}),
        (
            "inference-perf",
            "reports/summary_lifecycle_metrics.json",
            {"successes": {"count": 4}},
        ),
    ],
)
def test_historical_native_aliases_and_untracked_results(
    store, tmp_path, tool, summary, payload
):
    uri, client, exp = store
    original = client.create_run(exp, tags={"benchmark_tool": tool}).info.run_id
    files = {
        summary: (json.dumps(payload), "results"),
        "logs/console.log": ("reported errors", "logs"),
        "graphs/chart.html": ("chart", "reports"),
        "summary.csv": ("requests,4", "results"),
    }
    original_paths = set()
    for relative, (content, legacy_root) in files.items():
        for prefix in ("benchmark", legacy_root):
            name = f"{prefix}/{relative}"
            original_paths.add(name)
            client.log_text(original, content, artifact_file=name)
    client.set_terminated(original, status="FAILED")
    dest = download_bundle(original, tmp_path / "restored", tracking_uri=uri)
    assert not (dest / "logs").exists() and not (dest / "results").exists()
    assert not (dest / "reports").exists()
    for relative, (content, _) in files.items():
        assert (dest / "benchmark" / relative).read_text() == content
    published = publish_bundle(dest, tracking_uri=uri, experiment="test")
    assert original_paths.issubset(_run_artifact_sizes(client, published))
    assert client.get_run(published).data.metrics == {}
    downloaded = download_bundle(
        published, tmp_path / "restored-again", tracking_uri=uri
    )
    for relative, (content, _) in files.items():
        assert (downloaded / "benchmark" / relative).read_text() == content


def test_run_lifecycle_and_searchable_hardware_and_failure_reason(
    store, bundle, tmp_path
):
    uri, client, _ = store
    path = bundle / "bundle.json"
    data = json.loads(path.read_text())
    # The source run was opened before measurement and closed after cleanup.
    data.update(
        mlflow_lifecycle={"start_time_ms": 1000, "end_time_ms": 2_000_000_000_000},
        error_summary="benchmark failed during load",
        accelerator="H100",
    )
    path.write_text(json.dumps(data))
    rid = publish_bundle(bundle, tracking_uri=uri, experiment="test")
    run = client.get_run(rid)
    assert run.info.start_time == 1000 and run.info.end_time == 2_000_000_000_000
    assert run.data.params["accelerator"] == run.data.tags["accelerator"] == "H100"
    assert run.data.tags["benchflow.finalizer_reason"] == "benchmark failed during load"
    assert "from=1000&" not in run.data.tags["grafana_url"]
    recovered = load_bundle(download_bundle(rid, tmp_path / "old", tracking_uri=uri))
    assert recovered.measurement_window == data["measurement_window"]
    assert recovered.mlflow_lifecycle == data["mlflow_lifecycle"]


def test_distinct_historical_native_and_cluster_logs_both_survive(store, tmp_path):
    uri, client, exp = store
    original = client.create_run(exp, tags={"benchmark_tool": "aiperf"}).info.run_id
    client.log_text(original, "native", artifact_file="benchmark/console.log")
    client.log_text(original, "different", artifact_file="logs/console.log")
    client.set_terminated(original, status="FAILED")
    restored = download_bundle(original, tmp_path / "restore", tracking_uri=uri)
    assert (restored / "benchmark/console.log").read_text() == "native"
    assert (restored / "logs/console.log").read_text() == "different"
    rid = publish_bundle(restored, tracking_uri=uri, experiment="test")
    second = download_bundle(rid, tmp_path / "second", tracking_uri=uri)
    assert (second / "benchmark/console.log").read_text() == "native"
    assert (second / "logs/console.log").read_text() == "different"


def test_result_aliases_and_metric_archive_follow_logical_evidence_paths(
    store, tmp_path
):
    uri, client, _ = store
    src = tmp_path / "custom-layout"
    (src / "measurements").mkdir(parents=True)
    (src / "notes").mkdir()
    (src / "measurements/profile_export_aiperf.json").write_text('{"request_count":4}')
    (src / "bundle.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "producer": "external",
                "tool": "aiperf",
                "evidence": {"benchmark": "measurements", "metadata": "notes"},
            }
        )
    )
    rid = publish_bundle(src, tracking_uri=uri, experiment="test")
    paths = _run_artifact_sizes(client, rid)
    assert {
        "results/profile_export_aiperf.json",
        "benchmark/profile_export_aiperf.json",
    } <= paths.keys()
    dest = download_bundle(rid, tmp_path / "copied", tracking_uri=uri)
    assert not (dest / "benchmark").exists() and not (dest / "results").exists()
    assert (
        dest / "measurements/profile_export_aiperf.json"
    ).read_text() == '{"request_count":4}'
    assert (dest / "notes/mlflow-metrics.json").is_file()
    assert [sample.key for sample in read_metric_history(dest, load_bundle(dest))] == [
        "request_count"
    ]


def test_damaged_optional_metadata_cannot_prevent_historical_failure_recovery(
    store, tmp_path
):
    uri, client, exp = store
    rid = client.create_run(exp, tags={"benchmark_tool": "guidellm"}).info.run_id
    client.log_text(rid, "{", artifact_file="metadata.json")
    client.log_text(rid, "{}", artifact_file="metadata/run-plan.json")
    client.log_text(rid, "[", artifact_file="metrics/archive_index.json")
    client.log_text(rid, "process failed", artifact_file="logs/load.log")
    client.set_terminated(rid, status="FAILED")
    dest = download_bundle(rid, tmp_path / "restored", tracking_uri=uri)
    assert load_bundle(dest).outcome == "failed"
    assert (dest / "metadata.json").read_text() == "{"
    assert (dest / "metrics/archive_index.json").read_text() == "["
    assert (dest / "benchmark/load.log").read_text() == "process failed"
    copied = publish_bundle(dest, tracking_uri=uri, experiment="test")
    assert client.get_run(copied).info.status == "FAILED"


def test_native_sweep_uses_each_completed_loads_timestamp_and_keeps_good_points(
    store, bundle
):
    uri, client, _ = store
    file = bundle / "benchmark/benchmark_output.json"
    payload = json.loads(file.read_text())
    first, last = payload["benchmarks"]
    first["end_time"] = 1760000000.125
    last["end_time"] = 1760000020.5
    payload["benchmarks"] = [first, None, last]
    file.write_text(json.dumps(payload))
    rid = publish_bundle(bundle, tracking_uri=uri, experiment="test")
    points = client.get_metric_history(
        rid, "throughput/throughput_output_tokens_per_sec"
    )
    assert sorted((point.step, point.timestamp) for point in points) == [
        (1, 1760000000125),
        (4, 1760000020500),
    ]


def test_retry_of_earlier_publication_preserves_already_tracked_sweep_timestamps(
    store, bundle
):
    uri, client, _ = store
    output = bundle / "benchmark/benchmark_output.json"
    payload = json.loads(output.read_text())
    for index, benchmark in enumerate(payload["benchmarks"]):
        benchmark["end_time"] = 1760000000 + index
    output.write_text(json.dumps(payload))

    def previous_reader(*args, default_timestamp):
        return (
            replace(row, timestamp=default_timestamp)
            for row in read_metric_history(*args)
        )

    with patch.object(exchange, "read_metric_history", previous_reader):
        rid = publish_bundle(bundle, tracking_uri=uri, experiment="test")
    receipt = bundle / "publish.json"
    original = json.loads(receipt.read_text())
    original.pop("publication_version")
    receipt.write_text(json.dumps(original))

    assert publish_bundle(bundle, tracking_uri=uri, experiment="test") == rid
    (bundle / "reports/note.txt").write_text("revised report")
    assert publish_bundle(bundle, tracking_uri=uri, experiment="test") == rid
    history = client.get_metric_history(
        rid, "throughput/throughput_output_tokens_per_sec"
    )
    assert len(history) == 2
    assert {point.timestamp for point in history} == {client.get_run(rid).info.end_time}


@pytest.mark.parametrize(
    ("directory", "previous_path"),
    [
        ("native", "native/custom.json"),
        ("benchmark/tool", "results/tool/custom.json"),
    ],
)
def test_custom_guidellm_evidence_keeps_prior_publication_path(
    store, tmp_path, directory, previous_path
):
    uri, client, _ = store
    root = tmp_path / "bundle"
    output = root / directory / "custom.json"
    output.parent.mkdir(parents=True)
    output.write_text('{"benchmarks":[{"metrics":{"request_totals":{"total":2}}}]}')
    (root / "bundle.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "producer": "external",
                "tool": "guidellm",
                "evidence": {"benchmark": output.relative_to(root).as_posix()},
            }
        )
    )
    rid = publish_bundle(root, tracking_uri=uri, experiment="test")
    assert {previous_path, "results/custom.json"} <= _run_artifact_sizes(
        client, rid
    ).keys()
    restored = download_bundle(rid, tmp_path / "downloaded", tracking_uri=uri)
    assert (restored / directory / "custom.json").read_bytes() == output.read_bytes()


def test_known_plan_accelerator_is_searchable_without_an_artifact_collector(
    store, tmp_path
):
    uri, client, _ = store
    root = tmp_path / "stage"
    (root / "metadata").mkdir(parents=True)
    (root / "metadata/run-plan.json").write_text(
        json.dumps(
            {
                "benchmark": {"tool": "aiperf"},
                "deployment": {"options": {"accelerator": "MI300X"}},
            }
        )
    )
    assert load_bundle(root).accelerator == "MI300X"
    rid = publish_bundle(root, tracking_uri=uri, experiment="test")
    data = client.get_run(rid).data
    assert data.params["accelerator"] == data.tags["accelerator"] == "MI300X"


def test_simulator_reports_preserve_zero_physical_gpus_through_mlflow(
    tmp_path, store, monkeypatch
):
    from benchflow.bundle import BundleManifest, write_manifest
    from benchflow.loaders import ProfileCatalog, load_experiment
    from benchflow.matrix import resolve_experiment_matrix
    from benchflow.reporting import html
    from benchflow.reporting.comparison import report_compare
    from benchflow.toolbox.run_bundle import prepare_bundle, record_step

    repo = Path(__file__).resolve().parents[1]
    experiment = load_experiment(
        repo / "experiments/smoke/llm-d-inference-sim-smoke.yaml"
    )
    experiment.spec.benchmark_profile = "guidellm-smoke"
    plan = resolve_experiment_matrix(
        experiment, ProfileCatalog.load(repo / "profiles")
    )[0]
    native = tmp_path / "simulator"
    assert prepare_bundle(plan, native).gpu_count == 0
    raw = {
        "benchmarks": [
            {
                "config": {"strategy": {"rate": 2}},
                "metrics": {
                    "output_tokens_per_second": {"total": {"mean": 8000}},
                    "requests_per_second": {"total": {"mean": 1.8}},
                },
            }
        ]
    }
    (native / "benchmark").mkdir()
    (native / "benchmark/benchmarks.json").write_text(json.dumps(raw))
    manifest = record_step(plan, native, "benchmark", "succeeded", outcome="succeeded")
    assert manifest.gpu_count == 0 and (manifest.tp, manifest.replicas) == (1, 2)
    assert json.loads((native / "bundle.json").read_text())["gpu_count"] == 0
    uri, client, _ = store
    run_id = publish_bundle(native, tracking_uri=uri, experiment="simulation")
    assert client.get_run(run_id).data.params["gpu_count"] == "0"
    restored = download_bundle(run_id, tmp_path / "restored", tracking_uri=uri)
    assert load_bundle(restored).gpu_count == 0
    for root in (native, restored):
        page = report_run(root, root / "reports/run.html").read_text()
        assert "GPUs 0" in page and "Delivered Token Throughput" in page
        assert "Throughput per GPU" not in page
    figures = []
    render = html.render_report_html

    def capture(**kwargs):
        figures.extend(kwargs["figures"])
        render(**kwargs)

    monkeypatch.setattr(html, "render_report_html", capture)
    page = report_compare(
        (native, restored), tmp_path / "both-simulated.html"
    ).read_text()
    assert (
        "Throughput Efficiency by GPU" not in page
        and "per GPU vs End-to-End" not in page
    )
    rich = figures[0]
    assert [list(t.y) for t in rich.data if t.xaxis == "x" and t.yaxis == "y"] == [
        [8000],
        [8000],
    ]
    real = tmp_path / "real"
    real_data = real / "benchmark/benchmarks.json"
    real_data.parent.mkdir(parents=True)
    real_data.write_text(json.dumps(raw))
    (real / "metadata").mkdir()
    plan_data = plan.to_dict()
    (real / "metadata/run-plan.json").write_text(
        json.dumps({key: plan_data[key] for key in ("benchmark", "model")})
    )
    write_manifest(
        real,
        BundleManifest(
            producer="external",
            tool="guidellm",
            model=manifest.model,
            version_label="physical",
            tp=1,
            replicas=1,
            gpu_count=4,
            evidence={"benchmark": "benchmark"},
            params=manifest.params,
        ),
    )
    figures.clear()
    report_compare((native, real), tmp_path / "physical.html")
    normalized = [t for t in figures[0].data if t.yaxis == "y2"]
    assert (
        len(normalized) == 1
        and "physical" in normalized[0].name
        and list(normalized[0].y) == [2000]
    )


def test_legacy_mlflow_zero_gpu_parameter_is_preserved_without_simulator_tag(
    tmp_path, store
):
    uri, client, experiment = store
    run = client.create_run(experiment, tags={"benchmark_tool": "guidellm"})
    run_id = run.info.run_id
    for field, value in (("replicas", "1"), ("tp", "1"), ("gpu_count", "0")):
        client.log_param(run_id, field, value)
    client.set_terminated(run_id)
    root = download_bundle(run_id, tmp_path / "cpu", tracking_uri=uri)
    assert load_bundle(root).gpu_count == 0


def test_legacy_manifest_can_recover_simulator_image_and_collected_physical_count(
    tmp_path,
):
    root = tmp_path / "old"
    metadata = root / "recovered"
    metadata.mkdir(parents=True)
    (root / "bundle.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "producer": "benchflow",
                "tool": "guidellm",
                "tp": 1,
                "replicas": 1,
                "evidence": {"metadata": "recovered"},
            }
        )
    )
    (metadata / "run-plan.json").write_text(
        json.dumps(
            {"deployment": {"runtime": {"image": "registry/llm-d-inference-sim:v2"}}}
        )
    )
    assert load_bundle(root).gpu_count == 0
    (metadata / "run-plan.json").write_text(
        json.dumps({"deployment": {"runtime": {"image": "registry/vllm:v2"}}})
    )
    (root / "metadata.json").write_text(json.dumps({"gpu_count": "4"}))
    assert load_bundle(root).gpu_count == 4


@pytest.mark.parametrize(
    "relative", ["notes/run-info.json", "notes/mlflow-metrics.json", "metadata"]
)
def test_file_metadata_roundtrips_with_its_original_bytes_and_exact_metric_history(
    store, bundle, tmp_path, relative
):
    """Preserve custom evidence, even when it occupies a conventional archive filename."""
    from benchflow.benchmarks.metrics import metric_history_path

    uri, client, _ = store
    metadata = bundle / relative
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_bytes(b'{"board":"A100", "source":"workstation"}\n')
    raw = json.loads((bundle / "bundle.json").read_text())
    raw["evidence"]["metadata"] = relative
    # Another producer may already use the natural sibling filename for its own data.
    occupied = metadata.with_name("mlflow-metrics.json")
    if occupied != metadata:
        occupied.write_bytes(b"previous source data\n")
        raw["evidence"]["source-data"] = occupied.relative_to(bundle).as_posix()
    (bundle / "bundle.json").write_text(json.dumps(raw))
    source_run = publish_bundle(bundle, tracking_uri=uri, experiment="test")
    client.log_metric(source_run, "measured", 4.5, timestamp=123456, step=17)
    client.log_metric(source_run, "measured", 7.25, timestamp=123789, step=41)

    def history(run):
        return sorted(
            (key, p.value, p.step, p.timestamp)
            for key in client.get_run(run).data.metrics
            for p in client.get_metric_history(run, key)
        )

    expected = history(source_run)
    assert ("measured", 7.25, 41, 123789) in expected
    for name in ("downloaded", "downloaded-again"):
        output = download_bundle(source_run, tmp_path / name, tracking_uri=uri)
        restored = load_bundle(output)
        assert restored.evidence["metadata"] == relative
        assert (output / relative).read_bytes() == metadata.read_bytes()
        if occupied != metadata:
            assert (
                output / restored.evidence["source-data"]
            ).read_bytes() == occupied.read_bytes()
        archive = metric_history_path(output, restored)
        assert archive == output / restored.evidence["mlflow-metric-history"]
        assert archive != output / relative
        assert (
            sorted(
                (p.key, p.value, p.step, p.timestamp)
                for p in read_metric_history(output, restored)
            )
            == expected
        )
        if name == "downloaded":
            source_run = publish_bundle(output, tracking_uri=uri, experiment="test")
            assert history(source_run) == expected


@pytest.mark.parametrize("profile_root", ["benchmark/profiling", "collected/profiling"])
def test_py_spy_artifacts_and_diagnostic_identity_roundtrip(
    store, bundle, tmp_path, profile_root
):
    from benchflow.profiling.py_spy_report import analyze_capture
    from benchflow.reporting.comparison import report_compare
    from benchflow.reporting.post_run import generate_post_run_reports

    uri, client, _ = store
    metadata = json.loads((bundle / "bundle.json").read_text())
    if not profile_root.startswith("benchmark/"):
        metadata["evidence"]["profiling"] = profile_root
        (bundle / "bundle.json").write_text(json.dumps(metadata))
    pod = bundle / profile_root / "py-spy/worker"
    pod.mkdir(parents=True)
    (pod / "capture.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "required_pids": [2],
                "processes": [{"pid": 2, "role": "worker"}],
            }
        )
    )
    (pod / "capture.speedscope.json").write_text(
        json.dumps(
            {
                "shared": {"frames": [{"name": "sampled_function"}]},
                "profiles": [
                    {
                        "name": "Process 2 Thread 5",
                        "type": "sampled",
                        "unit": "seconds",
                        "samples": [[0]],
                        "weights": [0.125],
                    }
                ],
            }
        )
    )
    analyze_capture(pod)
    run_id = publish_bundle(bundle, tracking_uri=uri, experiment="test")
    assert client.get_run(run_id).data.tags["profiling_diagnostic"] == "true"
    sizes = _run_artifact_sizes(client, run_id)
    for artifact in pod.iterdir():
        assert (
            sizes[f"profiling/py-spy/worker/{artifact.name}"] == artifact.stat().st_size
        )
        assert artifact.relative_to(bundle).as_posix() not in sizes

    restored = download_bundle(run_id, tmp_path / "restored", tracking_uri=uri)
    assert load_bundle(restored).evidence["profiling"] == profile_root
    for artifact in pod.iterdir():
        assert (
            restored / artifact.relative_to(bundle)
        ).read_bytes() == artifact.read_bytes()
    reports = generate_post_run_reports(artifacts_dir=restored)
    assert not reports.errors and "sampled_function" in reports.profiling.read_text()
    with pytest.raises(ValidationError, match="diagnostic only.*py-spy"):
        report_compare((restored, bundle), tmp_path / "comparison.html")
    assert publish_bundle(bundle, tracking_uri=uri, experiment="test") == run_id


def test_legacy_py_spy_mlflow_tags_exclude_history_even_with_no_capture(
    store, tmp_path
):
    from benchflow.reporting.comparison import report_compare

    uri, client, exp = store
    native = client.create_run(
        exp, tags={"profiling_backend": "py-spy", "benchmark_tool": "guidellm"}
    )
    run_id = native.info.run_id
    client.log_metric(
        run_id, "throughput/throughput_output_tokens_per_sec", 42, timestamp=1, step=1
    )
    client.set_terminated(run_id)
    restored = download_bundle(run_id, tmp_path / "restored", tracking_uri=uri)
    control = tmp_path / "control"
    control.mkdir()
    (control / "bundle.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "producer": "test",
                "tool": "guidellm",
                "evidence": {},
            }
        )
    )
    with pytest.raises(ValidationError, match="diagnostic only.*py-spy"):
        report_compare((restored, control), tmp_path / "comparison.html")


def test_unindexed_py_spy_summary_restores_diagnostic_without_tracking_tags(
    store, tmp_path
):
    from benchflow.reporting.post_run import generate_post_run_reports

    uri, client, exp = store
    run_id = client.create_run(exp).info.run_id
    client.log_text(
        run_id,
        json.dumps(
            {
                "backend": "py-spy",
                "status": "failed",
                "error": "Insufficient worker coverage",
                "captures": [
                    {"pod": "serving-1", "error": "No Python samples for PID 3"}
                ],
            }
        ),
        "profiling/py-spy/summary.json",
    )
    client.set_terminated(run_id, status="FAILED")
    restored = download_bundle(run_id, tmp_path / "restored", tracking_uri=uri)
    manifest = load_bundle(restored)
    assert (
        manifest.evidence["profiling"] == "profiling"
        and manifest.tags["profiling_diagnostic"] == "true"
    )
    reports = generate_post_run_reports(artifacts_dir=restored)
    assert not reports.errors and reports.benchmark is None
    content = reports.profiling.read_text()
    assert (
        "Insufficient worker coverage" in content
        and "No Python samples for PID 3" in content
    )
