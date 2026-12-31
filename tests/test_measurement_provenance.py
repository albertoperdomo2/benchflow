import json
import shutil
from io import StringIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from unittest.mock import Mock

import pytest
from mlflow import MlflowClient

from benchflow.benchmarks.parameters import benchmark_parameters
from benchflow.bundle import load_bundle, write_manifest
from benchflow.config.inputs import resolve_benchmark_profile, resolve_inputs
from benchflow.contracts import BenchmarkOutcome, BundleManifest, ValidationError
from benchflow.contracts.endpoint import TARGET_SOURCE_TAG
from benchflow.gpu_resources import deployment_gpus
from benchflow.kube import executors
from benchflow.mlflow import download_bundle, publish_bundle
from benchflow.metrics import prometheus
from benchflow.plans import benchmark_for_release
from benchflow.reporting import guide_run, report_run
from benchflow.toolbox import artifacts, benchmark, metrics
from benchflow.toolbox.run_bundle import (
    collection_plan_for_release,
    prepare_bundle,
    record_step,
)


ROOT = Path(__file__).resolve().parents[1]
START = "2026-01-08T10:00:00Z"
END = "2026-01-08T10:01:00Z"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in (
        "MLFLOW_WORKSPACE",
        "MLFLOW_WORKSPACE_STORE_URI",
        "MLFLOW_TRACKING_URI",
    ):
        monkeypatch.delenv(key, raising=False)
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    client = MlflowClient(tracking_uri=uri)
    client.create_experiment(
        "provenance", artifact_location=(tmp_path / "objects").as_uri()
    )
    return uri, client


def _record_redirect(plan, bundle, monkeypatch):
    measured = "https://measured.example.test/proxy/v1"
    with monkeypatch.context() as native:
        native.setattr(
            executors,
            "select_executor",
            lambda *a, **kw: executors.LocalExecutor(False),
        )
        native.setattr(
            benchmark, "_execute_local", lambda *a, **kw: BenchmarkOutcome(START, END)
        )
        benchmark.run_plan_benchmark(plan, bundle=bundle, target_url=measured)
    return measured


@pytest.mark.parametrize(
    "plan_file",
    ["qwen3-06b-vllm-smoke.yaml", "qwen3-06b-existing-endpoint-metrics-smoke.yaml"],
)
def test_redirect_cannot_attach_the_original_servers_version_metrics_or_grafana(
    plan_file, tmp_path, monkeypatch, store
):
    uri, client = store
    (plan,) = resolve_inputs(ROOT / "experiments/smoke" / plan_file)
    plan.mlflow.version = "original-release-version"
    plan.target_cluster.grafana_url = "https://original-grafana.example.test"
    root = tmp_path / "source"
    measured = _record_redirect(plan, root, monkeypatch)

    def reject(*args, **kwargs):
        pytest.fail("Looked up the unmeasured release")

    monkeypatch.setattr(executors, "select_executor", reject)
    monkeypatch.setattr(artifacts, "resolve_target_base_url", reject)
    monkeypatch.setattr(artifacts, "_grafana_base_url", reject)
    monkeypatch.setattr(artifacts, "collect_artifacts", reject)
    with pytest.raises(ValidationError, match="no verified metrics release"):
        metrics.collect_plan_metrics(plan, bundle=root)
    assert load_bundle(root).steps["collect-metrics"] == "failed"
    with pytest.raises(ValidationError, match="no association"):
        collection_plan_for_release(plan, root)
    with monkeypatch.context() as http:
        request = Mock(return_value=Mock(json=lambda: {"version": "measured-1.0"}))
        http.setattr(artifacts.requests, "get", request)
        artifacts.collect_plan_artifacts(plan, bundle=root)
        assert request.call_args.args == (
            "https://measured.example.test/proxy/version",
        )
    raw = json.loads((root / "metadata.json").read_text())
    assert raw["vllm_version_endpoint"] == measured.removesuffix("/v1")
    assert not {"namespace", "release", "version", "grafana"}.intersection(raw)

    run = client.get_run(
        publish_bundle(root, tracking_uri=uri, experiment="provenance")
    )
    assert run.data.params["target"] == measured
    assert run.data.tags["vllm_version"] == "measured-1.0"
    assert not {"version", "gpu_count", "namespace", "release"}.intersection(
        run.data.params
    )
    assert not {"grafana_url", "deployment_profile"}.intersection(run.data.tags)
    assert (
        run.data.tags["benchflow.plan.deployment_profile"] == plan.profiles.deployment
    )
    restored = download_bundle(run.info.run_id, tmp_path / "restored", tracking_uri=uri)
    assert load_bundle(restored).params["vllm_version"] == "measured-1.0"
    assert not load_bundle(restored).grafana
    assert (
        load_bundle(restored).tags["benchflow.plan.deployment_profile"]
        == plan.profiles.deployment
    )


def test_legacy_redirect_does_not_restore_stale_tracking_tags_or_raw_metadata(
    tmp_path, store
):
    uri, client = store
    (plan,) = resolve_inputs(ROOT / "experiments/smoke/qwen3-06b-vllm-smoke.yaml")
    exp = client.get_experiment_by_name("provenance")
    run = client.create_run(
        exp.experiment_id,
        tags={
            TARGET_SOURCE_TAG: "external",
            "vllm_version": "wrong",
            "grafana_url": "https://wrong.test",
        },
    )
    run_id = run.info.run_id
    plan_file = tmp_path / "run-plan.json"
    plan_file.write_text(json.dumps(plan.to_dict()))
    client.log_artifact(run_id, str(plan_file), "metadata")
    metadata = tmp_path / "metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "gpu_count": 8,
                "version": "wrong-label",
                "vllm_version": "wrong",
                "release": "wrong",
                "namespace": "wrong",
            }
        )
    )
    client.log_artifact(run_id, str(metadata))
    for key, value in {
        "target": "https://another.test",
        "vllm_version": "wrong",
        "gpu_count": "8",
        "version": "wrong-label",
        "release": "wrong",
    }.items():
        client.log_param(run_id, key, value)
    client.set_terminated(run_id)
    restored = download_bundle(run_id, tmp_path / "restored", tracking_uri=uri)
    m = load_bundle(restored)
    assert m.gpu_count is None and m.version_label is None
    assert not {
        "vllm_version",
        "release",
        "namespace",
        "gpu_count",
        "version",
    }.intersection(m.params)
    assert not {"vllm_version", "grafana_url", "version"}.intersection(m.tags)
    assert (
        json.loads((restored / "metadata.json").read_text())["vllm_version"] == "wrong"
    )
    republished = client.get_run(
        publish_bundle(restored, tracking_uri=uri, experiment="provenance")
    )
    assert (
        "vllm_version" not in republished.data.tags
        and "release" not in republished.data.params
    )


def test_owned_sweep_uses_all_reserved_gpus_before_collection_and_after_download(
    tmp_path, store
):
    uri, client = store
    (full,) = resolve_inputs(ROOT / "experiments/vllm/inkling.yaml")
    plan = benchmark_for_release(
        full, resolve_benchmark_profile("guidellm-smoke", None)
    )
    root = tmp_path / "owned"
    assert prepare_bundle(plan, root).gpu_count == deployment_gpus(plan.deployment) == 8
    (root / "benchmark").mkdir()
    shutil.copyfile(
        ROOT / "docs/site/getting-started/benchmarks.json",
        root / "benchmark/benchmarks.json",
    )
    record_step(
        plan,
        root,
        "benchmark",
        "succeeded",
        outcome="succeeded",
        params=benchmark_parameters(plan, plan.deployment.target.base_url),
    )
    run = client.get_run(
        publish_bundle(root, tracking_uri=uri, experiment="provenance")
    )
    assert run.data.params["gpu_count"] == "8"
    restored = download_bundle(run.info.run_id, tmp_path / "restored", tracking_uri=uri)
    for directory in (root, restored):
        manifest = load_bundle(directory)
        assert manifest.tags[TARGET_SOURCE_TAG] == "deployment-ref"
        assert (manifest.tp, manifest.params["pp"], manifest.replicas) == (4, "2", 1)
        paths = guide_run._resolve_artifact_paths(directory, manifest)
        payload = guide_run._load_benchmark_payload(paths, partial=False)
        assert guide_run._load_report_metadata(paths, payload, manifest).total_gpus == 8
        assert (
            "Throughput per GPU"
            in report_run(directory, directory / "report.html").read_text()
        )


def test_redirect_rejects_serving_captures_before_contacting_the_release(
    tmp_path, monkeypatch
):
    (plan,) = resolve_inputs(ROOT / "experiments/smoke/qwen3-06b-vllm-smoke.yaml")
    monkeypatch.setattr(
        benchmark, "enabled_captures", lambda _: ("serving diagnostic",)
    )
    monkeypatch.setattr(
        executors,
        "select_executor",
        lambda *a, **kw: pytest.fail("contacted original release"),
    )
    root = tmp_path / "unmeasured"
    with pytest.raises(ValidationError, match="owned deployment's endpoint"):
        benchmark.run_plan_benchmark(
            plan, bundle=root, target_url="https://another.test"
        )
    assert not root.exists()


@pytest.mark.parametrize("internal", [False, True])
def test_endpoint_collects_self_contained_queries_without_a_serving_release(
    tmp_path, monkeypatch, internal
):
    (plan,) = resolve_inputs(
        ROOT / "experiments/smoke/qwen3-06b-existing-endpoint-metrics-smoke.yaml"
    )
    plan.deployment.target.metrics_release_name = ""
    url = (
        "https://prometheus.monitor.svc:9090"
        if internal
        else "https://monitor.example.test/prom"
    )
    plan.metrics.prometheus_url = url
    plan.metrics.queries = {"up": 'up{tenant="test"}'}
    root = tmp_path / "external"
    prepare_bundle(plan, root)
    record_step(
        plan,
        root,
        "benchmark",
        "succeeded",
        outcome="succeeded",
        window={"start": START, "end": END},
    )

    def http(req, **kw):
        assert req.full_url.startswith(url)
        assert parse_qs(urlsplit(req.full_url).query)["query"] == ['up{tenant="test"}']
        return StringIO(
            json.dumps(
                {"status": "success", "data": {"resultType": "matrix", "result": []}}
            )
        )

    class Worker:
        def run_bundle(self, source, *, args, **kw):
            cmd = args(root)
            assert source is plan and "--run-plan-json" not in cmd
            payload = cmd[cmd.index("--metrics-request-json") + 1]
            assert json.loads(payload)["query_values"] == {}
            metrics.collect_worker_metrics(payload, bundle=root, start=START, end=END)

    def executor(source, **kw):
        assert internal and kw == {"network": True, "endpoint": url}
        return Worker()

    monkeypatch.setattr(executors, "select_executor", executor)
    monkeypatch.setattr(prometheus.urllib.request, "urlopen", http)
    root_metrics = metrics.collect_plan_metrics(plan, bundle=root)
    archive = json.loads((root_metrics / "archive_index.json").read_text())
    assert "up" in archive["metrics"]
    assert "namespace" not in archive and "release_name" not in archive
    assert load_bundle(root).steps["collect-metrics"] == "succeeded"


@pytest.mark.parametrize("owned", [True, False])
def test_session_report_uses_known_hardware_and_omits_missing_fields(tmp_path, owned):
    root = tmp_path / "sessions"
    logs = root / "benchmark/logs"
    logs.mkdir(parents=True)
    (root / "benchmark/profile_export_aiperf.json").write_text('{"request_count":4}')
    (logs / "aiperf.log").write_text(
        "Phase profiling sending complete -- sessions: sent=2, completed=2\n"
    )
    manifest = BundleManifest(
        producer="benchflow",
        tool="aiperf",
        evidence={"benchmark": "benchmark"},
        version_label="serving-v2" if owned else None,
        accelerator="H200" if owned else None,
        tp=4 if owned else None,
        replicas=2 if owned else None,
        params={"pp": "2"} if owned else {},
        tags={} if owned else {TARGET_SOURCE_TAG: "external"},
    )
    write_manifest(root, manifest)
    page = report_run(root, root / "report.html").read_text()
    assert "Completion %" in page
    if owned:
        assert "serving-v2 | H200 | tp=4 | pp=2 | r=2" in page
    else:
        assert (
            ">sessions<" in page and "pp=None" not in page and "tp=unknown" not in page
        )


@pytest.mark.parametrize(
    "override,expected",
    [("https://OWNED.test:443/v1", True), ("http://localhost:8000", False)],
)
def test_dynamic_capture_binds_to_the_discovered_endpoint(
    tmp_path, monkeypatch, override, expected
):
    (plan,) = resolve_inputs(ROOT / "experiments/smoke/qwen3-06b-vllm-smoke.yaml")
    plan.deployment.target.discovery = "gateway-status-url"
    monkeypatch.setattr(benchmark, "enabled_captures", lambda _: ("profiling",))
    monkeypatch.setattr(
        executors, "select_executor", lambda *a, **kw: executors.LocalExecutor(False)
    )
    monkeypatch.setattr(
        "benchflow.toolbox.platform.resolve_target_url",
        lambda _: ("https://owned.test", "/v1/models"),
    )
    measured = Mock(return_value=BenchmarkOutcome(START, END))
    monkeypatch.setattr(benchmark, "_execute_local", measured)
    if expected:
        benchmark.run_plan_benchmark(plan, bundle=tmp_path, target_url=override)
        assert measured.call_args.kwargs["target_url"] == "https://owned.test"
        assert load_bundle(tmp_path).tags.get(TARGET_SOURCE_TAG) != "external"
    else:
        with pytest.raises(
            benchmark.BenchmarkRunFailed, match="discovered deployment endpoint"
        ):
            benchmark.run_plan_benchmark(plan, bundle=tmp_path, target_url=override)
        measured.assert_not_called()
        assert load_bundle(tmp_path).tags[TARGET_SOURCE_TAG] == "external"


def test_missing_accelerator_from_an_older_collector_does_not_replace_a_known_label(
    tmp_path,
):
    root = tmp_path / "owned"
    (plan,) = resolve_inputs(ROOT / "experiments/vllm/inkling.yaml")
    prepare_bundle(plan, root)
    (root / "metadata.json").write_text('{"accelerator":"unknown"}')
    assert (
        record_step(plan, root, "collect-artifacts", "succeeded").accelerator == "H200"
    )
    unlabelled = BundleManifest(
        producer="benchflow",
        tool="guidellm",
        evidence={},
        accelerator="unknown",
        tags={"accelerator": "unknown"},
    )
    assert write_manifest(tmp_path, unlabelled).accelerator is None
    assert "accelerator" not in load_bundle(tmp_path).tags


def test_full_native_metadata_retains_pipeline_parallelism_without_tracking(tmp_path):
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            {
                "benchmark_tool": "agentx",
                "tp": 4,
                "replicas": 1,
                "pipeline_parallelism": 2,
                "gpu_count": 8,
            }
        )
    )
    manifest = load_bundle(tmp_path)
    assert (
        manifest.tp,
        manifest.params["pp"],
        manifest.replicas,
        manifest.gpu_count,
    ) == (4, "2", 1, 8)


def test_invalid_redirect_is_rejected_before_it_can_enter_a_bundle(tmp_path):
    (plan,) = resolve_inputs(
        ROOT / "experiments/smoke/qwen3-06b-existing-endpoint-metrics-smoke.yaml"
    )
    root = tmp_path / "source"
    with pytest.raises(ValidationError, match="credentials"):
        benchmark.run_plan_benchmark(
            plan, bundle=root, target_url="https://person:bad@example.test"
        )
    assert not root.exists()


def test_archived_endpoint_input_identifies_a_url_only_run_without_the_newer_tag(
    tmp_path,
):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "endpoint-benchmark.json").write_text(
        '{"kind":"EndpointBenchmark","endpoint":"https://measured.test"}'
    )
    (tmp_path / "bundle.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "producer": "benchflow",
                "tool": "guidellm",
                "evidence": {"metadata": "inputs"},
                "tp": 4,
                "replicas": 2,
            }
        )
    )
    manifest = load_bundle(tmp_path)
    assert manifest.tags == {TARGET_SOURCE_TAG: "external"}
    assert manifest.tp is None and manifest.replicas is None
