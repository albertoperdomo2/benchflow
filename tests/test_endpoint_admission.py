import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from benchflow import kueue
from benchflow.benchmark import BenchmarkRunFailed
from benchflow.config.inputs import resolve_inputs
from benchflow.contracts import BenchmarkOutcome, ValidationError
from benchflow.contracts.endpoint import TARGET_SOURCE_TAG
from benchflow.loaders import load_run_plan_data
from benchflow.orchestration import service
from benchflow.plans import benchmark_for_release


ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "experiments/smoke/qwen3-06b-existing-endpoint-metrics-smoke.yaml"
REPLAY = (
    ROOT
    / "studies/experiments/llm-d/offloading/qwen32-kv-fallback-v5-short-replay2-s42.yaml"
)
STUDY_PROFILES = ROOT / "studies/profiles"


def test_existing_endpoint_admits_without_duplicating_serving_capacity(monkeypatch):
    (plan,) = resolve_inputs(EXTERNAL)
    assert plan.stages.benchmark and plan.stages.collect
    assert not plan.stages.deploy
    assert kueue.deployment_gpus(plan.deployment) == 8
    plan.deployment.runtime.placement = replace(
        plan.deployment.runtime.placement, mode="node-exclusive", spread_pool="h100"
    )
    manifest = service.render_execution_manifest(plan)
    service._scope_manifest_run_plan(manifest, "existing-server-smoke")
    labels = manifest["metadata"]["labels"]
    assert labels[kueue.REQUESTED_GPUS_LABEL] == "0"
    assert kueue.reservation_required_for_labels(labels)
    assert manifest["metadata"]["annotations"]["benchflow.io/setup-key"]
    assert kueue.NODE_EXCLUSIVE_RELEASE_LABEL not in labels

    configmap = {"data": {kueue.SUBMISSION_MANIFEST_KEY: json.dumps(manifest)}}
    monkeypatch.setattr(kueue, "_submission_configmap_payload", lambda *_: configmap)
    monkeypatch.setattr(
        kueue,
        "reserve_nodes",
        lambda *_: pytest.fail("claimed another release's nodes"),
    )
    assert (
        kueue._reserve_node_exclusive_workload(
            "execution", {"metadata": {"labels": labels}}
        )
        is None
    )


@pytest.fixture(scope="module")
def replay_plan():
    return resolve_inputs(REPLAY, profiles_dir=STUDY_PROFILES)[0]


def test_replay_needs_its_physical_release_for_experiment_and_saved_plan(replay_plan):
    managed = replace(replay_plan, stages=replace(replay_plan.stages, cleanup=False))
    assert kueue.requested_gpus(managed) == 8
    assert kueue.requested_gpus_for_matrix([managed, resolve_inputs(EXTERNAL)[0]]) == 8
    with pytest.raises(ValidationError, match="physical GPUs"):
        resolve_inputs(
            EXTERNAL,
            benchmark_profile=replay_plan.profiles.benchmark,
            profiles_dir=STUDY_PROFILES,
        )
    wrong = managed.to_dict()
    wrong["deployment"]["target"].update(
        discovery="static", base_url="https://unrelated.example.test"
    )
    with pytest.raises(ValidationError, match="physical GPUs"):
        load_run_plan_data(wrong)


def test_retained_release_replay_binds_load_to_its_serving_endpoint(
    tmp_path, monkeypatch, replay_plan
):
    from benchflow.config.inputs import resolve_benchmark_profile
    from benchflow.kube import executors
    from benchflow.toolbox import benchmark, platform

    profile = resolve_benchmark_profile(replay_plan.profiles.benchmark, STUDY_PROFILES)
    retained = benchmark_for_release(replay_plan, profile)
    assert not retained.stages.deploy and kueue.requested_gpus(retained) == 0
    with pytest.raises(ValidationError, match="deployment-ref"):
        service.render_execution_manifest(retained)
    owned_url = "https://owned.example.test"
    monkeypatch.setattr(
        executors,
        "select_executor",
        lambda *_a, **_kw: executors.LocalExecutor(requires_context=False),
    )
    monkeypatch.setattr(
        platform, "resolve_target_url", lambda scoped: (owned_url, "/v1/models")
    )
    measured = []

    def run(scoped, **kwargs):
        measured.append(kwargs["target_url"])
        return BenchmarkOutcome("2026-01-08T10:00:00Z", "2026-01-08T10:01:00Z")

    monkeypatch.setattr(benchmark, "_execute_local", run)
    with pytest.raises(BenchmarkRunFailed, match="verified serving release"):
        benchmark.run_plan_benchmark(
            retained,
            target_url="https://unrelated.example.test",
            bundle=tmp_path / "wrong",
        )
    assert measured == []
    benchmark.run_plan_benchmark(
        retained, target_url=owned_url + "/v1", bundle=tmp_path / "right"
    )
    assert measured == [owned_url]


def test_existing_endpoint_roundtrip_keeps_absolute_throughput_without_inventing_gpu_rates(
    tmp_path, monkeypatch
):
    from mlflow import MlflowClient

    from benchflow.benchmarks.parameters import benchmark_parameters
    from benchflow.bundle import load_bundle
    from benchflow.mlflow import download_bundle, publish_bundle
    from benchflow.reporting import report_run
    from benchflow.reporting.comparison import report_compare
    from benchflow.toolbox.run_bundle import prepare_bundle, record_step

    (plan,) = resolve_inputs(EXTERNAL)
    assert plan.mlflow.tags[TARGET_SOURCE_TAG] == "external"
    native = tmp_path / "source"
    prepare_bundle(plan, native)
    # Older collectors copied the unrelated deployment profile into metadata.json.
    (native / "metadata.json").write_text(
        json.dumps(
            {
                "tp": 2,
                "replicas": 4,
                "accelerator": "profile-accelerator",
                "runtime_args": "--profile-only",
            }
        )
    )
    (native / "benchmark").mkdir()
    shutil.copyfile(
        ROOT / "docs/site/getting-started/benchmarks.json",
        native / "benchmark/benchmarks.json",
    )
    params = benchmark_parameters(plan, plan.deployment.target.base_url)
    record_step(
        plan, native, "benchmark", "succeeded", outcome="succeeded", params=params
    )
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
        "endpoint", artifact_location=(tmp_path / "objects").as_uri()
    )
    run_id = publish_bundle(native, tracking_uri=uri, experiment="endpoint")
    data = client.get_run(run_id).data
    assert data.tags[TARGET_SOURCE_TAG] == "external"
    assert data.metrics["throughput/throughput_output_tokens_per_sec"] == 8000
    assert data.metrics["throughput/throughput_requests_per_sec"] == 3.5
    assert data.params["target"] == plan.deployment.target.base_url
    assert not (
        {"gpu_count", "replicas", "tp", "pp", "accelerator", "runtime_args"}
        & data.params.keys()
    )

    restored = download_bundle(run_id, tmp_path / "restored", tracking_uri=uri)
    for root in (native, restored):
        manifest = load_bundle(root)
        assert manifest.tags[TARGET_SOURCE_TAG] == "external"
        assert (
            manifest.gpu_count,
            manifest.tp,
            manifest.replicas,
            manifest.accelerator,
        ) == (None,) * 4
        page = report_run(root, root / "reports" / "run.html").read_text()
        assert "Delivered Token Throughput" in page
        assert "Throughput per GPU" not in page and "profile-accelerator" not in page
    combined = report_compare(
        (native, restored), tmp_path / "comparison.html"
    ).read_text()
    assert "Throughput Efficiency by GPU" not in combined


def test_external_artifact_collector_does_not_inspect_the_profile_release(
    tmp_path, monkeypatch
):
    from benchflow import artifacts

    (plan,) = resolve_inputs(EXTERNAL)
    monkeypatch.setattr(artifacts, "require_any_command", lambda *_: "offline-kubectl")
    monkeypatch.setattr(
        artifacts,
        "_collect_platform_state",
        lambda *_: pytest.fail("looked up a release BenchFlow did not deploy"),
    )
    monkeypatch.setattr(
        artifacts, "run_command", lambda *_a, **_kw: pytest.fail("queried Kubernetes")
    )
    artifacts.collect_artifacts(
        plan, artifacts_dir=tmp_path, include_workload=False, include_manifests=False
    )
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["release"] == plan.deployment.target.metrics_release_name
    assert not (
        {
            "tp",
            "pipeline_parallelism",
            "replicas",
            "gpu_count",
            "accelerator",
            "runtime_args",
        }
        & metadata.keys()
    )


def test_historical_static_endpoint_and_owned_release_have_distinct_topology(tmp_path):
    from benchflow.bundle import load_bundle
    from benchflow.config.inputs import resolve_benchmark_profile

    (legacy,) = resolve_inputs(EXTERNAL)
    payload = legacy.to_dict()
    payload["mlflow"]["tags"].pop(TARGET_SOURCE_TAG)
    payload["deployment"]["runtime"]["image"] = "registry/llm-d-inference-sim:v2"
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    saved = metadata / "run-plan.json"
    saved.write_text(json.dumps(payload))
    (tmp_path / "metadata.json").write_text(
        json.dumps({"gpu_count": 0, "replicas": 4, "tp": 2})
    )
    manifest = load_bundle(tmp_path)
    assert manifest.tags[TARGET_SOURCE_TAG] == "external"
    assert (manifest.gpu_count, manifest.tp, manifest.replicas) == (None, None, None)
    (tmp_path / "metadata.json").write_text(json.dumps({"gpu_count": 6}))
    manifest = load_bundle(tmp_path)
    assert (manifest.gpu_count, manifest.tp, manifest.replicas) == (6, None, None)

    (managed,) = resolve_inputs(ROOT / "experiments/smoke/qwen3-06b-vllm-smoke.yaml")
    owned = benchmark_for_release(
        managed, resolve_benchmark_profile("guidellm-smoke", None)
    )
    assert not owned.stages.deploy and owned.deployment.target.discovery == "static"
    saved.write_text(json.dumps(owned.to_dict()))
    (tmp_path / "metadata.json").write_text("{}")
    manifest = load_bundle(tmp_path)
    assert manifest.tags[TARGET_SOURCE_TAG] == "deployment-ref"
    assert (manifest.tp, manifest.replicas) == (
        owned.deployment.runtime.tensor_parallelism,
        owned.deployment.runtime.replicas,
    )


def test_redirected_benchmark_does_not_inherit_the_releases_hardware(
    tmp_path, monkeypatch
):
    from benchflow.bundle import load_bundle
    from benchflow.kube import executors
    from benchflow.toolbox import benchmark

    (plan,) = resolve_inputs(ROOT / "experiments/smoke/qwen3-06b-vllm-smoke.yaml")
    monkeypatch.setattr(
        executors,
        "select_executor",
        lambda *_a, **_kw: executors.LocalExecutor(requires_context=False),
    )
    monkeypatch.setattr(
        benchmark,
        "_execute_local",
        lambda *_a, **_kw: BenchmarkOutcome(
            "2026-01-08T10:00:00Z", "2026-01-08T10:01:00Z"
        ),
    )
    benchmark.run_plan_benchmark(
        plan, bundle=tmp_path, target_url="https://another-server.example.test/v1"
    )
    manifest = load_bundle(tmp_path)
    assert (
        manifest.tags[TARGET_SOURCE_TAG] == "external"
        and manifest.tp is None
        and manifest.replicas is None
    )
