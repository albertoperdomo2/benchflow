"""Independent stages compose through the public CLI and the bundle on disk."""

import json
from unittest.mock import Mock, patch

import pytest
import yaml
from click.testing import CliRunner

from benchflow import kueue
from benchflow.bundle import load_bundle
from benchflow.bundle.collection import collect_into_bundle
from benchflow.bundle.manifest import write_manifest
from benchflow.cli import cli
from benchflow.config.deployment import request_for_deployment
from benchflow.config.inputs import resolve_benchmark_profile
from benchflow.contracts import BundleManifest, ValidationError
from benchflow.loaders import load_deployment_source, load_run_plan_data
from benchflow.plans import benchmark_for_release


START = "2026-12-01T10:00:00Z"
END = "2026-12-01T10:05:00Z"


def test_installed_platform_help_shows_target_inputs_and_teardown_guard():
    runner = CliRunner()
    for action in ("status", "teardown"):
        help_text = runner.invoke(
            cli, ["platform", action, "--help"], catch_exceptions=False
        ).output
        assert "--cluster" in help_text and "--target-kubeconfig" in help_text
        assert "--model" not in help_text and "--metrics-profile" not in help_text
        assert ("--deployment-profile" in help_text) == (action == "teardown")


@pytest.fixture
def release(tmp_path, monkeypatch):
    creds = tmp_path / "target"
    creds.touch()
    return request_for_deployment("vllm", model="served/model", target_kubeconfig=creds)


def test_separate_release_can_choose_a_workload_through_cli(
    release, tmp_path, monkeypatch
):
    captured = []
    monkeypatch.setattr(
        "benchflow.deployment_lifecycle.plan_for_reference",
        lambda ref, namespace: release,
    )
    monkeypatch.setattr(
        "benchflow.toolbox.benchmark.run_plan_benchmark",
        lambda plan, **kw: captured.append(plan),
    )
    runner = CliRunner()
    base = [
        "benchmark",
        "run",
        "--bundle",
        str(tmp_path / "run"),
        "--deployment-ref",
        "retained",
    ]
    missing = runner.invoke(cli, base)
    assert isinstance(
        missing.exception, ValidationError
    ) and "--benchmark-profile" in str(missing.exception)
    result = runner.invoke(
        cli, [*base, "--benchmark-profile", "aiperf-smoke"], catch_exceptions=False
    )
    assert result.exit_code == 0
    (plan,) = captured
    assert plan.model == release.model and plan.deployment == release.deployment
    assert plan.benchmark.tool == "aiperf" and plan.profiles.metrics is None
    raw = plan.to_dict()
    assert raw["instrumentation"] == release.to_dict()["instrumentation"]
    assert all("metrics" not in section for section in (raw, raw["profiles"]))
    assert "metrics_profile" not in raw["mlflow"]["tags"]
    assert load_run_plan_data(raw).to_dict() == raw
    assert load_deployment_source(release.to_dict()).to_dict() == release.to_dict()


def test_release_measurement_preserves_only_the_selected_instrumentation(
    release, tmp_path
):
    from dataclasses import replace

    from benchflow.config.inputs import resolve_inputs
    from benchflow.contracts.models import ServingInstrumentation, TracingSpec
    from benchflow.remote_jobs import remote_run_plan_json

    release = replace(
        release,
        metrics_profile="serving-traces",
        instrumentation=ServingInstrumentation(tracing=TracingSpec(mode="standard")),
    )
    plan = benchmark_for_release(
        release, resolve_benchmark_profile("aiperf-smoke", None)
    )
    worker = remote_run_plan_json(plan)
    (restored,) = resolve_inputs(run_plan_json=worker, profiles_dir=tmp_path / "absent")
    assert restored.to_dict() == json.loads(worker)
    assert restored.metrics == release.instrumentation
    assert (
        restored.profiles.metrics
        == restored.mlflow.tags["metrics_profile"]
        == "serving-traces"
    )
    recorded = tmp_path / "measurement.json"
    recorded.write_text(json.dumps(plan.to_dict()))
    bundle = tmp_path / "bundle"
    result = CliRunner().invoke(
        cli, ["collect", "metrics", str(recorded), "--bundle", str(bundle)]
    )
    assert isinstance(result.exception, ValidationError)
    assert "--metrics-profile" in str(result.exception) and not bundle.exists()
    raw = restored.to_dict()
    for modified in (
        {**raw, "stages": {**raw["stages"], "collect": True}},
        {**raw, "metrics": {}},
        {**raw, "instrumentation": {"prometheus_url": "http://unused"}},
    ):
        with pytest.raises(ValidationError, match="instrumentation"):
            load_run_plan_data(modified)


@pytest.mark.parametrize("metrics_profile", [None, "serving-traces"])
def test_collecting_a_legacy_measurement_preserves_its_saved_inputs(
    release, tmp_path, metrics_profile
):
    from dataclasses import replace

    from benchflow.toolbox.run_bundle import collection_plan_for_release, prepare_bundle

    release = replace(release, metrics_profile=metrics_profile)
    plan = benchmark_for_release(
        release, resolve_benchmark_profile("aiperf-smoke", None)
    )
    raw = plan.to_dict()
    raw["profiles"]["metrics"] = metrics_profile or ""
    raw["metrics"] = {
        "prometheus_url": "",
        "query_step": "15s",
        "query_timeout": "30s",
        "verify_tls": False,
        "queries": {},
        **raw.pop("instrumentation"),
    }
    recorded = tmp_path / "metadata/run-plan.json"
    recorded.parent.mkdir()
    archived = json.dumps(raw)
    recorded.write_text(archived)
    assert load_run_plan_data(raw).to_dict() == raw
    assert collection_plan_for_release(release, tmp_path) is None
    prepare_bundle(plan, tmp_path)
    assert recorded.read_text() == archived
    raw["metrics"]["queries"] = {"unrelated": "up"}
    recorded.write_text(json.dumps(raw))
    with pytest.raises(ValidationError, match="different deployment"):
        collection_plan_for_release(release, tmp_path)


def test_measurement_honors_serving_context_length(release):
    profile = resolve_benchmark_profile("guidellm-smoke", None)
    profile.spec.requirements.min_max_model_len = 4096
    release.deployment.runtime.vllm_args = ["--max-model-len", "2048"]
    with pytest.raises(ValidationError, match="4096.*2048"):
        benchmark_for_release(release, profile)
    assert release.deployment.runtime.vllm_args == ["--max-model-len", "2048"]


def test_external_experiment_collects_self_contained_queries_without_a_release(
    tmp_path,
):
    from benchflow.config.inputs import resolve_inputs
    from benchflow.orchestration.service import render_execution_manifest

    profile = {
        "kind": "MetricsProfile",
        "metadata": {"name": "uptime"},
        "spec": {
            "prometheus_url": "http://monitor.example",
            "queries": {"uptime": 'up{job="engine"}'},
        },
    }
    (tmp_path / "uptime.yaml").write_text(yaml.safe_dump(profile))
    inputs = dict(
        model="served",
        deployment_profile="vllm",
        benchmark_profile="aiperf-smoke",
        profiles_dir=tmp_path,
    )
    target = ("target.base_url=https://server.example",)
    (plan,) = resolve_inputs(**inputs, metrics_profile="uptime", changes=target)
    assert plan.stages.collect and not plan.deployment.target.metrics_release_name
    params = {
        p["name"]: p["value"] for p in render_execution_manifest(plan)["spec"]["params"]
    }
    assert json.loads(params["RUN_PLAN"])["stages"]["collect"]
    (disabled,) = resolve_inputs(
        **inputs, metrics_profile="uptime", changes=(*target, "stages.collect=false")
    )
    assert not disabled.stages.collect
    (scoped,) = resolve_inputs(**inputs, metrics_profile="default", changes=target)
    assert not scoped.stages.collect


def test_artifacts_and_prometheus_can_be_combined_and_retried(tmp_path):
    root = tmp_path / "evidence"
    calls = []

    def pods(stage, window):
        calls.append("pods")
        assert window == {}
        (stage / "logs").mkdir()
        (stage / "logs/serving.log").write_text("started")

    def metrics(stage, window):
        calls.append("metrics")
        assert window == {"start": START, "end": END}
        (stage / "metrics").mkdir()
        (stage / "metrics/summary.json").write_text("{}")

    artifacts = dict(
        inputs={"namespace": "serve", "selector": "app=test"},
        evidence=("logs",),
        collect=pods,
    )
    monitoring = dict(
        inputs={"profile": "requests"},
        evidence=("metrics",),
        collect=metrics,
        require_window=True,
    )
    collect_into_bundle(root, "collect-artifacts", **artifacts)
    with pytest.raises(ValidationError, match="measurement window"):
        collect_into_bundle(root, "collect-metrics", **monitoring)
    collect_into_bundle(root, "collect-metrics", **monitoring, start=START, end=END)
    collect_into_bundle(root, "collect-artifacts", **artifacts)
    collect_into_bundle(root, "collect-metrics", **monitoring)
    assert calls == ["pods", "metrics"]
    manifest = load_bundle(root)
    assert manifest.steps == {
        "collect-metrics": "succeeded",
        "collect-artifacts": "succeeded",
    }
    assert manifest.evidence == {
        "collection": "collection",
        "metrics": "metrics",
        "logs": "logs",
    }
    assert manifest.outcome == "succeeded" and manifest.model is None


def test_supplementary_failure_survives_without_replacing_benchmark_outcome(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    original = BundleManifest(
        producer="external",
        tool="guidellm",
        outcome="failed",
        model="original",
        error_summary="load generator failed",
        steps={"benchmark": "failed"},
        evidence={},
    )
    write_manifest(root, original)

    def interrupted(stage, window):
        (stage / "logs").mkdir()
        (stage / "logs/partial").write_text("debug")
        raise RuntimeError("pod went away")

    args = dict(inputs={"selector": "app=test"}, evidence=("logs",))
    with pytest.raises(RuntimeError, match="pod went away"):
        collect_into_bundle(root, "collect-artifacts", **args, collect=interrupted)
    manifest = load_bundle(root)
    assert (
        manifest.outcome == original.outcome
        and manifest.error_summary == original.error_summary
    )
    assert (
        manifest.model == original.model
        and manifest.steps["collect-artifacts"] == "failed"
    )
    assert (root / "logs/partial").read_text() == "debug"
    with pytest.raises(ValidationError, match="different request"):
        collect_into_bundle(
            root, "collect-artifacts", **{**args, "inputs": {}}, collect=Mock()
        )
    assert (
        json.loads((root / "collection/collect-artifacts.json").read_text())["error"]
        == "pod went away"
    )


def test_public_metrics_with_custom_url_and_only_its_profile(tmp_path, monkeypatch):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "my.yaml").write_text(
        yaml.safe_dump(
            {
                "kind": "MetricsProfile",
                "metadata": {"name": "my-up"},
                "spec": {"queries": {"up": 'up{job="$job"}'}},
            }
        )
    )
    from io import StringIO
    from urllib.parse import parse_qs, urlsplit

    requests = []

    def query(req, **kw):
        requests.append(parse_qs(urlsplit(req.full_url).query)["query"])
        return StringIO(
            json.dumps(
                {
                    "status": "success",
                    "data": {
                        "resultType": "matrix",
                        "result": [
                            {"metric": {"job": "engine"}, "values": [[1796119200, "1"]]}
                        ],
                    },
                }
            )
        )

    monkeypatch.setattr("benchflow.metrics.prometheus.urllib.request.urlopen", query)
    root = tmp_path / "result"
    result = CliRunner().invoke(
        cli,
        [
            "collect",
            "metrics",
            "--profiles-dir",
            str(profiles),
            "--metrics-profile",
            "my-up",
            "--prometheus-url",
            "https://monitor.example",
            "--query-value",
            "job=engine",
            "--bundle",
            str(root),
            "--start",
            START,
            "--end",
            END,
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0 and requests == [['up{job="engine"}']]
    assert load_bundle(root).steps == {"collect-metrics": "succeeded"}
    assert (root / "metrics/archive_index.json").is_file()


def test_zero_gpu_operations_require_the_target_capacity_check(monkeypatch):
    monkeypatch.setattr(kueue, "require_any_command", lambda *args: "kubectl")
    with patch.object(kueue, "run_command") as apply:
        kueue.ensure_cluster_queue_resources(
            namespace="team", cluster_name="remote", gpu_capacity=8
        )
    queue = next(
        doc
        for doc in yaml.safe_load_all(apply.call_args.kwargs["input_text"])
        if doc["kind"] == "ClusterQueue"
    )
    assert queue["spec"]["admissionChecksStrategy"]["admissionChecks"] == [
        {"name": kueue.REMOTE_CAPACITY_ADMISSION_CHECK}
    ]


def test_collectors_use_the_measured_workload_on_an_experiment_owned_release(
    tmp_path, monkeypatch
):
    from benchflow.config.inputs import resolve_inputs
    from benchflow.toolbox.run_bundle import prepare_bundle

    (owner,) = resolve_inputs(
        model="served",
        deployment_profile="vllm",
        benchmark_profile="guidellm-smoke",
        metrics_profile="default",
    )
    measured = benchmark_for_release(
        owner, resolve_benchmark_profile("aiperf-smoke", None)
    )
    root = tmp_path / "run"
    prepare_bundle(measured, root)
    monkeypatch.setattr(
        "benchflow.deployment_lifecycle.plan_for_reference",
        lambda ref, namespace: owner,
    )
    collected = []

    def record(plan, **kwargs):
        collected.append(plan.to_dict())
        return root

    monkeypatch.setattr("benchflow.toolbox.artifacts.collect_plan_artifacts", record)
    monkeypatch.setattr("benchflow.toolbox.metrics.collect_plan_metrics", record)
    for command in ("artifacts", "metrics"):
        result = CliRunner().invoke(
            cli,
            ["collect", command, "--deployment-ref", "retained", "--bundle", str(root)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
    assert collected == [measured.to_dict(), measured.to_dict()]
    assert owner.benchmark.tool == "guidellm"


def test_measured_release_refuses_another_owner_for_either_collector(
    release, tmp_path, monkeypatch
):
    from dataclasses import replace
    from benchflow.toolbox.run_bundle import prepare_bundle

    root = tmp_path / "measurement"
    measured = benchmark_for_release(
        release, resolve_benchmark_profile("guidellm-smoke", None)
    )
    prepare_bundle(measured, root)
    other = replace(
        release, deployment=replace(release.deployment, release_name="other-server")
    )
    monkeypatch.setattr(
        "benchflow.deployment_lifecycle.plan_for_reference",
        lambda ref, namespace: other,
    )
    for command in ("artifacts", "metrics"):
        args = ["collect", command, "--deployment-ref", "other", "--bundle", str(root)]
        result = CliRunner().invoke(cli, args)
        assert isinstance(result.exception, ValidationError)
        assert "different deployment" in str(result.exception)
    assert not (root / "collection").exists()


def test_independent_collection_can_extend_a_target_download_directory(tmp_path):
    from benchflow.kube.executors import _job_journal

    root = tmp_path / "release"
    root.mkdir()
    _job_journal(
        root, update={"weights": {"job_kind": "download", "materialized": True}}
    )
    (root / "deployment-ref.json").write_text('{"release":"served"}')

    def collect(stage, _):
        (stage / "logs").mkdir()
        (stage / "logs/server.log").write_text("started")

    collect_into_bundle(
        root,
        "collect-artifacts",
        inputs={"release": "served"},
        evidence=("logs",),
        collect=collect,
    )
    assert load_bundle(root).evidence == {
        "metadata": "metadata",
        "deployment-ref.json": "deployment-ref.json",
        "logs": "logs",
        "collection": "collection",
    }


def test_supplementary_query_window_does_not_invent_imported_measurement_times(
    tmp_path,
):
    root = tmp_path / "import"
    root.mkdir()
    original = BundleManifest(
        producer="lab", tool="guidellm", outcome="succeeded", evidence={}
    )
    write_manifest(root, original)
    called = []

    def query(stage, window):
        called.append(window)
        (stage / "metrics").mkdir()
        (stage / "metrics/response.json").write_text("{}")

    args = dict(
        inputs={"profile": "up"},
        evidence=("metrics",),
        collect=query,
        require_window=True,
    )
    collect_into_bundle(root, "collect-metrics", **args, start=START, end=END)
    collect_into_bundle(root, "collect-metrics", **args)
    assert load_bundle(root).measurement_window == {}
    assert called == [{"start": START, "end": END}]
    assert (
        json.loads((root / "collection/collect-metrics.json").read_text())["request"][
            "window"
        ]
        == called[0]
    )


def test_zero_gpu_admission_waits_for_the_named_check():
    workload = {
        "metadata": {"labels": {kueue.REQUESTED_GPUS_LABEL: "0"}},
        "status": {"conditions": [{"type": "Admitted", "status": "True"}]},
    }
    assert not kueue.workload_can_start(workload)
    assert kueue._workload_status_summary(workload)[0] == "Queued"
    workload["status"]["admissionChecks"] = [{"name": "other-check", "state": "Ready"}]
    assert not kueue.workload_can_start(workload)
    workload["status"]["admissionChecks"].append(
        {"name": kueue.REMOTE_CAPACITY_ADMISSION_CHECK, "state": "Ready"}
    )
    assert kueue.workload_can_start(workload)
