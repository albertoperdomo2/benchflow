"""Exercise the public standalone benchmark command with local process doubles."""

import json
from pathlib import Path

import pytest
import yaml

from benchflow.benchmark import aiperf, guidellm, inference_perf, runtime
from benchflow.benchmarks.metrics import read_metric_history
from benchflow.bundle import inspect_bundle, load_bundle
from benchflow.cli import main


ENDPOINT = "http://127.0.0.1:8137"
MODEL = "served/customer-model"


def _arguments(bundle, profile):
    return [
        "benchmark",
        "run",
        "--target-url",
        ENDPOINT,
        "--model",
        MODEL,
        "--benchmark-profile",
        profile,
        "--bundle",
        str(bundle),
    ]


@pytest.fixture(autouse=True)
def forbid_cluster_access(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("An endpoint-only benchmark consulted the cluster")

    monkeypatch.chdir(tmp_path)
    for boundary in (
        "benchflow.commands.execution._plan",
        "benchflow.kube.executors.select_executor",
        "benchflow.toolbox.platform.resolve_target_url",
        "benchflow.captures.enabled_captures",
    ):
        monkeypatch.setattr(boundary, forbidden)


@pytest.mark.parametrize(
    ("profile", "tool"),
    [
        ("guidellm-smoke", "guidellm"),
        ("aiperf-smoke", "aiperf"),
        ("agentx", "agentx"),
        ("inference-perf-smoke", "inference-perf"),
    ],
)
def test_standalone_endpoint_uses_native_adapter_and_records_only_known_metadata(
    profile, tool, tmp_path, monkeypatch
):
    root = tmp_path / "bundle"
    output = root / "benchmark"

    def guide(*, output_path, target, model, **kwargs):
        assert (target, model) == (ENDPOINT, MODEL)
        path = Path(output_path)
        path.write_text(
            json.dumps({"benchmarks": [{"metrics": {"request_totals": {"total": 3}}}]})
        )
        log = path.with_suffix(".log")
        log.write_text("finished")
        return str(path), str(log)

    def trace(command, **kwargs):
        assert command[0] == tool
        assert command[command.index("--url") + 1] == ENDPOINT
        assert command[command.index("--model") + 1] == MODEL
        assert command[command.index("--endpoint") + 1] == "/v1/chat/completions"
        (output / "profile_export_aiperf.json").write_text(
            json.dumps({"request_count": 3, "metadata": {"submission_valid": True}})
        )

    def inference(command, **kwargs):
        config = yaml.safe_load(Path(command[-1]).read_text())
        assert config["server"]["base_url"] == ENDPOINT
        assert config["server"]["model_name"] == MODEL
        reports = output / "reports"
        reports.mkdir()
        (reports / "summary_lifecycle_metrics.json").write_text(
            '{"successes":{"count":3}}'
        )

    monkeypatch.setattr(guidellm, "_configure_benchmark_runtime", lambda: {})
    monkeypatch.setattr(runtime, "run_guidellm_cli", guide)
    monkeypatch.setattr(aiperf, "require_command", lambda *_: None)
    monkeypatch.setattr(aiperf, "_configure_aiperf_runtime", lambda: {})
    monkeypatch.setattr(aiperf, "_run_subprocess", trace)
    monkeypatch.setattr(inference_perf, "require_command", lambda *_: None)
    monkeypatch.setattr(inference_perf, "_runtime_environment", lambda: {})
    monkeypatch.setattr(inference_perf, "_run_command", inference)
    assert main(_arguments(root, profile)) == 0

    data = load_bundle(root)
    assert data.model == MODEL and data.tool == tool
    assert data.tags["benchmark_profile"] == profile
    assert (
        "benchflow.plan.deployment_profile" not in data.tags
        and "deployment_profile" not in data.tags
    )
    assert data.params["target"] == ENDPOINT
    assert data.outcome == data.steps["benchmark"] == "succeeded"
    assert data.measurement_window["start"] <= data.measurement_window["end"]
    assert (data.accelerator, data.gpu_count, data.replicas, data.tp) == (None,) * 4
    assert "pp" not in data.params and "deployment_type" not in data.tags
    assert any(point.value == 3 for point in read_metric_history(root, data))
    inputs = json.loads((root / "metadata/endpoint-benchmark.json").read_text())
    assert inputs["endpoint"] == ENDPOINT
    assert inputs["profile"]["metadata"]["name"] == profile
    assert inputs["model"]["name"] == MODEL
    assert not (root / "metadata/run-plan.json").exists()
    discovered = inspect_bundle(root)
    assert (discovered.tool, discovered.model) == (tool, MODEL)
    assert discovered.tags["benchmark_profile"] == profile
    assert discovered.params["target"] == ENDPOINT
    assert main(["report", "run", str(root)]) == 0
    assert (root / "reports/run.html").stat().st_size > 0


def test_endpoint_inherited_profile_partial_output_and_local_publication(
    tmp_path, monkeypatch
):
    from mlflow import MlflowClient
    from benchflow.mlflow import download_bundle, publish_bundle

    extra = tmp_path / "profiles"
    extra.mkdir()
    (extra / "deployment.yaml").write_text(
        "kind: DeploymentProfile\nmetadata: {name: other-team}\nextends: missing-deployment\nspec: {}\n"
    )
    (extra / "local.yaml").write_text(
        yaml.safe_dump(
            {
                "apiVersion": "benchflow.io/v1alpha1",
                "kind": "BenchmarkProfile",
                "metadata": {"name": "local-smoke"},
                "extends": "aiperf-smoke",
                "spec": {"aiperf": {"request_count": 17}},
            }
        )
    )
    root = tmp_path / "failed"
    raw = root / "benchmark/profile_export_aiperf.json"
    calls = []

    def malformed(command, **kwargs):
        calls.append(command)
        assert command[command.index("--request-count") + 1] == "17"
        raw.write_text('{"request_count":')

    monkeypatch.setattr(aiperf, "require_command", lambda *_: None)
    monkeypatch.setattr(aiperf, "_configure_aiperf_runtime", lambda: {})
    monkeypatch.setattr(aiperf, "_run_subprocess", malformed)
    args = [*_arguments(root, "local-smoke"), "--profiles-dir", str(extra)]
    assert main(args) == 1
    data = load_bundle(root)
    assert data.outcome == "failed"
    assert data.error_summary and "Invalid JSON" in data.error_summary
    assert data.params["request_count"] == "17"
    assert main(args) == 1
    assert len(calls) == 1

    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    monkeypatch.delenv("MLFLOW_WORKSPACE", raising=False)
    monkeypatch.delenv("MLFLOW_WORKSPACE_STORE_URI", raising=False)
    client = MlflowClient(tracking_uri=uri)
    client.create_experiment(
        "endpoint", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    run_id = publish_bundle(root, tracking_uri=uri, experiment="endpoint")
    assert publish_bundle(root, tracking_uri=uri, experiment="endpoint") == run_id
    run = client.get_run(run_id)
    assert run.info.status == "FAILED"
    assert run.data.params["model"] == MODEL
    assert run.data.tags["benchmark_profile"] == "local-smoke"
    assert not {"accelerator", "tp", "pp", "replicas", "gpu_count"}.intersection(
        run.data.params
    )
    restored = download_bundle(run_id, tmp_path / "restored", tracking_uri=uri)
    assert (restored / "benchmark" / raw.name).read_bytes() == raw.read_bytes()
    assert (restored / "metadata/endpoint-benchmark.json").is_file()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--target-url", ENDPOINT, "--model", MODEL], "--benchmark-profile together"),
        (
            [
                "--target-url",
                "local-server",
                "--model",
                MODEL,
                "--benchmark-profile",
                "aiperf-smoke",
            ],
            "absolute HTTP",
        ),
        (
            [
                "--target-url",
                ENDPOINT,
                "--model",
                MODEL,
                "--benchmark-profile",
                "absent",
            ],
            "Unknown benchmark profile",
        ),
        (["--deployment-ref", "release", "--model", MODEL], "already selects"),
    ],
)
def test_invalid_endpoint_inputs_fail_before_creating_a_bundle(
    options, message, tmp_path, capsys
):
    root = tmp_path / "bundle"
    assert main(["benchmark", "run", "--bundle", str(root), *options]) != 0
    captured = capsys.readouterr()
    assert message in captured.out + captured.err
    assert not root.exists()


def test_fixed_gpu_replay_requires_placement_before_creating_endpoint_bundle(
    tmp_path, capsys
):
    profiles = Path(__file__).resolve().parents[1] / "studies/profiles/benchmark"
    root = tmp_path / "bundle"
    args = _arguments(root, "kv-fallback-v5-qwen-p960-t2048-replay2-s42")
    assert main([*args, "--profiles-dir", str(profiles)]) == 1
    captured = capsys.readouterr()
    assert "verify the reserved physical GPUs" in captured.out + captured.err
    assert not root.exists()


def test_standalone_refuses_an_existing_release_or_redirected_metadata(tmp_path):
    root = tmp_path / "release"
    root.mkdir()
    (root / "deployment-ref.json").write_text('{"release":"team-a"}')
    assert main(_arguments(root, "guidellm-smoke")) == 1
    assert not (root / "metadata/endpoint-benchmark.json").exists()

    redirected = tmp_path / "redirected"
    redirected.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (redirected / "metadata").symlink_to(outside, target_is_directory=True)
    assert main(_arguments(redirected, "guidellm-smoke")) == 1
    assert not any(outside.iterdir())


def test_check_runs_without_a_plan_profile_bundle_or_load_generator(
    tmp_path, monkeypatch, capsys
):
    from io import BytesIO
    import urllib.request

    calls = []

    def serve(request, **_):
        calls.append((request.get_method(), request.full_url, request.data))
        data = (
            {"data": [{"id": MODEL}]}
            if request.data is None
            else {"choices": [{"text": "hello"}]}
        )

        class Reply(BytesIO):
            status = 200

        return Reply(json.dumps(data).encode())

    monkeypatch.setattr(urllib.request, "urlopen", serve)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "absent"))
    monkeypatch.setenv("BENCHFLOW_PROFILES_PATH", str(tmp_path / "absent"))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://unreachable.invalid")
    args = ["benchmark", "check", "--target-url", f"{ENDPOINT}/proxy/v1/"]
    assert main(args) == 0
    assert capsys.readouterr().out.splitlines() == [MODEL]
    assert [(method, url) for method, url, _ in calls] == [
        ("GET", f"{ENDPOINT}/proxy/v1/models")
    ]
    assert main([*args, "--model", MODEL]) == 0
    assert "Text completion succeeded" in capsys.readouterr().out
    assert calls[-1][:2] == ("POST", f"{ENDPOINT}/proxy/v1/completions")
    assert json.loads(calls[-1][2])["model"] == MODEL
    assert not list(tmp_path.iterdir())


def test_same_endpoint_accepts_versioned_url_at_service_boundary(tmp_path, monkeypatch):
    from benchflow.config.inputs import resolve_endpoint_benchmark
    from benchflow.contracts import BenchmarkOutcome
    from benchflow.toolbox import benchmark

    endpoint = resolve_endpoint_benchmark(ENDPOINT + "/v1/", MODEL, "guidellm-smoke")
    root = tmp_path / "run"

    def complete(_plan, *, target_url, **_):
        assert target_url == ENDPOINT
        return BenchmarkOutcome("2026-01-01T10:00:00Z", "2026-01-01T10:00:01Z")

    monkeypatch.setattr(benchmark, "_execute_local", complete)
    benchmark.run_plan_benchmark(endpoint, bundle=root, target_url=ENDPOINT + "/v1")
    assert load_bundle(root).outcome == "succeeded"
