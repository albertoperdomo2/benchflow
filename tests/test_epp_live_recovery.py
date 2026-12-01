from __future__ import annotations

import json
import sys
import shutil
import subprocess
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from benchflow.cluster import CommandError
from benchflow.deploy.llmd import _patch_recipe_gateway, _patch_scheduler_values
from benchflow.loaders import ProfileCatalog, load_experiment, load_run_plan_data
from benchflow.matrix import resolve_experiment_matrix
from benchflow.serving_diagnostics import (
    _watch_command,
    ServingDiagnosticsSession,
    gateway_access_log_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
NODE = "diadochos-hqxzk-gpu-h100-gjfjh"


@pytest.fixture(scope="module")
def plans():
    return resolve_experiment_matrix(
        load_experiment(
            ROOT / "experiments/llm-d/epp-tracing/epp-tracing-v1-remaining.yaml"
        ),
        ProfileCatalog.load(ROOT / "profiles"),
    )


def test_five_run_cohort_roundtrip_and_pinned_router_values(plans, tmp_path):
    assert len(plans) == 5
    assert [p.profiles.metrics for p in plans] == [
        "epp-tracing-off",
        "epp-tracing-one-percent",
        "epp-tracing-ten-percent",
        "epp-tracing-full",
        "epp-tracing-full-pprof",
    ]
    for index, plan in enumerate(plans):
        assert load_run_plan_data(plan.to_dict()).deployment == plan.deployment
        assert plan.deployment.runtime.replicas == 8
        assert plan.deployment.runtime.image == "vllm/vllm-openai:v0.27.0"
        assert plan.deployment.scheduler_image.endswith(":v1.0.0")
        assert plan.deployment.options["request_diagnostics"] is True
        assert plan.deployment.options["epp_node_name"] == NODE
        assert plan.mlflow.tags["rerun_batch"] == "live-fixed-epp-diagnostics-20261130"
        assert plan.profiles.benchmark == "guidellm-epp-tracing-rate-400-200-100"
        terms = plan.deployment.runtime.affinity["nodeAffinity"][
            "requiredDuringSchedulingIgnoredDuringExecution"
        ]["nodeSelectorTerms"]
        assert (
            "diadochos-hqxzk-gpu-h100-mt46x"
            in terms[0]["matchExpressions"][0]["values"]
        )
        path = tmp_path / f"router-{index}.yaml"
        path.write_text("router: {}\n")
        _patch_scheduler_values(plan, path, recipe_layout=True, router_chart=True)
        values = yaml.safe_load(path.read_text())["router"]
        expressions = values["epp"]["affinity"]["nodeAffinity"][
            "requiredDuringSchedulingIgnoredDuringExecution"
        ]["nodeSelectorTerms"][0]["matchExpressions"]
        assert {
            "key": "kubernetes.io/hostname",
            "operator": "In",
            "values": [NODE],
        } in expressions
        assert values["tracing"]["enabled"] == (index != 0)
        assert values["epp"]["flags"]["enable-pprof"] == (index == 4)


def test_final_three_preserves_clean_reference_runs_and_serving_configuration(plans):
    final = resolve_experiment_matrix(
        load_experiment(
            ROOT / "experiments/llm-d/epp-tracing/epp-tracing-v1-final-three.yaml"
        ),
        ProfileCatalog.load(ROOT / "profiles"),
    )
    assert [p.profiles.metrics for p in final] == [
        "epp-tracing-ten-percent",
        "epp-tracing-full",
        "epp-tracing-full-pprof",
    ]
    for previous, current in zip(plans[2:], final, strict=True):
        assert current.profiles.deployment == previous.profiles.deployment
        assert current.benchmark == previous.benchmark
        assert current.deployment.runtime == previous.deployment.runtime
        assert current.deployment.options == previous.deployment.options
        assert (
            current.mlflow.tags["comparison_cohort"]
            == previous.mlflow.tags["comparison_cohort"]
        )
        assert (
            current.mlflow.tags["reference_off_run_id"]
            == "a6adc07ec4044381b725739674b6b984"
        )
        assert (
            current.mlflow.tags["reference_one_percent_run_id"]
            == "765e1c4128554736940f70e8ef2d9cf1"
        )


def test_gateway_logging_is_release_scoped_and_in_kustomization(plans, tmp_path):
    plan = plans[0]
    base = tmp_path / "base"
    gateway = tmp_path / "istio"
    base.mkdir()
    gateway.mkdir()
    manifest = {
        "apiVersion": "gateway.networking.k8s.io/v1",
        "kind": "Gateway",
        "metadata": {"name": "llm-d-inference-gateway"},
        "spec": {
            "gatewayClassName": "istio",
            "listeners": [{"name": "http", "port": 80, "protocol": "HTTP"}],
        },
    }
    (base / "gateway.yaml").write_text(yaml.safe_dump(manifest))
    (gateway / "gateway.yaml").write_text(yaml.safe_dump(manifest))
    (gateway / "configmap.yaml").write_text(
        "apiVersion: v1\nkind: ConfigMap\nmetadata: {name: original}\n"
    )
    (gateway / "kustomization.yaml").write_text("resources: [../base]\n")
    _patch_recipe_gateway(plan, gateway)
    resources = yaml.safe_load((gateway / "kustomization.yaml").read_text())[
        "resources"
    ]
    assert "benchflow-access-logs.yaml" in resources
    log_config = yaml.safe_load((gateway / "benchflow-access-logs.yaml").read_text())
    assert log_config == gateway_access_log_manifest(plan)
    assert (
        log_config["metadata"]["labels"]["benchflow.io/release"]
        == plan.deployment.release_name
    )
    gateway_name = yaml.safe_load((gateway / "gateway.yaml").read_text())["metadata"][
        "name"
    ]
    assert log_config["spec"]["workloadSelector"]["labels"] == {
        "gateway.networking.k8s.io/gateway-name": gateway_name
    }
    fields = log_config["spec"]["configPatches"][0]["patch"]["value"]["typed_config"][
        "access_log"
    ][0]["typed_config"]["log_format"]["json_format"]
    assert fields["response_flags"] == "%RESPONSE_FLAGS%"
    assert fields["response_code_details"] == "%RESPONSE_CODE_DETAILS%"
    assert fields["upstream_host"] == "%UPSTREAM_HOST%"


def _pod(plan, suffix, container):
    return {
        "metadata": {
            "name": f"{plan.deployment.release_name}-{suffix}",
            "uid": suffix,
            "labels": {"benchflow.io/release": plan.deployment.release_name},
        },
        "spec": {
            "nodeName": NODE,
            "containers": [
                {
                    "name": container,
                    "env": [{"name": "SECRET", "value": "do-not-capture-this"}],
                }
            ],
        },
        "status": {
            "phase": "Running",
            "conditions": [{"type": "Ready", "status": "True"}],
            "containerStatuses": [
                {"name": container, "ready": True, "restartCount": 0}
            ],
        },
    }


@pytest.fixture
def fake_oc(plans, tmp_path, monkeypatch):
    plan = deepcopy(plans[0])
    plan.deployment.runtime.replicas = 1
    pods = [
        _pod(plan, "model", "modelserver"),
        _pod(plan, "epp", "epp"),
        _pod(plan, "gateway", "istio-proxy"),
    ]
    payload = {
        "pods": {"metadata": {"resourceVersion": "100"}, "items": pods},
        "endpoints": {"metadata": {"resourceVersion": "200"}, "items": []},
        "config": gateway_access_log_manifest(plan),
    }
    fixture = tmp_path / "api.json"
    fixture.write_text(json.dumps(payload))
    executable = tmp_path / "oc"
    executable.write_text(
        f"#!{sys.executable}\n"
        + """
import json, os, sys, time
from pathlib import Path
payload = json.loads(Path(os.environ["TEST_DIAGNOSTICS_API"]).read_text())
args = sys.argv[1:]
if args[0] == "exec":
    print(json.dumps({} if os.environ.get("TEST_BAD_GATEWAY") else payload["config"]))
elif args[0] == "logs":
    assert "--follow" in args and "--tail=-1" in args
    assert any(arg.startswith("--since-time=") for arg in args)
    print("full-window-log-start", flush=True)
    if "istio-proxy" in args:
        release = payload["config"]["metadata"]["labels"]["benchflow.io/release"]
        print("2026-11-30T00:00:00Z " + json.dumps({"benchflow_release": release, "response_code": 503, "response_flags": "UH", "response_code_details": "no_healthy_upstream"}), flush=True)
    if os.environ.get("TEST_LOG_ENDS") and "istio-proxy" in args:
        sys.exit(0)
    while True:
        time.sleep(1)
elif any(arg.startswith("--raw=") for arg in args):
    from urllib.parse import urlparse, parse_qs
    url = urlparse(next(arg.split("=", 1)[1] for arg in args if arg.startswith("--raw=")))
    query = parse_qs(url.query)
    assert query["watch"] == ["true"]
    assert query["resourceVersion"] == (["100"] if url.path.endswith("/pods") else ["200"])
    if os.environ.get("TEST_WATCH_ENDS"):
        print("watch authentication failed", file=sys.stderr, flush=True)
        sys.exit(1)
    if url.path.endswith("/pods"):
        pod = payload["pods"]["items"][0]
        pod["status"]["conditions"][0]["status"] = "False"
        if os.environ.get("TEST_RESTART"):
            pod["status"]["containerStatuses"][0]["restartCount"] = 1
        print(json.dumps({"type": "MODIFIED", "object": pod}, indent=2), flush=True)
        unrelated = {"metadata": {"name": "unrelated", "uid": "not-ours"}, "status": {"phase": "Running"}}
        print(json.dumps({"type": "MODIFIED", "object": unrelated}), flush=True)
    while True:
        time.sleep(1)
else:
    kind = args[1]
    if kind == "deployments":
        print('{"items": []}')
    else:
        print(json.dumps(payload["pods" if kind == "pods" else "endpoints"]))
"""
    )
    executable.chmod(0o755)
    monkeypatch.setenv("TEST_DIAGNOSTICS_API", str(fixture))
    monkeypatch.setattr(
        "benchflow.serving_diagnostics.require_any_command", lambda *_: str(executable)
    )
    return plan


def _wait_for_watch(session):
    deadline = time.monotonic() + 5
    path = session.output_dir / "pods.log"
    while time.monotonic() < deadline:
        if path.exists() and path.read_text().strip():
            return
        time.sleep(0.02)
    pytest.fail("fake Kubernetes watch did not produce its readiness event")


def test_full_window_streaming_and_native_readiness_events(fake_oc, tmp_path):
    session = ServingDiagnosticsSession(fake_oc, tmp_path / "results")
    session.start()
    _wait_for_watch(session)
    session.finish()
    status = json.loads((session.output_dir / "status.json").read_text())
    assert status["status"] == "complete"
    assert status["gateway_http_5xx"] == 1
    error = json.loads((session.output_dir / "gateway-http-errors.jsonl").read_text())
    assert error["response_flags"] == "UH"
    assert error["response_code_details"] == "no_healthy_upstream"
    events = [
        json.loads(line)
        for line in (session.output_dir / "pods.log").read_text().splitlines()
    ]
    assert len(events) == 1
    assert events[0]["object"]["conditions"][0]["status"] == "False"
    assert "do-not-capture-this" not in "".join(
        p.read_text() for p in session.output_dir.iterdir()
    )
    assert all(process.poll() is not None for _, process, _ in session._processes)
    for pod in status["pods"]:
        name = pod["name"]
        container = pod["containers"][0]["name"]
        assert (
            "full-window-log-start"
            in (session.output_dir / f"{name}.{container}.log").read_text()
        )


@pytest.mark.parametrize(
    "setting", ["TEST_LOG_ENDS", "TEST_RESTART", "TEST_WATCH_ENDS"]
)
def test_incomplete_capture_fails_and_keeps_diagnostics(
    fake_oc, tmp_path, monkeypatch, setting
):
    monkeypatch.setenv(setting, "1")
    session = ServingDiagnosticsSession(fake_oc, tmp_path / "results")
    if setting in {"TEST_LOG_ENDS", "TEST_WATCH_ENDS"}:
        with pytest.raises(CommandError, match="diagnostics incomplete"):
            session.start()
    else:
        session.start()
        _wait_for_watch(session)
        with pytest.raises(CommandError, match="diagnostics incomplete"):
            session.finish()
    assert (
        json.loads((session.output_dir / "status.json").read_text())["status"]
        == "incomplete"
    )
    assert all(process.poll() is not None for _, process, _ in session._processes)


def test_missing_gateway_configuration_stops_before_load(
    fake_oc, tmp_path, monkeypatch
):
    monkeypatch.setenv("TEST_BAD_GATEWAY", "1")
    session = ServingDiagnosticsSession(fake_oc, tmp_path / "results")
    with pytest.raises(
        CommandError, match="required release-scoped access log configuration"
    ):
        session.start()
    assert all(process.poll() is not None for _, process, _ in session._processes)
    assert (session.output_dir / "status.json").exists()


def test_cleanup_removes_only_release_filter_even_without_helm_release(
    plans, monkeypatch
):
    from benchflow.cleanup import llmd

    commands = []
    monkeypatch.setattr(llmd, "require_command", lambda *_: None)
    monkeypatch.setattr(llmd, "require_any_command", lambda *_: "oc")
    monkeypatch.setattr(llmd, "run_json_command", lambda *_: [])
    monkeypatch.setattr(llmd, "_stale_helm_release_names", lambda *_: set())
    monkeypatch.setattr(llmd, "_delete_storage_offloading_pvc", lambda *_, **__: False)
    monkeypatch.setattr(llmd, "_delete_runtime_pvcs", lambda *_, **__: None)
    monkeypatch.setattr(
        llmd,
        "run_command",
        lambda cmd, **_: (
            commands.append(cmd) or SimpleNamespace(returncode=0, stdout="", stderr="")
        ),
    )
    llmd.cleanup_llmd(plans[0])
    expected = gateway_access_log_manifest(plans[0])["metadata"]["name"]
    filters = [c for c in commands if "envoyfilter" in c]
    assert len(filters) == 1
    assert expected in filters[0]


def test_diagnostics_upload_keeps_event_streams_and_metadata_together():
    from benchflow.mlflow_upload import _benchmark_workspace_artifact_root

    for path in [
        "diagnostics/serving/status.json",
        "diagnostics/serving/pods.log",
        "diagnostics/serving/gateway-http-errors.jsonl",
    ]:
        assert _benchmark_workspace_artifact_root(Path(path)) == "benchmark"


@pytest.mark.parametrize(
    "outcome", ["success", "benchmark-failure", "interrupted", "capture-failure"]
)
def test_toolbox_starts_and_stops_both_capture_sessions(
    plans, tmp_path, monkeypatch, outcome
):
    from benchflow.toolbox import benchmark
    from benchflow.benchmark.common import BenchmarkRunFailed

    events = []

    class Diagnostics:
        def __init__(self, *_):
            pass

        def start(self):
            events.append("diagnostics-start")

        def finish(self):
            events.append("diagnostics-finish")
            if outcome == "capture-failure":
                raise CommandError("missing log window")

    class Pprof:
        def __init__(self, *_):
            pass

        def start(self):
            events.append("pprof-start")

        def finish(self, _):
            events.append("pprof-finish")

    def run(**kwargs):
        kwargs["on_load_generator_launch"]()
        if outcome == "benchmark-failure":
            raise BenchmarkRunFailed(
                "original benchmark error", run_id="run-id", end_time="end"
            )
        if outcome == "interrupted":
            raise KeyboardInterrupt()
        return "run-id", "start", "end"

    monkeypatch.setattr(benchmark, "ServingDiagnosticsSession", Diagnostics)
    monkeypatch.setattr(benchmark, "EppPprofSession", Pprof)
    monkeypatch.setattr(benchmark, "run_benchmark", run)
    kwargs = dict(
        plan=plans[-1],
        target_url="http://localhost:8000",
        output_dir=tmp_path,
        enable_mlflow=False,
    )
    if outcome == "success":
        assert benchmark.run_plan_benchmark(**kwargs).run_id == "run-id"
    elif outcome == "interrupted":
        with pytest.raises(KeyboardInterrupt):
            benchmark.run_plan_benchmark(**kwargs)
    else:
        with pytest.raises(
            BenchmarkRunFailed,
            match="original benchmark error"
            if outcome == "benchmark-failure"
            else "capture requirement failed",
        ) as failure:
            benchmark.run_plan_benchmark(**kwargs)
        assert failure.value.run_id == "run-id"
    assert events == [
        "diagnostics-start",
        "pprof-start",
        "diagnostics-finish",
        "pprof-finish",
    ]


@pytest.mark.parametrize("kind", ["pods", "endpointslices.discovery.k8s.io"])
def test_native_watch_argv_is_accepted_by_real_client(kind):
    client = shutil.which("oc") or shutil.which("kubectl")
    if client is None:
        pytest.skip("oc/kubectl is not installed")
    command = _watch_command(client, "benchflow", kind, "12345")
    # Exercise the actual CLI parser, without using user credentials or a
    # production API. An unreachable local endpoint must fail after parsing.
    result = subprocess.run(
        [
            *command,
            "--kubeconfig=/dev/null",
            "--server=http://127.0.0.1:1",
            "--request-timeout=1s",
        ],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode != 0
    assert "unknown flag" not in result.stderr
    assert "--resource-version" not in command
