from __future__ import annotations

import copy
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from benchflow import captures
from benchflow.cli import cli
from benchflow.benchmark import runtime
from benchflow.deploy.llmd import _patch_recipe_modelserver_overlay
from benchflow.loaders import ProfileCatalog, load_experiment, load_run_plan_data
from benchflow.matrix import resolve_experiment_matrix
from benchflow.mlflow.artifacts import _benchmark_workspace_artifact_root
from benchflow.models import ProfilingSpec, ValidationError
from benchflow.profiling import nsys
from benchflow.profiling.nsys_report import analyze_capture
from benchflow.renderers.deployment import (
    render_vllm_manifests,
    render_rhoai_manifest,
)
from benchflow.toolbox import benchmark as toolbox

ROOT = Path(__file__).resolve().parents[1]


def test_smoke_cli_preserves_nsys_backend_and_capture_duration(
    tmp_path, monkeypatch, replay_origins
):
    # This test exercises the profiling settings through the sealed CLI. The
    # recipe/Helm integration tests exercise the resolution of these inputs.
    from benchflow.replay import llmd, locking

    monkeypatch.setattr(locking, "resolve_commit", lambda *args: "b" * 40)
    chart = {
        "path": "router-chart.tgz",
        "size": 1,
        "sha256": "c" * 64,
        "source": "oci://registry.example/charts/router",
        "version": "1.0",
    }
    monkeypatch.setattr(
        llmd,
        "prepare_llmd",
        lambda plan, git, cache, **kw: ({**git, "chart": chart}, []),
    )
    experiment = yaml.safe_load(
        (ROOT / "experiments/smoke/qwen3-06b-llm-d-nsys-smoke.yaml").read_text()
    )
    experiment["spec"]["execution"]["profiling"]["duration_seconds"] = 17
    path = tmp_path / "smoke.yaml"
    path.write_text(yaml.safe_dump(experiment))
    result = CliRunner().invoke(
        cli,
        [
            "experiment",
            "render",
            str(path),
            "--benchflow-image",
            "ghcr.io/albertoperdomo2/benchflow:test",
        ],
    )
    assert result.exit_code == 0, result.output
    manifest = yaml.safe_load(result.output)
    payload = next(
        p["value"] for p in manifest["spec"]["params"] if p["name"] == "RUN_PLAN"
    )
    plan = load_run_plan_data(json.loads(payload))
    assert plan.execution.profiling.enabled
    assert plan.execution.profiling.backend == "nsys"
    assert plan.execution.profiling.duration_seconds == 17
    assert plan.deployment.runtime.replicas == 1
    assert plan.deployment.runtime.tensor_parallelism == 1
    assert plan.benchmark.guidellm.pre_warmup.enabled
    assert plan.stages.cleanup


@pytest.fixture
def plan():
    plan = resolve_experiment_matrix(
        load_experiment(ROOT / "experiments/vllm/inkling2-kv-offload-regression.yaml"),
        ProfileCatalog.load(ROOT / "profiles"),
    )[0]
    plan.execution.profiling = ProfilingSpec(
        enabled=True, backend="nsys", duration_seconds=1
    )
    return plan


@pytest.mark.parametrize(
    "raw",
    [
        {"backend": "bad"},
        {"duration_seconds": True},
        {"duration_seconds": 0},
        {"duration_seconds": 301},
        {"duration_seconds": "30"},
        {"backend": "nsys", "idle_seconds": 2},
    ],
)
def test_invalid_config(raw):
    with pytest.raises(ValidationError):
        ProfilingSpec.from_dict(raw)


def test_legacy_defaults_and_round_trip(plan):
    assert ProfilingSpec.from_dict({"enabled": True}).backend == "torch"
    assert (
        load_run_plan_data(plan.to_dict()).execution.profiling
        == plan.execution.profiling
    )


def test_matrix_keeps_nsys_configuration():
    experiment = load_experiment(
        ROOT / "experiments/vllm/inkling2-kv-offload-regression.yaml"
    )
    experiment.spec.execution.profiling = ProfilingSpec(
        enabled=True, backend="nsys", duration_seconds=17
    )
    for resolved in resolve_experiment_matrix(
        experiment, ProfileCatalog.load(ROOT / "profiles")
    ):
        assert resolved.execution.profiling.duration_seconds == 17
        assert resolved.execution.profiling.backend == "nsys"


def _assert_instrumented(container, spec):
    assert container["command"] == ["/bin/sh", "-ec"]
    assert "--trace=cuda,nvtx,osrt,nccl" in container["args"][0]
    # nsys launch exits when it sees these; they belong to nsys start.
    assert "--sample" not in container["args"][0]
    assert "--cpuctxsw" not in container["args"][0]
    assert "--trace-fork-before-exec=true" not in container["args"][0]
    assert "--kill" not in container["args"][0]
    assert any(item["name"] == "BENCHFLOW_NSYS_RELEASE" for item in container["env"])
    init = next(
        item
        for item in spec["initContainers"]
        if item["name"] == "benchflow-nsys-install"
    )
    assert init["image"] == nsys.NSYS_IMAGE
    assert not init.get("securityContext", {}).get("privileged")


def test_distributed_wrap_preserves_rank_dispatch(plan):
    sts = render_vllm_manifests(plan)[0]
    spec = sts["spec"]["template"]["spec"]
    container = spec["containers"][0]
    _assert_instrumented(container, spec)
    assert container["args"][2:4] == ["/bin/sh", "-c"]
    assert "--headless" in container["args"][4]
    assert ["vllm", "serve"] == container["args"][6:8]
    assert "--nnodes=2" in container["args"]


@pytest.mark.parametrize("mode", ["distributed-default", "isvc"])
def test_rhoai_renders_without_torch_patch(plan, mode):
    plan.deployment.platform = "rhoai"
    plan.deployment.mode = mode
    plan.deployment.runtime.tensor_parallelism = 4
    manifest = render_rhoai_manifest(plan)
    spec = (
        manifest["spec"]["predictor"]
        if mode == "isvc"
        else manifest["spec"]["template"]
    )
    container = spec["containers"][0]
    _assert_instrumented(container, spec)
    assert not any(item["name"] == "VLLM_PROFILER_RANGES" for item in container["env"])
    assert not any(volume["name"] == "vllm-profiler" for volume in spec["volumes"])


def test_llmd_router_recipe_instruments_modelserver(plan, tmp_path):
    plan.deployment.platform = "llm-d"
    plan.deployment.mode = "approximate-prefix-cache"
    plan.deployment.runtime.tensor_parallelism = 4
    (tmp_path / "kustomization.yaml").write_text("resources: []\nlabels: []\n")
    (tmp_path / "patch-vllm.yaml").write_text(
        yaml.safe_dump(
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {"name": "decode"},
                "spec": {
                    "template": {"spec": {"containers": [{"name": "modelserver"}]}}
                },
            }
        )
    )
    _patch_recipe_modelserver_overlay(plan, tmp_path)
    rendered = yaml.safe_load((tmp_path / "patch-vllm.yaml").read_text())
    spec = rendered["spec"]["template"]["spec"]
    container = spec["containers"][0]
    _assert_instrumented(container, spec)


def test_disabled_instrumentation_is_noop(plan):
    plan.execution.profiling.enabled = False
    container = {"name": "vllm", "command": ["vllm", "serve"], "args": ["model"]}
    pod = {"containers": [container]}
    original = copy.deepcopy(pod)
    nsys.instrument(container, pod, plan)
    assert pod == original


def test_install_leaves_volume_root_permissions_untouched(plan, tmp_path):
    container = {"name": "vllm", "command": ["vllm", "serve"]}
    spec = {}
    nsys.instrument(container, spec, plan)
    init = spec["initContainers"][0]
    source = tmp_path / "source"
    source.mkdir()
    binary = source / "nsys"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o700)
    library = source / ".library"
    library.write_text("library")
    library.chmod(0o600)
    volume = tmp_path / "tools"
    volume.mkdir()
    commands = tmp_path / "commands"
    commands.mkdir()
    # Model a writable kubelet-owned volume root that the init UID cannot chmod.
    chmod = commands / "chmod"
    chmod.write_text(
        "#!/bin/sh\nfor path do\n"
        '  if [ "$path" = "$VOLUME_ROOT" ]; then exit 1; fi\n'
        'done\nexec /bin/chmod "$@"\n'
    )
    chmod.chmod(0o755)
    subprocess.run(
        [*init["command"], init["args"][0].replace("/tools", str(volume))],
        env={
            "NSYS_INSTALL_DIR": str(source),
            "VOLUME_ROOT": str(volume),
            "PATH": f"{commands}:{os.environ['PATH']}",
        },
        check=True,
        capture_output=True,
        text=True,
    )
    assert (volume / "benchflow-nsys").resolve() == volume / "nsys"
    assert (volume / "nsys").stat().st_mode & 0o005 == 0o005
    assert (volume / ".library").stat().st_mode & 0o004


@pytest.mark.parametrize("change", ["agentx", "ray", "fork", "inference-sim"])
def test_unsupported_paths_fail_explicitly(plan, change):
    if change == "agentx":
        plan.benchmark.tool = "agentx"
    elif change == "ray":
        plan.deployment.runtime.vllm_args.append("--distributed-executor-backend=ray")
    elif change == "fork":
        plan.deployment.runtime.env["VLLM_WORKER_MULTIPROC_METHOD"] = "fork"
    else:
        plan.deployment.runtime.image = "ghcr.io/llm-d/llm-d-inference-sim:v1.0.0"
    with pytest.raises(ValidationError):
        nsys.validate(plan)


def test_launch_wrapper_preserves_application_argv_and_environment(plan, tmp_path):
    container = {"name": "vllm", "command": ["echo"], "args": ["a b", "--model=x"]}
    spec = {}
    nsys.instrument(container, spec, plan)
    recorder = tmp_path / "nsys"
    recorder.write_text(
        f"#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    recorder.chmod(0o755)
    script = container["args"][0].replace(nsys.BINARY, str(recorder))
    result = subprocess.run(
        ["/bin/sh", "-ec", script, *container["args"][1:]],
        env={**os.environ, "BENCHFLOW_NSYS_DIR": str(tmp_path / "state")},
        check=True,
        capture_output=True,
        text=True,
    )
    argv = json.loads(result.stdout)
    assert argv[-3:] == ["echo", "a b", "--model=x"]
    assert argv[:2] == ["launch", "--session-new=benchflow"]


def _database(path, gpus=2):
    path.mkdir(parents=True, exist_ok=True)
    (path / "capture.nsys-rep").write_bytes(b"report")
    with sqlite3.connect(path / "capture.sqlite") as db:
        db.execute("CREATE TABLE StringIds(id INTEGER, value TEXT)")
        db.execute("INSERT INTO StringIds VALUES(1, 'kernel <name>')")
        db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid INTEGER, deviceId INTEGER, start INTEGER, end INTEGER, demangledName INTEGER)"
        )
        for gpu in range(gpus):
            db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?, ?, 10, 20, 1)",
                (100 + gpu, gpu),
            )
        db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(copyKind INTEGER, deviceId INTEGER, start INTEGER, end INTEGER, bytes INTEGER)"
        )
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(1, 0, 10, 20, 1024)")


def test_sqlite_analysis_and_missing_telemetry(tmp_path):
    _database(tmp_path)
    report = analyze_capture(tmp_path, expected_gpus=2)
    assert report["status"] == "complete"
    assert report["observed_worker_processes"] == 2
    assert report["copy_bytes"] == 1024
    assert "cuda-api" in report["missing_event_families"]
    assert "kernel <name>" in (tmp_path / "kernels.csv").read_text()
    assert (tmp_path / "worker-coverage.csv").exists()


def test_partial_worker_coverage_fails(tmp_path):
    _database(tmp_path, gpus=1)
    with pytest.raises(ValueError, match="incomplete CUDA coverage"):
        analyze_capture(tmp_path, expected_gpus=2)


def test_nsys_artifacts_stay_together():
    for name in (
        "capture.nsys-rep",
        "capture.sqlite",
        "kernels.csv",
        "index.html",
        "summary.json",
    ):
        assert (
            _benchmark_workspace_artifact_root(Path("profiling/nsys") / name)
            == "benchmark"
        )


def test_post_warmup_hook_order(monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr(
        runtime, "_initialize_replay_output", lambda *_: None, raising=False
    )
    monkeypatch.setattr(runtime, "_prepare_replay_run", lambda **_: None, raising=False)
    monkeypatch.setattr(runtime, "_audit_replay_warmup", lambda *_: None, raising=False)
    monkeypatch.setattr(runtime, "_audit_replay_run", lambda *_: None, raising=False)
    monkeypatch.setattr(
        runtime, "_run_guidellm_pre_warmup", lambda **_: order.append("warmup")
    )
    monkeypatch.setattr(
        runtime,
        "_run_and_process_benchmark",
        lambda **_: (
            order.append("measurement") or str(tmp_path / "output.json"),
            str(tmp_path / "console.log"),
            [],
        ),
    )
    runtime.run_guidellm(
        target="http://example",
        model="test",
        benchmark_args={},
        output_dir=str(tmp_path),
        on_measurement_start=lambda: order.append("capture"),
    )
    assert order == ["warmup", "capture", "measurement"]


def test_toolbox_connects_capture_lifecycle(
    plan, tmp_path, monkeypatch, discovered_serving_endpoint
):
    monkeypatch.setenv("BENCHFLOW_TARGET_JOB", "1")
    calls = []

    class Capture:
        def __init__(self, *_):
            pass

        def prepare(self):
            calls.append("prepare")

        def start(self):
            calls.append("start")

        def finish(self, _):
            calls.append("finish")

    monkeypatch.setattr(captures, "NsysSession", Capture)

    def run(**kwargs):
        kwargs["on_measurement_start"]()
        return "run-id", "start", "end"

    monkeypatch.setattr(toolbox, "run_benchmark", run)
    toolbox.run_plan_benchmark(plan, bundle=tmp_path)
    assert calls == ["prepare", "start", "finish"]
    assert (
        json.loads((tmp_path / "bundle.json").read_text())["tags"][
            "profiling_diagnostic"
        ]
        == "true"
    )


def _session(plan, tmp_path, monkeypatch):
    monkeypatch.setattr(nsys, "require_any_command", lambda *_: "oc")
    session = nsys.NsysSession(plan, tmp_path)
    target = {
        "pod": "serving-0",
        "uid": "uid-0",
        "container": "vllm",
        "node": "node-0",
        "restart_count": 0,
        "ready": True,
        "directory": "/tmp/capture",
        "expected_gpus": 4,
    }
    session.targets = [target]
    monkeypatch.setattr(session, "_discover", lambda: copy.deepcopy(session.targets))
    return session, target


def test_capture_preserves_partial_files_and_stops_on_early_end(
    plan, tmp_path, monkeypatch
):
    session, target = _session(plan, tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(
        session,
        "_exec",
        lambda _, args, **kw: (
            calls.append(args) or subprocess.CompletedProcess(args, 0, "", "")
        ),
    )
    monkeypatch.setattr(session.cancel, "wait", lambda *_: True)
    monkeypatch.setattr(session, "_copy", lambda _, directory: _database(directory, 4))
    record = session._capture(target)
    assert [args[0] for args in calls] == ["start", "stop"]
    assert {"--sample=none", "--cpuctxsw=none"} <= set(calls[0])
    assert record["status"] == "failed"
    assert "full Nsight measurement window" in record["error"]
    assert (session.output / "serving-0/vllm/capture.nsys-rep").exists()


def test_failed_stop_is_retried_and_partial_report_copied(plan, tmp_path, monkeypatch):
    session, target = _session(plan, tmp_path, monkeypatch)
    calls = []

    def execute(_, args, **kwargs):
        calls.append((args[0], kwargs["log"]))
        if kwargs["log"] == "stop.log":
            raise nsys.CommandError("export failed")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(session, "_exec", execute)
    monkeypatch.setattr(session.cancel, "wait", lambda *_: False)
    monkeypatch.setattr(session, "_copy", lambda _, directory: _database(directory, 4))
    record = session._capture(target)
    assert calls[-1] == ("stop", "stop-after-failure.log")
    assert record["error"] == "export failed"
    assert (session.output / "serving-0/vllm/capture.sqlite").exists()


def test_preflight_rejects_missing_launch_session(plan, tmp_path, monkeypatch):
    session, target = _session(plan, tmp_path, monkeypatch)
    plan.deployment.runtime.replicas = 1
    monkeypatch.setattr(
        session,
        "_exec",
        lambda _, args, **kw: subprocess.CompletedProcess(
            args, 0, '{"sessions":[]}', ""
        ),
    )
    with pytest.raises(nsys.CommandError, match="launch session is missing"):
        session.prepare()


def test_all_replicas_required_before_capture(plan, tmp_path, monkeypatch):
    session, _ = _session(plan, tmp_path, monkeypatch)
    with pytest.raises(nsys.CommandError, match="every expected serving replica"):
        session.prepare()


def test_restart_is_incomplete_and_metadata_written(plan, tmp_path, monkeypatch):
    session, target = _session(plan, tmp_path, monkeypatch)
    monkeypatch.setattr(session, "_capture", lambda t: {**t, "status": "complete"})
    monkeypatch.setattr(session, "_discover", lambda: [{**target, "restart_count": 1}])
    session._run()
    session.thread = SimpleThread()
    with pytest.raises(nsys.CommandError, match="capture incomplete"):
        session.finish("end")
    summary = json.loads((session.output / "summary.json").read_text())
    assert "restarted" in summary["error"]
    assert summary["status"] == "incomplete"
    assert (session.output / "index.html").exists()


class SimpleThread:
    def join(self):
        pass


def test_complete_capture_collects_every_replica(plan, tmp_path, monkeypatch):
    session, target = _session(plan, tmp_path, monkeypatch)
    session.targets.append(
        {**target, "pod": "serving-1", "uid": "uid-1", "node": "node-1"}
    )
    monkeypatch.setattr(
        session,
        "_exec",
        lambda _, args, **kw: subprocess.CompletedProcess(
            args, 0, '{"sessions":[{"name":"benchflow"}]}', ""
        ),
    )
    monkeypatch.setattr(session.cancel, "wait", lambda *_: False)
    monkeypatch.setattr(session, "_copy", lambda _, directory: _database(directory, 4))
    session.prepare()
    session.start()
    session.thread.join()
    session.finish("end")
    summary = json.loads((session.output / "summary.json").read_text())
    assert summary["status"] == "complete"
    assert summary["expected_containers"] == 2
    assert {item["node"] for item in summary["captures"]} == {"node-0", "node-1"}
    assert all(item["observed_gpus"] == 4 for item in summary["captures"])


def test_torch_profiler_config_is_not_silently_combined(plan):
    plan.deployment.runtime.env["VLLM_TORCH_PROFILER_DIR"] = "/tmp/profiler"
    with pytest.raises(ValidationError, match="second vLLM/CUPTI profiler"):
        nsys.validate(plan)
