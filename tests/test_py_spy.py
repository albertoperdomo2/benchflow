from __future__ import annotations

import json
import os
import signal
import subprocess
from argparse import Namespace
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
import sys
from pathlib import Path
from textwrap import dedent

import pytest
import yaml
from click.testing import CliRunner

from benchflow import captures
from benchflow.bundle import load_bundle
from benchflow.cli import cli
from benchflow.benchmark import aiperf, run_benchmark, runtime
from benchflow.cluster import CommandError
from benchflow.config.inputs import resolve_endpoint_benchmark
from benchflow.loaders import ProfileCatalog, load_experiment, load_run_plan_data
from benchflow.matrix import resolve_experiment_matrix
from benchflow.models import ProfilingSpec, ValidationError
from benchflow.profiling import py_spy, py_spy_capture
from benchflow.renderers.deployment import render_vllm_manifests
from benchflow.toolbox import benchmark as toolbox

ROOT = Path(__file__).resolve().parents[1]


def test_smoke_cli_preserves_complete_profiling_configuration(tmp_path, replay_origins):
    experiment = yaml.safe_load(
        (ROOT / "experiments/smoke/qwen3-06b-vllm-py-spy-smoke.yaml").read_text()
    )
    expected = experiment["spec"]["execution"]["profiling"]
    expected.update(start_delay_seconds=23, duration_seconds=17, rate=53)
    path = tmp_path / "smoke.yaml"
    path.write_text(yaml.safe_dump(experiment))
    result = CliRunner().invoke(
        cli,
        [
            "experiment",
            "render",
            str(path),
            "--benchflow-image",
            "ghcr.io/example/benchflow:py-spy",
        ],
    )
    assert result.exit_code == 0, result.output
    manifest = yaml.safe_load(result.output)
    payload = next(
        p["value"] for p in manifest["spec"]["params"] if p["name"] == "RUN_PLAN"
    )
    locked = load_run_plan_data(json.loads(payload))
    assert locked.execution.profiling == ProfilingSpec.from_dict(expected)
    assert locked.replay.runner_platform == "linux/amd64"
    pod = render_vllm_manifests(locked)[0]["spec"]["template"]["spec"]
    assert pod["initContainers"][0]["image"] == locked.replay.runner_image
    assert locked.replay.runner_image.endswith("@" + replay_origins[2])
    assert (
        locked.deployment.runtime.node_selector["kubernetes.io/arch"]
        == pod["nodeSelector"]["kubernetes.io/arch"]
        == "amd64"
    )


@pytest.fixture
def plan():
    return resolve_experiment_matrix(
        load_experiment(ROOT / "experiments/smoke/qwen3-06b-vllm-py-spy-smoke.yaml"),
        ProfileCatalog.load(ROOT / "profiles"),
    )[0]


def test_config_roundtrip_and_tool_image_delivery(plan, monkeypatch):
    assert (
        load_run_plan_data(plan.to_dict()).execution.profiling
        == plan.execution.profiling
    )
    monkeypatch.setenv("BENCHFLOW_REMOTE_IMAGE", "example/benchflow:release")
    workload = render_vllm_manifests(plan)[0]
    spec = workload["spec"]["template"]["spec"]
    container = spec["containers"][0]
    assert spec["nodeSelector"]["kubernetes.io/hostname"].endswith("k6qsd")
    assert spec["serviceAccountName"] == py_spy.SERVICE_ACCOUNT
    assert container["command"] == [
        "python3",
        "-m",
        "vllm.entrypoints.openai.api_server",
    ]
    assert container["securityContext"]["capabilities"] == {
        "add": ["SYS_PTRACE"],
        "drop": ["ALL"],
    }
    assert not spec.get("hostPID")
    assert not container["securityContext"].get("privileged")
    installer = next(
        c for c in spec["initContainers"] if c["name"] == "benchflow-py-spy-install"
    )
    assert installer["image"] == "example/benchflow:release"
    assert "pip install" not in str(installer)


def test_disabled_render_preserves_regular_deployment(plan):
    plan.execution.profiling.enabled = False
    spec = render_vllm_manifests(plan)[0]["spec"]["template"]["spec"]
    assert "benchflow-py-spy" not in str(spec)
    assert "SYS_PTRACE" not in str(spec)


@pytest.mark.parametrize(
    "raw",
    [
        {"start_delay_seconds": True},
        {"start_delay_seconds": -1},
        {"start_delay_seconds": 86401},
        {"rate": 0},
        {"rate": 1001},
        {"rate": False},
        {"rate": "100"},
        {"call_ranges": "1-10"},
        {"idle_seconds": 2},
    ],
)
def test_invalid_py_spy_options(raw):
    with pytest.raises(ValidationError):
        ProfilingSpec.from_dict({"backend": "py-spy", **raw})


@pytest.mark.parametrize("backend", ["torch", "nsys"])
def test_new_knobs_do_not_silently_change_existing_backends(backend):
    with pytest.raises(ValidationError):
        ProfilingSpec.from_dict({"backend": backend, "start_delay_seconds": 1})
    assert ProfilingSpec.from_dict({"backend": backend}).start_delay_seconds == 0


@pytest.mark.parametrize("platform", ["llm-d", "rhoai"])
def test_unsupported_platform_is_explicit(plan, platform):
    plan.deployment.platform = platform
    with pytest.raises(ValidationError, match="only vllm raw-vllm"):
        py_spy.validate(plan)


def test_security_asset_is_scoped_to_profiling_account():
    documents = list(
        yaml.safe_load_all(
            (
                ROOT / "src/benchflow/assets/bootstrap/rbac/py-spy-runtime.yaml"
            ).read_text()
        )
    )
    scc, account, role, binding = documents
    assert scc["allowedCapabilities"] == ["SYS_PTRACE"]
    assert not any(
        scc[k]
        for k in [
            "allowPrivilegedContainer",
            "allowHostPID",
            "allowHostNetwork",
            "allowHostDirVolumePlugin",
            "allowPrivilegeEscalation",
        ]
    )
    assert (
        binding["subjects"][0]["name"]
        == account["metadata"]["name"]
        == py_spy.SERVICE_ACCOUNT
    )
    assert role["rules"][0]["resourceNames"] == [scc["metadata"]["name"]]


def _process(pid, role, ppid=1):
    return {
        "pid": pid,
        "ppid": ppid,
        "start_ticks": pid * 10,
        "role": role,
        "title": role,
    }


def test_process_tree_requires_engine_and_every_worker(monkeypatch):
    tree = [
        _process(1, "api", 0),
        _process(10, "engine"),
        _process(20, "worker", 10),
        _process(21, "worker", 10),
        _process(50, "worker", 49),
    ]
    monkeypatch.setattr(py_spy_capture, "processes", lambda: tree)
    snapshot = py_spy_capture.inspect_tree(2)
    assert snapshot["required_pids"] == [1, 10, 20, 21]
    with pytest.raises(RuntimeError, match="incomplete vLLM process tree"):
        py_spy_capture.inspect_tree(3)


def test_end_before_delay_never_records_an_idle_capture(plan, tmp_path, monkeypatch):
    monkeypatch.setattr(py_spy, "require_any_command", lambda *_: "oc")
    session = py_spy.PySpySession(plan, tmp_path)
    plan.execution.profiling.start_delay_seconds = 600
    session.targets = [{"pod": "model", "container": "vllm"}]
    calls = []
    monkeypatch.setattr(session, "_exec", lambda target, args, **kw: calls.append(args))
    session.start()
    session.end()
    with pytest.raises(CommandError, match="capture failed"):
        session.finish("end")
    assert not any("record" in args for args in calls)
    assert (
        json.loads((session.output / "summary.json").read_text())["status"] == "failed"
    )


@pytest.mark.parametrize("tool", ["guidellm", "aiperf", "agentx"])
def test_toolbox_uses_launch_and_exit_hooks(plan, tmp_path, monkeypatch, tool):
    plan.benchmark.tool = tool
    calls = []

    class Session:
        def __init__(self, *_):
            pass

        def prepare(self):
            calls.append("prepare")

        def start(self):
            calls.append("launch")

        def end(self):
            calls.append("exit")

        def finish(self, _):
            calls.append("finish")

    monkeypatch.setattr(captures, "PySpySession", Session)

    def run(**kwargs):
        with kwargs["native_process"]():
            calls.append("native")

    monkeypatch.setattr(toolbox, "run_benchmark", run)
    tags = {}
    toolbox._execute_local(
        plan,
        target_url="http://example",
        output_dir=tmp_path,
        measurement_started=lambda _: None,
        tags=tags,
    )
    assert tags["profiling_diagnostic"] == "true"
    assert tags["profiling_backend"] == "py-spy"
    assert calls == ["prepare", "launch", "native", "exit", "finish"]


def native_window(calls):
    @contextmanager
    def capture():
        calls.append("launch")
        try:
            yield
        finally:
            calls.append("exit")

    return capture


@pytest.mark.parametrize("exit_code", [0, 2])
def test_aiperf_hooks_bracket_actual_process(exit_code):
    calls = []
    try:
        aiperf._run_subprocess(
            [sys.executable, "-c", f"raise SystemExit({exit_code})"],
            env=dict(os.environ),
            native_process=native_window(calls),
        )
    except CommandError:
        assert exit_code == 2
    assert calls == ["launch", "exit"]


@pytest.mark.parametrize("profile", ["aiperf-smoke", "agentx"])
@pytest.mark.parametrize("can_launch", [True, False])
@pytest.mark.parametrize("with_profiler", [False, True])
def test_load_capture_follows_successful_aiperf_or_agentx_spawn(
    tmp_path, monkeypatch, profile, can_launch, with_profiler
):
    plan = resolve_endpoint_benchmark("http://unused.invalid", "test", profile)
    binary = tmp_path / plan.benchmark.tool
    interpreter = sys.executable if can_launch else tmp_path / "missing-interpreter"
    binary.write_text(
        f"#!{interpreter}\n"
        "import json, os\nfrom pathlib import Path\n"
        "output = Path(os.environ['AIPERF_ARTIFACT_DIR'], 'profile_export_aiperf.json')\n"
        "output.write_text(json.dumps({'request_count': 1, 'metadata': {'submission_valid': True}}))\n"
    )
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    calls = []
    popen = aiperf.subprocess.Popen

    def spawn(*args, **kwargs):
        process = popen(*args, **kwargs)
        calls.append("spawn")
        return process

    monkeypatch.setattr(aiperf.subprocess, "Popen", spawn)
    options = dict(
        plan=plan,
        target=plan.endpoint,
        output_dir=tmp_path / "result",
        on_measurement_start=lambda: calls.append("measurement"),
        on_load_generator_launch=lambda: calls.append("run capture"),
        native_process=native_window(calls) if with_profiler else None,
    )
    if can_launch:
        run_benchmark(**options)
        captured = (
            ["launch", "run capture", "exit"] if with_profiler else ["run capture"]
        )
        assert calls == ["measurement", "spawn", *captured]
    else:
        with pytest.raises(FileNotFoundError):
            run_benchmark(**options)
        assert calls == ["measurement"]


def test_guidellm_hooks_bracket_actual_process(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        runtime,
        "build_guidellm_v07_command",
        lambda **_: [sys.executable, "-c", "print('done')"],
    )
    runtime.run_guidellm_cli(
        "http://example",
        "model",
        {},
        str(tmp_path / "out.json"),
        native_process=native_window(calls),
    )
    assert calls == ["launch", "exit"]


def test_cancellation_signals_only_profiler_and_keeps_failed_metadata(
    tmp_path, monkeypatch
):
    snapshot = {
        "root_pid": 10,
        "required_pids": [10],
        "processes": [_process(10, "api")],
    }
    monkeypatch.setattr(py_spy_capture, "inspect_tree", lambda _: snapshot)
    signals = []

    class Profiler:
        returncode = None

        def __init__(self, command, **_):
            assert command[command.index("--pid") + 1] == "10"
            assert "--nonblocking" in command and "--subprocesses" in command

        def poll(self):
            return self.returncode

        def send_signal(self, sig):
            signals.append(sig)
            self.returncode = 0

        def wait(self, **_):
            return self.returncode

    monkeypatch.setattr(py_spy_capture.subprocess, "Popen", Profiler)
    monkeypatch.setattr(
        py_spy_capture.time, "sleep", lambda _: (tmp_path / "stop").touch()
    )
    with pytest.raises(RuntimeError, match="benchmark ended"):
        py_spy_capture.record(
            Namespace(
                directory=str(tmp_path),
                workers=0,
                binary="py-spy",
                rate=100,
                duration=120,
            )
        )
    assert signals == [signal.SIGINT]
    assert json.loads((tmp_path / "capture.json").read_text())["status"] == "failed"


@pytest.fixture
def fake_py_spy(tmp_path):
    def create(mode="normal"):
        path = tmp_path / "fake-py-spy"
        path.write_text(
            # Isolated and without site packages, to be ready before the window ends.
            f"#!{sys.executable} -IS\n"
            f"mode = {mode!r}\n"
            + dedent(
                """\
                import json, pathlib, signal, sys, time
                assert '--duration' not in sys.argv
                output = pathlib.Path(sys.argv[sys.argv.index('--output') + 1])
                capture = {'profiles': [{'type': 'sampled', 'samples': [[0], [0]]}]}

                def stop(_signal, _frame):
                    if mode == 'ignore':
                        return
                    if mode == 'empty':
                        output.write_text('')
                    elif mode == 'malformed':
                        output.write_text('invalid')
                    elif mode != 'missing':
                        output.write_text(json.dumps(
                            {'profiles': []} if mode == 'no-samples' else capture
                        ))
                    raise SystemExit(7 if mode == 'error' else 0)

                signal.signal(signal.SIGINT, stop)
                if mode == 'early':
                    output.write_text(json.dumps(capture))
                    raise SystemExit(0)
                while True:
                    time.sleep(0.01)
                """
            )
        )
        path.chmod(0o755)
        return str(path)

    return create


@pytest.fixture
def capture_args(tmp_path, monkeypatch):
    snapshot = {
        "root_pid": 10,
        "required_pids": [10],
        "processes": [_process(10, "api")],
    }
    monkeypatch.setattr(py_spy_capture, "inspect_tree", lambda _: snapshot)
    return Namespace(
        directory=str(tmp_path), workers=0, binary="py-spy", rate=20, duration=1
    )


def test_capture_owns_window_and_flushes_on_sigint(tmp_path, capture_args, fake_py_spy):
    capture_args.binary = fake_py_spy()
    py_spy_capture.record(capture_args)
    metadata = json.loads((tmp_path / "capture.json").read_text())
    assert metadata["status"] == "complete"
    assert metadata["returncode"] == 0
    assert metadata["sample_count"] == 2
    assert metadata["requested_duration_seconds"] == 1
    assert metadata["elapsed_seconds"] >= 1
    assert metadata["interrupt_sent_at"]
    assert metadata["export_elapsed_seconds"] >= 0
    assert "--duration" not in metadata["command"]


@pytest.mark.parametrize(
    ("mode", "message", "returncode"),
    [
        ("early", "exited before capture window ended", 0),
        ("error", "failed after SIGINT", 7),
        ("missing", "nonempty speedscope file", 0),
        ("empty", "nonempty speedscope file", 0),
        ("no-samples", "no nonempty samples", 0),
        ("malformed", "Expecting value", 0),
    ],
)
def test_capture_preserves_real_failures(
    tmp_path, capture_args, fake_py_spy, mode, message, returncode
):
    capture_args.binary = fake_py_spy(mode)
    # A previous capture must not hide missing output from this invocation.
    (tmp_path / "capture.speedscope.json").write_text(
        json.dumps({"profiles": [{"samples": [[0]]}]})
    )
    with pytest.raises(RuntimeError, match=message):
        py_spy_capture.record(capture_args)
    metadata = json.loads((tmp_path / "capture.json").read_text())
    assert metadata["status"] == "failed"
    assert metadata["returncode"] == returncode
    assert metadata["elapsed_seconds"] is not None
    if mode in {"early", "error"}:
        assert metadata["sample_count"] == 2


def test_capture_kills_only_profiler_if_sigint_export_times_out(
    tmp_path, capture_args, fake_py_spy, monkeypatch
):
    capture_args.binary = fake_py_spy("ignore")
    wait = subprocess.Popen.wait

    def bounded_wait(process, timeout=None):
        return wait(process, timeout=0.05 if timeout == 30 else timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", bounded_wait)
    with pytest.raises(RuntimeError, match="within 30 seconds after SIGINT"):
        py_spy_capture.record(capture_args)
    metadata = json.loads((tmp_path / "capture.json").read_text())
    assert metadata["status"] == "failed"
    assert metadata["returncode"] == -signal.SIGKILL


def test_restart_or_pid_reuse_invalidates_capture(tmp_path, monkeypatch, fake_py_spy):
    original = {
        "root_pid": 10,
        "required_pids": [10],
        "processes": [_process(10, "api")],
    }
    replacement = {
        "root_pid": 10,
        "required_pids": [10],
        "processes": [{**_process(10, "api"), "start_ticks": 999}],
    }
    snapshots = iter([original, replacement])
    monkeypatch.setattr(py_spy_capture, "inspect_tree", lambda _: next(snapshots))

    with pytest.raises(RuntimeError, match="processes changed"):
        py_spy_capture.record(
            Namespace(
                directory=str(tmp_path),
                workers=0,
                binary=fake_py_spy(),
                rate=100,
                duration=1,
            )
        )
    assert json.loads((tmp_path / "capture.json").read_text())["status"] == "failed"


def test_published_smoke_and_legacy_serialization(plan):
    assert (
        plan.execution.profiling.start_delay_seconds,
        plan.execution.profiling.duration_seconds,
        plan.execution.profiling.rate,
    ) == (30, 15, 10)
    plan.execution.profiling = ProfilingSpec()
    raw = plan.to_dict()
    assert set(raw["execution"]["profiling"]) == {
        "enabled",
        "backend",
        "idle_seconds",
        "duration_seconds",
        "call_ranges",
    }
    assert load_run_plan_data(raw).to_dict() == raw


def test_sealed_profiler_fails_early_for_incompatible_node_architecture(
    plan, replay_origins
):
    from benchflow.replay.locking import seal_plans

    plan.deployment.runtime.node_selector["kubernetes.io/arch"] = "arm64"
    with pytest.raises(ValidationError, match="runner platform"):
        seal_plans([plan], benchflow_image="ghcr.io/example/benchflow:py-spy")


def test_owned_retained_measurement_can_profile_and_external_target_cannot(plan):
    from benchflow.contracts.endpoint import TARGET_SOURCE_TAG
    from benchflow.plans import release_measurement_plan

    cat = ProfileCatalog.load(ROOT / "profiles")
    child = release_measurement_plan(plan, cat.require_benchmark("guidellm-smoke"))
    assert not child.stages.deploy
    assert child.mlflow.tags[TARGET_SOURCE_TAG] == "deployment-ref"
    assert captures.enabled_captures(child)
    assert toolbox.requires_configuration(child, None)
    child.mlflow.tags[TARGET_SOURCE_TAG] = "external"
    with pytest.raises(ValidationError, match="owned deployment"):
        py_spy.validate(child)
    with pytest.raises(ValidationError, match="owned deployment"):
        toolbox.requires_configuration(child, "http://unrelated.invalid")
    with pytest.raises(ValidationError, match="GuideLLM, AIPerf and AgentX"):
        release_measurement_plan(
            plan,
            replace(
                cat.require_benchmark("guidellm-smoke"),
                spec=replace(plan.benchmark, tool="inference-perf"),
            ),
        )


def test_failed_preflight_saves_evidence_and_tags(plan, tmp_path, monkeypatch):
    from benchflow.kube import executors
    from benchflow.toolbox import platform

    monkeypatch.setattr(
        executors, "select_executor", lambda *_, **kw: executors.LocalExecutor()
    )
    monkeypatch.setattr(
        platform,
        "resolve_target_url",
        lambda *_args, **_kw: ("http://owned.invalid", "/v1/models"),
    )
    monkeypatch.setattr(py_spy, "require_any_command", lambda *_: "kubectl")
    monkeypatch.setattr(py_spy.PySpySession, "_discover", lambda self: [])
    monkeypatch.setattr(
        toolbox, "run_benchmark", lambda **_: pytest.fail("native process launched")
    )
    with pytest.raises(
        toolbox.BenchmarkRunFailed, match="every instrumented serving replica"
    ):
        toolbox.run_plan_benchmark(plan, bundle=tmp_path)
    manifest = load_bundle(tmp_path)
    assert manifest.tags["profiling_diagnostic"] == "true"
    assert manifest.outcome == "failed"
    summary = json.loads(
        (tmp_path / "benchmark/profiling/py-spy/summary.json").read_text()
    )
    assert summary["status"] == "failed"
    assert summary["load_generator_launched_at"] is None
    assert "every instrumented serving replica" in summary["error"]


def test_repeated_and_concurrent_captures_use_own_remote_directory(
    plan, tmp_path, monkeypatch
):
    from benchflow.cluster import use_kubeconfig

    target = {
        "pod": "serving-1",
        "container": "model",
        "uid": "abc",
        "ready": True,
        "restart_count": 0,
    }
    kubeconfig = tmp_path / "target.yaml"
    kubeconfig.touch()
    commands = []

    def run(argv, **kwargs):
        commands.append((list(argv), kwargs["env"]["KUBECONFIG"]))
        data = "py-spy 0.4.4" if "--version" in argv else "{}"
        return SimpleNamespace(returncode=0, stdout=data, stderr="")

    import subprocess

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(py_spy, "require_any_command", lambda *_: "kubectl")
    monkeypatch.setattr(py_spy.PySpySession, "_discover", lambda self: [target])
    import benchflow.profiling.py_spy_report as report

    monkeypatch.setattr(
        report,
        "analyze_capture",
        lambda _path: {"started_at": "a", "stopped_at": "b", "processes": [{}]},
    )
    plan.execution.profiling.start_delay_seconds = 0
    sessions = []
    with use_kubeconfig(kubeconfig):
        for name in ("first", "second"):
            session = py_spy.PySpySession(plan, tmp_path / name)
            session.prepare()
            session.start()
            session.thread.join(5)
            session.end()
            session.finish("end")
            result = json.loads((session.output / "summary.json").read_text())
            assert result["status"] == "complete"
            assert result["remote_directory"] == session.remote_directory
            sessions.append(session)
    assert sessions[0].remote_directory != sessions[1].remote_directory
    for session in sessions:
        directory = session.remote_directory
        assert any("record" in argv and directory in argv for argv, _ in commands)
        assert any(
            "cp" in argv and f"serving-1:{directory}/." in argv for argv, _ in commands
        )
        assert any("clean" in argv and directory in argv for argv, _ in commands)
    assert all(credential == str(kubeconfig.resolve()) for _, credential in commands)


def test_profiled_release_on_remote_target_uses_target_job(plan, monkeypatch):
    from benchflow.kube.executors import TargetJobExecutor, select_executor

    plan.target_cluster.kubeconfig_secret = "registered-workload"
    monkeypatch.delenv("BENCHFLOW_TARGET_JOB", raising=False)
    assert isinstance(
        select_executor(
            plan, network=True, target_api=toolbox._requires_target_capture(plan)
        ),
        TargetJobExecutor,
    )


def test_profile_account_is_registered_for_workload_namespace(
    plan, tmp_path, monkeypatch
):
    from benchflow import bootstrap_roles
    from benchflow.platforms import VllmPlatform
    from benchflow import platforms

    workload = bootstrap_roles._ctx("serving-blue", runner="remote-job")
    captured = []
    monkeypatch.setattr(
        workload, "_apply_documents", lambda docs, **_: captured.extend(docs)
    )
    component = next(
        c for c in bootstrap_roles.WORKLOAD if c.label == "Python profiler security"
    )
    component.ensure(workload)
    binding = next(item for item in captured if item["kind"] == "RoleBinding")
    assert (
        binding["metadata"]["namespace"]
        == binding["subjects"][0]["namespace"]
        == "serving-blue"
    )
    assert binding["subjects"][0]["name"] == py_spy.SERVICE_ACCOUNT
    calls = []
    monkeypatch.setattr(
        platforms,
        "run_command",
        lambda argv, **_: calls.append(argv) or SimpleNamespace(stdout=""),
    )
    monkeypatch.setattr(platforms, "require_any_command", lambda *_: "oc")
    plan.deployment.namespace = "serving-blue"
    with pytest.raises(ValidationError, match="serving-blue"):
        VllmPlatform().prepare_apply(plan)
    assert calls[-1][:6] == [
        "oc",
        "get",
        "serviceaccount",
        py_spy.SERVICE_ACCOUNT,
        "-n",
        "serving-blue",
    ]


@pytest.mark.parametrize("can_launch", [True, False])
@pytest.mark.parametrize("with_profiler", [False, True])
def test_guidellm_capture_starts_once_after_prewarm_and_successful_spawn(
    tmp_path, monkeypatch, can_launch, with_profiler
):
    events = []
    plan = resolve_endpoint_benchmark("http://unused.invalid", "test", "guidellm-smoke")
    spec = plan.benchmark.guidellm
    spec.args = {
        "profile": {"streams": [1, 2]},
        "data": {"prompt_tokens": "2*concurrency"},
    }
    spec.pre_warmup.enabled = True
    spec.pre_warmup.args = {"rate": 1}

    def native(*, output_path, **_):
        events.append(Path(output_path).name)
        if not can_launch and Path(output_path).name != "pre_warmup_output.json":
            return [str(tmp_path / "missing-guidellm")]
        script = "from pathlib import Path; import sys; Path(sys.argv[1]).write_text(sys.argv[2])"
        return [
            sys.executable,
            "-c",
            script,
            output_path,
            '{"benchmarks":[{"metrics":{"request_totals":{"total":1}}}]}',
        ]

    monkeypatch.setattr(runtime, "build_guidellm_v07_command", native)
    options = dict(
        plan=plan,
        target=plan.endpoint,
        output_dir=tmp_path,
        on_measurement_start=lambda: events.append("measurement"),
        on_load_generator_launch=lambda: events.append("run capture"),
        native_process=native_window(events) if with_profiler else None,
    )
    expected = ["pre_warmup_output.json", "measurement", "benchmark_output_rate_1.json"]
    if can_launch:
        run_benchmark(**options)
        first = ["launch", "run capture", "exit"] if with_profiler else ["run capture"]
        second = ["launch", "exit"] if with_profiler else []
        assert events == [*expected, *first, "benchmark_output_rate_2.json", *second]
    else:
        with pytest.raises(
            runtime.BenchmarkExecutionError, match="multiturn benchmark failed"
        ):
            run_benchmark(**options)
        assert events == [*expected, "benchmark_output_rate_2.json"]


def test_local_copy_failure_retains_the_exact_remote_attempt(
    plan, tmp_path, monkeypatch
):
    plan.execution.profiling.start_delay_seconds = 0
    session = py_spy.PySpySession(plan, tmp_path)
    target = {
        "pod": "m",
        "container": "vllm",
        "uid": "1",
        "ready": True,
        "restart_count": 0,
    }
    session.targets = [target]
    (session.output / target["pod"]).mkdir(parents=True)
    monkeypatch.setattr(session, "_discover", lambda: [target])
    calls = []

    def rpc(_target, args, **_):
        calls.append(args)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(session, "_exec", rpc)
    monkeypatch.setattr(
        py_spy,
        "run_command",
        lambda *_a, **_k: SimpleNamespace(
            returncode=1, stdout="", stderr="unavailable"
        ),
    )
    session.start()
    session.thread.join(5)
    session.end()
    with pytest.raises(CommandError, match="capture failed"):
        session.finish("end")
    assert all("clean" not in args for args in calls)
    summary = json.loads((session.output / "summary.json").read_text())
    assert summary["remote_directory"] == session.remote_directory
    assert summary["captures"][0]["error"] == "could not collect py-spy artifacts"
    assert (session.output / "m/copy.log").read_text() == "unavailable"


def test_native_exit_does_not_wait_for_archive_transfer(plan, tmp_path, monkeypatch):
    from threading import Event

    plan.execution.profiling.start_delay_seconds = 0
    session = py_spy.PySpySession(plan, tmp_path)
    target = {
        "pod": "m",
        "container": "model",
        "uid": "1",
        "ready": True,
        "restart_count": 0,
    }
    session.targets = [target]
    copying, transfer_complete = Event(), Event()

    def transfer(target):
        copying.set()
        assert transfer_complete.wait(3)
        return {**target, "status": "complete"}

    monkeypatch.setattr(session, "_capture", transfer)
    monkeypatch.setattr(session, "_discover", lambda: [target])
    monkeypatch.setattr(
        session, "_exec", lambda *_, **kw: SimpleNamespace(returncode=0)
    )
    session.start()
    assert copying.wait(3)
    try:
        session.end()
        assert session.thread.is_alive()
        assert session.load_ended_at
    finally:
        transfer_complete.set()
        session.finish("end")
    assert (
        json.loads((session.output / "summary.json").read_text())["status"]
        == "complete"
    )


@pytest.mark.parametrize("window_ends_first", [True, False])
def test_only_the_sampling_window_must_end_before_the_load(
    plan, tmp_path, monkeypatch, window_ends_first
):
    from threading import Event

    import benchflow.profiling.py_spy_report as report

    plan.execution.profiling.start_delay_seconds = 0
    session = py_spy.PySpySession(plan, tmp_path)
    target = {
        "pod": "m",
        "container": "model",
        "uid": "1",
        "ready": True,
        "restart_count": 0,
    }
    session.targets = [target]
    (session.output / "m").mkdir(parents=True)
    recording, load_ended = Event(), Event()
    capture = {}

    def rpc(_target, args, **_):
        if "record" in args:
            if window_ends_first:
                capture["interrupt_sent_at"] = py_spy.now()
            recording.set()
            assert load_ended.wait(3)
            capture.setdefault("interrupt_sent_at", py_spy.now())
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def copy(*_args, **_kwargs):
        (session.output / "m/capture.json").write_text(json.dumps(capture))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(session, "_exec", rpc)
    monkeypatch.setattr(session, "_discover", lambda: [target])
    monkeypatch.setattr(py_spy, "run_command", copy)
    monkeypatch.setattr(
        report,
        "analyze_capture",
        lambda _: {"started_at": "a", "stopped_at": "b", "processes": [{}]},
    )
    session.start()
    assert recording.wait(3)
    session.end()
    load_ended.set()
    if window_ends_first:
        session.finish("end")
    else:
        with pytest.raises(CommandError, match="capture failed"):
            session.finish("end")
    summary = json.loads((session.output / "summary.json").read_text())
    assert summary["status"] == ("complete" if window_ends_first else "failed")
    if not window_ends_first:
        assert "before the sampling window ended" in summary["captures"][0]["error"]


def test_capture_discovery_confirms_release_marker_and_pod_readiness(
    plan, tmp_path, monkeypatch
):
    session = py_spy.PySpySession(plan, tmp_path)
    session.kubectl = "oc"
    release = plan.deployment.release_name

    def pod(name, marker, ready):
        return {
            "metadata": {"name": name, "uid": name},
            "spec": {
                "containers": [
                    {
                        "name": "model",
                        "image": "server",
                        "env": [{"name": "BENCHFLOW_PY_SPY_RELEASE", "value": marker}],
                    }
                ]
            },
            "status": {
                "conditions": [{"type": "Ready", "status": str(ready)}],
                "containerStatuses": [
                    {"name": "model", "ready": True, "restartCount": 0}
                ],
            },
        }

    def discover(cmd):
        assert cmd[cmd.index("-n") + 1] == plan.deployment.namespace
        assert f"benchflow.io/release={release}" in cmd[cmd.index("-l") + 1]
        return {
            "items": [
                pod("other", "other", True),
                pod("not-ready", release, False),
                pod("serving", release, True),
            ]
        }

    monkeypatch.setattr(py_spy, "run_json_command", discover)
    assert [(row["pod"], row["ready"]) for row in session._discover()] == [
        ("not-ready", False),
        ("serving", True),
    ]
