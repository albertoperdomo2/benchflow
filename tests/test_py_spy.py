from __future__ import annotations

import json
import os
import signal
import subprocess
from argparse import Namespace
import sys
from pathlib import Path
from textwrap import dedent

import pytest
import yaml
from click.testing import CliRunner

from benchflow.cli import cli
from benchflow.benchmark import aiperf, runtime
from benchflow.cluster import CommandError
from benchflow.loaders import ProfileCatalog, load_experiment, load_run_plan_data
from benchflow.matrix import resolve_experiment_matrix
from benchflow.mlflow_upload import _benchmark_workspace_artifact_root
from benchflow.models import ProfilingSpec, ValidationError
from benchflow.profiling import py_spy, py_spy_capture, reject_diagnostic_comparison
from benchflow.profiling.py_spy_report import analyze_capture
from benchflow.renderers.deployment import render_rhaiis_raw_vllm_manifests
from benchflow.toolbox import benchmark as toolbox

ROOT = Path(__file__).resolve().parents[1]


def test_smoke_cli_preserves_complete_profiling_configuration(tmp_path):
    experiment = yaml.safe_load(
        (ROOT / "experiments/smoke/qwen3-06b-rhaiis-py-spy-smoke.yaml").read_text()
    )
    expected = experiment["spec"]["execution"]["profiling"]
    expected.update(start_delay_seconds=23, duration_seconds=17, rate=53)
    path = tmp_path / "smoke.yaml"
    path.write_text(yaml.safe_dump(experiment))
    result = CliRunner().invoke(
        cli,
        [
            "experiment",
            "render-pipelinerun",
            str(path),
            "--repo-root",
            str(ROOT),
            "--benchflow-image",
            "example/benchflow:py-spy",
        ],
    )
    assert result.exit_code == 0, result.output
    manifest = yaml.safe_load(result.output)
    payload = next(
        p["value"] for p in manifest["spec"]["params"] if p["name"] == "RUN_PLAN"
    )
    actual = load_run_plan_data(json.loads(payload)).execution.profiling
    assert actual == ProfilingSpec.from_dict(expected)


@pytest.fixture
def plan():
    return resolve_experiment_matrix(
        load_experiment(ROOT / "experiments/smoke/qwen3-06b-rhaiis-py-spy-smoke.yaml"),
        ProfileCatalog.load(ROOT / "profiles"),
    )[0]


def test_config_roundtrip_and_tool_image_delivery(plan, monkeypatch):
    assert (
        load_run_plan_data(plan.to_dict()).execution.profiling
        == plan.execution.profiling
    )
    monkeypatch.setenv("BENCHFLOW_REMOTE_IMAGE", "example/benchflow:release")
    workload = render_rhaiis_raw_vllm_manifests(plan)[0]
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
    spec = render_rhaiis_raw_vllm_manifests(plan)[0]["spec"]["template"]["spec"]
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
    with pytest.raises(ValidationError, match="only rhaiis raw-vllm"):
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


def _capture(directory, *, include_worker=True):
    tree = [_process(1, "api"), _process(10, "engine"), _process(20, "worker", 10)]
    metadata = {
        "status": "complete",
        "processes": tree,
        "required_pids": [1, 10, 20],
        "started_at": "start",
        "stopped_at": "end",
    }
    (directory / "capture.json").write_text(json.dumps(metadata))
    capture = {
        "shared": {
            "frames": [
                {"name": "<module>", "file": "worker.py", "line": 1},
                {"name": "execute_model", "file": "worker.py", "line": 30},
            ]
        },
        "profiles": [
            {
                "name": f'Process {pid} Thread 1 "main"',
                "type": "sampled",
                "unit": "seconds",
                "samples": [[0, 1], [0]],
                "weights": [0.01, 0.01],
            }
            for pid in ([1, 10, 20] if include_worker else [1, 10])
        ],
    }
    (directory / "capture.speedscope.json").write_text(json.dumps(capture))


def test_report_preserves_process_identity_and_sample_semantics(tmp_path):
    _capture(tmp_path)
    summary = analyze_capture(tmp_path)
    assert [p["pid"] for p in summary["processes"]] == [1, 10, 20]
    assert summary["processes"][0]["samples"] == 2
    assert "not CPU time" in summary["interpretation"]
    assert (tmp_path / "functions.csv").exists()
    assert "execute_model" in (tmp_path / "index.html").read_text()


def test_missing_worker_samples_fail_capture(tmp_path):
    _capture(tmp_path, include_worker=False)
    with pytest.raises(ValueError, match="missing Python samples.*20"):
        analyze_capture(tmp_path)


def test_empty_samples_fail_capture(tmp_path):
    _capture(tmp_path)
    path = tmp_path / "capture.speedscope.json"
    d = json.loads(path.read_text())
    d["profiles"] = []
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="missing Python samples"):
        analyze_capture(tmp_path)


def test_end_before_delay_never_records_an_idle_capture(plan, tmp_path, monkeypatch):
    monkeypatch.setattr(py_spy, "require_any_command", lambda *_: "oc")
    plan.execution.profiling.start_delay_seconds = 600
    session = py_spy.PySpySession(plan, tmp_path)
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

    monkeypatch.setattr(toolbox, "PySpySession", Session)

    def run(**kwargs):
        assert kwargs["extra_tags"]["profiling_diagnostic"] == "true"
        kwargs["on_load_generator_launch"]()
        kwargs["on_load_generator_exit"]()
        return "run", "start", "end"

    monkeypatch.setattr(toolbox, "run_benchmark", run)
    toolbox.run_plan_benchmark(
        plan, target_url="http://example", output_dir=tmp_path, enable_mlflow=False
    )
    assert calls == ["prepare", "launch", "exit", "finish"]


@pytest.mark.parametrize("exit_code", [0, 2])
def test_aiperf_hooks_bracket_actual_process(exit_code):
    calls = []
    try:
        aiperf._run_subprocess(
            [sys.executable, "-c", f"raise SystemExit({exit_code})"],
            env=dict(os.environ),
            on_launch=lambda: calls.append("launch"),
            on_exit=lambda: calls.append("exit"),
        )
    except CommandError:
        assert exit_code == 2
    assert calls == ["launch", "exit"]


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
        on_load_generator_launch=lambda: calls.append("launch"),
        on_load_generator_exit=lambda: calls.append("exit"),
    )
    assert calls == ["launch", "exit"]


def test_artifact_layout_and_comparison_rejection():
    assert (
        _benchmark_workspace_artifact_root(
            Path("profiling/py-spy/model/capture.speedscope.json")
        )
        == ""
    )
    assert (
        _benchmark_workspace_artifact_root(Path("profiling/nsys/model/capture.sqlite"))
        == "benchmark"
    )
    with pytest.raises(ValidationError, match="diagnostic only"):
        reject_diagnostic_comparison({"profiling_backend": "py-spy"})
    reject_diagnostic_comparison({})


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
            f"#!{sys.executable}\n"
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
