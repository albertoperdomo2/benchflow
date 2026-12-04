from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from benchflow import loaders, mlflow_upload
from benchflow.benchmark import runtime
from benchflow.models import GuidellmReplaySpec, ValidationError


REVISION = "9216db5781bf21249d130ec9da846c4624c16137"


def test_replay_profile_survives_run_plan_serialization_without_becoming_cli_flag(
    tmp_path,
):
    path = tmp_path / "profile.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "apiVersion": "benchflow.io/v1alpha1",
                "kind": "BenchmarkProfile",
                "metadata": {"name": "replay"},
                "spec": {
                    "guidellm": {
                        "profile": {"kind": "poisson"},
                        "replay": {
                            "rate": 4.0,
                            "duration_seconds": 1800,
                            "tokenizer_revision": REVISION,
                        },
                    }
                },
            }
        )
    )
    profile = loaders.load_benchmark_profile(path)
    restored = loaders._resolved_benchmark_profile_spec_from_dict(asdict(profile.spec))
    assert restored.guidellm.replay == profile.spec.guidellm.replay
    assert restored.guidellm.replay.rate == 4.0
    assert "replay" not in restored.guidellm.args
    command = runtime.build_guidellm_v07_command(
        "http://localhost", "model", restored.guidellm.args, "out.json"
    )
    assert "--replay" not in command


@pytest.mark.parametrize(
    "change",
    [
        {"rate": 0},
        {"rate": float("nan")},
        {"rate": True},
        {"duration_seconds": -1},
        {"drain_seconds": float("inf")},
        {"max_start_lag_seconds": 0},
        {"tokenizer_revision": "main"},
        {"unknown": True},
    ],
)
def test_replay_rejects_ambiguous_or_nonfinite_contract(change):
    config = {
        "rate": 4.0,
        "duration_seconds": 1800,
        "tokenizer_revision": REVISION,
        **change,
    }
    with pytest.raises(ValidationError):
        loaders._guidellm_replay_from_dict(config)


def _fake_replay(monkeypatch, tmp_path, *, valid=True, warmup_valid=True):
    events = []
    prepared = SimpleNamespace(
        args={"profile": {"kind": "trace"}},
        pre_warmup={"enabled": True, "rate": 32},
        artifact_dir=tmp_path / "replay",
    )

    def prepare(**kwargs):
        events.append("prepare")
        prepared.artifact_dir.mkdir(exist_ok=True)
        (prepared.artifact_dir / "manifest.json").write_text("{}")
        return prepared

    def warmup(**kwargs):
        assert kwargs["benchmark_args"] is prepared.args
        assert kwargs["pre_warmup"] is prepared.pre_warmup
        events.append("warmup")
        path = tmp_path / "pre_warmup_output.json"
        path.write_text("{}")
        return str(path), str(tmp_path / "pre_warmup_output_console.log")

    def measure(**kwargs):
        assert kwargs["benchmark_args"] is prepared.args
        events.append("measure")
        path = tmp_path / "benchmark_output.json"
        path.write_text('{"benchmarks": []}')
        return str(path), str(tmp_path / "benchmark_output_console.log"), []

    def audit(**kwargs):
        events.append("audit")
        assert kwargs["prepared"] is prepared
        assert kwargs["warmup_json_path"].is_file()
        assert kwargs["benchmark_json_path"].is_file()
        value = {"valid": valid, "reasons": [] if valid else ["late dispatch"]}
        (prepared.artifact_dir / "audit.json").write_text(json.dumps(value))
        return value

    def audit_warmup(**kwargs):
        events.append("warmup-audit")
        assert kwargs["warmup_json_path"].is_file()
        return {"valid": warmup_valid, "reasons": ["missing warmup requests"]}

    monkeypatch.setitem(
        sys.modules,
        "benchflow.benchmark.replay",
        SimpleNamespace(
            prepare_replay=prepare,
            audit_replay=audit,
            audit_replay_warmup=audit_warmup,
        ),
    )
    monkeypatch.setattr(runtime, "_run_guidellm_pre_warmup", warmup)
    monkeypatch.setattr(runtime, "_run_and_process_benchmark", measure)
    return events


def test_local_replay_freezes_before_warmup_then_audits_measured_requests(
    monkeypatch, tmp_path
):
    events = _fake_replay(monkeypatch, tmp_path)
    result = runtime.run_benchmark_without_mlflow(
        target="http://localhost",
        model="model",
        benchmark_args={},
        output_dir=str(tmp_path),
        replay=GuidellmReplaySpec(4, 1800, REVISION),
    )
    assert Path(result).is_file()
    assert events == ["prepare", "warmup", "warmup-audit", "measure", "audit"]


def test_failed_replay_keeps_raw_results_and_audit_in_mlflow(monkeypatch, tmp_path):
    events = _fake_replay(monkeypatch, tmp_path, valid=False)
    archived = []
    fake_mlflow = SimpleNamespace(
        set_experiment=lambda *_: None,
        start_run=lambda **_: nullcontext(
            SimpleNamespace(info=SimpleNamespace(run_id="run-1"))
        ),
        log_params=lambda *_: None,
        log_param=lambda *_: None,
        set_tags=lambda *_: None,
        log_artifact=lambda path, root: archived.append((Path(path).name, root)),
        log_artifacts=lambda path, artifact_path: archived.extend(
            (p.name, artifact_path) for p in Path(path).iterdir()
        ),
    )
    monkeypatch.setattr(runtime, "mlflow", fake_mlflow)
    monkeypatch.setattr(runtime, "configure_mlflow_tracking", lambda *_: None)
    monkeypatch.setattr(
        runtime.requests,
        "get",
        lambda *_, **__: SimpleNamespace(json=lambda: {"version": "test"}),
    )
    with pytest.raises(
        runtime.BenchmarkExecutionError, match="late dispatch"
    ) as failure:
        runtime.run_benchmark_with_mlflow(
            target="http://localhost",
            model="model",
            benchmark_args={},
            output_dir=str(tmp_path),
            replay=GuidellmReplaySpec(4, 1800, REVISION),
        )
    assert failure.value.run_id == "run-1"
    assert events == ["prepare", "warmup", "warmup-audit", "measure", "audit"]
    assert ("manifest.json", "replay") in archived
    assert ("audit.json", "replay") in archived
    assert ("benchmark_output.json", "results") in archived
    assert ("pre_warmup_output.json", "warmup") in archived


def test_fallback_upload_keeps_replay_inputs_and_audit_together(monkeypatch, tmp_path):
    replay = tmp_path / "replay"
    replay.mkdir()
    (replay / "manifest.json").write_text("{}")
    (replay / "requests.jsonl").write_text("{}\n")
    archived = []
    monkeypatch.setattr(mlflow_upload, "_list_run_artifact_paths", lambda *_: set())
    monkeypatch.setattr(
        mlflow_upload,
        "_upload_artifact_with_recovery",
        lambda *_, **kwargs: archived.append(kwargs["remote_path"]),
    )
    count = mlflow_upload._upload_missing_benchmark_artifacts(
        client=object(), mlflow_run_id="run-1", benchmark_dir=tmp_path
    )
    assert count == 2
    assert sorted(archived) == ["replay/manifest.json", "replay/requests.jsonl"]


def test_invalid_warmup_prevents_measured_traffic(monkeypatch, tmp_path):
    events = _fake_replay(monkeypatch, tmp_path, warmup_valid=False)
    with pytest.raises(
        runtime.BenchmarkExecutionError, match="missing warmup requests"
    ):
        runtime.run_benchmark_without_mlflow(
            target="http://localhost",
            model="model",
            benchmark_args={},
            output_dir=str(tmp_path),
            replay=GuidellmReplaySpec(4, 1800, REVISION),
        )
    assert events == ["prepare", "warmup", "warmup-audit"]


def test_preflight_failure_prevents_any_warmup_traffic(monkeypatch, tmp_path):
    events = _fake_replay(monkeypatch, tmp_path)

    def preflight():
        events.append("preflight")
        raise RuntimeError("wrong physical GPU UUIDs")

    with pytest.raises(RuntimeError, match="wrong physical GPU UUIDs"):
        runtime.run_benchmark_without_mlflow(
            target="http://localhost",
            model="model",
            benchmark_args={},
            output_dir=str(tmp_path),
            replay=GuidellmReplaySpec(4, 1800, REVISION),
            before_replay_warmup=preflight,
        )
    assert events == ["prepare", "preflight"]


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize(
    "existing",
    [
        "replay/audit.json",
        "benchmark_output.json",
        "benchmark_output_console.log",
        "pre_warmup_output.json",
        "pre_warmup_output_console.log",
    ],
)
def test_reused_replay_output_refused_before_execution_or_upload(
    monkeypatch, tmp_path, tracked, existing
):
    stale = tmp_path / existing
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("previous run evidence")
    uploads = []

    def unexpected(*args, **kwargs):
        pytest.fail("reused output must be rejected before preparing or tracking")

    monkeypatch.setattr(runtime, "_prepare_replay_run", unexpected)
    monkeypatch.setattr(runtime, "configure_mlflow_tracking", unexpected)
    monkeypatch.setattr(runtime, "_log_replay_artifacts", uploads.append)
    run = (
        runtime.run_benchmark_with_mlflow
        if tracked
        else runtime.run_benchmark_without_mlflow
    )
    with pytest.raises(runtime.BenchmarkExecutionError, match="requires fresh output"):
        run(
            target="http://localhost",
            model="model",
            benchmark_args={},
            output_dir=str(tmp_path),
            replay=GuidellmReplaySpec(4, 1800, REVISION),
        )
    assert stale.read_text() == "previous run evidence"
    assert uploads == []
    if existing != "replay/audit.json":
        assert not (tmp_path / "replay").exists()


def test_replay_output_refuses_dangling_prior_result_symlink(tmp_path):
    stale = tmp_path / "benchmark_output.json"
    stale.symlink_to(tmp_path / "missing-prior-result.json")
    with pytest.raises(runtime.BenchmarkExecutionError, match="requires fresh output"):
        runtime.run_benchmark_without_mlflow(
            target="http://localhost",
            model="model",
            benchmark_args={},
            output_dir=str(tmp_path),
            replay=GuidellmReplaySpec(4, 1800, REVISION),
        )
    assert stale.is_symlink()
    assert not (tmp_path / "replay").exists()


def test_non_replay_output_keeps_existing_reuse_behavior(monkeypatch, tmp_path):
    path = tmp_path / "benchmark_output.json"
    path.write_text("prior output")
    monkeypatch.setattr(runtime, "_run_guidellm_pre_warmup", lambda **_: None)
    monkeypatch.setattr(
        runtime,
        "_run_and_process_benchmark",
        lambda **_: (str(path), str(tmp_path / "console.log"), []),
    )
    result = runtime.run_benchmark_without_mlflow(
        target="http://localhost",
        model="model",
        benchmark_args={},
        output_dir=str(tmp_path),
    )
    assert result == str(path)
    assert not (tmp_path / "replay").exists()
