"""Exercise the CLI-to-OCI-to-CLI handoff without a cluster or registry."""

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
import sys
import textwrap

import pytest
from click.testing import CliRunner

from benchflow.bundle import load_bundle
from benchflow.cli import cli
from benchflow.contracts import ValidationError
from benchflow.loaders import ProfileCatalog, load_experiment
from benchflow.matrix import resolve_experiment_matrix
from benchflow.replay import locking, runner


def executable(path, body):
    path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body))
    path.chmod(0o755)


@pytest.fixture
def saved(tmp_path, monkeypatch, request):
    root = Path(__file__).resolve().parents[1]
    selected = ProfileCatalog.load(root / "profiles")
    (base,) = resolve_experiment_matrix(
        load_experiment(root / "experiments/smoke/qwen3-06b-vllm-smoke.yaml"), selected
    )
    base.stages.deploy = base.stages.download = base.stages.collect = False
    discovery = getattr(request, "param", "static")
    base.deployment.target = replace(
        base.deployment.target,
        discovery=discovery,
        base_url="https://recorded.invalid/team" if discovery == "static" else "",
        endpoint_scope="external",
    )
    base.benchmark = selected.require_benchmark("aiperf-smoke").spec
    base.profiles.benchmark = "aiperf-smoke"
    tok = tmp_path / "source-tokenizer"
    tok.mkdir()
    (tok / "tokenizer.json").write_text('{"immutable":true}')
    base.benchmark.aiperf.args["tokenizer"] = str(tok)
    ref = "registry.invalid:5443/team/runner:dev@sha256:" + "a" * 64
    monkeypatch.setattr(locking, "pin_runner_image", lambda _: (ref, "linux/amd64", ""))
    cache = tmp_path / "replay cache"
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(cache))
    monkeypatch.setenv("PYTHONPATH", str(root / "src"))
    for name in (
        "KUBERNETES_SERVICE_HOST",
        "BENCHFLOW_TARGET_JOB",
        "BENCHFLOW_RUNNER_IMAGE",
        "BENCHFLOW_OCI_BENCHMARK_CLAIM",
    ):
        monkeypatch.delenv(name, raising=False)
    (plan,) = locking.seal_plans(
        [base], benchflow_image=ref.split("@")[0], cache_dir=cache
    )
    file = tmp_path / "saved-plan.json"
    file.write_text(json.dumps(plan.to_dict()))
    (tok / "tokenizer.json").unlink()
    return file, plan


@pytest.fixture
def engine(tmp_path, monkeypatch):
    bin_dir = tmp_path / "cli-tools"
    bin_dir.mkdir()
    log = tmp_path / "engine-argv"
    monkeypatch.setenv("TEST_ENGINE_LOG", str(log))
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    executable(
        bin_dir / "podman",
        r"""
        import csv,json,os,subprocess,sys
        from pathlib import Path
        args=sys.argv[1:]
        if args == ["info"]:
            sys.exit(0)
        assert args[0]=="run"
        Path(os.environ["TEST_ENGINE_LOG"]).write_text(json.dumps(args))
        env=dict(os.environ)
        mounts={}
        for i,k in enumerate(args):
            if k=="--mount":
                fields=next(csv.reader([args[i+1]]))
                mount=dict(field.split("=",1) for field in fields if "=" in field)
                mounts[mount["target"]]=mount["source"]
            elif k=="--env":
                key,sep,value=args[i+1].partition("=")
                if sep:
                    env[key]=value
        env["BENCHFLOW_REPLAY_CACHE"]=mounts[env["BENCHFLOW_REPLAY_CACHE"]]
        worker_args=args[args.index("--entrypoint")+3:]
        worker_args=[mounts.get(value,value) for value in worker_args]
        sys.exit(subprocess.run([sys.executable,"-B","-m","benchflow.cli",*worker_args],env=env).returncode)
    """,
    )
    executable(
        bin_dir / "aiperf",
        r"""
        import json,os,sys
        from pathlib import Path
        args=sys.argv[1:]
        assert os.environ["BENCHFLOW_RUNNER_IMAGE"].startswith("registry.invalid:5443/team/runner:dev@sha256:")
        from huggingface_hub import snapshot_download
        tokenizer=snapshot_download(args[args.index("--tokenizer")+1], local_files_only=True)
        assert json.loads((Path(tokenizer)/"tokenizer.json").read_text())=={"immutable":True}
        out=Path(args[args.index("--artifact-dir")+1])
        (out/"observed.json").write_text(json.dumps({"endpoint":args[args.index("--url")+1],"model":args[args.index("--model")+1]}))
        if os.environ.get("TEST_NATIVE_FAIL"):
            sys.exit(12)
        (out/"profile_export_aiperf.json").write_text('{"request_count":3,"metadata":{"submission_valid":true}}')
    """,
    )
    return log


@pytest.mark.parametrize("fail", [False, True])
def test_sealed_laptop_invokes_image_and_shares_attempt_evidence(
    saved, engine, tmp_path, monkeypatch, fail
):
    file, plan = saved
    if fail:
        monkeypatch.setenv("TEST_NATIVE_FAIL", "1")
    root = tmp_path / "results, with spaces"
    result = CliRunner().invoke(
        cli,
        ["benchmark", "run", str(file), "--bundle", str(root)],
        catch_exceptions=fail,
    )
    assert (result.exit_code != 0) == fail, result.output
    observed = json.loads((root / "benchmark/observed.json").read_text())
    assert observed == {
        "model": plan.model.name,
        "endpoint": "https://recorded.invalid/team",
    }
    manifest = load_bundle(root)
    assert manifest.steps["benchmark"] == ("failed" if fail else "succeeded")
    assert manifest.measurement_window["start"] <= manifest.measurement_window["end"]
    assert json.loads((root / "metadata/run-plan.json").read_text()) == plan.to_dict()
    args = json.loads(engine.read_text())
    assert args[args.index("--platform") + 1] == "linux/amd64"
    assert (
        args[args.index("--entrypoint") + 2]
        == "registry.invalid:5443/team/runner@sha256:" + "a" * 64
    )
    assert f"BENCHFLOW_RUNNER_IMAGE={plan.replay.runner_image}" in args
    assert "BENCHFLOW_REPLAY_CACHE=/workspace/replay-cache" in args
    assert args[args.index("--network") + 1] == "host"
    previous = (root / "bundle.json").read_bytes()
    retry = CliRunner().invoke(
        cli, ["benchmark", "run", str(file), "--bundle", str(root)]
    )
    assert retry.exit_code and (root / "bundle.json").read_bytes() == previous


def test_sealed_external_endpoint_mismatch_fails_before_attempt(
    saved, engine, tmp_path
):
    file, _ = saved
    root = tmp_path / "different"
    result = CliRunner().invoke(
        cli,
        [
            "benchmark",
            "run",
            str(file),
            "--bundle",
            str(root),
            "--target-url",
            "https://other.invalid/team",
        ],
    )
    assert result.exit_code and "static endpoint" in str(result.exception)
    assert not root.exists() and not engine.exists()


def test_unidentified_cluster_worker_and_mismatched_marker_fail_without_local_fallback(
    saved, monkeypatch
):
    _, plan = saved
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "test-only")
    with pytest.raises(ValidationError, match="did not identify"):
        runner.in_recorded_image(plan)
    monkeypatch.setenv(runner.RUNNER_ENV, "registry.invalid/other@sha256:" + "f" * 64)
    with pytest.raises(ValidationError, match="differs"):
        runner.in_recorded_image(plan)


def test_verified_archived_image_import_checks_the_local_config_id(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    from benchflow.replay import oci

    layout = tmp_path / "layout"
    blobs = layout / "blobs/sha256"
    blobs.mkdir(parents=True)

    def blob(payload, content_type):
        data = json.dumps(payload).encode()
        digest = hashlib.sha256(data).hexdigest()
        (blobs / digest).write_bytes(data)
        return {
            "digest": "sha256:" + digest,
            "size": len(data),
            "mediaType": content_type,
        }

    config = blob(
        {
            "architecture": "amd64",
            "os": "linux",
            "rootfs": {"type": "layers", "diff_ids": []},
        },
        "application/vnd.oci.image.config.v1+json",
    )
    kind = "application/vnd.oci.image.manifest.v1+json"
    manifest = blob(
        {"schemaVersion": 2, "mediaType": kind, "config": config, "layers": []}, kind
    )
    manifest["annotations"] = {"org.opencontainers.image.ref.name": "replay"}
    (layout / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')
    (layout / "index.json").write_text(
        json.dumps({"schemaVersion": 2, "manifests": [manifest]})
    )
    ref = "registry.invalid/runner@" + manifest["digest"]
    oci.verify_layout(ref, layout)
    plan = SimpleNamespace(
        replay=SimpleNamespace(runner_image=ref, runner_platform="linux/amd64")
    )
    calls = []

    def skopeo(*args):
        calls.append(args)
        assert args[1] == f"oci:{layout}:replay" and args[2].startswith(
            "docker-archive:"
        )

    def engine(args, **kwargs):
        calls.append(args)
        if args[1] == "load":
            return SimpleNamespace(returncode=0)
        installed = any(c[1] == "load" for c in calls)
        return SimpleNamespace(
            returncode=0 if installed else 1,
            stdout=config["digest"] if installed else "",
        )

    monkeypatch.setattr(runner, "skopeo", skopeo)
    monkeypatch.setattr(runner.subprocess, "run", engine)
    assert runner._archive_runner("docker", plan, layout, tmp_path) == config["digest"]
    assert sum(c[1] == "load" for c in calls) == 1
    assert all(not any("docker://" in value for value in call) for call in calls)
    (blobs / config["digest"][7:]).write_text("{}")
    with pytest.raises(ValidationError, match="OCI blob does not match"):
        runner._archive_runner("docker", plan, layout, tmp_path)


@pytest.mark.parametrize("saved", ["gateway-status-url"], indirect=True)
def test_discovery_occurs_on_the_caller_and_must_match_an_explicit_override(
    saved, engine, tmp_path, monkeypatch
):
    from benchflow.kube import executors
    from benchflow.toolbox import platform

    file, _ = saved
    calls = []

    def discover(scoped, **kwargs):
        assert not kwargs
        calls.append(scoped.deployment.target.discovery)
        return "https://discovered.invalid/from-host", "/v1/models"

    monkeypatch.setattr(platform, "resolve_target_url", discover)
    monkeypatch.setattr(
        executors,
        "resolve_target_base_url",
        lambda *_: "https://discovered.invalid/from-host",
    )
    root = tmp_path / "discovered"
    result = CliRunner().invoke(
        cli,
        ["benchmark", "run", str(file), "--bundle", str(root)],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    assert calls == ["gateway-status-url"]
    assert (
        json.loads((root / "benchmark/observed.json").read_text())["endpoint"]
        == "https://discovered.invalid/from-host"
    )
    engine.unlink()
    rejected = CliRunner().invoke(
        cli,
        [
            "benchmark",
            "run",
            str(file),
            "--bundle",
            str(tmp_path / "redirected"),
            "--target-url",
            "https://other.invalid",
        ],
    )
    assert rejected.exit_code and "differs from" in str(rejected.exception)
    assert not engine.exists()


def test_unreachable_loopback_is_rejected_before_native_execution(
    saved, engine, tmp_path, monkeypatch
):
    from benchflow.toolbox.run_bundle import start_benchmark

    _, plan = saved
    root = tmp_path / "claimed"
    start = "2026-01-01T10:00:00+00:00"
    start_benchmark(plan, root, start)
    monkeypatch.setenv(
        "BENCHFLOW_OCI_LOOPBACK", json.dumps(["127.0.0.1", 2, "test-nonce"])
    )

    def unreachable(*args, **kwargs):
        raise ConnectionRefusedError

    monkeypatch.setattr(runner.socket, "create_connection", unreachable)
    with pytest.raises(ValidationError, match="loopback"):
        runner.acknowledge_claim(plan, root, start, "http://127.0.0.1:8000")
    with pytest.raises(ValidationError, match="does not own"):
        runner.acknowledge_claim(plan, root, "wrong", "https://recorded.invalid/team")
