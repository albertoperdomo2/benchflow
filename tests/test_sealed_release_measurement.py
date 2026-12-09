"""Measure an existing sealed owner without selecting its serving inputs again."""

from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path

from click.testing import CliRunner
import pytest
import yaml

from benchflow.cli import cli
from benchflow.config.inputs import resolve_benchmark_profile, resolve_inputs
from benchflow.contracts import BenchmarkOutcome, ValidationError
from benchflow.kube import executors
from benchflow.loaders import load_run_plan_data
from benchflow.plans import benchmark_for_release
from benchflow.remote_jobs import remote_run_plan_json
from benchflow.replay import input_store, inputs, locking
from benchflow.toolbox import artifacts, benchmark, metrics
from benchflow.toolbox.run_bundle import collection_plan_for_release

ROOT = Path(__file__).resolve().parents[1]
A, B = "a" * 40, "b" * 40
RUNNER = "registry.invalid/runner@sha256:" + "d" * 64


@pytest.fixture
def author(tmp_path, monkeypatch):
    (source,) = resolve_inputs(ROOT / "experiments/smoke/qwen3-06b-vllm-smoke.yaml")
    calls = []

    def fetch(repo, *, repo_type, revision, tokenizer_only, cache, origins):
        calls.append((repo, revision))
        revision = revision or A
        files = (
            ["tokenizer.json"]
            if tokenizer_only
            else ["tokenizer.json", "model.safetensors"]
        )
        return {
            "kind": "huggingface",
            "repo": repo,
            "repo_type": repo_type,
            "revision": revision,
            "files": [
                input_store.store_stream(
                    BytesIO((revision + path).encode()), cache, path
                )
                for path in files
            ],
        }

    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(inputs, "hf_source", fetch)
    monkeypatch.setattr(
        locking,
        "pin_image",
        lambda ref: ref if "@" in ref else ref + "@sha256:" + "f" * 64,
    )

    monkeypatch.setattr(
        locking, "pin_runner_image", lambda ref: (ref, "linux/amd64", "")
    )

    def seal(*, measure=True, benchmark_profile=None):
        source.stages.benchmark = measure
        if benchmark_profile is not None:
            source.benchmark = benchmark_profile.spec
            source.profiles = replace(
                source.profiles, benchmark=benchmark_profile.metadata.name
            )
        return locking.seal_plans([source], benchflow_image=RUNNER)[0]

    return seal, calls


def test_new_benchmark_and_collectors_reuse_retained_owner(
    tmp_path, monkeypatch, author
):
    seal, calls = author
    owner = seal()
    monkeypatch.setenv("BENCHFLOW_RUNNER_IMAGE", owner.replay.runner_image)
    # Supply a new workload whose bytes must travel independently of this laptop.
    root = tmp_path / "measurement"
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    trace = tmp_path / "data.jsonl"
    trace.write_text('{"text":"a distinct workload"}\n')
    (profiles / "run.yaml").write_text(
        yaml.safe_dump(
            {
                "kind": "BenchmarkProfile",
                "metadata": {"name": "retained-workload"},
                "extends": "aiperf-smoke",
                "spec": {"aiperf": {"input_file": str(trace)}},
            }
        )
    )

    def no_fetch(*a, **kw):
        pytest.fail("A retained serving or client dependency was fetched again")

    monkeypatch.setattr(inputs, "hf_source", no_fetch)
    monkeypatch.setattr(locking, "pin_image", no_fetch)
    monkeypatch.setattr(locking, "pin_runner_image", no_fetch)
    monkeypatch.setattr(
        "benchflow.deployment_lifecycle.plan_for_reference",
        lambda ref, namespace: owner,
    )
    monkeypatch.setattr(
        executors, "select_executor", lambda *a, **kw: executors.LocalExecutor(False)
    )
    monkeypatch.setattr("benchflow.replay.runner.in_recorded_image", lambda plan: True)
    monkeypatch.setattr(
        "benchflow.toolbox.platform.resolve_target_url",
        lambda *a, **kw: ("http://unused", "/v1/models"),
    )
    monkeypatch.setattr(
        benchmark,
        "_execute_local",
        lambda *a, **kw: BenchmarkOutcome(
            "2026-01-01T10:00:00Z", "2026-01-01T10:01:00Z"
        ),
    )
    result = CliRunner().invoke(
        cli,
        [
            "benchmark",
            "run",
            "--deployment-ref",
            "retained",
            "--profiles-dir",
            str(profiles),
            "--benchmark-profile",
            "retained-workload",
            "--bundle",
            str(root),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    recorded = json.loads((root / "metadata/run-plan.json").read_text())
    measured = load_run_plan_data(recorded)
    pins = measured.replay
    assert (
        measured.deployment == owner.deployment and measured.benchmark.tool == "aiperf"
    )
    assert (
        measured.mlflow.tags["benchflow.deployment.owner_replay_sha256"]
        == owner.replay.digest
    )
    assert pins.digest != owner.replay.digest and pins.runner_image == RUNNER
    assert pins.runner_platform == owner.replay.runner_platform
    assert set(pins.images.values()) == {RUNNER} and pins.git == pins.platform == {}
    assert set(pins.inputs["sources"]) == {"tokenizer", "data"}
    assert (
        pins.inputs["sources"]["tokenizer"]
        == owner.replay.inputs["sources"]["tokenizer"]
    )
    assert calls == [(owner.model.resolved_name(), "")]
    assert (
        pins.inputs["inline"]
        and json.loads((root / "bundle.json").read_text())["steps"]["benchmark"]
        == "succeeded"
    )
    (worker,) = resolve_inputs(run_plan_json=remote_run_plan_json(measured))
    assert worker.replay.digest == pins.digest
    trace.unlink()
    (profiles / "run.yaml").unlink()
    monkeypatch.setattr(inputs, "lock_inputs", no_fetch)
    monkeypatch.setattr(inputs, "data_file", no_fetch)
    monkeypatch.setenv("BENCHFLOW_PROFILES_PATH", str(tmp_path / "missing"))
    collected = []

    def record(plan, **kw):
        collected.append(plan.to_dict())
        return root

    monkeypatch.setattr(artifacts, "collect_plan_artifacts", record)
    monkeypatch.setattr(metrics, "collect_plan_metrics", record)
    for operation in ("artifacts", "metrics"):
        result = CliRunner().invoke(
            cli,
            [
                "collect",
                operation,
                "--deployment-ref",
                "retained",
                "--bundle",
                str(root),
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
    assert collected == [recorded, recorded]
    other = replace(
        owner, deployment=replace(owner.deployment, release_name="another-release")
    )
    with pytest.raises(ValidationError, match="different deployment"):
        collection_plan_for_release(other, root)


def test_deploy_only_owner_uses_its_model_tokenizer_unless_profile_requests_another_revision(
    author,
):
    seal, calls = author
    owner = seal(measure=False)
    assert set(owner.replay.inputs["sources"]) == {"model"}
    measured = benchmark_for_release(owner, None)
    assert set(measured.replay.inputs["sources"]) == {"tokenizer"}
    assert measured.replay.inputs["sources"]["tokenizer"]["revision"] == A
    assert calls == [(owner.model.resolved_name(), "")]
    profile = resolve_benchmark_profile("aiperf-smoke", None)
    profile.spec.aiperf.args["tokenizer_revision"] = B
    measured = benchmark_for_release(owner, profile)
    assert measured.replay.inputs["sources"]["tokenizer"]["revision"] == B
    assert calls[-1] == (owner.model.resolved_name(), B)
    assert (
        load_run_plan_data(measured.to_dict()).replay.digest == measured.replay.digest
    )


@pytest.mark.parametrize("size", [32, 40000])
def test_matching_input_keeps_its_recorded_bytes_or_detached_digest(
    author, tmp_path, monkeypatch, size
):
    seal, _ = author
    data = tmp_path / "trace.jsonl"
    data.write_bytes(b"a" * size)
    original = resolve_benchmark_profile("aiperf-smoke", None)
    original.spec.aiperf.args["input_file"] = str(data)
    owner = seal(benchmark_profile=original)
    measured_profile = resolve_benchmark_profile("aiperf-smoke", None)
    measured_profile.spec.aiperf.args.update(input_file=str(data), request_count=100)
    data.unlink()
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(tmp_path / "different-machine"))
    measured = benchmark_for_release(owner, measured_profile)
    assert (
        measured.replay.inputs["sources"]["data"]
        == owner.replay.inputs["sources"]["data"]
    )
    assert measured.replay.inputs["inline"] == owner.replay.inputs["inline"]
    assert bool(inputs.detached_input_digests(measured.replay.inputs)) == (size > 32768)
    assert measured.replay.inputs["workload"] != owner.replay.inputs["workload"]
