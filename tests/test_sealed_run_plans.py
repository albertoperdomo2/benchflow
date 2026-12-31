"""Public author, replay and offline pack paths with disposable local origins."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from click.testing import CliRunner
import pytest
import yaml

from benchflow.cli import cli
from benchflow.config.inputs import resolve_inputs
from benchflow.contracts import ValidationError
from benchflow.contracts.transport import unpack_run_plan
from benchflow.loaders import load_run_plan_data
from benchflow.plans import scope_execution_release
from benchflow.replay import git, oci


def command(*args):
    result = CliRunner().invoke(cli, list(args), catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output.strip()


def experiment(directory):
    source = directory / "experiment.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "kind": "Experiment",
                "metadata": {"name": "seal-test"},
                "spec": {
                    "model": {"name": "example/model"},
                    "deployment_profile": "vllm",
                    "benchmark_profile": "guidellm-smoke",
                    "metrics_profile": "default",
                },
            }
        )
    )
    return source


def test_sealed_plan_outlives_catalog_and_registry(
    tmp_path, monkeypatch, replay_origins
):
    from benchflow.replay import images
    from benchflow.config import inputs
    from benchflow.orchestration import templates

    source = experiment(tmp_path)
    overrides = tmp_path / "custom-profiles"
    overrides.mkdir()
    (overrides / "override.yml").write_text(
        yaml.safe_dump(
            {
                "kind": "DeploymentProfile",
                "extends": "vllm",
                "metadata": {"name": "vllm"},
                "spec": {"runtime": {"replicas": 3}},
            }
        )
    )
    monkeypatch.setenv("BENCHFLOW_PROFILES_DIR", str(overrides))
    monkeypatch.setenv("BENCHFLOW_NAMESPACE", "original-team")
    monkeypatch.setenv("BENCHFLOW_CLUSTER", "local")
    saved = tmp_path / "plan.json"
    saved.write_text(command("experiment", "resolve", str(source), "--format", "json"))
    original = json.loads(saved.read_text())
    assert original["execution"]["namespace"] == "original-team"
    assert original["target_cluster"]["name"] == "local"
    assert not original["target_cluster"]["kubeconfig_secret"]
    assert original["deployment"]["runtime"]["replicas"] == 3
    assert original["replay"]["runner_image"].endswith("@" + replay_origins[2])
    plan = load_run_plan_data(original)
    assert plan.to_dict() == original
    scoped = scope_execution_release(plan, execution_name="new-attempt")
    assert scoped.replay.digest == plan.replay.digest
    assert (
        load_run_plan_data(scoped.to_dict()).deployment.release_name
        != plan.deployment.release_name
    )

    overrides.rename(tmp_path / "retired-profile-directory")
    source.unlink()
    monkeypatch.setenv("BENCHFLOW_IMAGE", "example/changed:next")
    monkeypatch.setenv("BENCHFLOW_PROFILES_PATH", str(overrides))
    monkeypatch.setenv("BENCHFLOW_NAMESPACE", "another-execution-namespace")
    monkeypatch.setenv("BENCHFLOW_CLUSTER", "another-target")

    def unavailable(*a, **k):
        pytest.fail("A saved plan tried to resolve an authoring input")

    monkeypatch.setattr(images, "skopeo", unavailable)
    monkeypatch.setattr(inputs.ProfileCatalog, "load", unavailable)
    monkeypatch.setattr(templates, "packaged_pipeline_specs", unavailable)
    monkeypatch.setattr("huggingface_hub.HfApi.repo_info", unavailable)
    assert command("experiment", "validate", str(saved)).startswith("valid\n")
    rendered = json.loads(
        command("experiment", "render", str(saved), "--format", "json")
    )
    params = {p["name"]: p["value"] for p in rendered["spec"]["params"]}
    assert params["BENCHFLOW_IMAGE"] == plan.replay.runner_image
    assert unpack_run_plan(json.loads(params["RUN_PLAN"])) == original
    assert rendered["spec"]["pipelineSpec"] == plan.replay.pipelines["benchflow-e2e"]
    assert all("taskRef" not in t for t in rendered["spec"]["pipelineSpec"]["tasks"])
    assert resolve_inputs(run_plan_json=json.dumps(original))[0].to_dict() == original
    for selector in ("--workload-namespace", "--cluster"):
        with pytest.raises(ValidationError, match="immutable"):
            command("experiment", "render", str(saved), selector, "another")
    with pytest.raises(ValidationError, match="runner image"):
        command(
            "experiment",
            "render",
            str(saved),
            "--benchflow-image",
            "example/changed:next",
        )
    for field in ("replay", "deployment", "target_cluster"):
        edited = deepcopy(original)
        if field == "replay":
            edited["replay"]["pipelines"]["benchflow-e2e"]["tasks"][0]["name"] = (
                "edited"
            )
        elif field == "target_cluster":
            edited[field]["kubeconfig_secret"] = "different-target"
        else:
            edited["deployment"]["runtime"]["replicas"] = 100
        with pytest.raises(ValidationError, match="digest|sha256"):
            load_run_plan_data(edited)
    with pytest.raises(ValidationError, match="requires replay"):
        load_run_plan_data({k: v for k, v in original.items() if k != "replay"})


def test_a_saved_plan_with_report_panels_loads_again(tmp_path, replay_origins):
    source = experiment(tmp_path)
    document = yaml.safe_load(source.read_text())
    document["spec"]["benchmark_profile"] = "aiperf-smoke"
    source.write_text(yaml.safe_dump(document))
    for fmt in ("json", "yaml"):
        text = command("experiment", "resolve", str(source), "--format", fmt)
        saved = tmp_path / f"plan.{fmt}"
        saved.write_text(text)
        if fmt == "json":
            assert '"scale": 1e-09' in text
        (plan,) = resolve_inputs(saved)
        assert plan.replay and plan.report_metrics


def test_old_plan_stays_readable_without_inventing_pins(tmp_path):
    (old,) = resolve_inputs(experiment(tmp_path))
    (result,) = resolve_inputs(run_plan_json=json.dumps(old.to_dict()), seal=True)
    assert result.replay is None and old.to_dict() == result.to_dict()


@pytest.mark.skipif(
    shutil.which("skopeo") is None, reason="skopeo is required for a real OCI transfer"
)
def test_offline_pack_includes_verified_oci_layers_and_model(
    tmp_path, monkeypatch, replay_origins
):
    cache, layout, digest = replay_origins
    source = experiment(tmp_path)
    saved = tmp_path / "plan.json"
    saved.write_text(command("experiment", "resolve", str(source), "--format", "json"))
    plan = load_run_plan_data(json.loads(saved.read_text()))
    root = oci.image_path(plan.replay.runner_image, cache)
    oci.write_layout("oci:" + str(layout) + ":replay", plan.replay.runner_image, root)
    output = tmp_path / "transported"
    assert command("experiment", "pack", str(saved), "-o", str(output)) == str(output)
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(tmp_path / "empty"))
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", lambda **k: pytest.fail("pack contacted Hub")
    )
    assert command("experiment", "validate", str(output)).startswith("valid\n")
    copied = output / "images" / digest[7:]
    raw = subprocess.check_output(
        ["skopeo", "inspect", "--raw", f"oci:{copied}:replay"]
    )
    assert "sha256:" + hashlib.sha256(raw).hexdigest() == digest
    config = json.loads(raw)["config"]["digest"][7:]
    (copied / "blobs/sha256" / config).write_bytes(b"tampered")
    with pytest.raises(ValidationError, match="OCI blob"):
        command("experiment", "validate", str(output))
    with pytest.raises(ValidationError, match="already exists"):
        command("experiment", "pack", str(saved), "-o", str(output))


def test_git_bundle_checks_out_original_commit_after_annotated_tag_moves(
    tmp_path, monkeypatch
):
    origin = tmp_path / "repo"
    origin.mkdir()

    def commit(*args):
        return subprocess.check_output(
            [
                "git",
                "-C",
                str(origin),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                *args,
            ],
            text=True,
        ).strip()

    commit("init", "--quiet")
    (origin / "values.yaml").write_text("first")
    commit("add", "values.yaml")
    commit("commit", "--quiet", "-m", "first")
    commit("tag", "-a", "v1.0", "-m", "release")
    sha = git.resolve_commit(str(origin), "v1.0")
    assert sha == commit("rev-parse", "HEAD")
    pins = {"url": str(origin), "commit": sha}
    pack = tmp_path / "pack"
    git.export_git(pins, pack)
    git.verify_git(pins, pack)
    (origin / "values.yaml").write_text("second")
    commit("commit", "-qam", "second")
    commit("tag", "-f", "v1.0")
    assert git.resolve_commit(str(origin), "v1.0") != sha
    origin.rename(tmp_path / "gone")
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(pack))
    from benchflow.repository import clone_repo

    target = tmp_path / "checkout"
    assert clone_repo(url=pins["url"], revision=sha, output_dir=target) == sha
    assert (target / "values.yaml").read_text() == "first"


def test_checkout_has_a_distinct_overlay_for_same_name_profiles():
    root = Path(__file__).resolve().parents[1]
    from benchflow.resources import builtin_profiles

    assert (root / "profiles").is_dir()
    assert not (root / "profiles").samefile(builtin_profiles())


def test_large_plans_reach_workers_without_oversize_arguments(tmp_path, replay_origins):
    from benchflow.contracts.transport import local_worker_args, remote_worker_args
    from benchflow.orchestration.service import render_execution_manifest

    (plan,) = resolve_inputs(experiment(tmp_path), seal=True)
    manifest = render_execution_manifest(plan)
    parent = (
        "@benchflow-run/$(context.pipelineRun.namespace)/$(context.pipelineRun.name)"
    )
    for task in (
        manifest["spec"]["pipelineSpec"]["tasks"]
        + manifest["spec"]["pipelineSpec"]["finally"]
    ):
        for param in task.get("params", []):
            if param["name"] == "RUN_PLAN":
                assert param["value"] == parent
    huge = json.dumps({"data": "a" * 250_000})
    original = ["experiment", "validate", "--run-plan-json", huge, "--format", "json"]
    remote = remote_worker_args(original)
    assert max(map(len, remote)) < 64 * 1024

    def from_run(namespace, name):
        assert (namespace, name) == ("team", "attempt")
        return huge

    assert local_worker_args(remote, from_run) == original
    inline = [*original[:3], "@benchflow-run/team/attempt", *original[4:]]
    assert local_worker_args(inline, from_run) == original


def test_matrix_transports_one_copy_of_each_file_inventory(tmp_path, replay_origins):
    from benchflow.orchestration.matrix_payloads import (
        expand_matrix_payload,
        matrix_payload_json,
    )

    (plan,) = resolve_inputs(experiment(tmp_path), seal=True)
    raw = plan.to_dict()
    packed = json.loads(matrix_payload_json([raw, raw]))
    assert len(packed["sources"]) == len(raw["replay"]["inputs"]["sources"])
    assert (
        packed["plans"][0]["replay"]["inputs"]["sources"]
        == packed["plans"][1]["replay"]["inputs"]["sources"]
    )
    assert expand_matrix_payload(packed) == [raw, raw]
    packed["sources"].clear()
    with pytest.raises(ValidationError, match="inventory"):
        expand_matrix_payload(packed)
