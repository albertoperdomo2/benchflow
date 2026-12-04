import json
from pathlib import Path

import pytest
import yaml

from benchflow.config.inputs import resolve_inputs
from benchflow.config.profiles import named_document
from benchflow.contracts import ValidationError
from benchflow.loaders import load_run_plan_data

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "experiments/smoke/qwen3-06b-vllm-smoke.yaml"


def profile(
    directory, name, spec, parent=None, kind="DeploymentProfile", filename=None
):
    raw = {"kind": kind, "metadata": {"name": name}, "spec": spec}
    if parent is not None:
        raw["extends"] = parent
    (directory / (filename or f"{name}.yaml")).write_text(yaml.safe_dump(raw))


def test_inherit_builtins_and_override_by_type(tmp_path, monkeypatch):
    profile(
        tmp_path,
        "team-base",
        {"runtime": {"env": {"TEAM": "one"}, "vllm_args": ["--abc"]}},
        "vllm",
    )
    profile(
        tmp_path,
        "team-small",
        {"runtime": {"env": {"USER": None, "EXTRA": "two"}, "vllm_args": ["--new"]}},
        "team-base",
    )
    monkeypatch.setenv("BENCHFLOW_PROFILES_PATH", str(tmp_path))
    spec = named_document("team-small", "deployment").data["spec"]
    assert spec["runtime"]["env"] == {"TEAM": "one", "EXTRA": "two"}
    assert spec["runtime"]["vllm_args"] == ["--new"]
    assert spec["platform"] == "vllm"
    assert named_document("vllm").data["spec"]["runtime"]["env"]["USER"] == "benchflow"


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        ("missing", "Unknown parent"),
        ("cycle", "inheritance cycle"),
        ("duplicate", "Duplicate"),
    ],
)
def test_bad_catalog_has_no_implicit_fallback(tmp_path, invalid, message):
    if invalid == "duplicate":
        profile(tmp_path, "vllm", {})
    elif invalid == "cycle":
        profile(tmp_path, "one", {}, "two")
        profile(tmp_path, "two", {}, "one")
    else:
        profile(tmp_path, "child", {}, "absent")
    with pytest.raises(ValidationError, match=message):
        named_document("vllm", extra=tmp_path)


def test_typed_cli_values_and_immutable_saved_plan(tmp_path):
    plans = resolve_inputs(
        model="Qwen/Qwen3-0.6B",
        deployment_profile="vllm",
        benchmark_profile="guidellm-smoke",
        changes=("overrides.scale.replicas=[1, 2]", "stages.cleanup=false"),
    )
    assert [p.deployment.runtime.replicas for p in plans] == [1, 2]
    assert all(not p.stages.cleanup for p in plans)
    saved = tmp_path / "plans.json"
    saved.write_text(json.dumps([p.to_dict() for p in plans]))
    assert [p.to_dict() for p in resolve_inputs(saved)] == [p.to_dict() for p in plans]
    with pytest.raises(ValidationError, match="immutable"):
        resolve_inputs(saved, changes=("stages.cleanup=true",))
    for value in (
        "overrides.scale.typo=1",
        "execution._namespace_explicit=false",
        "stages.deploy=[true]",
        "overrides.scale.replicas=3.5",
    ):
        with pytest.raises(ValidationError):
            resolve_inputs(SMOKE, changes=(value,))


def test_historical_platform_name_preserves_release_and_original_profile_identity():
    data = resolve_inputs(SMOKE)[0].to_dict()
    data["deployment"]["platform"] = "rhaiis"
    data["deployment"]["release_name"] = "old-serving-release"
    data["profiles"]["deployment"] = "rhaiis-raw-vllm"
    plan = load_run_plan_data(data)
    assert plan.deployment.platform == "vllm"
    assert plan.deployment.release_name == "old-serving-release"
    assert plan.profiles.deployment == "rhaiis-raw-vllm"
    assert load_run_plan_data(plan.to_dict()).to_dict() == plan.to_dict()


def test_study_is_an_explicit_addition_to_the_installed_catalog():
    name = "epp-tracing-full-pprof"
    with pytest.raises(ValidationError):
        named_document(name, "metrics")
    assert (
        named_document(name, "metrics", ROOT / "studies/profiles").data["metadata"][
            "name"
        ]
        == name
    )


def test_direct_target_selection_is_portable_and_renders_offline():
    plan = resolve_inputs(SMOKE, cluster="gpu-a")[0]
    assert plan.target_cluster.kubeconfig_secret == "gpu-a"
