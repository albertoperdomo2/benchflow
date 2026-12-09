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


def test_experiment_only_requires_prometheus_for_the_selected_collector(tmp_path):
    profile(
        tmp_path,
        "serving-instrumentation",
        {"tracing": {"mode": "off"}},
        kind="MetricsProfile",
    )
    profile(
        tmp_path,
        "collector",
        {"prometheus_url": "http://metrics.example"},
        "serving-instrumentation",
        kind="MetricsProfile",
    )
    (plan,) = resolve_inputs(SMOKE, metrics_profile="collector", profiles_dir=tmp_path)
    assert plan.collection_profile().spec.prometheus_url == "http://metrics.example"
    with pytest.raises(ValidationError, match="spec.prometheus_url"):
        resolve_inputs(
            SMOKE, metrics_profile="serving-instrumentation", profiles_dir=tmp_path
        )


def test_yaml_and_direct_fields_use_one_schema(tmp_path):
    raw = yaml.safe_load(SMOKE.read_text())
    raw["spec"].update(service_account="team-runner", ttl_seconds_after_finished=0)
    file = tmp_path / "experiment.yaml"
    file.write_text(yaml.safe_dump(raw))
    (direct,) = resolve_inputs(
        SMOKE, changes=("service_account=team-runner", "ttl_seconds_after_finished=0")
    )
    assert resolve_inputs(file)[0].to_dict() == direct.to_dict()
    assert (
        direct.service_account == "team-runner"
        and direct.ttl_seconds_after_finished == 0
    )
    raw["spec"]["stages"] = {"clenaup": False}
    file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError, match="stages.clenaup"):
        resolve_inputs(file)
    with pytest.raises(ValidationError, match="stages.clenaup"):
        resolve_inputs(SMOKE, changes=("stages.clenaup=false",))


@pytest.mark.parametrize("value", [-1, 0.1, True])
def test_invalid_retention_does_not_render(value, tmp_path):
    raw = yaml.safe_load(SMOKE.read_text())
    raw["spec"]["ttl_seconds_after_finished"] = value
    file = tmp_path / "experiment.yaml"
    file.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError, match="ttl_seconds_after_finished"):
        resolve_inputs(file)


def test_historical_llmd_plan_reports_pinned_version_during_validation():
    source = ROOT / "experiments/smoke/qwen3-06b-llm-d-smoke.yaml"
    data = resolve_inputs(source)[0].to_dict()
    data["deployment"]["repo_ref"] = "v0.8.0"
    with pytest.raises(ValidationError, match=r"v0.9.0.*v0.8.0"):
        load_run_plan_data(data)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("rhaiis-raw-vllm", "vllm"),
        ("rhaiis-glm-5-2-fp8-h200-node2", "vllm-glm-5-2-fp8-h200-node2"),
        ("rhaiis-kimi-k3-tp8-dp4-ep32", "vllm-kimi-k3-tp8-dp4-ep32"),
    ],
)
def test_original_experiment_selects_the_canonical_deployment(old, new):
    from benchflow.loaders import ProfileCatalog

    catalog = ProfileCatalog.load()
    assert old not in catalog.deployments
    assert catalog.require_deployment(old) is catalog.require_deployment(new)
