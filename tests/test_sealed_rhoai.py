"""Replay RHOAI's installed configuration without contacting a cluster or registry."""

from pathlib import Path
from dataclasses import replace

import pytest

from benchflow.commands.inputs import single_plan
from benchflow.contracts import ValidationError
from benchflow.loaders import load_run_plan_data
from benchflow.platforms import RhoaiPlatform
from benchflow.renderers.deployment import render_rhoai_manifest
from benchflow.replay import locking, rhoai


def test_preset_images_and_semantic_identities_survive_archival(
    rhoai_inventory, replay_origins
):
    plan, sets, config, _ = rhoai_inventory
    (sealed,) = locking.seal_plans([plan], benchflow_image="test/benchflow:v1")
    archived = load_run_plan_data(sealed.to_dict())
    state = archived.replay.platform
    spec = render_rhoai_manifest(archived)["spec"]
    assert spec["baseRefs"] == [{"name": name} for name in state["base_refs"]]
    assert state["presets"][0]["namespace"] == plan.deployment.namespace
    assert set(state["images"]) == {
        "test/runtime:local",
        "test/epp:1",
        "test/init:1",
        "test/sidecar:1",
    }
    pins = archived.replay.images
    scheduler = spec["router"]["scheduler"]["template"]["containers"]
    assert scheduler == [{"name": "epp", "image": pins["test/epp:1"]}]
    runtime = spec["template"]
    assert runtime["containers"][0]["image"] == pins["test/runtime:local"]
    assert runtime["containers"][1:] == [
        {"name": "sidecar", "image": pins["test/sidecar:1"]}
    ]
    assert runtime["initContainers"] == [{"name": "init", "image": pins["test/init:1"]}]
    assert "@sha256:" in pins["test/epp:1"]
    sets[plan.deployment.namespace][0]["metadata"]["resourceVersion"] = "22"
    config["data"]["unused"] = "changes independently"
    rhoai.verify_rhoai(archived)
    config["data"]["scheduler.yaml"] = "profiles: [different]"
    with pytest.raises(ValidationError, match="differ from this sealed"):
        RhoaiPlatform().prepare_apply(archived)
    config["data"]["scheduler.yaml"] = "profiles: [one]"
    sets[plan.deployment.namespace][0]["spec"]["template"]["containers"][1]["args"] = [
        "drift"
    ]
    with pytest.raises(ValidationError, match="differ from this sealed"):
        RhoaiPlatform().prepare_apply(archived)


def test_missing_required_preset_stops_sealing_and_plain_isvc_skips_the_lookup(
    rhoai_inventory, monkeypatch
):
    plan, sets, _, calls = rhoai_inventory
    sets[rhoai.RHOAI_APPLICATIONS_NAMESPACE].pop(1)
    with pytest.raises(
        ValidationError, match="Cannot select one installed RHOAI scheduler"
    ):
        rhoai.prepare_rhoai(plan)
    calls.clear()
    plain = single_plan(Path("experiments/smoke/qwen3-06b-rhoai-isvc-smoke.yaml"))
    assert rhoai.prepare_rhoai(plain) == (plain, {})
    assert not calls
    monkeypatch.setattr(rhoai, "run_json_command", lambda _: {"resources": []})
    with pytest.raises(ValidationError, match="does not serve.*v1alpha1"):
        rhoai.prepare_rhoai(plan)


def test_explicit_primary_image_overrides_unresolved_operator_default(
    rhoai_inventory, replay_origins
):
    plan, sets, _, _ = rhoai_inventory
    pod = sets[plan.deployment.namespace][0]["spec"]["template"]
    pod["containers"][0]["image"] = "{{ .RuntimeImage }}"
    with pytest.raises(ValidationError, match="runtime/containers/main is a template"):
        rhoai.prepare_rhoai(plan)
    runtime = replace(plan.deployment.runtime, image="registry.test/vllm:chosen")
    plan = replace(plan, deployment=replace(plan.deployment, runtime=runtime))
    (sealed,) = locking.seal_plans([plan], benchflow_image="test/benchflow:v1")
    rhoai.verify_rhoai(sealed)
    assert (
        sealed.deployment.runtime.image
        == sealed.replay.images["registry.test/vllm:chosen"]
    )


def test_separate_epp_default_and_values_substituted_by_controller(
    rhoai_inventory, replay_origins, monkeypatch
):
    plan, sets, _, _ = rhoai_inventory
    system = rhoai.RHOAI_APPLICATIONS_NAMESPACE
    scheduler = sets[system][1]
    del scheduler["spec"]["router"]["scheduler"]["config"]
    epp = {
        "metadata": {
            "name": scheduler["metadata"]["name"] + "-eppconfig-default",
            "namespace": system,
        },
        "spec": {
            "router": {
                "scheduler": {
                    "config": {"inline": {"schedulingProfiles": [{"name": "default"}]}}
                }
            }
        },
    }
    sets[system].append(epp)
    sets[plan.deployment.namespace][0]["spec"]["template"]["containers"][0]["args"] = [
        "{{ .GlobalConfig.EnableTLS }}"
    ]
    query = rhoai.run_json_command
    config = {"data": {"ingress": '{"enableTLS":true}'}}

    def api(argv):
        if argv[2] == "configmap" and argv[3] == "inferenceservice-config":
            assert argv[5] == system
            return config
        return query(argv)

    monkeypatch.setattr(rhoai, "run_json_command", api)
    (sealed,) = locking.seal_plans([plan], benchflow_image="test/benchflow:v1")
    state = sealed.replay.platform
    assert state["base_refs"][-1] == epp["metadata"]["name"]
    assert state["system_config"]["namespace"] == system
    assert "enableTLS" not in str(state)
    rhoai.verify_rhoai(sealed)
    config["data"]["ingress"] = '{"enableTLS":false}'
    with pytest.raises(ValidationError, match="differ from this sealed"):
        rhoai.verify_rhoai(sealed)
