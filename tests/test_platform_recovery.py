"""Offline recovery of targeted installation and its coordination state."""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from benchflow.cluster import CommandError
from benchflow.commands.inputs import single_plan
from benchflow.platforms import RhoaiPlatform
from benchflow.platform_state import setup_key_for_plan
from benchflow.setup import llmd
from benchflow.toolbox import platform


def test_partial_installer_resumes_its_saved_ownership_and_failed_teardown_holds_state(
    monkeypatch,
):
    plan = single_plan(
        Path("experiments/smoke/qwen3-06b-rhoai-distributed-default-smoke.yaml")
    )
    state = {}
    calls = []
    monkeypatch.setattr(platform, "require_any_command", lambda *_: "oc")
    monkeypatch.setattr(
        platform, "platform_prepare_lock", lambda *_a, **_k: nullcontext()
    )
    monkeypatch.setattr(
        platform, "load_cluster_platform_state", lambda *_: deepcopy(state)
    )
    monkeypatch.setattr(
        platform,
        "persist_cluster_platform_state",
        lambda _k, _ns, data: state.update(deepcopy(data)),
    )
    monkeypatch.setattr(
        platform, "clear_cluster_platform_state", lambda *_: state.clear()
    )

    def install(self, scoped, *, previous, checkpoint, **kwargs):
        calls.append(deepcopy(previous))
        if previous is None:
            checkpoint({"platform": "rhoai", "operatorgroup_managed": True})
            raise CommandError("interrupted during subscription creation")
        assert previous["operatorgroup_managed"]
        return {**previous, "operator_subscription_managed": True}

    monkeypatch.setattr(RhoaiPlatform, "setup", install)
    with pytest.raises(CommandError, match="interrupted"):
        platform.setup_platform(plan)
    assert not state["installed_key"] and state["setup_state"]["operatorgroup_managed"]
    platform.setup_platform(plan)
    assert state["installed_key"] == setup_key_for_plan(plan)
    assert len(calls) == 2
    deleted = []

    def teardown(self, scoped, saved, **_):
        deleted.append(saved)
        assert saved["operatorgroup_managed"] and saved["operator_subscription_managed"]
        if len(deleted) == 1:
            raise CommandError("operator deletion pending")

    monkeypatch.setattr(RhoaiPlatform, "reset", teardown)
    with pytest.raises(CommandError, match="pending"):
        platform.teardown_platform(plan, {})
    assert (
        not state["installed_key"]
        and state["setup_state"]["operator_subscription_managed"]
    )
    platform.teardown_platform(plan, {})
    assert not state


def test_llmd_teardown_removes_only_confirmed_gateway_crds(monkeypatch):
    installs = {
        "gateways.gateway.networking.k8s.io": "preexisting",
        "httproutes.gateway.networking.k8s.io": "ours",
        "inferencepools.inference.networking.k8s.io": "recreated",
    }
    monkeypatch.setattr(llmd, "_gateway_crds", lambda *_: installs)
    monkeypatch.setattr(llmd, "require_any_command", lambda *_: "oc")
    commands = []
    monkeypatch.setattr(llmd, "run_command", lambda cmd, **kw: commands.append(cmd))
    llmd.teardown_llmd(
        None,
        {
            "platform": "llm-d",
            "gateway": "standalone",
            "gateway_dependencies_managed": True,
            "gateway_crds_before": {
                "gateways.gateway.networking.k8s.io": "preexisting"
            },
            "gateway_crds_created": {
                "httproutes.gateway.networking.k8s.io": "ours",
                "inferencepools.inference.networking.k8s.io": "used-to-be-ours",
            },
        },
    )
    assert [cmd[3] for cmd in commands] == ["httproutes.gateway.networking.k8s.io"]


def test_shared_lmcache_lives_in_coordination_namespace_and_restricts_ingress_to_the_workload():
    from benchflow.lmcache import configure_lmcache, lmcache_documents

    plan = single_plan(
        Path("experiments/smoke/qwen3-06b-rhoai-distributed-default-smoke.yaml")
    )
    deployment = replace(
        plan.deployment,
        namespace="team-a",
        options={"lmcache": {"cpu_gib": 8}},
        runtime=replace(
            plan.deployment.runtime,
            image="example.invalid/vllm-lmcache",
            replicas=1,
            tensor_parallelism=1,
        ),
    )
    plan = replace(
        plan,
        deployment=configure_lmcache(
            deployment, model_name=plan.model.name, namespace="coord"
        ),
        target_cluster=replace(plan.target_cluster, coordination_namespace="coord"),
    )
    docs = lmcache_documents(plan)
    assert all(doc["metadata"]["namespace"] == "coord" for doc in docs)
    policy = next(doc for doc in docs if doc["kind"] == "NetworkPolicy")
    assert "team-a" in str(policy["spec"]["ingress"])
    other = replace(plan, deployment=replace(plan.deployment, namespace="team-b"))
    assert setup_key_for_plan(other) != setup_key_for_plan(plan)


def test_target_teardown_pins_configmap_uid_and_validates_owned_resources(monkeypatch):
    import json
    from types import SimpleNamespace
    from benchflow import platform_state as state
    from benchflow.contracts import ValidationError

    resource = {
        "metadata": {"uid": "first"},
        "data": {
            state.PLATFORM_STATE_DATA_KEY: json.dumps(
                {
                    "installed_key": "rhoai:version",
                    "setup_state": {
                        "platform": "rhoai",
                        "operator_namespace_created": False,
                    },
                }
            )
        },
    }
    monkeypatch.setattr(
        state,
        "run_command",
        lambda *_, **__: SimpleNamespace(stdout=json.dumps(resource)),
    )

    def read():
        return state.load_cluster_platform_state("test-kubectl", "ns", include_uid=True)

    observed = read()
    first = state.teardown_state_digest(observed)
    assert "configmap_uid" not in state.load_cluster_platform_state(
        "test-kubectl", "ns"
    )
    assert state.teardown_state_digest({**observed, "installed_key": ""}) == first
    resource["metadata"]["uid"] = "replacement"
    assert state.teardown_state_digest(read()) != first
    for field, value in {
        "operator_namespace_created": "false",
        "operator_csv_name": ["csv"],
        "gateway_dependencies_managed": 1,
        "shared_services": "lmcache",
        "lmcache": "false",
        "gateway_crds_before": [],
        "patched_istio_crds": [{"name": "crd", "labels": "wrong"}],
        "restorable_manifests": [{"metadata": {}}],
    }.items():
        with pytest.raises(ValidationError, match=field):
            state.teardown_state_digest(
                {**observed, "setup_state": {"platform": "rhoai", field: value}}
            )
