"""Reconstruct remote runs from the serialized objects Tekton actually stores."""

from dataclasses import replace
import json
from pathlib import Path

import pytest

from benchflow.commands.inputs import single_plan
from benchflow.contracts.models import RuntimePVCMountSpec
from benchflow.loaders import load_run_plan_data
from benchflow.orchestration import rerun
from benchflow.orchestration.matrix_payloads import RUN_PLANS_ANNOTATION
from benchflow.orchestration.service import render_execution_manifest
from benchflow.plans import scope_execution_release, scope_matrix_child_release


@pytest.mark.parametrize("selection", ["all", "failed"])
def test_remote_rerun_restores_execution_identity_image_and_pre_matrix_claims(
    monkeypatch, selection
):
    image = "test-registry/runner@sha256:" + "f" * 64
    plan = single_plan(Path("experiments/smoke/qwen3-06b-vllm-smoke.yaml"))
    ns = "run-team"
    plan = replace(
        plan,
        execution=replace(plan.execution, namespace=ns),
        target_cluster=replace(
            plan.target_cluster, name="west", kubeconfig_secret="gpu-west"
        ),
        deployment=replace(
            plan.deployment,
            runtime=replace(
                plan.deployment.runtime,
                pvc_mounts=[
                    RuntimePVCMountSpec(
                        "scratch",
                        "scratch",
                        "/scratch",
                        create=True,
                        size="1Gi",
                        access_modes=["ReadWriteOnce"],
                    )
                ],
            ),
        ),
    )
    children = []
    for idx in range(2):
        name = f"original-child-{idx}"
        child = scope_matrix_child_release(
            plan, matrix_execution_name="original-parent"
        )
        child = scope_execution_release(child, execution_name=name)
        payload = render_execution_manifest(child, benchflow_image=image)
        payload["metadata"]["name"] = name
        raw = json.loads(
            next(
                p["value"] for p in payload["spec"]["params"] if p["name"] == "RUN_PLAN"
            )
        )
        assert (
            raw["target_cluster"]["kubeconfig"]
            and raw["target_cluster"]["kubeconfig_secret"] == "gpu-west"
        )
        children.append(payload)
    parent = {
        "metadata": {
            "name": "original-parent",
            "labels": {
                "benchflow.io/platform": "matrix",
                "benchflow.io/mode": "matrix",
            },
        },
        "spec": {"params": [{"name": "BENCHFLOW_IMAGE", "value": image}]},
    }
    by_name = {r["metadata"]["name"]: r for r in [parent, *children]}
    monkeypatch.setattr(rerun, "get_execution", lambda ns, name: by_name[name])
    monkeypatch.setattr(
        rerun,
        "summarize_execution",
        lambda ns, name: {"finished": True, "succeeded": name.endswith("-1")},
    )
    monkeypatch.setattr(rerun, "list_execution_payloads", lambda *a, **k: children)

    result = rerun.render_rerun(ns, "original-parent", selection)
    params = {p["name"]: p["value"] for p in result["spec"]["params"]}
    assert params["BENCHFLOW_IMAGE"] == image
    assert result["metadata"]["namespace"] == ns
    saved = (
        json.loads(result["metadata"]["annotations"][RUN_PLANS_ANNOTATION])
        if selection == "all"
        else [json.loads(params["RUN_PLAN"])]
    )
    assert len(saved) == (2 if selection == "all" else 1)
    for raw in saved:
        assert raw["target_cluster"]["kubeconfig_secret"] == "gpu-west"
        assert raw["deployment"]["runtime"]["pvc_mounts"][0]["claim_name"] == "scratch"
        assert load_run_plan_data(raw).execution.namespace == ns
    override = rerun.render_rerun(
        ns,
        children[0]["metadata"]["name"],
        "all",
        benchflow_image="test-registry/other",
    )
    assert (
        next(
            p["value"]
            for p in override["spec"]["params"]
            if p["name"] == "BENCHFLOW_IMAGE"
        )
        == "test-registry/other"
    )
