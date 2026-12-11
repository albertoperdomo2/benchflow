from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from benchflow import kueue
from benchflow.cluster import CommandError
from benchflow.config.inputs import resolve_inputs
from benchflow.contracts.transport import unpack_run_plan
from benchflow.orchestration import service
from benchflow.orchestration.service import _wait_for_matrix_children
from benchflow.orchestration.tekton import pipeline_parameter


@patch("benchflow.orchestration.service.time.sleep")
@patch("benchflow.orchestration.service.summarize_execution")
def test_matrix_watcher_survives_transient_api_failure(summarize, sleep) -> None:
    summarize.side_effect = [
        CommandError(
            "oc get pipelinerun child: The connection to the server was refused"
        ),
        {
            "status": "Succeeded",
            "finished": True,
            "succeeded": True,
            "message": "",
        },
    ]
    failures: list[str] = []

    _wait_for_matrix_children(["child"], namespace="benchflow", failures=failures)

    assert failures == []
    assert summarize.call_count == 2
    sleep.assert_called_once_with(5)


@patch("benchflow.orchestration.service.summarize_execution")
def test_matrix_watcher_preserves_non_transient_failure(summarize) -> None:
    summarize.side_effect = CommandError("oc get pipelinerun child: forbidden")

    with pytest.raises(CommandError, match="forbidden"):
        _wait_for_matrix_children(["child"], namespace="benchflow", failures=[])


@pytest.fixture
def matrix_cluster(monkeypatch):
    events = []
    children = {}
    summary = []

    def submit(manifest, namespace):
        labels = manifest["metadata"]["labels"]
        assert kueue.reservation_required_for_labels(labels)
        index = int(labels[service.MATRIX_CHILD_INDEX_LABEL])
        assert labels[service.MATRIX_PARENT_EXECUTION_LABEL] == "parent"
        assert (
            pipeline_parameter(manifest, service.MATRIX_RESULTS_CONFIGMAP_PARAM)
            == "results"
        )
        name = f"child-{index}"
        manifest["metadata"]["name"] = name
        scoped, _ = service._materialize_execution_name(manifest, namespace)
        children[index] = unpack_run_plan(
            json.loads(pipeline_parameter(scoped, "RUN_PLAN"))
        )
        events.append(("submit", (name,)))
        return name

    monkeypatch.setattr(service, "submit_execution_manifest", submit)
    monkeypatch.setattr(service._TEKTON, "get", lambda *_: {})
    monkeypatch.setattr(
        service, "create_matrix_results_configmap", lambda **_: "results"
    )
    monkeypatch.setattr(
        service,
        "_wait_for_matrix_children",
        lambda names, **_: events.append(("wait", tuple(names))),
    )
    monkeypatch.setattr(
        service,
        "print_matrix_results_summary",
        lambda *, child_names, **_: summary.extend(child_names),
    )
    return events, children, summary


@pytest.mark.parametrize("mode", ["parallel", "sequential"])
def test_raw_vllm_deployments_follow_submission_mode(matrix_cluster, mode):
    experiment = Path("experiments/vllm/inkling2-kv-offload-regression.yaml")
    plans = resolve_inputs(experiment)
    assert len(plans) == 2 and all(p.stages.deploy for p in plans)
    for plan in plans:
        plan.execution.mode = mode
    events, children, summary = matrix_cluster
    assert (
        service.run_matrix_supervisor(
            plans, child_execution_name="benchflow", parent_execution_name="parent"
        )
        == []
    )
    assert len({plan["deployment"]["release_name"] for plan in children.values()}) == 2
    assert summary == ["child-1", "child-2"]
    if mode == "parallel":
        assert events == [
            ("submit", ("child-1",)),
            ("submit", ("child-2",)),
            ("wait", tuple(summary)),
        ]
    else:
        assert events == [
            (action, (name,)) for name in summary for action in ("submit", "wait")
        ]


@pytest.mark.parametrize("platform_profile", ["vllm", "rhoai-distributed-default"])
def test_matrix_serializes_shared_endpoints_and_preserves_child_indices(
    matrix_cluster, platform_profile
):
    source = Path("experiments/smoke/qwen3-06b-existing-endpoint-metrics-smoke.yaml")
    (template,) = resolve_inputs(source, deployment_profile=platform_profile)
    urls = ["https://one.TEST", "https://one.test:443/v1/", "https://two.test"]
    plans = [
        replace(
            template,
            deployment=replace(
                template.deployment,
                target=replace(template.deployment.target, base_url=url),
            ),
        )
        for url in urls
    ]
    events, children, summary = matrix_cluster
    assert (
        service.run_matrix_supervisor(
            plans, child_execution_name="benchflow", parent_execution_name="parent"
        )
        == []
    )
    assert events == [
        ("submit", ("child-1",)),
        ("submit", ("child-3",)),
        ("wait", ("child-1",)),
        ("submit", ("child-2",)),
        ("wait", ("child-3", "child-2")),
    ]
    assert summary == ["child-1", "child-2", "child-3"]
    assert [
        children[i]["deployment"]["target"]["base_url"] for i in range(1, 4)
    ] == urls
    assert all(not child["stages"]["deploy"] for child in children.values())
