from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from benchflow.cluster import CommandError
from benchflow.loaders import ProfileCatalog, load_experiment
from benchflow.matrix import resolve_experiment_matrix
from benchflow.orchestration import service
from benchflow.orchestration.service import _wait_for_matrix_children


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


@pytest.mark.parametrize("mode", ["parallel", "sequential"])
def test_raw_vllm_supervisor_honors_submission_order(monkeypatch, mode) -> None:
    root = Path(__file__).resolve().parents[1]
    experiment = load_experiment(
        root / "experiments/rhaiis/inkling2-kv-offload-regression.yaml"
    )
    experiment.spec.execution.mode = mode
    experiment.spec.overrides.images.runtime = [
        "example.invalid/vllm:first",
        "example.invalid/vllm:second",
    ]
    plans = resolve_experiment_matrix(
        experiment,
        ProfileCatalog.load(root / "profiles"),
    )
    assert len(plans) == 4
    events = []
    releases = []
    rendered = []
    render_manifest = service.render_execution_manifest

    def render(plan, **kwargs):
        assert kwargs["setup_mode"] == "auto"
        assert not kwargs["skip_kueue_reservation"]
        manifest = render_manifest(plan, **kwargs)
        rendered.append(manifest)
        manifest["metadata"]["name"] = f"child-{len(rendered)}"
        manifest["metadata"].pop("generateName", None)
        return manifest

    def submit(manifest, namespace):
        assert namespace == "benchflow"
        manifest, name = service._materialize_execution_name(manifest)
        payload = next(
            p["value"] for p in manifest["spec"]["params"] if p["name"] == "RUN_PLAN"
        )
        releases.append(json.loads(payload)["deployment"]["release_name"])
        events.append(("submit", (name,)))
        return name

    def wait(names, **kwargs):
        assert kwargs["namespace"] == "benchflow"
        events.append(("wait", tuple(names)))

    monkeypatch.setattr(service, "render_execution_manifest", render)
    monkeypatch.setattr(service, "submit_execution_manifest", submit)
    monkeypatch.setattr(service, "_wait_for_matrix_children", wait)
    assert service.run_matrix_supervisor(plans, child_execution_name="benchflow") == []
    assert len(set(releases)) == 4
    children = [f"child-{i}" for i in range(1, 5)]
    if mode == "parallel":
        assert events == [("submit", (name,)) for name in children] + [
            ("wait", tuple(children))
        ]
    else:
        assert events == [
            event
            for name in children
            for event in [("submit", (name,)), ("wait", (name,))]
        ]
