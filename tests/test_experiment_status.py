"""One-shot status, bounded watching and the compact matrix summary."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from benchflow import cluster
from benchflow.cli import main
from benchflow.config.inputs import resolve_inputs
from benchflow.orchestration import service, tekton

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def _run(name, status=None, reason="", message="", *, labels=None, matrix=False):
    conditions = (
        [{"status": status, "reason": reason, "message": message}] if status else []
    )
    run_labels = {"benchflow.io/experiment": "smoke", **(labels or {})}
    if matrix:
        run_labels |= {
            "benchflow.io/platform": "matrix",
            "benchflow.io/mode": "matrix",
        }
    return {
        "metadata": {"name": name, "namespace": "team", "labels": run_labels},
        "spec": {
            "pipelineSpec": {
                "tasks": [{"name": "deploy"}, {"name": "benchmark"}],
                "finally": [{"name": "finalize"}],
            }
        },
        "status": {"startTime": "2026-12-01T10:00:00Z", "conditions": conditions},
    }


def _task(name, status, message=""):
    return {
        "metadata": {"labels": {"tekton.dev/pipelineTask": name}},
        "status": {
            "startTime": "2026-12-01T10:00:00Z",
            "conditions": [{"status": status, "message": message}],
        },
    }


@pytest.fixture
def control_plane(monkeypatch):
    state = SimpleNamespace(runs={}, tasks=[], now=0.0)
    monkeypatch.setattr(
        tekton, "_get_pipelinerun", lambda _, name: state.runs.get(name)
    )
    monkeypatch.setattr(
        tekton, "_list_pipelineruns", lambda *_, **__: list(state.runs.values())
    )
    monkeypatch.setattr(tekton, "_list_taskruns", lambda *_: state.tasks)
    monkeypatch.setattr(service, "list_reservation_workloads", lambda _: [])
    monkeypatch.setattr(
        service, "reservation_workload_by_execution_name", lambda *_: None
    )
    clock = SimpleNamespace(
        monotonic=lambda: state.now,
        sleep=lambda seconds: setattr(state, "now", state.now + seconds),
    )
    monkeypatch.setattr(tekton, "time", clock)
    monkeypatch.setattr(service, "time", clock)
    monkeypatch.setattr(cluster, "time", clock)
    return state


def _json(capsys, *args, code=0):
    assert main([*args, "--namespace", "team", "--format", "json"]) == code
    captured = capsys.readouterr()
    error = captured.err.splitlines()[-1] if code else ""
    return json.loads(captured.out), json.loads(error)["error"] if error else None


def test_status_points_from_a_failed_run_to_the_logs_of_its_first_failure(
    control_plane, capsys
):
    control_plane.runs["run"] = _run("run", "False", "Failed", "Tasks Completed: 2")
    control_plane.tasks = [
        _task("finalize", "False", "outcome failed"),
        _task("deploy", "False", "pod unschedulable"),
    ]
    # Reading a failed run is itself a successful operation.
    status, _ = _json(capsys, "experiment", "status", "run")
    assert (status["status"], status["finished"], status["succeeded"]) == (
        "Failed",
        True,
        False,
    )
    assert [(t["name"], t["status"]) for t in status["tasks"]] == [
        ("deploy", "Failed"),
        ("benchmark", "NotRecorded"),
        ("finalize", "Failed"),
    ]
    assert status["tasks"][0]["message"] == "pod unschedulable"
    assert status["next"] == (
        "bflow experiment logs run --namespace team --step deploy --tail 200"
    )
    assert main(["experiment", "status", "run", "--namespace", "team"]) == 0
    text = capsys.readouterr().out
    assert "pod unschedulable" in text and "NAME" in text


def test_matrix_status_lists_children_and_points_to_the_failed_one(
    control_plane, capsys
):
    def child(index, *condition):
        return _run(
            f"child-{index}",
            *condition,
            labels={
                "benchflow.io/parent-execution": "parent",
                "benchflow.io/matrix-index": str(index),
                "benchflow.io/matrix-size": "11",
            },
        )

    control_plane.runs = {
        "parent": _run("parent", "False", "Failed", matrix=True),
        "child-10": child(10, "True", "Succeeded"),
        "child-2": child(2, "False", "Failed", "deploy failed"),
        "unrelated": _run("unrelated", "True", "Succeeded"),
    }
    status, _ = _json(capsys, "experiment", "status", "parent")
    assert status["matrix_size"] == "11"
    assert status["children"] == [
        {
            "name": "child-2",
            "matrix_index": "2",
            "status": "Failed",
            "message": "deploy failed",
        },
        {"name": "child-10", "matrix_index": "10", "status": "Succeeded"},
    ]
    assert status["next"] == "bflow experiment status child-2 --namespace team"


def test_status_shows_the_settings_that_each_run_used(control_plane, capsys):
    plans = resolve_inputs(
        model="Qwen/Qwen3-0.6B",
        deployment_profile="vllm",
        benchmark_profile="guidellm-smoke",
        metrics_profile="default",
        changes=("overrides.scale.tensor_parallelism=[1, 2]",),
    )

    def child(index, plan):
        run = _run(
            f"child-{index}",
            "False",
            "Failed",
            labels={
                "benchflow.io/parent-execution": "parent",
                "benchflow.io/matrix-index": str(index),
                "benchflow.io/matrix-size": "2",
            },
        )
        run["spec"]["params"] = [{"name": "RUN_PLAN", "value": json.dumps(plan)}]
        return run

    control_plane.runs = {
        "parent": _run("parent", "False", "Failed", matrix=True),
        "child-1": child(1, plans[0].to_dict()),
    }
    # One of two runs exists, so the settings they share are not known yet.
    status, _ = _json(capsys, "experiment", "status", "parent")
    assert "settings" not in status and "settings" not in status["children"][0]

    control_plane.runs["child-2"] = child(2, plans[1].to_dict())
    status, _ = _json(capsys, "experiment", "status", "parent")
    assert status["settings"]["model"] == "Qwen/Qwen3-0.6B"
    assert [run["settings"]["tensor_parallelism"] for run in status["children"]] == [
        1,
        2,
    ]
    assert main(["experiment", "status", "parent", "--namespace", "team"]) == 0
    assert "TENSOR_PARALLELISM" in capsys.readouterr().out

    status, _ = _json(capsys, "experiment", "status", "child-2")
    assert status["settings"]["tensor_parallelism"] == 2
    control_plane.runs["child-2"] = child(2, {"kind": "Unreadable"})
    status, _ = _json(capsys, "experiment", "status", "child-2")
    assert status["status"] == "Failed" and "settings" not in status


def test_watch_stops_at_its_timeout_and_reports_a_running_execution(
    control_plane, capsys
):
    control_plane.runs["run"] = _run("run", "Unknown", "Running")
    status, error = _json(
        capsys, "experiment", "watch", "run", "--timeout", "12", code=124
    )
    assert control_plane.now == 12
    assert status["status"] == "Running" and not status["finished"]
    assert (error["code"], error["retryable"]) == ("timeout", True)
    assert error["next"].startswith("bflow experiment watch run --namespace team")


def test_watch_distinguishes_failure_from_success(control_plane, capsys):
    control_plane.runs["run"] = _run("run", "False", "Failed", "boom")
    status, error = _json(
        capsys, "experiment", "watch", "run", "--timeout", "5", code=1
    )
    assert status["finished"] and not status["succeeded"]
    assert (error["code"], error["retryable"]) == ("execution_failed", False)
    assert "boom" in error["message"]

    control_plane.runs["run"] = _run("run", "True", "Succeeded")
    status, _ = _json(capsys, "experiment", "watch", "run")
    assert status["succeeded"]
    assert status["next"] == (
        "bflow experiment results run --namespace team --output run"
    )
    assert main(["experiment", "watch", "run", "--namespace", "team"]) == 0
    assert capsys.readouterr().out == ""


def test_a_queued_execution_has_a_status_and_a_bounded_watch(
    control_plane, monkeypatch, capsys
):
    workload = {
        "metadata": {
            "name": "reservation",
            "namespace": "team",
            "labels": {"benchflow.io/experiment": "smoke"},
        },
        "status": {
            "admissionChecks": [{"state": "Pending", "message": "waiting for 8 GPUs"}]
        },
    }
    monkeypatch.setattr(
        service, "reservation_workload_by_execution_name", lambda *_: workload
    )
    status, error = _json(
        capsys, "experiment", "watch", "queued", "--timeout", "3", code=124
    )
    assert (status["status"], status["tasks"]) == ("Queued", [])
    assert status["message"] == "waiting for 8 GPUs"
    assert error["code"] == "timeout"


def _validate(capsys, *args):
    assert main(["experiment", "validate", *map(str, args), "--format", "json"]) == 0
    return json.loads(capsys.readouterr().out)


def test_validate_lists_only_what_varies_between_runs(capsys):
    summary = _validate(capsys, EXPERIMENTS / "llm-d/release/gpt-oss-120b-release.yaml")
    assert summary["valid"] and summary["runs"] == len(summary["matrix"]) == 6
    assert summary["shared"]["model"] == "openai/gpt-oss-120b"
    assert summary["shared"]["gpus"] == 8
    assert all(
        set(run)
        == {"index", "deployment_profile", "benchmark_profile", "load", "vllm_args"}
        for run in summary["matrix"]
    )
    assert summary["matrix"][0]["load"]["streams"] == [300, 200, 100, 50, 1]
    assert summary["matrix"][0]["load"]["constraints"]
    assert summary["shared"]["matrix_order"].startswith("parallel")
    sequential = _validate(
        capsys,
        EXPERIMENTS / "llm-d/release/gpt-oss-120b-release.yaml",
        "--set=execution.mode=sequential",
    )
    assert sequential["shared"]["matrix_order"] == "one at a time"


PINNED = EXPERIMENTS / "smoke/qwen3-06b-llm-d-smoke.yaml"
UNPINNED = (
    "--name=a-release-name-long-enough-to-be-shortened-in-service-names",
    "--model=Qwen/Qwen3-0.6B",
    "--deployment-profile=llm-d-optimized-baseline-gateway",
    "--benchmark-profile=guidellm-smoke",
    "--metrics-profile=default",
)


@pytest.mark.parametrize(
    "args, identical",
    [
        ((*UNPINNED, "--set=overrides.scale.replicas=[1, 2, 1, 2]"), "1, 3; 2, 4"),
        ((*UNPINNED, "--set=overrides.scale.replicas=[1, 2]"), ""),
        ((PINNED,), ""),
    ],
)
def test_validate_warns_about_identical_runs(args, identical, capsys):
    summary = _validate(capsys, *args)
    if not identical:
        assert "warnings" not in summary
        return
    (message,) = summary["warnings"]
    assert f"Identical runs: {identical}. " in message
    assert "model_overrides" in message
    assert main(["experiment", "validate", *map(str, args)]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("valid\n") and "Identical" not in captured.out
    assert "Identical runs" in " ".join(captured.err.split())


def test_validate_warns_when_a_file_pins_a_field_it_also_varies(tmp_path, capsys):
    document = yaml.safe_load(PINNED.read_text())
    document["spec"]["overrides"] = {"scale": {"tensor_parallelism": [1, 2]}}
    path = tmp_path / "pinned.yaml"
    path.write_text(yaml.safe_dump(document))
    (message,) = _validate(capsys, path)["warnings"]
    assert "Identical runs: 1, 2. " in message


def test_validate_describes_a_single_run_without_a_matrix(capsys):
    path = EXPERIMENTS / "smoke/llm-d-inference-sim-smoke.yaml"
    summary = _validate(capsys, path)
    assert "matrix" not in summary and summary["runs"] == 1
    assert summary["shared"]["load"] == {
        "concurrency": 2,
        "request_count": 10,
        "synthetic_input_tokens_mean": 64,
        "output_tokens_mean": 16,
    }
    assert "matrix_order" not in summary["shared"]
    assert main(["experiment", "validate", str(path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "valid"
    assert any(line.split() == ["runs", "1"] for line in lines)
    assert (
        main(["experiment", "validate", str(EXPERIMENTS / "smoke"), "--format=json"])
        == 1
    )


def test_every_tool_reports_its_offered_load(capsys):
    path = EXPERIMENTS / "smoke/qwen3-06b-llm-d-inference-perf-smoke.yaml"
    assert _validate(capsys, path)["shared"]["load"] == {
        "kind": "constant",
        "rate": [1],
    }
