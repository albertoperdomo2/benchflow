import json
import re
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from benchflow.cli import cli
from benchflow.loaders import ProfileCatalog, load_experiment
from benchflow.matrix import resolve_experiment_matrix
from benchflow.orchestration.service import render_execution_manifest

ROOT = Path(__file__).resolve().parents[1]
TEKTON = ROOT / "tekton"


@pytest.fixture(scope="module")
def tasks():
    definitions = {}
    for path in (TEKTON / "tasks").rglob("*.yaml"):
        task = yaml.safe_load(path.read_text())
        name = task["metadata"]["name"]
        assert name not in definitions, f"duplicate Task {name}"
        definitions[name] = task["spec"]
    return definitions


@pytest.mark.parametrize(
    "path", sorted((TEKTON / "pipelines").glob("*.yaml")), ids=lambda path: path.stem
)
def test_pipeline_task_bindings(path, tasks):
    pipeline = yaml.safe_load(path.read_text())["spec"]
    pipeline_params = {p["name"] for p in pipeline.get("params", [])}
    calls = pipeline["tasks"] + pipeline.get("finally", [])
    producing_tasks = {call["name"]: tasks[call["taskRef"]["name"]] for call in calls}
    for call in calls:
        name = call["name"]
        params = producing_tasks[name].get("params", [])
        declared = {p["name"] for p in params}
        required = {p["name"] for p in params if "default" not in p}
        bindings = call.get("params", [])
        bound = {p["name"] for p in bindings}
        assert len(bound) == len(bindings), f"{name} has duplicate bindings"
        assert bound <= declared, f"{name} has undeclared params {bound - declared}"
        assert required <= bound, f"{name} is missing params {required - bound}"

        # Check the other end of substitutions in params and when expressions.
        expressions = json.dumps(call)
        for param in re.findall(r"\$\(params\.([\w-]+)\)", expressions):
            assert param in pipeline_params, f"{name} refers to unknown param {param}"
        for producer, result in re.findall(
            r"\$\(tasks\.([\w-]+)\.results\.([\w-]+)\)", expressions
        ):
            outputs = {r["name"] for r in producing_tasks[producer].get("results", [])}
            assert result in outputs, (
                f"{name} refers to unknown result {producer}.{result}"
            )


@pytest.mark.parametrize("enabled", [False, True])
def test_completion_probe_obeys_resolved_experiment(
    enabled, tasks, tmp_path, monkeypatch
):
    from benchflow.kube import executors

    source = ROOT / "experiments" / "smoke" / "qwen3-06b-llm-d-smoke.yaml"
    experiment = yaml.safe_load(source.read_text())
    experiment["spec"].setdefault("execution", {})["verify_completions"] = enabled
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(yaml.safe_dump(experiment))
    (plan,) = resolve_experiment_matrix(
        load_experiment(experiment_path), ProfileCatalog.load(ROOT / "profiles")
    )
    # External serving endpoints need no deployment reference. Exercise the
    # actual shipped wait command with network probes replaced by recorders.
    plan.stages.deploy = False
    run = render_execution_manifest(plan)
    serialized = next(
        p["value"] for p in run["spec"]["params"] if p["name"] == "RUN_PLAN"
    )
    wait = tasks["wait"]["steps"][0]
    values = {
        "$(params.RUN_PLAN)": serialized,
        "$(workspaces.bundle.path)": str(tmp_path),
    }
    calls = []
    monkeypatch.setattr(
        executors, "select_executor", lambda *_, **kw: executors.LocalExecutor(False)
    )
    monkeypatch.setattr(
        executors, "resolve_target_base_url", lambda *_: "http://example.test"
    )
    monkeypatch.setattr(
        executors, "wait_for_endpoint", lambda **_: calls.append("models")
    )
    monkeypatch.setattr(
        executors, "wait_for_completions", lambda **_: calls.append("completion")
    )
    result = CliRunner().invoke(
        cli, [values.get(a, a) for a in wait["args"]], catch_exceptions=False
    )
    assert result.exit_code == 0
    assert calls == (["models", "completion"] if enabled else ["models"])
