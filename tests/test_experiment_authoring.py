"""Discover commands and fields, then write an Experiment that is known to work."""

import json

import pytest
import yaml

from benchflow.cli import cli, main
from benchflow.commands.describe import COMMAND_EFFECTS, EFFECTS, public_commands
from benchflow.config.inputs import resolve_inputs
from benchflow.config.schema import patch_spec, settable_fields

SELECTION = (
    "--model=Qwen/Qwen3-0.6B",
    "--deployment-profile=vllm",
    "--benchmark-profile=guidellm-smoke",
    "--metrics-profile=default",
)
SAMPLES = {
    "string": "text",
    "integer": "3",
    "boolean": "true",
    "mapping": "{}",
    "list of string": "[a]",
    "list of integer": "[1]",
    "list of mapping": "[{}]",
}


def _json(capsys, *args, code=0):
    assert main([*map(str, args), "--format", "json"]) == code
    captured = capsys.readouterr()
    if code:
        return json.loads(captured.err.splitlines()[-1])["error"]
    return json.loads(captured.out)


def test_create_writes_an_experiment_that_validates(tmp_path, capsys):
    path = tmp_path / "studies/smoke.yaml"
    result = _json(
        capsys,
        *("experiment", "create", *SELECTION, "-o", path),
        *("--timeout", "2h", "--set", "overrides.scale.replicas=[1, 2]"),
    )
    assert (result["path"], result["runs"]) == (str(path), 2)
    document = yaml.safe_load(path.read_text())
    assert list(document) == ["apiVersion", "kind", "metadata", "spec"]
    assert document["metadata"]["name"] == "qwen-qwen3-06b"
    assert document["spec"]["execution"] == {"timeout": "2h"}
    assert "namespace" not in document["spec"]
    assert list(path.parent.iterdir()) == [path]
    summary = _json(capsys, "experiment", "validate", path)
    assert summary["matrix"] == result["matrix"]


def test_create_starts_from_an_existing_experiment(tmp_path, capsys):
    base, derived = tmp_path / "base.yaml", tmp_path / "derived.yaml"
    assert main(["experiment", "create", *SELECTION, "-o", str(base)]) == 0
    assert capsys.readouterr().out == f"{base}\n"
    original = base.read_text()
    arguments = ("experiment", "create", base, "--name", "longer", "-o", derived)
    assert _json(capsys, *arguments)["name"] == "longer"
    before, after = yaml.safe_load(original), yaml.safe_load(derived.read_text())
    assert after == {**before, "metadata": {**before["metadata"], "name": "longer"}}
    assert base.read_text() == original


@pytest.mark.parametrize(
    "change, code, message",
    [
        (("--deployment-profile=missing",), "not_found", "missing"),
        (("--set", "overrides.scale.replicas=many"), "invalid_input", "integer"),
        (("--cluster", "local"), "invalid_input", "experiment run"),
    ],
)
def test_create_leaves_no_file_behind_when_it_fails(
    change, code, message, tmp_path, capsys
):
    path = tmp_path / "bad.yaml"
    arguments = ("experiment", "create", *SELECTION, *change, "-o", path)
    # A repeated axis option would add a value instead of replacing it.
    if change[0].startswith("--deployment-profile"):
        arguments = tuple(a for a in arguments if a != "--deployment-profile=vllm")
    error = _json(capsys, *arguments, code=1)
    assert error["code"] == code and message in error["message"]
    assert not list(tmp_path.iterdir())


def test_a_missing_tool_is_not_reported_as_bad_input(tmp_path, monkeypatch, capsys):
    path = tmp_path / "smoke.yaml"
    _json(capsys, "experiment", "create", *SELECTION, "-o", path)
    monkeypatch.setenv("PATH", str(tmp_path))
    error = _json(capsys, "experiment", "resolve", path, code=1)
    assert error["code"] == "missing_tool" and "skopeo" in error["message"]


@pytest.mark.parametrize(
    "change, message",
    [
        ("execution.timeout=soon", "Invalid execution timeout: 'soon'"),
        ("execution.timeout=3600", "Invalid execution timeout: '3600'"),
        ("overrides.scale.replicas=-1", "only positive integers"),
        ("overrides.scale.replicas=[1, 0]", "only positive integers"),
        ("overrides.scale.tensor_parallelism=0", "only positive integers"),
    ],
)
def test_validate_refuses_values_that_cannot_run(change, message, capsys):
    arguments = ("experiment", "validate", *SELECTION, "--set", change)
    error = _json(capsys, *arguments, code=1)
    assert error["code"] == "invalid_input" and message in error["message"]


@pytest.fixture
def pinned(tmp_path):
    """An Experiment whose model_overrides set fields for one of its two models."""
    path = tmp_path / "pinned.yaml"
    assert main(["experiment", "create", *SELECTION, "-o", str(path)]) == 0
    document = yaml.safe_load(path.read_text())
    document["spec"]["model"]["name"] = ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B"]
    document["spec"]["model_overrides"] = {
        "Qwen/Qwen3-0.6B": {
            "scale": {"replicas": 1},
            "runtime": {
                "env": {"LEVEL": "info"},
                "vllm_extra_args": ["--model-flag"],
                "resources": {"limits": {"memory": "8Gi"}},
            },
        }
    }
    path.write_text(yaml.safe_dump(document))
    return path


@pytest.mark.parametrize(
    "change, reason, fix",
    [
        ("scale.replicas=2", "sets scale.replicas to 1", "scale.replicas=VALUE"),
        ("scale.replicas=[1, 2]", "sets scale.replicas to 1", "scale.replicas=null"),
        ("scale={replicas: 2}", "sets scale.replicas to 1", "scale.replicas=VALUE"),
        (
            "runtime.env={LEVEL: debug, OTHER: a}",
            "sets runtime.env.LEVEL to info",
            "runtime.env.LEVEL=VALUE",
        ),
        (
            r"runtime.resources.limits.nvidia\.com/gpu=2",
            "replaces runtime.resources",
            r"runtime.resources.limits.nvidia\.com/gpu=VALUE",
        ),
    ],
)
@pytest.mark.parametrize("command", ["validate", "create"])
def test_an_override_that_a_model_replaces_is_refused(
    command, change, reason, fix, pinned, tmp_path, capsys
):
    output = tmp_path / "derived.yaml"
    written = ("-o", output) if command == "create" else ()
    capsys.readouterr()
    arguments = ("experiment", command, pinned, "--set", f"overrides.{change}")
    error = _json(capsys, *arguments, *written, code=1)
    assert error["code"] == "invalid_input"
    expected = f"no effect on Qwen/Qwen3-0.6B because model_overrides {reason} "
    assert expected in error["message"]
    assert rf"'model_overrides.Qwen/Qwen3-0\.6B.{fix}'" in error["message"]
    assert not output.exists()


@pytest.mark.parametrize(
    "options, replicas",
    [
        # The suggested changes work.
        ([r"--set=model_overrides.Qwen/Qwen3-0\.6B.scale.replicas=2"], [8, 2]),
        (
            [
                r"--set=model_overrides.Qwen/Qwen3-0\.6B.scale.replicas=null",
                "--set=overrides.scale.replicas=[1, 2]",
            ],
            [1, 2, 1, 2],
        ),
        # These reach every model.
        (["--set=overrides.scale.replicas=1"], [1, 1]),
        (["--set=overrides.scale.tensor_parallelism=1"], [8, 1]),
        (["--set=overrides.runtime.env.OTHER=a"], [8, 1]),
        (["--set=overrides.runtime.vllm_extra_args=[--shared-flag]"], [8, 1]),
        # The model with its own values is not selected.
        (["--model=Qwen/Qwen3-1.7B", "--set=overrides.scale.replicas=2"], [2]),
    ],
)
def test_overrides_that_take_effect_are_accepted(options, replicas, pinned):
    changes = tuple(o.removeprefix("--set=") for o in options if "--set=" in o)
    models = [o.removeprefix("--model=") for o in options if "--model=" in o]
    plans = resolve_inputs(pinned, changes=changes, model=models or None)
    assert [plan.deployment.runtime.replicas for plan in plans] == replicas


def test_create_never_replaces_a_file(tmp_path, capsys):
    path = tmp_path / "mine.yaml"
    path.write_text("mine")
    error = _json(capsys, "experiment", "create", *SELECTION, "-o", path, code=1)
    assert error["code"] == "conflict" and path.read_text() == "mine"


def test_every_public_command_states_its_effect(capsys):
    commands = {path for path, _ in public_commands(cli)}
    assert commands == set(COMMAND_EFFECTS)
    listed = _json(capsys, "describe")
    assert {entry["command"] for entry in listed["commands"]} == {
        f"bflow {path}" for path in commands
    }
    assert {entry["effect"] for entry in listed["commands"]} == set(EFFECTS)
    assert all(entry["summary"] for entry in listed["commands"])
    group = _json(capsys, "describe", "cluster")
    assert len(group["commands"]) == 4


def test_describe_explains_one_command(capsys):
    record = _json(capsys, "describe", "experiment", "run")
    assert record["effect"] == "changes-remote"
    options = {option["name"]: option for option in record["options"]}
    assert options["--model"]["repeatable"] and options["--follow"]["type"] == "flag"
    assert options["--format"]["choices"] == ["text", "json"]
    assert "--run-plan-json" not in options
    assert record["set_fields"]["execution.timeout"] == "string"
    error = _json(capsys, "describe", "experiment", "launch", code=1)
    assert (error["code"], error["next"]) == ("not_found", "bflow describe")
    assert main(["describe", "deploy", "delete"]) == 0
    assert "destructive" in capsys.readouterr().out


def test_every_described_field_is_settable():
    for path, kind in settable_fields().items():
        if path == "model_overrides.MODEL":
            continue
        spec = {}
        patch_spec(spec, (f"{path}={SAMPLES[kind.split(' or ')[0].split(',')[0]]}",))
        assert spec, path
