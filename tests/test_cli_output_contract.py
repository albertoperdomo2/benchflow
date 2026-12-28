"""Stdout carries a command's result. Failures are prompt, visible and nonzero."""

import json
import subprocess
from contextlib import nullcontext
from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner

from benchflow import cluster
from benchflow.cli import cli, main
from benchflow.cluster import CommandError
from benchflow.commands import deployment, experiment
from benchflow.contracts import ValidationError
from benchflow.orchestration import service, tekton
from benchflow.orchestration.templates import packaged_pipeline_specs
from benchflow.ui import detail, step, success

RUN = {
    "metadata": {"name": "run", "namespace": "team"},
    "spec": {"pipelineSpec": {"tasks": [{"name": "benchmark"}]}},
    "status": {},
}
POD = {"metadata": {"name": "run-pod"}, "spec": {"containers": [{}, {}]}}


@pytest.fixture
def clients(monkeypatch):
    """Choose the installed executables and record log commands."""
    installed = {"oc"}
    streamed = []
    status = SimpleNamespace(code=0)
    monkeypatch.setattr(
        tekton.shutil, "which", lambda name: name if name in installed else None
    )
    monkeypatch.setattr(tekton, "_get_pipelinerun", lambda *_: RUN)
    monkeypatch.setattr(
        tekton, "_taskruns_for_step", lambda *_: [{"metadata": {"name": "run-task"}}]
    )
    monkeypatch.setattr(tekton, "run_json_command", lambda _: {"items": [POD]})

    def stream(argv, **_):
        streamed.append(argv)
        return subprocess.CompletedProcess(argv, status.code)

    monkeypatch.setattr(tekton.subprocess, "run", stream)
    return SimpleNamespace(installed=installed, streamed=streamed, status=status)


def test_progress_and_child_process_chatter_stay_off_stdout(capfd):
    step("Installing")
    detail("configured")
    success("Ready")
    cluster.run_command(["echo", "configmap/state created"])
    captured = capfd.readouterr()
    assert captured.out == ""
    for line in ("Installing", "configured", "Ready", "configmap/state created"):
        assert line in captured.err
    result = cluster.run_command(["echo", "value"], capture_output=True)
    assert result.stdout == "value\n"


def test_platform_setup_prints_only_its_json_result(monkeypatch):
    def setup(*_, **__):
        step("Installing llm-d prerequisites")
        return {"phase": "Completed"}

    monkeypatch.setattr(deployment, "_serving_input", lambda *_, **__: None)
    monkeypatch.setattr(deployment.lifecycle, "platform_operation", setup)
    result = CliRunner().invoke(cli, ["platform", "setup"], catch_exceptions=False)
    assert json.loads(result.stdout) == {"phase": "Completed"}
    assert "Installing llm-d prerequisites" in result.stderr


def test_list_reports_a_failed_read_instead_of_an_empty_list(monkeypatch, capsys):
    def forbidden(*_, **__):
        raise CommandError("pipelineruns.tekton.dev is forbidden")

    monkeypatch.setattr(tekton, "_list_pipelineruns", forbidden)
    monkeypatch.setattr(service, "list_reservation_workloads", lambda _: [])
    assert main(["experiment", "list", "--namespace", "team"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "forbidden" in captured.err


@pytest.mark.parametrize(
    "arguments", [["list"], ["watch", "run"], ["cancel", "run"], ["logs", "run"]]
)
def test_interactive_reads_give_up_promptly_on_an_unreachable_cluster(
    arguments, monkeypatch, capsys
):
    clock = SimpleNamespace(now=0.0)

    def sleep(seconds):
        clock.now += seconds

    def refused(argv, **_):
        raise CommandError(f"{argv[0]}: connection refused")

    monkeypatch.setattr(cluster.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(cluster.time, "sleep", sleep)
    monkeypatch.setattr(tekton, "require_any_command", lambda *_: "oc")
    monkeypatch.setattr(tekton, "run_command", refused)
    monkeypatch.setattr(tekton, "run_json_command", refused)
    assert main(["experiment", *arguments, "--namespace", "team"]) == 1
    # Cancel looks up an execution name, then an experiment name.
    assert clock.now <= 2 * cluster.INTERACTIVE_RETRY_SECONDS
    captured = capsys.readouterr()
    assert captured.out == "" and "connection refused" in captured.err


def test_workers_keep_the_long_outage_budget(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(cluster.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        cluster.time, "sleep", lambda s: setattr(clock, "now", clock.now + s)
    )

    def recovers_after_five_minutes():
        if clock.now < 300:
            raise CommandError("connection refused")
        return "ready"

    assert (
        cluster.retry_transient_kubernetes_operation(
            recovers_after_five_minutes, description="reading"
        )
        == "ready"
    )


@pytest.mark.parametrize("client", ["oc", "kubectl"])
@pytest.mark.parametrize("selection", [["--all"], ["--step", "benchmark"]])
def test_tail_is_bounded_and_does_not_follow(clients, client, selection):
    clients.installed.clear()
    clients.installed.update({client, "tkn"})
    arguments = ["experiment", "logs", "run", "--namespace", "team"]
    assert main([*arguments, *selection, "--tail", "50"]) == 0
    (argv,) = clients.streamed
    assert argv[:2] == [client, "logs"]
    assert "--tail=50" in argv and "-f" not in argv


@pytest.mark.parametrize("installed", ["oc", "tkn"])
@pytest.mark.parametrize("selection", [["--all"], ["--step", "benchmark"]])
def test_logs_follow_by_default_and_report_client_failure(
    clients, installed, selection, capsys
):
    clients.installed.add(installed)
    clients.status.code = 1
    arguments = ["experiment", "logs", "run", "--namespace", "team"]
    assert main([*arguments, *selection]) == 1
    (argv,) = clients.streamed
    assert argv[0] == installed and "-f" in argv
    assert "exited with status 1" in capsys.readouterr().err


def test_tail_needs_a_log_selection():
    assert main(["experiment", "logs", "run", "--tail", "5"]) == 2


@pytest.mark.parametrize("command", ["validate", "resolve", "render", "run"])
def test_authoring_names_the_workload_namespace_explicitly(command, capsys):
    assert main(["experiment", command, "--namespace", "team"]) == 2
    assert "--workload-namespace" in capsys.readouterr().err


def test_deploy_wait_shares_one_deadline(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    budgets = []

    def wait_ready(_, timeout):
        budgets.append(timeout)
        clock.now += 70

    platform = SimpleNamespace(wait_ready=wait_ready)
    monkeypatch.setattr(deployment.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(deployment, "target_plan", nullcontext)
    monkeypatch.setattr(deployment, "platform_for", lambda _: platform)
    monkeypatch.setattr(
        deployment.lifecycle, "plan_for_reference", lambda *_, **__: None
    )
    monkeypatch.setattr(deployment.lifecycle, "confirm_ready", lambda *_: None)
    monkeypatch.setattr(
        deployment,
        "probe_endpoint",
        lambda _, timeout_seconds, bundle: budgets.append(timeout_seconds) or "url",
    )
    assert main(["deploy", "wait", "release", "--timeout", "100"]) == 0
    assert budgets == [100, 30]


def test_execution_timeout_is_the_only_benchmark_limit():
    tasks = packaged_pipeline_specs()["benchflow-e2e"]["tasks"]
    benchmark = next(task for task in tasks if task["name"] == "benchmark")
    # Zero disables the per-task limit. An absent value means Tekton's 60 minutes.
    assert benchmark["timeout"] == "0s"


def test_every_public_option_is_described():
    def commands(command, path=()):
        yield path, command
        for name, child in getattr(command, "commands", {}).items():
            if not child.hidden:
                yield from commands(child, (*path, name))

    missing = [
        f"{' '.join(path)} {option.opts[0]}"
        for path, command in commands(cli)
        for option in command.params
        if isinstance(option, click.Option) and not option.hidden and not option.help
    ]
    assert not missing


def _error(capsys, *args, code=1):
    assert main(list(args)) == code
    captured = capsys.readouterr()
    return captured.out, json.loads(captured.err.splitlines()[-1])["error"]


def test_a_failure_requested_as_json_names_its_kind_and_the_next_command(
    monkeypatch, capsys
):
    monkeypatch.setattr(tekton, "_get_pipelinerun", lambda *_: None)
    monkeypatch.setattr(service, "_pending_execution_summary", lambda *_: None)
    arguments = ("experiment", "logs", "missing", "--namespace", "team")
    out, error = _error(capsys, *arguments, "--format", "json")
    assert out == ""
    assert error == {
        "code": "not_found",
        "message": "PipelineRun missing in namespace team was not found",
        "retryable": False,
        "next": "bflow experiment list --namespace team",
    }
    assert main(list(arguments)) == 1
    text = capsys.readouterr().err
    assert "was not found" in text and "Next: bflow experiment list" in text


def test_usage_errors_are_typed_even_before_the_format_option_is_parsed(capsys):
    out, error = _error(capsys, "experiment", "list", "--nope", "--format=json", code=2)
    assert out == ""
    assert error["code"] == "usage" and "--nope" in error["message"]
    assert error["next"] == "bflow experiment list --help"


@pytest.mark.parametrize(
    "failure, code, retryable",
    [
        (CommandError("oc: connection refused"), "unavailable", True),
        (CommandError("timed out waiting for remote job x"), "timeout", True),
        (
            CommandError('Error from server (Forbidden): pods is forbidden: User "a"'),
            "forbidden",
            False,
        ),
        (CommandError("make: *** [all] Error 2"), "command_failed", False),
        (ValidationError("bad field"), "invalid_input", False),
        (FileNotFoundError("skopeo"), "not_found", False),
        (KeyError("surprise"), "internal", False),
    ],
)
def test_failures_have_stable_codes(failure, code, retryable, monkeypatch, capsys):
    def fail(*_, **__):
        raise failure

    monkeypatch.setattr(deployment.lifecycle, "list_deployments", fail)
    out, error = _error(capsys, "deploy", "list", "--format", "json")
    assert out == ""
    assert (error["code"], error["retryable"]) == (code, retryable)


def test_an_unexpected_exception_keeps_its_traceback(monkeypatch, capsys):
    def fail(*_, **__):
        raise KeyError("surprise")

    monkeypatch.setattr(deployment.lifecycle, "list_deployments", fail)
    with pytest.raises(KeyError):
        main(["deploy", "list"])
    assert main(["deploy", "list", "--format", "json"]) == 1
    assert "Traceback" in capsys.readouterr().err


def test_submission_and_cancellation_return_records(monkeypatch, capsys):
    monkeypatch.setattr(experiment, "render_rerun", lambda *_, **__: {"metadata": {}})
    monkeypatch.setattr(experiment, "submit_execution_manifest", lambda *_: "run-2")
    arguments = ["experiment", "rerun", "run", "--namespace", "team"]
    assert main(arguments) == 0
    assert capsys.readouterr().out == "run-2\n"
    assert main([*arguments, "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"name": "run-2", "namespace": "team"}

    monkeypatch.setattr(
        experiment, "_resolve_cancel_targets", lambda *_, **__: [{"name": "run-2"}]
    )
    monkeypatch.setattr(experiment, "cancel_execution", lambda *_: None)
    assert main(["experiment", "cancel", "x", "--namespace", "team"]) == 0
    assert capsys.readouterr().out == "run-2\n"
    assert (
        main(["experiment", "cancel", "x", "--namespace", "team", "--format=json"]) == 0
    )
    assert json.loads(capsys.readouterr().out)["cancelled"] == ["run-2"]


def _public_commands(group, prefix=()):
    for name, command in group.commands.items():
        if command.hidden:
            continue
        if isinstance(command, click.Group):
            yield from _public_commands(command, (*prefix, name))
        else:
            yield " ".join((*prefix, name)), command


def test_every_command_with_a_result_offers_json():
    without = {
        name
        for name, command in _public_commands(cli)
        if not any(
            option.name == "fmt" and "json" in option.type.choices
            for option in command.params
        )
    }
    # These act and report only through their exit code.
    assert without == {
        "bootstrap control-plane",
        "bootstrap namespace",
        "bootstrap target",
        "cluster register",
        "cluster remove",
        "deploy delete",
        # Replaced by later results in this file as they gain a record.
        "experiment validate",
        "experiment watch",
        "report compare",
    }
