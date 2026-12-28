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
from benchflow.commands import deployment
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
