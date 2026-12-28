"""Run the public quickstarts without kube credentials, and check cluster example syntax."""

import json
import re
import shlex
import shutil
import textwrap
from pathlib import Path
from unittest.mock import patch

import click
import yaml
from click.testing import CliRunner

import benchflow
from benchflow.cli import cli

SITE = Path(__file__).resolve().parents[1] / "docs/site"


def _block(filename: str, language: str, *, section: str | None = None) -> str:
    source = (SITE / filename).read_text()
    if section is not None:
        source = source.split(f"\n{section}\n", 1)[1]
    after = source.split(f".. code-block:: {language}\n", 1)[1]
    lines = after.splitlines()
    while lines and (not lines[0].strip() or lines[0].lstrip().startswith(":")):
        lines.pop(0)
    body = []
    for line in lines:
        if line and not line.startswith("   "):
            break
        body.append(line)
    return textwrap.dedent("\n".join(body)).strip()


def _bflow(*args):
    result = CliRunner().invoke(cli, list(args), catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output.strip()


def _run_cli_block(script: str) -> None:
    for line in script.splitlines():
        command, redirect, destination = line.partition(" > ")
        output = _bflow(*shlex.split(command)[1:])
        if redirect:
            Path(destination).write_text(output)


def test_quickstarts_from_the_public_site(tmp_path, monkeypatch, replay_origins):
    from benchflow.contracts.transport import unpack_run_plan

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "no-cluster"))
    shutil.copy(SITE / "getting-started/benchmarks.json", "benchmarks.json")
    _run_cli_block(
        _block(
            "getting-started/local-results.rst",
            "bash",
            section="Plot a saved benchmark",
        )
    )
    assert (tmp_path / "baseline/reports/run.html").stat().st_size > 1000
    Path("smoke.yaml").write_text(
        _block("getting-started/first-experiment.rst", "yaml")
    )
    _run_cli_block(_block("getting-started/first-experiment.rst", "bash"))
    plan = json.loads(Path("runplan.json").read_text())
    assert plan["deployment"]["platform"] == "vllm"
    rendered = yaml.safe_load(Path("pipelinerun.yaml").read_text())
    assert (
        unpack_run_plan(
            json.loads(
                next(
                    p["value"]
                    for p in rendered["spec"]["params"]
                    if p["name"] == "RUN_PLAN"
                )
            )
        )
        == plan
    )
    Path("team-profiles").mkdir()
    Path("team-profiles/profile.yaml").write_text(
        _block("concepts/profiles.rst", "yaml")
    )
    monkeypatch.setenv("BENCHFLOW_PROFILES_DIR", str(tmp_path / "team-profiles"))
    shown = yaml.safe_load(_bflow("profiles", "show", "team-vllm"))
    assert shown["spec"]["runtime"]["replicas"] == 1


def test_existing_endpoint_quickstart_uses_the_local_runner(tmp_path, monkeypatch):
    from benchflow.benchmark import runtime
    from benchflow.kube import executors

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "no-cluster"))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.delenv("BENCHFLOW_TARGET_JOB", raising=False)
    source = "getting-started/local-results.rst"
    heading = "Benchmark an existing endpoint"
    invoked = []

    def native_guidellm(*, target, model, output_dir, on_measurement_start, **_):
        invoked.append((target, model))
        on_measurement_start()
        shutil.copy(
            SITE / "getting-started/benchmarks.json",
            Path(output_dir) / "benchmark_output.json",
        )

    monkeypatch.setattr(runtime, "run_guidellm", native_guidellm)
    with patch.object(
        executors.TargetJobExecutor,
        "run_bundle",
        side_effect=AssertionError("External smoke selected a target Job"),
    ):
        _run_cli_block(_block(source, "bash", section=heading))
    record = json.loads(
        Path("external-run/metadata/endpoint-benchmark.json").read_text()
    )
    assert record["kind"] == "EndpointBenchmark"
    assert not Path("external-run/metadata/run-plan.json").exists()
    assert invoked == [("http://127.0.0.1:8000", "Qwen/Qwen3-0.6B")]
    assert Path("external-run/reports/run.html").stat().st_size > 1000


def test_direct_matrix_example_is_equivalent_to_an_experiment(tmp_path, replay_origins):
    line = next(
        line.strip()
        for line in (SITE / "concepts/profiles.rst").read_text().splitlines()
        if "--name smoke-matrix" in line
    )
    direct = json.loads(_bflow(*shlex.split(line)[1:]))
    path = tmp_path / "matrix.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "kind": "Experiment",
                "metadata": {"name": "smoke-matrix"},
                "spec": {
                    "model": {"name": ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"]},
                    "deployment_profile": "vllm",
                    "benchmark_profile": "guidellm-smoke",
                    "metrics_profile": "default",
                },
            }
        )
    )
    assert (
        json.loads(_bflow("experiment", "resolve", str(path), "--format", "json"))
        == direct
    )


def test_documented_shell_commands_match_click(monkeypatch):
    # Exercise Click's real group, command and option parsing without invoking
    # a command body or requiring a kubeconfig file for cluster examples.
    def disable_callback(command):
        monkeypatch.setattr(command, "callback", lambda **_: None)
        if isinstance(command, click.Group):
            for child in command.commands.values():
                disable_callback(child)

    disable_callback(cli)
    monkeypatch.setattr(click.Path, "convert", lambda self, value, param, ctx: value)
    skill = Path(benchflow.__file__).parent / "assets/skills/benchflow/SKILL.md"
    for path in (skill, *SITE.rglob("*.rst")):
        prefix = r"^" if path == skill else r"^\s+(?:\$ )?(?:run_id=\$\()?"
        for line in path.read_text().splitlines():
            match = re.match(prefix + r"bflow (.+)$", line)
            if match:
                args = shlex.split(match[1].removesuffix(")").split(" > ", 1)[0])
                _bflow(*args)
