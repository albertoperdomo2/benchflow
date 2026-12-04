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

from benchflow.cli import cli

SITE = Path(__file__).resolve().parents[1] / "docs/site"


def _block(filename: str, language: str) -> str:
    after = (SITE / filename).read_text().split(f".. code-block:: {language}\n", 1)[1]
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


def test_quickstarts_from_the_public_site(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "no-cluster"))
    shutil.copy(SITE / "getting-started/benchmarks.json", "benchmarks.json")
    for line in _block("getting-started/local-results.rst", "bash").splitlines():
        _bflow(*shlex.split(line)[1:])
    assert (tmp_path / "baseline/reports/run.html").stat().st_size > 1000
    Path("smoke.yaml").write_text(_block("getting-started/first-experiment.rst", "yaml"))
    for line in _block("getting-started/first-experiment.rst", "bash").splitlines():
        command, redirect, destination = line.partition(" > ")
        output = _bflow(*shlex.split(command)[1:])
        if redirect:
            Path(destination).write_text(output)
    plan = json.loads(Path("runplan.json").read_text())
    assert plan["deployment"]["platform"] == "vllm"
    rendered = yaml.safe_load(Path("pipelinerun.yaml").read_text())
    assert json.loads(next(p["value"] for p in rendered["spec"]["params"] if p["name"] == "RUN_PLAN")) == plan
    Path("team-profiles").mkdir()
    Path("team-profiles/profile.yaml").write_text(_block("concepts/profiles.rst", "yaml"))
    assert yaml.safe_load(_bflow("profiles", "show", "team-vllm", "--profiles-dir", "team-profiles"))["spec"]["runtime"]["replicas"] == 1


def test_direct_matrix_example_is_equivalent_to_an_experiment(tmp_path):
    line = next(line.strip() for line in (SITE / "concepts/profiles.rst").read_text().splitlines() if "--model model-a" in line)
    direct = json.loads(_bflow(*shlex.split(line)[1:]))
    path = tmp_path / "matrix.yaml"
    path.write_text(yaml.safe_dump({"kind": "Experiment", "metadata": {"name": "model-a"}, "spec": {
        "model": {"name": ["model-a", "model-b"]}, "deployment_profile":"vllm", "benchmark_profile": "guidellm-smoke", "metrics_profile": "default"}}))
    assert json.loads(_bflow("experiment", "resolve", str(path), "--format", "json")) == direct


def test_documented_shell_commands_match_click():
    # Parse argv and all required options without running cluster commands.
    for path in SITE.rglob("*.rst"):
        for line in path.read_text().splitlines():
            match = re.match(r"^\s+(?:\$ )?(?:run_id=\$\()?bflow (.+)$", line)
            if not match:
                continue
            args = shlex.split(match[1].removesuffix(")").split(" > ", 1)[0])
            group = cli
            with click.Context(cli, info_name="bflow") as parent:
                while isinstance(group, click.Group):
                    names = group.list_commands(parent)
                    index = next((i for i, word in enumerate(args) if word in names), None)
                    if index is None:
                        break
                    key = args[index]
                    with patch.object(click.Path, "convert", lambda self, value, param, ctx: value):
                        group.make_context(parent.info_name, args[:index] + [key], parent=parent, resilient_parsing=True)
                    group = group.get_command(parent, key)
                    args = args[index + 1:]
                if "--help" in args:
                    continue
                with patch.object(click.Path, "convert", lambda self, value, param, ctx: value):
                    group.make_context(group.name, args, parent=parent)
