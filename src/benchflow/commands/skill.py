from __future__ import annotations

import click

from ..toolbox.skill import install_benchflow_skill
from ..ui import success
from .shared import print_result, text_format


@click.group(
    "skill",
    help="Install BenchFlow guidance for supported coding agents.",
    short_help="Manage the BenchFlow agent skill",
)
def skill_group() -> None:
    pass


@skill_group.command(
    "install",
    help="Install the packaged BenchFlow skill for Codex and Claude Code.",
    short_help="Install for Codex and Claude",
)
@click.option(
    "--force",
    is_flag=True,
    help="Replace an existing skill that was not installed by BenchFlow.",
)
@text_format
def skill_install(force: bool, fmt: str) -> None:
    results = install_benchflow_skill(force=force)
    changed = [result for result in results if result.status != "unchanged"]
    if changed:
        success("Installed BenchFlow agent skill")
    else:
        success("BenchFlow agent skill is already current")
    print_result(
        {
            "installs": [
                {"agent": r.agent, "path": str(r.path), "status": r.status}
                for r in results
            ]
        },
        "\n".join(f"{r.agent}: {r.path} ({r.status})" for r in results),
        fmt,
    )
