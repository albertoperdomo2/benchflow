"""Describe the command tree as data, including what each command can change."""

from __future__ import annotations

from collections.abc import Iterator

import click

from ..config.schema import settable_fields
from ..contracts import ValidationError
from .shared import dump, format_fields, format_table, text_format

EFFECTS = {
    "read-only": "Changes nothing.",
    "writes-local": "Writes files on this machine.",
    "changes-remote": "Creates or changes state on a cluster, server, registry or "
    "tracking store. It can use GPUs.",
    "destructive": "Cancels or removes remote state.",
}
COMMAND_EFFECTS = {
    "benchmark check": "read-only",
    "benchmark run": "changes-remote",
    "bootstrap": "changes-remote",
    "bootstrap control-plane": "changes-remote",
    "bootstrap namespace": "changes-remote",
    "bootstrap target": "changes-remote",
    "bundle compare-replays": "read-only",
    "bundle init": "writes-local",
    "bundle show": "read-only",
    "bundle validate": "read-only",
    "cluster list": "read-only",
    "cluster register": "changes-remote",
    "cluster remove": "destructive",
    "cluster status": "read-only",
    "collect artifacts": "writes-local",
    "collect metrics": "writes-local",
    "deploy apply": "changes-remote",
    "deploy delete": "destructive",
    "deploy list": "read-only",
    "deploy render": "writes-local",
    "deploy wait": "changes-remote",
    "describe": "read-only",
    "experiment cancel": "destructive",
    "experiment create": "writes-local",
    "experiment list": "read-only",
    "experiment logs": "read-only",
    "experiment pack": "writes-local",
    "experiment render": "read-only",
    "experiment rerun": "changes-remote",
    "experiment resolve": "read-only",
    "experiment results": "writes-local",
    "experiment run": "changes-remote",
    "experiment status": "read-only",
    "experiment validate": "read-only",
    "experiment watch": "read-only",
    "image build": "changes-remote",
    "mlflow download": "writes-local",
    "mlflow publish": "changes-remote",
    "model download": "changes-remote",
    "platform setup": "changes-remote",
    "platform status": "read-only",
    "platform teardown": "destructive",
    "profiles list": "read-only",
    "profiles show": "read-only",
    "report compare": "writes-local",
    "report metrics": "writes-local",
    "report run": "writes-local",
    "skill install": "writes-local",
}


def public_commands(
    group: click.Group, prefix: tuple[str, ...] = ()
) -> Iterator[tuple[str, click.Command]]:
    """Yield each command that can run, by its path below bflow."""
    for name, command in sorted(group.commands.items()):
        if command.hidden:
            continue
        path = (*prefix, name)
        if not isinstance(command, click.Group) or command.invoke_without_command:
            yield " ".join(path), command
        if isinstance(command, click.Group):
            yield from public_commands(command, path)


def _formats(command: click.Command) -> list[str]:
    return next(
        (list(p.type.choices) for p in command.params if p.name == "fmt"),
        [],
    )


def _parameter(parameter: click.Parameter) -> dict[str, object]:
    option = isinstance(parameter, click.Option)
    record = {
        "name": max(parameter.opts, key=len)
        if option
        else parameter.human_readable_name,
        "type": "flag" if option and parameter.is_flag else parameter.type.name,
        "choices": list(getattr(parameter.type, "choices", ())),
        "required": parameter.required,
        "repeatable": parameter.multiple if option else parameter.nargs == -1,
        "environment": parameter.envvar,
        "help": parameter.help if option else "",
    }
    if isinstance(parameter.default, str | int) and parameter.default is not False:
        record["default"] = parameter.default
    return {key: value for key, value in record.items() if value}


def _describe(path: str, command: click.Command) -> dict[str, object]:
    parameters = [
        p for p in command.params if not (isinstance(p, click.Option) and p.hidden)
    ]
    record = {
        "command": f"bflow {path}",
        "effect": COMMAND_EFFECTS[path],
        "help": " ".join((command.help or "").split()),
        "arguments": [
            _parameter(p) for p in parameters if isinstance(p, click.Argument)
        ],
        "options": [_parameter(p) for p in parameters if isinstance(p, click.Option)],
    }
    if any(p.name == "changes" for p in parameters):
        record["set_fields"] = settable_fields()
    return record


@click.command("describe")
@click.argument("command", nargs=-1)
@text_format
@click.pass_context
def describe_command(ctx: click.Context, command: tuple[str, ...], fmt: str) -> None:
    """List every command with its effect, or describe the COMMAND named.

    An effect tells what a command can change. Commands with a --set option also
    list the Experiment fields it accepts.
    """
    wanted = " ".join(part for part in command if part != "bflow")
    available = dict(public_commands(ctx.find_root().command))
    group = {
        path: entry
        for path, entry in available.items()
        if not wanted or path == wanted or path.startswith(f"{wanted} ")
    }
    if not group:
        raise ValidationError(
            f"Unknown command: {wanted}",
            code="not_found",
            next_command="bflow describe",
        )
    if wanted in group and len(group) == 1:
        record = _describe(wanted, group[wanted])
        click.echo(dump(record, fmt) if fmt == "json" else _format(record))
        return
    commands = [
        {
            "command": f"bflow {path}",
            "effect": COMMAND_EFFECTS[path],
            "formats": _formats(entry),
            "summary": entry.get_short_help_str(limit=120),
        }
        for path, entry in group.items()
    ]
    if fmt == "json":
        click.echo(dump({"commands": commands, "effects": EFFECTS}, fmt))
    else:
        click.echo(f"{format_table(commands)}\n\n{format_fields(EFFECTS)}")


def _format(record: dict) -> str:
    fields = {key: record[key] for key in ("command", "effect", "help")}
    sections = [format_fields(fields)]
    for key in ("arguments", "options"):
        rows = [
            {
                "name": row["name"],
                "type": "|".join(row.get("choices", [])) or row["type"],
                "default": "required" if "required" in row else row.get("default", ""),
                "help": row.get("help", ""),
            }
            for row in record[key]
        ]
        if rows:
            sections.append(format_table(rows))
    if "set_fields" in record:
        sections.append(f"--set fields\n{format_fields(record['set_fields'])}")
    return "\n\n".join(sections)
