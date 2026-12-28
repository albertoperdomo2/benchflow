"""Result formats shared by every command."""

from __future__ import annotations

import json

import click
import yaml


def dump_yaml(data) -> str:
    return yaml.safe_dump(data, sort_keys=False, width=1_000_000)


def dump(data, output_format: str) -> str:
    if output_format == "json":
        return json.dumps(data, indent=2, sort_keys=True)
    return dump_yaml(data)


def format_option(*choices: str):
    """Offer the listed result formats. The first one is the default."""
    return click.option(
        "--format",
        "fmt",
        type=click.Choice(choices),
        default=choices[0],
        help="Result format on stdout. With json, a failure ends stderr with one JSON line.",
    )


text_format = format_option("text", "json")
document_format = format_option("json", "yaml")


def print_result(data: dict[str, object], text: object, fmt: str) -> None:
    """Print the record a program reads, or the plain value a person or shell uses."""
    click.echo(dump(data, fmt) if fmt == "json" else text)


def format_table(rows: list[dict[str, object]]) -> str:
    """Align records under one heading per key. Missing values stay blank."""
    keys = list(dict.fromkeys(key for row in rows for key in row))
    cells = [[key.upper() for key in keys]] + [
        [format_value(row.get(key, "")) for key in keys] for row in rows
    ]
    widths = [max(map(len, column)) for column in zip(*cells, strict=True)]
    return "\n".join(
        "  ".join(
            cell.ljust(width) for cell, width in zip(line, widths, strict=True)
        ).rstrip()
        for line in cells
    )


def format_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(
            f"{k}={{{format_value(v)}}}"
            if isinstance(v, dict)
            else f"{k}={format_value(v)}"
            for k, v in value.items()
        )
    if isinstance(value, list):
        return ",".join(format_value(item) for item in value)
    return str(value)


def format_fields(data: dict[str, object]) -> str:
    width = max(map(len, data), default=0)
    return "\n".join(
        f"{key.ljust(width)}  {format_value(value)}".rstrip()
        for key, value in data.items()
    )


def print_path(path: object, fmt: str) -> None:
    print_result({"path": str(path)}, path, fmt)


def format_profile_list(entries: list[dict[str, object]]) -> str:
    if not entries:
        return ""

    kind_width = max(len("KIND"), max(len(str(entry["kind"])) for entry in entries))
    name_width = max(len("NAME"), max(len(str(entry["name"])) for entry in entries))
    path_width = max(len("PATH"), max(len(str(entry["path"])) for entry in entries))

    lines = [
        f"{'KIND':<{kind_width}}  {'NAME':<{name_width}}  {'PATH':<{path_width}}  DETAILS",
    ]
    for entry in entries:
        details = ", ".join(f"{key}={value}" for key, value in entry["details"].items())
        lines.append(
            f"{entry['kind']:<{kind_width}}  {entry['name']:<{name_width}}  "
            f"{entry['path']:<{path_width}}  {details}"
        )
    return "\n".join(lines)


def format_experiment_list(entries: list[dict[str, object]]) -> str:
    if not entries:
        return ""

    tree_entries = _experiment_tree_entries(entries)
    status_width = max(
        len("STATUS"), max(len(str(entry["status"])) for entry in entries)
    )
    name_width = max(
        len("RUN"), max(len(display_name) for _, display_name in tree_entries)
    )
    experiment_width = max(
        len("EXPERIMENT"), max(len(str(entry["experiment"])) for entry in entries)
    )
    platform_width = max(
        len("PLATFORM"), max(len(str(entry["platform"])) for entry in entries)
    )
    mode_width = max(len("MODE"), max(len(str(entry["mode"])) for entry in entries))
    started_width = max(
        len("STARTED"), max(len(str(entry["start_time"])) for entry in entries)
    )

    lines = [
        f"{'STATUS':<{status_width}}  {'RUN':<{name_width}}  "
        f"{'EXPERIMENT':<{experiment_width}}  {'PLATFORM':<{platform_width}}  "
        f"{'MODE':<{mode_width}}  {'STARTED':<{started_width}}",
    ]
    for entry, display_name in tree_entries:
        lines.append(
            f"{entry['status']:<{status_width}}  {display_name:<{name_width}}  "
            f"{entry['experiment']:<{experiment_width}}  {entry['platform']:<{platform_width}}  "
            f"{entry['mode']:<{mode_width}}  "
            f"{entry['start_time']:<{started_width}}"
        )
    return "\n".join(lines)


def _experiment_tree_entries(
    entries: list[dict[str, object]],
) -> list[tuple[dict[str, object], str]]:
    names = {str(entry.get("name") or "") for entry in entries}
    children: dict[str, list[tuple[int, dict[str, object]]]] = {}
    roots: list[dict[str, object]] = []

    for position, entry in enumerate(entries):
        parent = str(entry.get("parent_execution") or "")
        if parent and parent in names:
            children.setdefault(parent, []).append((position, entry))
        else:
            roots.append(entry)

    rendered: list[tuple[dict[str, object], str]] = []
    for entry in roots:
        name = str(entry.get("name") or "")
        rendered.append((entry, name))
        child_entries = children.get(name, [])
        child_entries.sort(key=lambda item: _matrix_child_sort_key(item[1], item[0]))
        for index, (_, child) in enumerate(child_entries):
            branch = "└──" if index == len(child_entries) - 1 else "├──"
            matrix_index = str(child.get("matrix_index") or "?").strip()
            matrix_size = str(
                child.get("matrix_size") or entry.get("matrix_size") or "n"
            ).strip()
            rendered.append(
                (
                    child,
                    f"{branch} ({matrix_index}/{matrix_size}) "
                    f"{child.get('name') or ''}",
                )
            )
    return rendered


def _matrix_child_sort_key(entry: dict[str, object], position: int) -> tuple[int, int]:
    raw_index = str(entry.get("matrix_index") or "").strip()
    try:
        return (int(raw_index), position)
    except ValueError:
        return (2_147_483_647, position)
