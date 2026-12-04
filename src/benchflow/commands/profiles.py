"""Inspect the catalog used by experiment resolution."""

import click
from ..config.profiles import KINDS, named_document
from ..loaders import list_profile_entries
from .inputs import profile_option
from .shared import dump, format_profile_list


@click.group("profiles")
def profiles_group():
    """Inspect installed profiles and additional profile directories."""


@profiles_group.command("list")
@profile_option
@click.option("--kind", type=click.Choice(tuple(KINDS.values())))
@click.option(
    "--format", "fmt", type=click.Choice(("table", "json", "yaml")), default="table"
)
def profiles_list(profiles_dir, kind, fmt):
    """List named profiles and their source paths."""
    entries = [
        e.to_dict()
        for e in list_profile_entries(profiles_dir)
        if kind is None or e.kind == kind
    ]
    click.echo(format_profile_list(entries) if fmt == "table" else dump(entries, fmt))


@profiles_group.command("show")
@click.argument("name")
@profile_option
@click.option("--kind", type=click.Choice(tuple(KINDS.values())))
@click.option("--format", "fmt", type=click.Choice(("json", "yaml")), default="yaml")
def profiles_show(name, profiles_dir, kind, fmt):
    """Print a profile with all inherited values resolved."""
    click.echo(dump(named_document(name, kind, profiles_dir).data, fmt))
