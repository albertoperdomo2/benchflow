"""Inspect the catalog used by experiment resolution."""

import click
from ..config.profiles import KINDS, named_document
from ..loaders import list_profile_entries
from .inputs import profile_option
from .shared import dump, format_profile_list


_kind = click.option(
    "--kind",
    type=click.Choice(tuple(KINDS.values())),
    help="Limit to one profile kind.",
)


@click.group("profiles")
def profiles_group():
    """Inspect the effective profiles from installed, checkout and user catalogs."""


@profiles_group.command("list")
@profile_option
@_kind
@click.option(
    "--format",
    "fmt",
    type=click.Choice(("table", "json", "yaml")),
    default="table",
    help="Output format.",
)
def profiles_list(profiles_dir, kind, fmt):
    """List named profiles and their source paths."""
    entries = [e.to_dict() for e in list_profile_entries(profiles_dir, kind=kind)]
    click.echo(format_profile_list(entries) if fmt == "table" else dump(entries, fmt))


@profiles_group.command("show")
@click.argument("name")
@profile_option
@_kind
@click.option(
    "--format",
    "fmt",
    type=click.Choice(("json", "yaml")),
    default="yaml",
    help="Output format.",
)
def profiles_show(name, profiles_dir, kind, fmt):
    """Print a profile with all inherited values resolved."""
    click.echo(dump(named_document(name, kind, profiles_dir).data, fmt))
