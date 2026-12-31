from __future__ import annotations

from pathlib import Path

import click

from ..toolbox.image import build_image
from ..ui import success
from .shared import print_result, text_format


@click.group(
    "image", help="Prepare serving images locally, outside benchmark execution."
)
def image_group() -> None:
    pass


@image_group.command(
    "build",
    help="Build, check, and publish a vLLM+LMCache or vLLM+Mooncake image to Quay using Podman.",
)
@click.argument("config", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--dry-run",
    is_flag=True,
    help="Show the recipe and commands without calling Podman.",
)
@text_format
def image_build(config: Path, dry_run: bool, fmt: str) -> None:
    if dry_run and fmt == "json":
        raise click.UsageError("--dry-run prints the recipe as text.")
    result = build_image(config, dry_run=dry_run)
    if result:
        record = config.resolve().with_suffix(".image.json")
        success(f"Image record: {record}")
        print_result(
            {"image": result["image"], "record": str(record)}, result["image"], fmt
        )
