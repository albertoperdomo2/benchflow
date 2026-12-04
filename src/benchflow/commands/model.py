from pathlib import Path

import click

from ..contracts import ExecutionContext
from ..kube.executors import probe_endpoint
from ..toolbox.model import download_cached_model
from .inputs import plan_source_options, single_plan


@click.group("model")
def model_group():
    """Manage model weights on target storage."""


@model_group.command("download")
@plan_source_options
@click.option(
    "--models-storage-path",
    type=click.Path(path_type=Path, file_okay=False),
    help="Path to the mounted target models claim.",
)
@click.option(
    "--bundle",
    type=click.Path(path_type=Path, file_okay=False),
    help="Track a target download for cancellation and recovery.",
)
@click.option("--skip-if-exists/--no-skip-if-exists", default=True)
def download_command(
    source, run_plan_json, profiles_dir, models_storage_path, skip_if_exists, bundle
):
    plan = single_plan(
        source, run_plan_json=run_plan_json, profiles_dir=profiles_dir, configure=True
    )
    click.echo(
        download_cached_model(
            plan,
            context=ExecutionContext(models_storage_path=models_storage_path),
            skip_if_exists=skip_if_exists,
            bundle=bundle,
        )
    )


@click.command("probe", hidden=True)
@plan_source_options
@click.option("--timeout-seconds", type=click.IntRange(min=1), default=900)
@click.option("--retry-interval", type=click.IntRange(min=1), default=10)
def probe_command(source, run_plan_json, profiles_dir, timeout_seconds, retry_interval):
    plan = single_plan(
        source, run_plan_json=run_plan_json, profiles_dir=profiles_dir, configure=True
    )
    click.echo(
        probe_endpoint(
            plan, timeout_seconds=timeout_seconds, retry_interval=retry_interval
        )
    )
