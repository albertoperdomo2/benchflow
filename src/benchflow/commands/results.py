"""Local bundle commands and standalone transfers to an MLflow tracking store."""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import click

from .inputs import profile_option
from ..bundle import import_results, load_bundle


_DIRECTORY = click.Path(exists=True, file_okay=False, path_type=Path)
_FILE_OUTPUT = click.Path(dir_okay=False, path_type=Path)
_DIR_OUTPUT = click.Path(file_okay=False, path_type=Path)


@click.group("bundle")
def bundle_group() -> None:
    """Import and validate portable benchmark results."""


@bundle_group.command("init")
@click.argument("raw_output", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--tool",
    type=click.Choice(["guidellm", "aiperf", "agentx", "inference-perf", "forge"]),
    required=True,
)
@click.option(
    "-o",
    "--output",
    type=_DIR_OUTPUT,
    required=True,
    help="A new or empty bundle directory.",
)
@click.option("--model", help="Model name recorded for this benchmark.")
@click.option("--version-label", help="Label used when comparing runs.")
@click.option("--accelerator", help="Accelerator model used for the run.")
@click.option("--gpu-count", type=click.IntRange(min=1))
@click.option("--replicas", type=click.IntRange(min=1))
@click.option(
    "--tp", type=click.IntRange(min=1), help="Tensor parallelism per replica."
)
def bundle_init(raw_output: Path, output: Path, **metadata: object) -> None:
    """Copy raw benchmark output into a layout-v1 bundle."""
    click.echo(import_results(raw_output, output, **metadata))


@bundle_group.command("validate")
@click.argument("bundle", type=_DIRECTORY)
def bundle_validate(bundle: Path) -> None:
    """Validate the manifest and evidence, or inspect a legacy results directory."""
    click.echo(json.dumps(load_bundle(bundle).to_dict(), indent=2))


@bundle_group.command(
    "compare-replays",
    help="Validate matching frozen traces and physical GPUs across same-seed replay arms.",
)
@click.argument(
    "directories",
    nargs=-1,
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
def bundle_compare_replays_command(directories: tuple[Path, ...]) -> None:
    from ..benchmark.replay import compare_replays

    try:
        result = compare_replays(list(directories))
    except (OSError, ValueError, KeyError) as exc:
        raise click.ClickException(
            f"Replay evidence is missing or malformed: {exc}"
        ) from exc
    click.echo(json.dumps(result, indent=2))
    if not result["valid"]:
        raise click.ClickException("Replay arms are not a valid controlled comparison")


@click.group("report")
def report_group() -> None:
    """Generate HTML reports from local results."""


@report_group.command("run")
@click.argument("bundle", type=_DIRECTORY)
@click.option(
    "-o",
    "--output",
    type=_FILE_OUTPUT,
    help="Defaults to reports/run.html in the bundle.",
)
@click.option("--title", help="Title for the report.")
def report_run_command(bundle: Path, output: Path | None, title: str | None) -> None:
    """Plot one benchmark and its available diagnostics."""
    from ..reporting.post_run import generate_post_run_reports

    reports = generate_post_run_reports(
        artifacts_dir=bundle, output=output, title=title
    )
    for result in (reports.benchmark, reports.tracing):
        if result is not None:
            click.echo(result)
    if reports.errors:
        raise click.ClickException("\n".join(reports.errors))


@report_group.command("compare")
@click.argument("bundles", type=_DIRECTORY, nargs=-1, required=True)
@click.option(
    "-o", "--output", type=_FILE_OUTPUT, required=True, help="Output HTML file."
)
@click.option("--forge-workload", help="Workload label for a Forge comparison.")
def report_compare_command(
    bundles: tuple[Path, ...], output: Path, forge_workload: str | None
) -> None:
    """Compare local runs from the same benchmark tool."""
    from ..reporting.comparison import report_compare

    click.echo(report_compare(bundles, output, forge_workload=forge_workload))


@report_group.command("metrics")
@click.argument("bundles", type=_DIRECTORY, nargs=-1, required=True)
@click.option(
    "-o", "--output", type=_FILE_OUTPUT, required=True, help="Output HTML file."
)
@click.option(
    "--profile",
    help="Named report-metrics profile. The default renders the full dashboard.",
)
@profile_option
def report_metrics_command(
    bundles: tuple[Path, ...],
    output: Path,
    profile: str | None,
    profiles_dir: Path | None,
) -> None:
    """Plot collected Prometheus metrics from one or more local bundles."""
    from ..reporting.metrics import report_metrics

    from ..config.profiles import named_document

    selection = (
        named_document(profile, "report-metrics", profiles_dir).data["spec"]
        if profile
        else None
    )
    click.echo(report_metrics(bundles, output, profile=selection))


def _tracking_option(command):
    return click.option(
        "--tracking-uri",
        envvar="MLFLOW_TRACKING_URI",
        required=True,
        show_envvar=True,
        help="MLflow tracking URI.",
    )(command)


@click.group("mlflow")
def mlflow_group():
    """Publish and recover run bundles using a tracking store."""


@mlflow_group.command("publish")
@click.argument("bundle", type=_DIRECTORY)
@_tracking_option
@click.option(
    "--experiment",
    envvar="MLFLOW_EXPERIMENT_NAME",
    default="Default",
    show_default=True,
)
def mlflow_publish(bundle: Path, tracking_uri: str, experiment: str) -> None:
    """Publish a local bundle and print its MLflow run ID. Rerun to resume."""
    from mlflow.exceptions import MlflowException

    from ..mlflow import publish_bundle

    try:
        # Keep stdout usable as a run ID even when a transfer logs its recovery.
        with redirect_stdout(sys.stderr):
            run_id = publish_bundle(
                bundle, tracking_uri=tracking_uri, experiment=experiment
            )
    except MlflowException as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(run_id)


@mlflow_group.command("download")
@click.argument("run_id")
@click.option(
    "-o",
    "--output",
    type=_DIR_OUTPUT,
    required=True,
    help="A new or empty bundle directory.",
)
@_tracking_option
def mlflow_download(run_id: str, output: Path, tracking_uri: str) -> None:
    """Download a new or historical MLflow run as a local bundle."""
    from mlflow.exceptions import MlflowException

    from ..mlflow import download_bundle

    try:
        click.echo(download_bundle(run_id, output, tracking_uri=tracking_uri))
    except MlflowException as exc:
        raise click.ClickException(str(exc)) from exc
