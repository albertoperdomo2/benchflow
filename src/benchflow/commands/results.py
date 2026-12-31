"""Local bundle commands and standalone transfers to an MLflow tracking store."""

from __future__ import annotations

import sys
from contextlib import redirect_stdout
from pathlib import Path

import click

from .inputs import profile_option
from .shared import (
    document_format,
    dump,
    format_fields,
    format_table,
    print_path,
    print_result,
    text_format,
)
from ..benchmarks.registry import TOOLS
from ..bundle import import_results, load_bundle
from ..contracts import ValidationError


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
    type=click.Choice(tuple(TOOLS)),
    required=True,
    help="Benchmark tool that wrote the raw output.",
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
@click.option(
    "--gpu-count", type=click.IntRange(min=0), help="Total GPUs serving the model."
)
@click.option(
    "--replicas", type=click.IntRange(min=1), help="Number of model server replicas."
)
@click.option(
    "--tp", type=click.IntRange(min=1), help="Tensor parallelism per replica."
)
@text_format
def bundle_init(raw_output: Path, output: Path, fmt: str, **metadata: object) -> None:
    """Copy raw benchmark output into a layout-v1 bundle."""
    print_path(import_results(raw_output, output, **metadata), fmt)


def _format_summary(summary: dict) -> str:
    fields = {k: v for k, v in summary.items() if k not in {"points", "evidence"}}
    points = [
        {**point["load"], **{k: f"{v:.6g}" for k, v in point["metrics"].items()}}
        for point in summary["points"]
    ]
    sections = [
        format_fields(fields),
        *(format_table(rows) for rows in (points, summary["evidence"]) if rows),
    ]
    return "\n\n".join(sections)


@bundle_group.command("show")
@click.argument("bundle", type=_DIRECTORY)
@text_format
def bundle_show(bundle: Path, fmt: str) -> None:
    """Show the outcome, headline measurements and evidence in a bundle."""
    from ..reporting.summary import bundle_summary

    summary = bundle_summary(bundle)
    click.echo(dump(summary, fmt) if fmt == "json" else _format_summary(summary))


@bundle_group.command("validate")
@click.argument("bundle", type=_DIRECTORY)
@document_format
def bundle_validate(bundle: Path, fmt: str) -> None:
    """Validate the manifest and evidence, or inspect a legacy results directory."""
    click.echo(dump(load_bundle(bundle).to_dict(), fmt))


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
@document_format
def bundle_compare_replays_command(directories: tuple[Path, ...], fmt: str) -> None:
    from ..benchmark.replay import compare_replays

    try:
        result = compare_replays(list(directories))
    except (OSError, ValueError, KeyError) as exc:
        raise click.ClickException(
            f"Replay evidence is missing or malformed: {exc}"
        ) from exc
    click.echo(dump(result, fmt))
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
    help="Destination for the primary report. Defaults to the bundle's reports directory.",
)
@click.option("--title", help="Title for the report.")
@click.option(
    "--figures",
    "figures_dir",
    type=_DIR_OUTPUT,
    help="Also export native GuideLLM figures as SVG, PNG and PDF in this directory.",
)
@click.option(
    "--profile", help="Report-metrics profile name or file for AIPerf/AgentX panels."
)
@profile_option
@text_format
def report_run_command(
    bundle: Path,
    output: Path | None,
    title: str | None,
    figures_dir: Path | None,
    profile: str | None,
    profiles_dir: Path | None,
    fmt: str,
) -> None:
    """Plot results and diagnostics from the evidence present in one bundle."""
    from ..reporting.post_run import generate_post_run_reports

    reports = generate_post_run_reports(
        artifacts_dir=bundle,
        output=output,
        title=title,
        figures_dir=figures_dir,
        profile=_metrics_profile(profile, profiles_dir),
        profiles_dir=profiles_dir,
    )
    paths = [
        path
        for path in (reports.benchmark, reports.tracing, reports.profiling)
        if path is not None
    ]
    if figures_dir is not None and not reports.errors:
        paths.append(figures_dir / "figures.pdf")
    if paths or fmt == "json":
        print_result(
            {"paths": [str(path) for path in paths]}, "\n".join(map(str, paths)), fmt
        )
    if reports.errors:
        raise click.ClickException("\n".join(reports.errors))


@report_group.command("compare")
@click.argument("bundles", type=_DIRECTORY, nargs=-1, required=True)
@click.option(
    "-o",
    "--output",
    type=_FILE_OUTPUT,
    help="Output HTML file. Optional with --format json.",
)
@click.option("--forge-workload", help="Workload label for a Forge comparison.")
@click.option(
    "--additional-csv",
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Historical GuideLLM or Forge dashboard CSV. Repeat for multiple files.",
)
@click.option(
    "--baseline",
    help="Run label, directory or historical CSV version to use as the baseline.",
)
@click.option(
    "--profile",
    help="Report-metrics profile name or file whose panels appear in the comparison.",
)
@profile_option
@text_format
def report_compare_command(
    bundles: tuple[Path, ...],
    output: Path | None,
    forge_workload: str | None,
    baseline: str | None,
    profile: str | None,
    profiles_dir: Path | None,
    additional_csv: tuple[Path, ...],
    fmt: str,
) -> None:
    """Compare local runs from the same benchmark tool.

    With --format json, print a verdict, its reasons and the headline
    measurements at each load with their change against the baseline. Exits 1
    when the verdict is invalid.
    """
    from ..reporting.comparison import report_compare

    if output is None:
        html_only = {
            "--forge-workload": forge_workload,
            "--additional-csv": additional_csv,
            "--profile": profile,
        }
        if fmt != "json":
            raise click.UsageError(
                "Supply --output for an HTML report or --format json for data."
            )
        if unused := [name for name, value in html_only.items() if value]:
            raise click.UsageError(f"{', '.join(unused)} requires --output.")
    comparison = None
    if fmt == "json":
        from ..reporting.comparison_data import compare_bundles

        comparison = compare_bundles(bundles, baseline=baseline)
    if output is not None and (
        comparison is None or comparison["verdict"] != "invalid"
    ):
        report_compare(
            bundles,
            output,
            forge_workload=forge_workload,
            baseline=baseline,
            profile=_metrics_profile(profile, profiles_dir),
            additional_csv=additional_csv,
        )
        if comparison is None:
            click.echo(output)
            return
        comparison["report"] = str(output)
    click.echo(dump(comparison, fmt))
    if comparison["verdict"] == "invalid":
        raise ValidationError(
            f"The runs are not comparable: {comparison['reasons'][0]}",
            code="not_comparable",
        )


@report_group.command("metrics")
@click.argument("bundles", type=_DIRECTORY, nargs=-1, required=True)
@click.option(
    "-o", "--output", type=_FILE_OUTPUT, required=True, help="Output HTML file."
)
@click.option(
    "--profile",
    help="Report-metrics profile name or file. The default plots all archived queries.",
)
@profile_option
@text_format
def report_metrics_command(
    bundles: tuple[Path, ...],
    output: Path,
    profile: str | None,
    profiles_dir: Path | None,
    fmt: str,
) -> None:
    """Plot collected Prometheus metrics from one or more local bundles."""
    from ..reporting.metrics import report_metrics

    print_path(
        report_metrics(
            bundles, output, profile=_metrics_profile(profile, profiles_dir)
        ),
        fmt,
    )


def _metrics_profile(profile, profiles_dir):
    from ..config.profiles import file_document, named_document

    if not profile:
        return None
    path = Path(profile).expanduser()
    if path.is_file():
        doc = file_document(path, profiles_dir)
        if doc.get("kind") != "ReportMetricsProfile" or not isinstance(
            doc.get("spec"), dict
        ):
            raise ValidationError(f"{path} must be a ReportMetricsProfile")
        return doc["spec"]
    return named_document(profile, "report-metrics", profiles_dir).data["spec"]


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
    help="MLflow experiment that receives the run.",
)
@text_format
def mlflow_publish(bundle: Path, tracking_uri: str, experiment: str, fmt: str) -> None:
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
    print_result({"run_id": run_id}, run_id, fmt)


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
@text_format
def mlflow_download(run_id: str, output: Path, tracking_uri: str, fmt: str) -> None:
    """Download a new or historical MLflow run as a local bundle."""
    from mlflow.exceptions import MlflowException

    from ..mlflow import download_bundle

    try:
        print_path(download_bundle(run_id, output, tracking_uri=tracking_uri), fmt)
    except MlflowException as exc:
        raise click.ClickException(str(exc)) from exc
