"""Run a benchmark or finalize a Tekton execution."""

from pathlib import Path

import click

from .inputs import plan_source_options, single_plan, step_input, step_plan as _plan
from .shared import dump, print_path, text_format


@click.group()
def benchmark():
    """Check a serving endpoint or run a benchmark and record its results."""


@benchmark.command("check")
@click.option("--target-url", required=True, help="OpenAI-compatible server base URL.")
@click.option("--model", help="Also test a text completion with this served model.")
@text_format
def benchmark_check(target_url: str, model: str | None, fmt: str):
    """List the models served by a reachable endpoint from this machine."""
    from ..toolbox import check_endpoint

    models = check_endpoint(target_url, model)
    if fmt == "json":
        click.echo(dump({"models": models, "completion_checked": model}, fmt))
        return
    if model is not None:
        click.echo(f"Text completion succeeded for {model}.")
    click.echo("\n".join(models) if models else "No models advertised.")


@benchmark.command("run")
@step_input
@click.option("--target-url", help="Use this endpoint for the load generator.")
@click.option("--model", help="Served model name for an endpoint-only benchmark.")
@click.option(
    "--benchmark-profile", help="Workload to run against a URL or saved deployment."
)
@click.option("--execution-name", default="", hidden=True)
@text_format
def benchmark_run(
    source,
    profiles_dir,
    run_plan_json,
    deployment_ref,
    namespace,
    bundle,
    target_url,
    model,
    benchmark_profile,
    execution_name,
    fmt,
):
    """Benchmark a URL with a served model and benchmark profile, or use a saved plan or release."""
    from ..toolbox.benchmark import requires_configuration, run_plan_benchmark

    if deployment_ref:
        if model is not None:
            raise click.UsageError(
                "The deployment reference already selects the served model."
            )
        from ..config.inputs import resolve_benchmark_profile
        from ..plans import benchmark_for_release

        release = _plan(source, profiles_dir, run_plan_json, deployment_ref, namespace)
        profile = (
            resolve_benchmark_profile(benchmark_profile, profiles_dir)
            if benchmark_profile
            else None
        )
        plan = benchmark_for_release(release, profile)
    elif source or run_plan_json is not None:
        if model is not None or benchmark_profile is not None:
            raise click.UsageError(
                "The Experiment or RunPlan already selects the model and benchmark profile."
            )
        if namespace:
            raise click.UsageError(
                "--namespace selects a release with --deployment-ref."
            )
        plan = _plan(
            source,
            profiles_dir,
            run_plan_json,
            deployment_ref,
            namespace,
            configure=lambda plan: requires_configuration(plan, target_url),
        )
    else:
        if not (target_url and model and benchmark_profile):
            raise click.UsageError(
                "Supply an Experiment, RunPlan, deployment reference, or --target-url, --model and --benchmark-profile together."
            )
        if namespace:
            raise click.UsageError(
                "--namespace selects a release with --deployment-ref."
            )
        from ..config.inputs import resolve_endpoint_benchmark

        plan = resolve_endpoint_benchmark(
            target_url, model, benchmark_profile, profiles_dir=profiles_dir
        )
        target_url = None
    run_plan_benchmark(
        plan, bundle=bundle, target_url=target_url or "", execution_name=execution_name
    )
    print_path(bundle, fmt)


@click.command("finalize")
@plan_source_options
@click.option(
    "--bundle", required=True, type=click.Path(file_okay=False, path_type=Path)
)
@click.option("--execution-name", required=True)
@click.option("--tasks-status", required=True)
@click.option("--benchmark-status", required=True)
@click.option("--artifacts-status", required=True)
@click.option("--metrics-status", required=True)
@click.option("--matrix-configmap", default="")
@click.option("--tracking-uri", envvar="MLFLOW_TRACKING_URI", default="")
def internal_finalize(source, profiles_dir, run_plan_json, **options):
    from ..orchestration.finalize import finalize

    finalize(
        single_plan(
            source,
            profiles_dir=profiles_dir,
            run_plan_json=run_plan_json,
            configure=True,
        ),
        **options,
    )
