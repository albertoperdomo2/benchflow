"""Run a benchmark, collect evidence, or finalize a Tekton execution."""

from pathlib import Path

import click

from ..contracts import ValidationError
from .inputs import plan_source_options, single_plan


def _plan(
    source, profiles_dir, run_plan_json, deployment_ref, namespace, *, configure=True
):
    if deployment_ref:
        if source or run_plan_json:
            raise ValidationError(
                "Choose one deployment reference, Experiment or RunPlan"
            )
        from ..deployment_lifecycle import plan_for_reference

        return plan_for_reference(deployment_ref, namespace=namespace)
    return single_plan(
        source,
        profiles_dir=profiles_dir,
        run_plan_json=run_plan_json,
        configure=configure,
    )


def _step_input(func):
    func = click.option(
        "--bundle", required=True, type=click.Path(file_okay=False, path_type=Path)
    )(func)
    func = click.option(
        "--deployment-ref", help="Saved deployment reference path or release name."
    )(func)
    func = click.option(
        "--namespace",
        help="Execution namespace of the release. By default, search onboarded namespaces.",
    )(func)
    return plan_source_options(func)


@click.group()
def benchmark():
    """Check a serving endpoint or run a benchmark and record its results."""


@benchmark.command("check")
@click.option("--target-url", required=True, help="OpenAI-compatible server base URL.")
@click.option("--model", help="Also test a text completion with this served model.")
def benchmark_check(target_url: str, model: str | None):
    """List the models served by a reachable endpoint from this machine."""
    from ..toolbox import check_endpoint

    models = check_endpoint(target_url, model)
    if model is not None:
        click.echo(f"Text completion succeeded for {model}.")
    click.echo("\n".join(models) if models else "No models advertised.")


@benchmark.command("run")
@_step_input
@click.option("--target-url", help="Use this endpoint for the load generator.")
@click.option("--model", help="Served model name for an endpoint-only benchmark.")
@click.option(
    "--benchmark-profile", help="Named benchmark profile to run against the endpoint."
)
@click.option("--execution-name", default="", hidden=True)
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
):
    """Benchmark a URL with a served model and benchmark profile, or use a saved plan or release."""
    from ..toolbox.benchmark import requires_configuration, run_plan_benchmark

    if source or run_plan_json or deployment_ref:
        if model is not None or benchmark_profile is not None:
            raise click.UsageError(
                "The Experiment, RunPlan or deployment reference already selects the model and benchmark profile."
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
    click.echo(bundle)


@click.group()
def collect():
    """Collect evidence into a run bundle."""


def _window(func):
    func = click.option("--end", default="", help="Measurement end timestamp.")(func)
    return click.option("--start", default="", help="Measurement start timestamp.")(
        func
    )


@collect.command("artifacts")
@_step_input
@_window
@click.option(
    "--execution-name", default="", help="PipelineRun whose logs should be collected."
)
def artifacts(
    source,
    profiles_dir,
    run_plan_json,
    deployment_ref,
    namespace,
    bundle,
    start,
    end,
    execution_name,
):
    from ..toolbox.artifacts import collect_plan_artifacts

    plan = _plan(source, profiles_dir, run_plan_json, deployment_ref, namespace)
    click.echo(
        collect_plan_artifacts(
            plan,
            bundle=bundle,
            execution_name=execution_name,
            benchmark_start_time=start,
            benchmark_end_time=end,
        )
    )


@collect.command("metrics")
@_step_input
@_window
def metrics(
    source, profiles_dir, run_plan_json, deployment_ref, namespace, bundle, start, end
):
    from ..toolbox.metrics import collect_plan_metrics

    plan = _plan(source, profiles_dir, run_plan_json, deployment_ref, namespace)
    click.echo(
        collect_plan_metrics(
            plan, bundle=bundle, benchmark_start_time=start, benchmark_end_time=end
        )
    )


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
