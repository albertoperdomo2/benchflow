"""Shared Click options for commands accepting an Experiment or a RunPlan."""

from collections.abc import Callable
from pathlib import Path

import click

from ..config.inputs import resolve_inputs
from ..contracts import ResolvedRunPlan, ValidationError


def profile_option(func):
    return click.option(
        "--profiles-dir",
        type=click.Path(exists=True, file_okay=False, path_type=Path),
        help="Look here first for profiles. Overrides BENCHFLOW_PROFILES_DIR and "
        "BENCHFLOW_PROFILES_PATH.",
    )(func)


def _source_path(ctx, param, value):
    if value is not None and Path(value).is_dir() and not ctx.resilient_parsing:
        from ..replay.input_store import use_cache

        ctx.with_resource(use_cache(Path(value)))
    return value


def plan_source_options(func):
    func = profile_option(func)
    func = click.option("--run-plan-json", hidden=True)(func)
    return click.argument(
        "source",
        required=False,
        type=click.Path(exists=True, path_type=Path),
        callback=_source_path,
    )(func)


def _axis(ctx, param, values):
    if not values:
        return None
    return values[0] if len(values) == 1 else list(values)


def experiment_options(func):
    for flag in ("model", "deployment-profile", "benchmark-profile", "metrics-profile"):
        func = click.option(
            f"--{flag}",
            multiple=True,
            callback=_axis,
            help="Repeat to create a matrix axis.",
        )(func)
    func = click.option("--name", help="Experiment name (metadata.name).")(func)
    func = click.option(
        "--timeout",
        help="Budget of each run including finalization (spec.execution.timeout), for example 8h. "
        "A matrix gets the sum of its runs plus one hour.",
    )(func)
    func = click.option(
        "--workload-namespace",
        "namespace",
        help="Namespace for model servers and target Jobs (spec.namespace). "
        "Select the execution namespace with --set execution.namespace=NAME.",
    )(func)
    func = click.option(
        "--cluster",
        help="Registered target. Defaults to BENCHFLOW_CLUSTER when absent from the Experiment.",
    )(func)
    func = click.option(
        "--priority",
        type=click.IntRange(min=0),
        help="Kueue admission priority (spec.execution.priority).",
    )(func)
    func = click.option(
        "--set",
        "changes",
        multiple=True,
        metavar="FIELD=VALUE",
        help="Set a documented experiment field to a YAML value. Repeat for multiple fields.",
    )(func)
    return plan_source_options(func)


def single_plan(
    source: Path | None = None,
    *,
    run_plan_json: str | None = None,
    profiles_dir: Path | None = None,
    configure: bool | Callable[[ResolvedRunPlan], bool] = False,
) -> ResolvedRunPlan:
    plans = resolve_inputs(
        source,
        run_plan_json=run_plan_json,
        profiles_dir=profiles_dir,
        configure=configure,
    )
    if len(plans) != 1:
        raise ValidationError(
            "This operation needs one RunPlan. Choose one member of the matrix."
        )
    return plans[0]


def step_plan(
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


def step_input(func):
    func = click.option(
        "--bundle",
        required=True,
        type=click.Path(file_okay=False, path_type=Path),
        help="Run bundle that receives this step's evidence.",
    )(func)
    func = click.option(
        "--deployment-ref", help="Saved deployment reference path or release name."
    )(func)
    func = click.option(
        "--namespace",
        help="Release owner namespace, or workload namespace for collection by selector or metrics profile.",
    )(func)
    return plan_source_options(func)
