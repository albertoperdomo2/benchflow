"""Collect Kubernetes evidence or Prometheus ranges using their own inputs."""

from pathlib import Path

import click

from ..config.targets import default_namespace
from ..contracts import ResolvedRunPlan
from ..contracts.deployment import DeploymentRequest
from ..metrics.request import variables
from .inputs import step_input, step_plan
from .shared import print_path, text_format


@click.group()
def collect():
    """Collect evidence into a run bundle."""


def _window(func):
    func = click.option("--end", default="", help="Measurement end timestamp.")(func)
    return click.option("--start", default="", help="Measurement start timestamp.")(
        func
    )


def _measurement(plan, deployment_ref, bundle):
    if deployment_ref:
        from ..toolbox.run_bundle import collection_plan_for_release

        return collection_plan_for_release(plan, bundle)
    return plan


@collect.command("artifacts")
@step_input
@_window
@click.option(
    "--execution-name", default="", help="PipelineRun whose logs should be collected."
)
@click.option(
    "--selector", help="Kubernetes label selector for pods to snapshot in --namespace."
)
@click.option(
    "--target-kubeconfig",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Kubeconfig for collection by selector. Defaults to the current context.",
)
@text_format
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
    selector,
    target_kubeconfig,
    fmt,
):
    """Snapshot workload manifests and logs, or collect an execution's evidence."""
    from ..toolbox.artifacts import (
        collect_plan_artifacts,
        collect_release_artifacts,
        collect_workload_artifacts,
    )

    scoped = source or run_plan_json is not None or deployment_ref
    if scoped and (selector or target_kubeconfig):
        raise click.UsageError(
            "Choose a deployment reference or Experiment/RunPlan, or select pods directly with --namespace and --selector."
        )
    if not scoped:
        namespace = namespace or default_namespace()
        if not (namespace and selector):
            raise click.UsageError(
                "Supply --namespace and --selector, a deployment reference, or an Experiment/RunPlan."
            )
        if execution_name or start or end:
            raise click.UsageError(
                "A pod snapshot takes --namespace and --selector. Measurement times and --execution-name require an execution."
            )
        result = collect_workload_artifacts(
            namespace=namespace,
            selector=selector,
            bundle=bundle,
            target_kubeconfig=target_kubeconfig,
        )
    else:
        if not deployment_ref and namespace:
            raise click.UsageError(
                "The Experiment or RunPlan already selects its namespace."
            )
        plan = step_plan(source, profiles_dir, run_plan_json, deployment_ref, namespace)
        run = _measurement(plan, deployment_ref, bundle)
        if not isinstance(run, ResolvedRunPlan):
            if execution_name or start or end:
                raise click.UsageError(
                    "This release has no experiment execution. Use its reference alone to snapshot its pods."
                )
            result = collect_release_artifacts(plan, bundle=bundle)
        else:
            result = collect_plan_artifacts(
                run,
                bundle=bundle,
                execution_name=execution_name,
                benchmark_start_time=start,
                benchmark_end_time=end,
            )
    print_path(result, fmt)


def _query_values(entries):
    values = {}
    for entry in entries:
        name, sep, value = entry.partition("=")
        if not sep or not name.isascii() or not name.isidentifier() or name in values:
            raise click.UsageError(
                "Each --query-value must supply a distinct NAME=VALUE."
            )
        values[name] = value
    return values


@collect.command("metrics")
@step_input
@_window
@click.option("--metrics-profile", help="Named Prometheus queries to collect.")
@click.option(
    "--prometheus-url",
    help="Prometheus HTTP(S) base URL. Defaults to the metrics profile URL.",
)
@click.option("--release", help="Release name for queries scoped to a workload.")
@click.option(
    "--query-value",
    multiple=True,
    metavar="NAME=VALUE",
    help="Bind a variable used by the profile's PromQL. Repeat for multiple variables.",
)
@click.option("--metrics-request-json", hidden=True)
@text_format
def metrics(
    source,
    profiles_dir,
    run_plan_json,
    deployment_ref,
    namespace,
    bundle,
    start,
    end,
    metrics_profile,
    prometheus_url,
    release,
    query_value,
    metrics_request_json,
    fmt,
):
    """Query Prometheus over an explicit time range or the window recorded in a bundle."""
    from ..config.inputs import resolve_metrics_profile
    from ..toolbox.metrics import (
        collect_plan_metrics,
        collect_profile_metrics,
        collect_worker_metrics,
    )

    custom = metrics_profile or prometheus_url or release or query_value
    if metrics_request_json is not None:
        if any(
            (
                source,
                run_plan_json is not None,
                deployment_ref,
                namespace,
                custom,
                profiles_dir,
            )
        ) or not (start and end):
            raise click.UsageError(
                "A target metrics request requires its sealed input and measurement window."
            )
        print_path(
            collect_worker_metrics(
                metrics_request_json, bundle=bundle, start=start, end=end
            ),
            fmt,
        )
        return
    if (source or run_plan_json is not None) and (custom or namespace):
        raise click.UsageError(
            "The Experiment or RunPlan already selects the metrics source. Supply a metrics profile separately to select another source."
        )

    plan = (
        step_plan(source, profiles_dir, run_plan_json, deployment_ref, namespace)
        if source or run_plan_json is not None or deployment_ref
        else None
    )
    run = _measurement(plan, deployment_ref, bundle)
    if isinstance(run, ResolvedRunPlan) and not custom:
        print_path(
            collect_plan_metrics(
                run, bundle=bundle, benchmark_start_time=start, benchmark_end_time=end
            ),
            fmt,
        )
        return
    if isinstance(plan, ResolvedRunPlan) and not metrics_profile:
        profile = plan.collection_profile()
    else:
        selected = metrics_profile or (
            plan.metrics_profile if isinstance(plan, DeploymentRequest) else None
        )
        if not selected:
            raise click.UsageError(
                "Supply --metrics-profile to select the queries for this collection."
            )
        profile = resolve_metrics_profile(selected, profiles_dir, prometheus_url)
    values = _query_values(query_value)
    if (
        not deployment_ref
        and not namespace
        and "namespace" not in values
        and "namespace" in variables(profile.spec.queries)
    ):
        namespace = default_namespace()
    print_path(
        collect_profile_metrics(
            profile,
            bundle=bundle,
            prometheus_url=prometheus_url,
            namespace=None if deployment_ref else namespace,
            release=release,
            query_values=values,
            start=start,
            end=end,
            deployment=plan,
        ),
        fmt,
    )
