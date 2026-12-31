"""Public platform and deployment operations."""

import time
from pathlib import Path

import click

from .. import deployment_lifecycle as lifecycle
from ..config.deployment import request_for_deployment
from ..contracts import ValidationError
from ..contracts.deployment import DeploymentRequest
from ..kube import target_plan
from ..kube.executors import probe_endpoint
from ..platforms import platform_for
from ..platforms.request import request_for_profile, request_for_target
from .inputs import plan_source_options, single_plan
from .shared import document_format, dump, print_path, print_result, text_format


_deployment_ref = click.option(
    "--deployment-ref",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Saved reference file, instead of a release name.",
)


def _target_options(func):
    func = plan_source_options(func)
    func = click.option(
        "--cluster", help="Target registered in the execution namespace."
    )(func)
    func = click.option(
        "--namespace",
        help="Execution namespace and coordination namespace for a direct target.",
    )(func)
    return click.option(
        "--target-kubeconfig",
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        help="Connect directly to this target through its kubeconfig.",
    )(func)


def _serving_options(func):
    func = _target_options(func)
    func = click.option("--deployment-profile", help="Serving deployment profile.")(
        func
    )
    func = click.option(
        "--metrics-profile",
        help="Use the serving instrumentation configured by this metrics profile.",
    )(func)
    return click.option(
        "--model",
        help="Model ID to serve, or the model identity for shared cache setup.",
    )(func)


def _installed_platform_options(func):
    # Older profile-scoped invocations also supplied model and instrumentation.
    func = _target_options(func)
    func = click.option("--metrics-profile", hidden=True)(func)
    return click.option("--model", hidden=True)(func)


def _serving_input(
    action,
    *,
    source,
    run_plan_json,
    profiles_dir,
    deployment_profile,
    model,
    namespace,
    cluster,
    metrics_profile,
    target_kubeconfig,
):
    if source or run_plan_json is not None:
        if any(
            (
                deployment_profile,
                model,
                namespace,
                cluster,
                metrics_profile,
                target_kubeconfig,
            )
        ):
            raise ValidationError(
                "Choose either an Experiment/RunPlan or standalone profile options"
            )
        return single_plan(
            source,
            run_plan_json=run_plan_json,
            profiles_dir=profiles_dir,
            configure=True,
        )
    if action == "status" or (action == "teardown" and not deployment_profile):
        if not deployment_profile and (model or metrics_profile):
            raise ValidationError(
                "This target-wide operation needs only the target and namespace"
            )
        return request_for_target(
            namespace=namespace, cluster=cluster, target_kubeconfig=target_kubeconfig
        )
    if not deployment_profile:
        raise ValidationError("Provide --deployment-profile or an Experiment/RunPlan")
    options = dict(
        profiles_dir=profiles_dir,
        model=model,
        namespace=namespace,
        cluster=cluster,
        metrics_profile=metrics_profile,
        target_kubeconfig=target_kubeconfig,
    )
    if action in {"render", "apply"}:
        return request_for_deployment(deployment_profile, **options)
    return request_for_profile(deployment_profile, action=action, **options)


@click.group("deploy")
def deploy_group():
    """Render, apply and manage a release on a target cluster."""


@deploy_group.command("render")
@_serving_options
@click.option(
    "-o",
    "--output",
    required=True,
    type=click.Path(path_type=Path, file_okay=False),
    help="Directory for the rendered manifests.",
)
@text_format
def deploy_render(output, fmt, **source):
    """Render reviewable manifests for a model and deployment profile, Experiment or RunPlan."""
    plan = _serving_input("render", **source)
    print_path(lifecycle.render_deployment(plan, output), fmt)


@deploy_group.command("apply")
@_serving_options
@click.option(
    "--bundle",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Directory for the deployment reference and rendered manifests.",
)
@click.option("--execution-name", default="", hidden=True)
@text_format
def deploy_apply(bundle, execution_name, fmt, **source):
    """Acquire capacity and create a separately identifiable deployment."""
    plan = _serving_input("apply", **source)
    if execution_name and isinstance(plan, DeploymentRequest):
        raise ValidationError("A pipeline execution name requires a resolved RunPlan")
    ref = bundle / "deployment-ref.json"
    lifecycle.apply_deployment(
        plan,
        reference=ref,
        execution_name=execution_name,
    )
    print_path(ref, fmt)


def _release_reference(release, deployment_ref):
    if release and deployment_ref:
        raise click.UsageError("Choose either a release name or --deployment-ref.")
    return deployment_ref or release


@deploy_group.command("wait")
@click.argument("release", required=False)
@_deployment_ref
@click.option("--bundle", type=click.Path(path_type=Path, file_okay=False), hidden=True)
@click.option("--run-plan-json", hidden=True)
@click.option("--namespace", default=None, help="Execution namespace of the owner.")
@click.option(
    "--timeout",
    type=click.IntRange(min=1),
    default=7200,
    help="Total seconds for readiness and every endpoint probe.",
)
@text_format
def deploy_wait(
    release, deployment_ref, bundle, run_plan_json, namespace, timeout, fmt
):
    """Wait for Kubernetes readiness and probe the serving endpoint."""
    deadline = time.monotonic() + timeout
    ref = _release_reference(release, deployment_ref)
    if not ref and bundle and (bundle / "deployment-ref.json").is_file():
        ref = bundle / "deployment-ref.json"
    if ref:
        plan = lifecycle.plan_for_reference(ref, namespace=namespace)
        with target_plan(plan) as scoped:
            platform_for(scoped).wait_ready(scoped, timeout)
    elif run_plan_json:
        plan = single_plan(run_plan_json=run_plan_json)
        if plan.stages.deploy:
            raise ValidationError(
                "The pipeline bundle is missing its deployment reference"
            )
    else:
        raise ValidationError("Provide the deployment release or reference file")
    remaining = max(1, int(deadline - time.monotonic()))
    endpoint = probe_endpoint(plan, timeout_seconds=remaining, bundle=bundle)
    if ref:
        lifecycle.confirm_ready(ref, namespace)
    print_result({"endpoint": endpoint}, endpoint, fmt)


@deploy_group.command("list")
@click.option("--namespace", default=None, help="Filter by execution namespace.")
@document_format
def deploy_list(namespace, fmt):
    """List deployment references, including partial deployments and held reservations."""
    click.echo(dump(lifecycle.list_deployments(namespace), fmt))


@deploy_group.command("delete")
@click.argument("release", required=False)
@_deployment_ref
@click.option("--namespace", default=None, help="Execution namespace of the owner.")
def deploy_delete(release, deployment_ref, namespace):
    """Delete the recorded resources and release the deployment's capacity."""
    ref = _release_reference(release, deployment_ref)
    if not ref:
        raise ValidationError("Provide the deployment release or reference file")
    lifecycle.delete_deployment(ref, namespace=namespace)


@click.group("platform")
def platform_group():
    """Manage shared, target-wide platform state."""


@platform_group.command("status")
@_installed_platform_options
@click.option("--deployment-profile", hidden=True)
@document_format
def platform_status(fmt, **source):
    """Read the installed setup key and confirmed setup state from the target."""
    click.echo(dump(lifecycle.platform_status(_serving_input("status", **source)), fmt))


@platform_group.command("setup")
@_serving_options
@click.option("--execution-name", default="", hidden=True)
@document_format
def platform_setup(execution_name, fmt, **source):
    """Install or reuse the platform under a setup-key reservation."""
    click.echo(
        dump(
            lifecycle.platform_operation(
                _serving_input("setup", **source),
                "setup",
                execution_name=execution_name,
            ),
            fmt,
        )
    )


@platform_group.command("teardown")
@_installed_platform_options
@click.option(
    "--deployment-profile",
    help="Only remove the platform family selected by this profile.",
)
@document_format
def platform_teardown(fmt, **source):
    """Drain other reservations and remove the installed platform."""
    click.echo(
        dump(
            lifecycle.platform_operation(
                _serving_input("teardown", **source), "teardown"
            ),
            fmt,
        )
    )
