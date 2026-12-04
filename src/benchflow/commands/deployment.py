"""Public platform and deployment operations."""

import json
from pathlib import Path

import click

from .. import deployment_lifecycle as lifecycle
from ..contracts import ValidationError
from ..kube import target_plan
from ..kube.executors import probe_endpoint
from ..platforms import platform_for
from .inputs import plan_source_options, single_plan


@click.group("deploy")
def deploy_group():
    """Render, apply and manage a release on a target cluster."""


@deploy_group.command("render")
@plan_source_options
@click.option(
    "-o", "--output", required=True, type=click.Path(path_type=Path, file_okay=False)
)
def deploy_render(output, **source):
    """Render reviewable Kubernetes manifests for an experiment or RunPlan."""
    plan = single_plan(**source, configure=True)
    click.echo(lifecycle.render_deployment(plan, output))


@deploy_group.command("apply")
@plan_source_options
@click.option(
    "--bundle",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Directory for the deployment reference and rendered manifests.",
)
@click.option("--execution-name", default="", hidden=True)
def deploy_apply(bundle, execution_name, **source):
    """Acquire capacity and create a separately identifiable deployment."""
    ref = bundle / "deployment-ref.json"
    lifecycle.apply_deployment(
        single_plan(**source, configure=True),
        reference=ref,
        execution_name=execution_name,
    )
    click.echo(ref)


@deploy_group.command("wait")
@click.argument("release", required=False)
@click.option("--deployment-ref", type=click.Path(exists=True, path_type=Path))
@click.option("--bundle", type=click.Path(path_type=Path, file_okay=False), hidden=True)
@click.option("--run-plan-json", hidden=True)
@click.option("--namespace", default=None, help="Execution namespace of the owner.")
@click.option("--timeout", type=click.IntRange(min=1), default=7200)
def deploy_wait(release, deployment_ref, bundle, run_plan_json, namespace, timeout):
    """Wait for Kubernetes readiness and probe the serving endpoint."""
    ref = deployment_ref or release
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
    endpoint = probe_endpoint(plan, timeout_seconds=timeout, bundle=bundle)
    if ref:
        lifecycle.confirm_ready(ref, namespace)
    click.echo(endpoint)


@deploy_group.command("list")
@click.option("--namespace", default=None, help="Filter by execution namespace.")
def deploy_list(namespace):
    """List deployment references, including partial deployments and held reservations."""
    click.echo(json.dumps(lifecycle.list_deployments(namespace), indent=2))


@deploy_group.command("delete")
@click.argument("release", required=False)
@click.option("--deployment-ref", type=click.Path(exists=True, path_type=Path))
@click.option("--namespace", default=None, help="Execution namespace of the owner.")
def deploy_delete(release, deployment_ref, namespace):
    """Delete the recorded resources and release the deployment's capacity."""
    if not (deployment_ref or release):
        raise ValidationError("Provide the deployment release or reference file")
    lifecycle.delete_deployment(deployment_ref or release, namespace=namespace)


@click.group("platform")
def platform_group():
    """Manage shared, target-wide platform state."""


@platform_group.command("status")
@plan_source_options
def platform_status(**source):
    """Read the installed setup key and confirmed setup state from the target."""
    click.echo(
        json.dumps(
            lifecycle.platform_status(single_plan(**source, configure=True)), indent=2
        )
    )


@platform_group.command("setup")
@plan_source_options
@click.option("--execution-name", default="", hidden=True)
def platform_setup(execution_name, **source):
    """Install or reuse the platform under a setup-key reservation."""
    click.echo(
        json.dumps(
            lifecycle.platform_operation(
                single_plan(**source, configure=True),
                "setup",
                execution_name=execution_name,
            ),
            indent=2,
        )
    )


@platform_group.command("teardown")
@plan_source_options
def platform_teardown(**source):
    """Drain other reservations and remove the installed platform."""
    click.echo(
        json.dumps(
            lifecycle.platform_operation(
                single_plan(**source, configure=True), "teardown"
            ),
            indent=2,
        )
    )
