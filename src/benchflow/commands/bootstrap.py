"""Install BenchFlow roles and manage registered targets."""

from ipaddress import ip_address
from pathlib import Path

import click

from .. import bootstrap_roles as roles
from ..kueue import DEFAULT_CONTROLLER_IMAGE
from ..contracts.models import NamespaceResources, pvc_name, resource_name
from .shared import document_format, dump


def _control(ctx):
    parent = ctx.find_root().find_object(dict) or {}
    return (ctx.obj or parent).get("control_namespace", "benchflow")


def control_option(func):
    return click.option(
        "--control-namespace",
        default="benchflow",
        envvar="BENCHFLOW_CONTROL_NAMESPACE",
        show_default=True,
        help="Namespace of the BenchFlow control plane.",
    )(func)


@click.group("bootstrap", invoke_without_command=True)
@control_option
@click.option(
    "--image",
    default=DEFAULT_CONTROLLER_IMAGE,
    envvar="BENCHFLOW_IMAGE",
    show_default=True,
    help="BenchFlow image for the capacity controller.",
)
@click.pass_context
def bootstrap_command(ctx, control_namespace, image):
    """Install BenchFlow on one cluster, or install an individual role."""
    ctx.ensure_object(dict)
    ctx.obj.update(control_namespace=control_namespace, image=image)
    if ctx.invoked_subcommand is None:
        roles.control_plane(control_namespace, image=image)
        roles.register_target(
            control_namespace,
            "local",
            kubeconfig=None,
            coordination=None,
            install=True,
        )
        roles.onboard(
            control_namespace,
            control_namespace,
            target="local",
            deployment=control_namespace,
            runner="benchflow-runner",
            models_pvc="models-storage",
            resources=NamespaceResources(),
            omitted=roles.NAMESPACE_OPTIONS - {"target"},
        )


@bootstrap_command.command("control-plane")
@click.pass_context
def control_command(ctx):
    """Install Tekton, Kueue, the capacity controller and Grafana."""
    roles.control_plane(_control(ctx), image=ctx.obj["image"])


def target_options(func):
    func = click.option(
        "--grafana-url", help="Dashboard base URL for this target's metrics."
    )(func)
    func = click.option(
        "--name",
        default="local",
        show_default=True,
        help="Name that Experiments select with --cluster.",
    )(func)
    func = click.option(
        "--kubeconfig",
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        help="Credentials for a remote target. Omit for the control plane's own cluster.",
    )(func)
    func = click.option(
        "--coordination-namespace",
        help="Namespace shared by this target's platform and node leases.",
    )(func)
    return click.option(
        "--host-alias",
        multiple=True,
        metavar="HOST=IP",
        help="Override target API DNS for the capacity controller and tasks.",
    )(func)


def _aliases(values):
    result = {}
    for value in values:
        host, sep, ip = value.partition("=")
        if not sep or not host:
            raise click.BadParameter("Use HOST=IP for each host alias")
        try:
            result[host] = str(ip_address(ip))
        except ValueError as exc:
            raise click.BadParameter(str(exc)) from exc
    return result or None


@bootstrap_command.command("target")
@target_options
@click.pass_context
def target_command(
    ctx, name, kubeconfig, coordination_namespace, host_alias, grafana_url
):
    """Prepare accelerators, monitoring and security, then register the target."""
    roles.register_target(
        _control(ctx),
        name,
        kubeconfig=kubeconfig,
        coordination=coordination_namespace,
        host_aliases=_aliases(host_alias),
        grafana_url=grafana_url,
        install=True,
    )


@bootstrap_command.command("namespace")
@click.argument("namespace")
@click.option(
    "--target",
    default="local",
    help="Defaults to the namespace's current target, or local on first onboarding.",
)
@click.option(
    "--deployment-namespace",
    help="Target namespace for model servers, Jobs and persistent claims.",
)
@click.option(
    "--models-pvc",
    default="models-storage",
    help="Models claim in the workload namespace.",
)
@click.option(
    "--results-pvc",
    default="benchmark-results",
    help="Claim that retains run bundles in the execution namespace.",
)
@click.option(
    "--target-results-pvc", help="Claim used by target Jobs. Defaults to --results-pvc."
)
@click.option("--models-storage-class", help="Storage class for a new models claim.")
@click.option(
    "--models-size", "models_storage_size", help="Size of a new models claim."
)
@click.option(
    "--models-access-mode",
    "models_storage_access_mode",
    type=click.Choice(["ReadWriteOnce", "ReadWriteMany", "ReadWriteOncePod"]),
    help="Access mode of a new models claim.",
)
@click.option("--results-storage-class", help="Storage class for new results claims.")
@click.option(
    "--results-size",
    "results_storage_size",
    help="Size of new results claims. Finished runs stay there until you delete them.",
)
@click.option(
    "--results-access-mode",
    "results_storage_access_mode",
    type=click.Choice(["ReadWriteOnce", "ReadWriteMany", "ReadWriteOncePod"]),
    help="Access mode of new results claims.",
)
@click.option(
    "--runner",
    default="benchflow-runner",
    help="ServiceAccount for PipelineRuns in the execution namespace.",
)
@click.option(
    "--target-service-account",
    default="benchflow-runner",
    help="ServiceAccount for Jobs in the workload namespace.",
)
@click.option(
    "--hf-secret",
    default="huggingface-token",
    help="Secret with the Hugging Face token.",
)
@click.option(
    "--mlflow-secret",
    default="mlflow-ui-auth",
    help="Secret with the MLflow tracking URI and credentials.",
)
@click.option(
    "--mlflow-s3-secret",
    default="mlflow-s3-secret",
    help="Secret with the MLflow artifact store credentials.",
)
@click.pass_context
def namespace_command(
    ctx,
    namespace,
    target,
    deployment_namespace,
    models_pvc,
    results_pvc,
    target_results_pvc,
    runner,
    target_service_account,
    hf_secret,
    mlflow_secret,
    mlflow_s3_secret,
    **storage,
):
    """Onboard an execution namespace and its workload namespace for a target."""
    resources = NamespaceResources.from_dict(
        dict(
            results_pvc=results_pvc,
            target_results_pvc=target_results_pvc or results_pvc,
            target_service_account=target_service_account,
            hf_secret=hf_secret,
            mlflow_secret=mlflow_secret,
            mlflow_s3_secret=mlflow_s3_secret,
        )
    )
    roles.onboard(
        _control(ctx),
        resource_name(namespace, "namespace"),
        target=target,
        deployment=resource_name(
            deployment_namespace or namespace, "deployment_namespace"
        ),
        runner=resource_name(runner, "runner"),
        models_pvc=pvc_name(models_pvc, "models_pvc"),
        resources=resources,
        storage={k: v for k, v in storage.items() if v},
        omitted=frozenset(
            name
            for name in roles.NAMESPACE_OPTIONS
            if ctx.get_parameter_source(name) == click.core.ParameterSource.DEFAULT
        ),
    )


@click.group("cluster")
@control_option
@click.pass_context
def cluster_group(ctx, control_namespace):
    """Manage targets registered on the control plane."""
    ctx.ensure_object(dict)
    ctx.obj["control_namespace"] = control_namespace


@cluster_group.command("register")
@target_options
@click.pass_context
def register_command(
    ctx, name, kubeconfig, coordination_namespace, host_alias, grafana_url
):
    """Register a prepared target and reconcile its queue capacity."""
    roles.register_target(
        _control(ctx),
        name,
        kubeconfig=kubeconfig,
        coordination=coordination_namespace,
        host_aliases=_aliases(host_alias),
        grafana_url=grafana_url,
        install=False,
    )


@cluster_group.command("list")
@document_format
@click.pass_context
def list_command(ctx, fmt):
    """List target registrations."""
    click.echo(dump(roles.inventory(_control(ctx)), fmt))


@cluster_group.command("status")
@document_format
@click.pass_context
def status_command(ctx, fmt):
    """Show target registrations and reservations across onboarded namespaces."""
    click.echo(dump(roles.status(_control(ctx)), fmt))


@cluster_group.command("remove")
@click.argument("name")
@click.pass_context
def remove_command(ctx, name):
    """Remove an idle target registration and its namespace credentials."""
    roles.remove_target(_control(ctx), name)
