import json
from pathlib import Path

import click

from ..config.deployment import request_for_model_cache
from ..config.targets import default_cluster, default_namespace
from ..contracts import ExecutionContext, ValidationError
from ..contracts.deployment import DeploymentSource
from ..contracts.model_cache import ModelCacheRequest
from ..loaders import load_deployment_source
from ..kube.executors import probe_endpoint
from ..toolbox.model import download_cached_model, download_local_model
from .inputs import plan_source_options, single_plan
from .shared import print_path, text_format


def _worker_source(
    source: Path | None, run_plan_json: str | None, profiles_dir: Path | None
) -> DeploymentSource | ModelCacheRequest:
    if run_plan_json is not None:
        if source:
            raise ValidationError("Choose either an input file or --run-plan-json")
        try:
            raw = json.loads(run_plan_json)
        except ValueError as exc:
            raise ValidationError(f"Invalid deployment source JSON: {exc}") from exc
        if isinstance(raw, list) and len(raw) == 1:
            raw = raw[0]
        if not isinstance(raw, dict):
            raise ValidationError("Expected one deployment source")
        if raw.get("kind") == "ModelCacheRequest":
            try:
                return ModelCacheRequest.from_dict(raw)
            except (TypeError, KeyError) as exc:
                raise ValidationError(f"Invalid model cache request: {exc}") from exc
        return load_deployment_source(raw)
    return single_plan(source, profiles_dir=profiles_dir, configure=True)


@click.group("model")
def model_group():
    """Download model weights to local or target storage."""


@model_group.command("download")
@plan_source_options
@click.option("--model", help="Hugging Face model ID to download.")
@click.option(
    "--deployment-profile", help="Use this deployment profile's target storage claim."
)
@click.option(
    "--models-pvc", help="Name of an existing models claim in the workload namespace."
)
@click.option("--namespace", help="Execution namespace for the selected target.")
@click.option("--cluster", help="Target registered in the execution namespace.")
@click.option(
    "--target-kubeconfig",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Connect directly to this target through its kubeconfig.",
)
@click.option(
    "--models-storage-path",
    type=click.Path(path_type=Path, file_okay=False),
    help="Root of the local model cache or mounted target models claim.",
)
@click.option(
    "--bundle",
    type=click.Path(path_type=Path, file_okay=False),
    help="Track a target download for cancellation and recovery.",
)
@click.option(
    "--skip-if-exists/--no-skip-if-exists",
    default=True,
    help="Reuse weights already present at the destination.",
)
@text_format
def download_command(
    source,
    run_plan_json,
    profiles_dir,
    model,
    deployment_profile,
    models_pvc,
    namespace,
    cluster,
    target_kubeconfig,
    models_storage_path,
    skip_if_exists,
    bundle,
    fmt,
):
    """Download weights to local storage or a target's models claim."""
    if (
        model is not None
        and not source
        and run_plan_json is None
        and models_storage_path is None
    ):
        namespace = namespace or default_namespace()
        if not target_kubeconfig:
            cluster = cluster or default_cluster()
    if (
        deployment_profile
        or models_pvc is not None
        or namespace
        or cluster
        or target_kubeconfig
    ):
        if source or run_plan_json is not None or models_storage_path is not None:
            raise click.UsageError(
                "Choose one destination: target storage, an input file, or --models-storage-path."
            )
        if profiles_dir and not deployment_profile:
            raise click.UsageError("--profiles-dir applies to --deployment-profile.")
        plan = request_for_model_cache(
            deployment_profile,
            model=model,
            models_pvc=models_pvc,
            profiles_dir=profiles_dir,
            namespace=namespace,
            cluster=cluster,
            target_kubeconfig=target_kubeconfig,
        )
    elif model is not None:
        if source or run_plan_json is not None or profiles_dir or bundle:
            raise click.UsageError(
                "Choose either --model with local storage or an Experiment/RunPlan."
            )
        if models_storage_path is None:
            raise click.UsageError(
                "Provide --models-storage-path for a local cache or select target storage, for example with --cluster or --models-pvc."
            )
        print_path(
            download_local_model(
                model,
                models_storage_path=models_storage_path,
                skip_if_exists=skip_if_exists,
            ),
            fmt,
        )
        return
    else:
        plan = _worker_source(source, run_plan_json, profiles_dir)
    print_path(
        download_cached_model(
            plan,
            context=ExecutionContext(models_storage_path=models_storage_path),
            skip_if_exists=skip_if_exists,
            bundle=bundle,
        ),
        fmt,
    )


@click.command("probe", hidden=True)
@plan_source_options
@click.option("--timeout-seconds", type=click.IntRange(min=1), default=900)
@click.option("--retry-interval", type=click.IntRange(min=1), default=10)
def probe_command(source, run_plan_json, profiles_dir, timeout_seconds, retry_interval):
    plan = _worker_source(source, run_plan_json, profiles_dir)
    if isinstance(plan, ModelCacheRequest):
        raise ValidationError("Endpoint probing requires a serving target")
    click.echo(
        probe_endpoint(
            plan, timeout_seconds=timeout_seconds, retry_interval=retry_interval
        )
    )
