"""Resolve an independent serving release from just its deployment inputs."""

import re
from pathlib import Path

from ..contracts.deployment import DeploymentRequest, ServingInstrumentation
from ..contracts.models import Metadata, ModelSpec, ValidationError, sanitize_name
from ..kube.namespaces import configure_profile_target, profile_target
from ..loaders import load_deployment_profile, load_serving_instrumentation
from ..plans import resolve_deployment, validate_serving_instrumentation
from ..platforms.options import validate_features
from .profiles import named_document


def request_for_deployment(
    name: str,
    *,
    model: str | None,
    profiles_dir: Path | None = None,
    metrics_profile: str | None = None,
    namespace: str | None = None,
    cluster: str | None = None,
    target_kubeconfig: Path | None = None,
) -> DeploymentRequest:
    if not model or not model.strip():
        raise ValidationError("A standalone deployment requires --model")
    model = model.strip()
    execution, target = profile_target(namespace, cluster, target_kubeconfig)
    document = named_document(name, "deployment", profiles_dir)
    profile = load_deployment_profile(document.path, raw=document.data)
    instrumentation = ServingInstrumentation()
    if metrics_profile:
        document = named_document(metrics_profile, "metrics", profiles_dir)
        instrumentation = load_serving_instrumentation(document.data["spec"], "spec")
        validate_serving_instrumentation(profile.spec, instrumentation)

    release = sanitize_name(
        re.sub(r"[^a-z0-9-]+", "-", f"{model}-{profile.metadata.name}".lower())
    ).rstrip("-")
    deployment = resolve_deployment(
        profile,
        model_name=model,
        release_name=release,
        namespace=execution.namespace,
        coordination_namespace=target.coordination_namespace,
    )
    request = DeploymentRequest(
        metadata=Metadata(name=release),
        deployment_profile=profile.metadata.name,
        metrics_profile=metrics_profile,
        model=ModelSpec(name=model),
        deployment=deployment,
        execution=execution,
        target_cluster=target,
        instrumentation=instrumentation,
    )
    return configure_profile_target(validate_features(request))
