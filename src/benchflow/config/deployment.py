"""Resolve an independent serving release from just its deployment inputs."""

import re
from dataclasses import replace
from pathlib import Path

from ..contracts.deployment import DeploymentRequest, ServingInstrumentation
from ..contracts.model_cache import ModelCacheRequest
from ..contracts.models import node_names
from ..contracts.models import (
    Metadata,
    ModelSpec,
    ModelStorageSpec,
    ValidationError,
    resource_name,
    sanitize_name,
)
from ..kube.namespaces import configure_profile_target, profile_target
from ..loaders import (
    load_deployment_profile,
    load_serving_instrumentation,
)
from ..plans import resolve_deployment, validate_serving_instrumentation
from ..platforms.options import validate_features
from .profiles import named_document


def _operation_name(model: str, profile_name: str) -> str:
    return sanitize_name(
        re.sub(r"[^a-z0-9-]+", "-", f"{model}-{profile_name}".lower())
    ).rstrip("-")


def request_for_model_cache(
    name: str | None = None,
    *,
    model: str | None,
    models_pvc: str | None = None,
    profiles_dir: Path | None = None,
    namespace: str | None = None,
    cluster: str | None = None,
    target_kubeconfig: Path | None = None,
) -> ModelCacheRequest:
    if not model or not model.strip():
        raise ValidationError("A target model download requires --model")
    if name and models_pvc is not None:
        raise ValidationError(
            "Choose either --deployment-profile or --models-pvc for target storage"
        )
    claim_storage = (
        ModelStorageSpec.from_dict({"pvc_name": models_pvc})
        if models_pvc is not None
        else None
    )
    model = model.strip()
    execution, target = profile_target(namespace, cluster, target_kubeconfig)
    spec = named_document(name, "deployment", profiles_dir).data["spec"] if name else {}
    workload = spec.get("namespace")
    claim = (spec.get("options") or {}).get("gpu_claim") or {}
    excluded = claim.get("exclude_helpers_from", []) if isinstance(claim, dict) else []
    request = configure_profile_target(
        ModelCacheRequest(
            metadata=Metadata(name=_operation_name(model, name or "download")),
            model=ModelSpec(model),
            storage=ModelStorageSpec.from_dict(spec.get("model_storage")),
            namespace=resource_name(workload or execution.namespace, "namespace"),
            _namespace_explicit=bool(workload),
            excluded_helper_nodes=node_names(
                excluded, "gpu_claim.exclude_helpers_from"
            ),
            execution=execution,
            target_cluster=target,
        )
    )
    # An explicitly named claim is authoritative, even when its name matches the
    # conventional models-storage name that registration resolves by default.
    if claim_storage:
        request = replace(request, storage=claim_storage)
    if not name and not request.target_cluster.name:
        # A file-only model worker needs no Kubernetes privileges or installation.
        request = replace(
            request,
            resources=replace(request.resources, target_service_account="default"),
        )
    return request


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

    release = _operation_name(model, profile.metadata.name)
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
