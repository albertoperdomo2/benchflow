"""Resolve the same experiment document from a file, direct flags or Tekton JSON."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path

from ..loaders import (
    ProfileCatalog,
    load_benchmark_profile,
    load_experiment_data,
    load_metrics_profile,
    load_run_plan_data,
)
from ..matrix import resolve_experiment_matrix
from ..contracts.benchmark import EndpointBenchmark
from ..contracts.models import (
    BenchmarkProfile,
    MetricsProfile,
    ModelSpec,
    ResolvedRunPlan,
    ValidationError,
    resource_name,
    sanitize_name,
)
from .profiles import named_document, read_document
from .schema import patch_spec
from .targets import default_cluster, default_namespace


def resolve_benchmark_profile(
    profile: str, profiles_dir: Path | None
) -> BenchmarkProfile:
    document = named_document(profile, "benchmark", profiles_dir)
    return load_benchmark_profile(document.path, raw=document.data)


def resolve_metrics_profile(
    profile: str, profiles_dir: Path | None, prometheus_url: str | None = None
) -> MetricsProfile:
    document = named_document(profile, "metrics", profiles_dir)
    raw = document.data
    if prometheus_url is not None:
        raw = {**raw, "spec": {**raw.get("spec", {}), "prometheus_url": prometheus_url}}
    return load_metrics_profile(document.path, raw=raw)


def resolve_endpoint_benchmark(
    endpoint: str, model: str, profile: str, *, profiles_dir: Path | None = None
) -> EndpointBenchmark:
    return EndpointBenchmark(
        endpoint.strip(),
        ModelSpec(model.strip()),
        resolve_benchmark_profile(profile, profiles_dir),
    )


def resolve_inputs(
    source: Path | None = None,
    *,
    run_plan_json: str | None = None,
    profiles_dir: Path | None = None,
    model: str | list[str] | None = None,
    deployment_profile: str | list[str] | None = None,
    benchmark_profile: str | list[str] | None = None,
    metrics_profile: str | list[str] | None = None,
    name: str | None = None,
    namespace: str | None = None,
    cluster: str | None = None,
    priority: int | None = None,
    timeout: str | None = None,
    changes: tuple[str, ...] = (),
    configure: bool | Callable[[ResolvedRunPlan], bool] = False,
    seal: bool = False,
    benchflow_image: str | None = None,
) -> list[ResolvedRunPlan]:
    if source and run_plan_json:
        raise ValidationError("Choose either an input file or --run-plan-json")
    packed = None
    if run_plan_json is not None:
        try:
            raw = json.loads(run_plan_json)
        except ValueError as exc:
            raise ValidationError(f"Invalid RunPlan JSON: {exc}") from exc
    elif source is not None and source.is_dir():
        from ..replay.pack import read_pack

        packed = read_pack(source)
        raw = [plan.to_dict() for plan in packed]
    elif source is not None:
        raw = read_document(source)
    else:
        raw = {"kind": "Experiment", "metadata": {}, "spec": {}}
    if (
        run_plan_json is not None
        or isinstance(raw, list)
        or (isinstance(raw, dict) and raw.get("kind") == "RunPlan")
    ):
        if changes or any(
            v is not None
            for v in (
                model,
                deployment_profile,
                benchmark_profile,
                metrics_profile,
                name,
                namespace,
                cluster,
                priority,
                timeout,
            )
        ):
            raise ValidationError(
                "A resolved RunPlan is immutable. Apply overrides to an Experiment."
            )
        items = raw if isinstance(raw, list) else [raw]
        if not items or not all(
            isinstance(item, dict) and item.get("kind") == "RunPlan" for item in items
        ):
            raise ValidationError("Expected a RunPlan or a nonempty array of RunPlans")
        plans = (
            packed
            if packed is not None
            else [load_run_plan_data(item) for item in items]
        )
        if benchflow_image and any(
            plan.replay and plan.replay.runner_image != benchflow_image
            for plan in plans
        ):
            raise ValidationError(
                "The runner image differs from the sealed RunPlan. Resolve a new Experiment to change it."
            )
        return plans
    if not isinstance(raw, dict) or raw.get("kind") != "Experiment":
        raise ValidationError("Expected an Experiment or RunPlan document")
    spec, metadata = raw.setdefault("spec", {}), raw.setdefault("metadata", {})
    if not isinstance(spec, dict) or not isinstance(metadata, dict):
        raise ValidationError("Experiment spec and metadata must be mappings")
    for field, selected in (
        ("model", {"name": model} if model else None),
        ("deployment_profile", deployment_profile),
        ("benchmark_profile", benchmark_profile),
        ("metrics_profile", metrics_profile),
        ("namespace", namespace),
    ):
        if selected is not None:
            spec[field] = selected
    if name:
        metadata["name"] = name
    elif not metadata.get("name") and model:
        metadata["name"] = sanitize_name(model[0] if isinstance(model, list) else model)
    if cluster:
        cluster = resource_name(cluster, "cluster")
        spec["target_cluster"] = {"kubeconfig_secret": cluster}
    if priority is not None or timeout is not None:
        execution = spec.setdefault("execution", {})
        if not isinstance(execution, dict):
            raise ValidationError("Experiment execution must be a mapping")
        if priority is not None:
            execution["priority"] = priority
        if timeout is not None:
            execution["timeout"] = timeout
    patch_spec(spec, changes)
    try:
        experiment = load_experiment_data(raw, source or "CLI experiment")
    except ValidationError:
        raise
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValidationError(f"Invalid experiment field: {exc}") from exc
    execution = experiment.spec.execution
    if not execution._namespace_explicit and (
        selected_namespace := default_namespace()
    ):
        execution.namespace = selected_namespace
        execution._namespace_explicit = True
    target = experiment.spec.target_cluster
    target_fields = spec.get("target_cluster") or {}
    if not {"kubeconfig", "kubeconfig_secret"}.intersection(target_fields):
        cluster = default_cluster()
        target.kubeconfig_secret = cluster or ""
    # Local registrations use the control cluster's credentials. Preserve the
    # name for onboarding lookup without mounting a Secret named "local".
    if cluster == target.kubeconfig_secret == "local" and not target.kubeconfig:
        target.name, target.kubeconfig_secret = "local", ""
    catalog = ProfileCatalog.load(profiles_dir, experiment=experiment)
    plans = resolve_experiment_matrix(experiment, catalog)
    if configure:
        from ..kube.namespaces import configure_plan

        plans = [
            configure_plan(plan) if configure is True or configure(plan) else plan
            for plan in plans
        ]
    if seal:
        from ..replay.locking import seal_plans

        return seal_plans(plans, benchflow_image=benchflow_image)
    return plans
