"""Resolve the same experiment document from a file, direct flags or Tekton JSON."""

from __future__ import annotations

from collections.abc import Callable
import json
import re
from dataclasses import is_dataclass
from pathlib import Path
from types import UnionType
from typing import Any, get_args, get_origin, get_type_hints

import yaml

from ..loaders import ProfileCatalog, load_experiment_data, load_run_plan_data
from ..matrix import resolve_experiment_matrix
from ..contracts.models import (
    ExecutionSpec,
    ExperimentTargetSpec,
    MlflowSpec,
    OverrideSpec,
    ResolvedRunPlan,
    StageSpec,
    ValidationError,
    sanitize_name,
)
from .profiles import read_document


_PATCH_TYPES = {
    "overrides": OverrideSpec,
    "model_overrides": dict[str, OverrideSpec],
    "stages": StageSpec,
    "mlflow": MlflowSpec,
    "execution": ExecutionSpec,
    "target": ExperimentTargetSpec,
}


def _child_type(parent: Any, key: str, path: str) -> Any:
    if parent is Any:
        return Any
    if get_origin(parent) is dict:
        return get_args(parent)[1]
    for candidate in (parent, *get_args(parent)):
        if is_dataclass(candidate):
            names = get_type_hints(candidate)
            if key in names and not key.startswith("_"):
                return names[key]
        if get_origin(candidate) is dict:
            return get_args(candidate)[1]
    raise ValidationError(f"Unknown experiment field {path}")


def _check_mapping(value: Any, expected: Any, path: str) -> None:
    if expected is Any:
        return
    candidates = (
        get_args(expected) if get_origin(expected) is UnionType else (expected,)
    )
    if isinstance(value, dict):
        if not any(is_dataclass(t) or get_origin(t) is dict for t in candidates):
            raise ValidationError(f"Expected a scalar value in {path}")
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValidationError(f"Expected string field names in {path}")
            child_path = f"{path}.{key}"
            _check_mapping(child, _child_type(expected, key, child_path), child_path)
    elif isinstance(value, list):
        item_types = [get_args(t)[0] for t in candidates if get_origin(t) is list]
        if not item_types:
            raise ValidationError(f"Expected a scalar or mapping in {path}")
        for item in value:
            _check_mapping(item, item_types[0], path)
    elif value is None:
        if type(None) not in candidates:
            raise ValidationError(f"Expected a value for {path}")
    elif all(
        is_dataclass(t) or get_origin(t) in (dict, list) or t is type(None)
        for t in candidates
    ):
        raise ValidationError(f"Expected a collection or mapping in {path}")
    elif bool in candidates and type(value) is not bool:
        raise ValidationError(f"Expected a boolean for {path}")
    elif int in candidates and str not in candidates and type(value) is not int:
        raise ValidationError(f"Expected an integer for {path}")


def patch_spec(spec: dict, changes: tuple[str, ...]) -> None:
    for change in changes:
        key, sep, raw_value = change.partition("=")
        parts = [part.replace("\\.", ".") for part in re.split(r"(?<!\\)\.", key)]
        if not sep or len(parts) < 2 or not all(parts) or parts[0] not in _PATCH_TYPES:
            raise ValidationError(
                f"Unsupported --set path {key!r}. Choose a field under {', '.join(_PATCH_TYPES)}."
            )
        expected = _PATCH_TYPES[parts[0]]
        for index, part in enumerate(parts[1:], 2):
            expected = _child_type(expected, part, ".".join(parts[:index]))
        try:
            value = yaml.safe_load(raw_value)
        except yaml.YAMLError as exc:
            raise ValidationError(f"Invalid YAML value for {key!r}: {exc}") from exc
        _check_mapping(value, expected, key)
        node = spec
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValidationError(f"Cannot set {key!r} through a non-mapping field")
        node[parts[-1]] = value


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
) -> list[ResolvedRunPlan]:
    if source and run_plan_json:
        raise ValidationError("Choose either an input file or --run-plan-json")
    if run_plan_json is not None:
        try:
            raw = json.loads(run_plan_json)
        except ValueError as exc:
            raise ValidationError(f"Invalid RunPlan JSON: {exc}") from exc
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
        return [load_run_plan_data(item) for item in items]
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
    plans = resolve_experiment_matrix(experiment, ProfileCatalog.load(profiles_dir))
    if configure:
        from ..kube.namespaces import configure_plan

        return [
            configure_plan(plan) if configure is True or configure(plan) else plan
            for plan in plans
        ]
    return plans
