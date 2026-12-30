"""Field validation shared by Experiment documents and command-line patches."""

import re
from dataclasses import is_dataclass
from types import UnionType
from typing import Any, get_args, get_origin, get_type_hints

import yaml

from ..contracts.models import (
    ClusterTargetSpec,
    ExecutionSpec,
    ExperimentSpec,
    ExperimentTargetSpec,
    MlflowSpec,
    OverrideSpec,
    ProfilingSpec,
    StageSpec,
    ValidationError,
)

_PATCH_TYPES = {
    "service_account": str,
    "ttl_seconds_after_finished": int,
    "target_cluster": ClusterTargetSpec,
    "overrides": OverrideSpec,
    "model_overrides": dict[str, OverrideSpec],
    "stages": StageSpec,
    "mlflow": MlflowSpec,
    "execution": ExecutionSpec,
    "target": ExperimentTargetSpec,
}

# Set by target registration, never by an Experiment.
REGISTRATION_FIELDS = frozenset({"name", "coordination_namespace", "grafana_url"})


def _child_type(parent: Any, key: str, path: str) -> Any:
    if parent is ProfilingSpec and key == "profiling_ranges":
        key = "call_ranges"  # Historical Experiment spelling.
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


def _check_mapping(
    value: Any, expected: Any, path: str, *, names_only: bool = False
) -> None:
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
            _check_mapping(
                child,
                _child_type(expected, key, child_path),
                child_path,
                names_only=names_only,
            )
    elif isinstance(value, list):
        item_types = [get_args(t)[0] for t in candidates if get_origin(t) is list]
        if not item_types:
            raise ValidationError(f"Expected a scalar or mapping in {path}")
        for item in value:
            _check_mapping(item, item_types[0], path, names_only=names_only)
    elif names_only:
        return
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


def _type_name(expected: Any) -> str:
    if expected is Any:
        return "any"
    if get_origin(expected) is UnionType:
        names = [_type_name(t) for t in get_args(expected) if t is not type(None)]
        return " or ".join(names)
    if get_origin(expected) is list:
        return f"list of {_type_name(get_args(expected)[0])}"
    if get_origin(expected) is dict or is_dataclass(expected):
        return "mapping"
    return {str: "string", int: "integer", bool: "boolean", float: "number"}.get(
        expected, getattr(expected, "__name__", str(expected))
    )


def _leaf_fields(expected: Any, path: str) -> dict[str, str]:
    for candidate in (expected, *get_args(expected)):
        if is_dataclass(candidate):
            fields: dict[str, str] = {}
            for name, child in get_type_hints(candidate).items():
                if not name.startswith("_"):
                    fields |= _leaf_fields(child, f"{path}.{name}")
            return fields
    if get_origin(expected) is dict:
        return {f"{path}.NAME": _type_name(get_args(expected)[1])}
    return {path: _type_name(expected)}


_FIELD_NOTES = {
    "overrides.runtime.vllm_args": "replaces the arguments of the profile",
    "overrides.runtime.vllm_extra_args": "appended to the arguments of the profile",
}


def settable_fields() -> dict[str, str]:
    """List the paths that --set accepts with the type of each value."""
    fields: dict[str, str] = {}
    for name, expected in _PATCH_TYPES.items():
        if name == "model_overrides":
            fields["model_overrides.MODEL"] = (
                "the fields of overrides, for one model. Write a dot in its name as \\."
            )
        else:
            fields |= _leaf_fields(expected, name)
    for name in REGISTRATION_FIELDS:
        del fields[f"target_cluster.{name}"]
    for name, note in _FIELD_NOTES.items():
        fields[name] += f", {note}"
    return fields


def validate_experiment_fields(spec: dict) -> None:
    if not isinstance(spec, dict):
        raise ValidationError("Experiment spec must be a mapping")
    for key, value in spec.items():
        if not isinstance(key, str):
            raise ValidationError("Expected string field names in spec")
        field_type = _child_type(ExperimentSpec, key, f"spec.{key}")
        _check_mapping(value, field_type, f"spec.{key}", names_only=True)


def change_path(change: str) -> list[str]:
    """Split the path of a --set change. A backslash escapes a dot in a key."""
    key = change.partition("=")[0]
    return [part.replace("\\.", ".") for part in re.split(r"(?<!\\)\.", key)]


def patch_spec(spec: dict, changes: tuple[str, ...]) -> None:
    for change in changes:
        key, sep, raw_value = change.partition("=")
        parts = change_path(change)
        if (
            not sep
            or not all(parts)
            or parts[0] not in _PATCH_TYPES
            or (len(parts) == 1 and _PATCH_TYPES[parts[0]] not in (str, int))
        ):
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
