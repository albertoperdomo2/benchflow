"""Validate the public option schema before any platform changes are attempted."""

from typing import get_args, get_type_hints, is_typeddict

import yaml

from ..contracts.platform_options import LlmdOptions, MooncakeOptions, RhoaiOptions
from ..contracts.models import ValidationError, _as_bool
from ..rhoai_mooncake import validate_mooncake_options


def _options(schema, values, field):
    if not isinstance(values, dict):
        raise ValidationError(f"{field} must be a mapping")
    if schema is MooncakeOptions:
        validate_mooncake_options(values)
    hints = get_type_hints(schema)
    unknown = sorted(set(values) - hints.keys())
    if unknown:
        raise ValidationError(f"Unknown {field} fields: {', '.join(unknown)}")
    output = {}
    for key, value in values.items():
        name = f"{field}.{key}"
        if value is None:
            continue
        hint = hints[key]
        options = get_args(hint)
        if bool in options and value is False:
            output[key] = False
            continue
        if key == "startup_probe" and isinstance(value, str):
            try:
                value = yaml.safe_load(value)
            except yaml.YAMLError as exc:
                raise ValidationError(f"Invalid {name}: {exc}") from exc
        scalar = next((t for t in options if is_typeddict(t)), hint)
        if is_typeddict(scalar):
            value = _options(scalar, value, name)
        elif scalar is float and type(value) in (float, int):
            value = float(value)
        elif scalar is bool:
            value = _as_bool(value, False)
        elif scalar is int and isinstance(value, str) and value.isdigit():
            value = int(value)
        elif type(value) is not scalar:
            raise ValidationError(f"{name} must be {scalar.__name__}")
        output[key] = value
    return output


def platform_options(platform, values):
    values = {} if values is None else values
    if platform == "vllm":
        from ..loaders import _vllm_options_from_dict

        return _vllm_options_from_dict(values)
    schema = {"llm-d": LlmdOptions, "rhoai": RhoaiOptions}.get(platform)
    if schema is None:
        raise ValidationError(f"Unsupported deployment platform {platform!r}")
    return _options(schema, values, f"{platform} spec.options")


def validate_features(plan):
    """Validate feature semantics on both profile resolution and saved RunPlan input."""
    from ..cluster import CommandError
    from ..profiling.py_spy import validate as validate_py_spy
    from ..rhoai_mooncake import rhoai_mooncake_spec
    from ..serving_diagnostics import diagnostics_enabled, epp_node_name
    from ..storage_offloading import storage_offloading_config
    from .rhoai_dra import validate_gpu_claim

    try:
        validate_gpu_claim(plan)
        validate_py_spy(plan)
        storage_offloading_config(plan)
        rhoai_mooncake_spec(plan)
        diagnostics_enabled(plan)
        epp_node_name(plan)
    except CommandError as exc:
        raise ValidationError(str(exc)) from exc
    return plan
