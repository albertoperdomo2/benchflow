"""Workload compatibility checks shared by local and tracked comparisons."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

DATA_PROFILE_PARAMS = {
    "prompt_tokens",
    "prompt_tokens_stdev",
    "prompt_tokens_min",
    "prompt_tokens_max",
    "output_tokens",
    "output_tokens_stdev",
    "output_tokens_min",
    "output_tokens_max",
    "turns",
    "prefix_tokens",
    "prefix_count",
    "prefix_buckets",
}


def _is_data_profile_param(key: str, value: Any) -> bool:
    if value is None:
        return False
    # Pre-warmup is an execution phase used to populate caches; it does not
    # define the benchmark workload shape being compared.
    if key.startswith("pre_warmup_"):
        return False
    return key in DATA_PROFILE_PARAMS


def _coerce_profile_value(raw: Any) -> Any:
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return cleaned
        try:
            return int(cleaned)
        except ValueError:
            try:
                return float(cleaned)
            except ValueError:
                return cleaned
    return raw


def _extract_data_profile_params(params: dict[str, Any]) -> dict[str, Any]:
    preferred_order = [
        "prompt_tokens",
        "prompt_tokens_stdev",
        "prompt_tokens_min",
        "prompt_tokens_max",
        "output_tokens",
        "output_tokens_stdev",
        "output_tokens_min",
        "output_tokens_max",
        "turns",
        "prefix_tokens",
        "prefix_count",
    ]
    extracted = {
        key: _coerce_profile_value(value)
        for key, value in params.items()
        if _is_data_profile_param(key, value)
    }
    ordered: dict[str, Any] = {}
    for key in preferred_order:
        if key in extracted:
            ordered[key] = extracted.pop(key)
    for key in sorted(extracted):
        ordered[key] = extracted[key]
    return ordered


def validate_runs_compatibility(runs_data: list) -> tuple:
    """
    Validate that runs have compatible configurations for plotting.

    Args:
        runs_data: List of run data dictionaries

    Returns:
        Tuple of (model, data_profile) if compatible

    Raises:
        ValueError if runs are incompatible
    """
    if not runs_data:
        raise ValueError("No runs provided for validation")

    # Extract model and data profile from first run
    first_run = runs_data[0]
    model = first_run["params"].get("model")

    first_profile = _extract_data_profile_params(first_run["params"])
    rate_configs = [first_run["params"].get("rates")]

    # Validate all runs have same configuration
    for run_data in runs_data[1:]:
        params = run_data["params"]

        if params.get("model") != model:
            raise ValueError(
                f"Model mismatch: {params.get('model')} != {model}. "
                f"All runs must use the same model."
            )

        rate_configs.append(params.get("rates"))

        current_profile = _extract_data_profile_params(params)
        if current_profile != first_profile:
            all_keys = sorted(set(first_profile) | set(current_profile))
            mismatch_parts = [
                f"{key}={current_profile.get(key)} != {first_profile.get(key)}"
                for key in all_keys
                if current_profile.get(key) != first_profile.get(key)
            ]
            raise ValueError(
                "Data profile mismatch: "
                + "; ".join(mismatch_parts)
                + ". All runs must use the same data profile."
            )

    profile_parts = [
        f"{param}={value}"
        for param, value in first_profile.items()
        if value is not None
    ]

    data_profile = ",".join(profile_parts) if profile_parts else None

    logger.info("All runs validated successfully:")
    logger.info(f"  Model: {model}")
    unique_rate_configs = {str(value) for value in rate_configs}
    if len(unique_rate_configs) == 1:
        logger.info(f"  Rate: {rate_configs[0]}")
    else:
        logger.info(
            "  Rate: mixed configurations; comparison report will use each "
            "benchmark row's own load-axis value"
        )
    logger.info(f"  Data profile: {data_profile}")

    return model, data_profile
