"""Preserve the workload and topology used for historical benchmark comparisons."""

from __future__ import annotations

import json
from pathlib import Path

from ..contracts.benchmark import BenchmarkSource, EndpointBenchmark
from ..contracts.endpoint import plan_targets_external


def _scalar(value) -> str:
    return (
        json.dumps(value, separators=(",", ":"))
        if isinstance(value, (dict, list))
        else str(value)
    )


def benchmark_parameters(plan: BenchmarkSource, endpoint: str) -> dict[str, str]:
    from ..benchmark import runtime

    spec = plan.benchmark
    params = {"target": endpoint}
    if not isinstance(plan, EndpointBenchmark) and not plan_targets_external(plan):
        params.update(
            pp=plan.deployment.runtime.pipeline_parallelism,
            runtime_args=" ".join(plan.deployment.runtime.vllm_args),
        )
    if spec.tool == "guidellm":
        args = spec.guidellm.args
        profile = runtime.guidellm_profile_mapping(args)
        backend = runtime.guidellm_backend_mapping(args)
        loads = runtime.guidellm_load_values(args)
        params.update(
            profile=profile,
            profile_kind=profile.get("kind"),
            backend=backend,
            backend_type=backend.get("kind"),
            load_field=runtime.guidellm_load_field(args),
            multiturn_mode=runtime._multiturn_mode_enabled(args),
        )
        if loads:
            params["rates"] = params["load_values"] = ",".join(map(str, loads))
        params.update(
            {k: v for k, v in args.items() if k not in {"profile", "backend", "data"}}
        )
        params.update(runtime.guidellm_data_mapping(args))
        warmup = spec.guidellm.pre_warmup
        if warmup.enabled:
            params.update(
                {f"pre_warmup_{key}": val for key, val in warmup.args.items()}
            )
        replay = spec.guidellm.replay
        if replay:
            for name in (
                "rate",
                "duration_seconds",
                "tokenizer_revision",
                "max_start_lag_seconds",
            ):
                params[f"replay_{name}"] = getattr(replay, name)
    elif spec.tool in {"aiperf", "agentx"}:
        settings = getattr(spec, spec.tool)
        if settings.dataset_url:
            params.update(
                dataset_url=settings.dataset_url, dataset_cap=settings.dataset_cap
            )
        elif not settings.args.get("public_dataset"):
            params["dataset_type"] = "synthetic"
        params.update(backend_type="openai_http", max_seconds=settings.max_seconds)
        params.update(settings.args)
    elif spec.tool == "inference-perf":
        config = spec.inference_perf.config
        params.update(
            backend_type=(config.get("server") or {}).get("type"),
            inference_perf_data_type=(config.get("data") or {}).get("type"),
            inference_perf_load_type=(config.get("load") or {}).get("type"),
        )
    return {key: _scalar(value) for key, value in params.items() if value is not None}


def benchmark_tags(plan: BenchmarkSource, root: Path) -> dict[str, str]:
    tags = {}
    if plan.benchmark.tool == "agentx":
        path = root / "benchmark" / "profile_export_aiperf.json"
        if path.is_file():
            try:
                meta = json.loads(path.read_text()).get("metadata") or {}
                valid = meta.get("submission_valid")
                tags["agentx.submission_valid"] = (
                    str(valid).lower() if isinstance(valid, bool) else "unknown"
                )
                tags["agentx.submission_invalid_reasons"] = json.dumps(
                    meta.get("submission_invalid_reasons") or []
                )
            except (ValueError, AttributeError):
                pass
    return tags
