"""Describe an expanded experiment by what its runs share and what varies."""

from __future__ import annotations

from typing import Any

from .benchmark import runtime
from .contracts import ResolvedRunPlan
from .gpu_resources import deployment_gpus
from .matrix import runs_in_parallel

_AIPERF_LOAD = (
    "scenario",
    "concurrency",
    "request_rate",
    "request_count",
    "benchmark_duration",
    "public_dataset",
    "dataset_type",
    "synthetic_input_tokens_mean",
    "output_tokens_mean",
)


def _load(plan: ResolvedRunPlan) -> dict[str, Any]:
    """Return the offered load in the benchmark tool's own terms."""
    benchmark = plan.benchmark
    if benchmark.tool == "guidellm":
        if replay := benchmark.guidellm.replay:
            return {
                "kind": "replay",
                "rate": replay.rate,
                "duration_seconds": replay.duration_seconds,
            }
        args = benchmark.guidellm.args
        load = {"kind": runtime.guidellm_profile_mapping(args).get("kind")}
        if field := runtime.guidellm_load_field(args):
            load[field] = runtime.guidellm_load_values(args)
        load["data"] = args.get("data")
        load["constraints"] = runtime.guidellm_constraints(args)
        return {key: value for key, value in load.items() if value}
    if benchmark.tool == "inference-perf":
        load = benchmark.inference_perf.config.get("load") or {}
        return {
            "kind": load.get("type"),
            "rate": [stage.get("rate") for stage in load.get("stages") or []],
        }
    args = getattr(benchmark, benchmark.tool).args
    return {key: args[key] for key in _AIPERF_LOAD if key in args}


def _fields(plan: ResolvedRunPlan) -> dict[str, Any]:
    deployment = plan.deployment
    record: dict[str, Any] = {
        "model": plan.model.name,
        "deployment_profile": plan.profiles.deployment,
        "benchmark_profile": plan.profiles.benchmark,
        "metrics_profile": plan.profiles.metrics,
        "stages": [
            name
            for name in ("download", "deploy", "benchmark", "collect", "cleanup")
            if getattr(plan.stages, name)
        ],
        "target": plan.target_cluster.name or plan.target_cluster.kubeconfig_secret,
        "execution_namespace": plan.execution.namespace,
        "workload_namespace": deployment.namespace,
        "timeout": plan.execution.timeout,
    }
    if plan.stages.benchmark:
        record.update(tool=plan.benchmark.tool, load=_load(plan))
    if plan.stages.deploy:
        record.update(
            platform=deployment.platform,
            runtime_image=deployment.runtime.image,
            scheduler_image=deployment.scheduler_image,
            repo_ref=deployment.repo_ref,
            replicas=deployment.runtime.replicas,
            tensor_parallelism=deployment.runtime.tensor_parallelism,
            vllm_args=deployment.runtime.vllm_args,
            gpus=deployment_gpus(deployment),
        )
    return record


def summarize_plans(plans: list[ResolvedRunPlan]) -> dict[str, Any]:
    """Return common settings once and list only the differences for each run."""
    records = [_fields(plan) for plan in plans]
    keys = dict.fromkeys(key for record in records for key in record)
    shared = {
        key: records[0].get(key)
        for key in keys
        if all(record.get(key) == records[0].get(key) for record in records)
    }
    if len(plans) > 1:
        shared["matrix_order"] = (
            "parallel, as capacity allows"
            if runs_in_parallel(plans)
            else "one at a time"
        )
    summary: dict[str, Any] = {
        "name": plans[0].metadata.name,
        "runs": len(plans),
        "shared": {k: v for k, v in shared.items() if v not in (None, "", {}, [])},
    }
    if len(plans) > 1:
        summary["matrix"] = [
            {
                "index": index,
                **{key: record.get(key) for key in keys if key not in shared},
            }
            for index, record in enumerate(records, 1)
        ]
    return summary
