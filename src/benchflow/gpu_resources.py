"""Validate the physical GPU reservation independently of model parallelism."""

from __future__ import annotations

import re

from .contracts.models import ResolvedDeployment, RuntimeSpec, ValidationError
from .runtime_images import is_inference_sim_image

NVIDIA_GPU_RESOURCE = "nvidia.com/gpu"


def deployment_gpus(deployment: ResolvedDeployment) -> int:
    """Physical GPU capacity reserved for the complete serving deployment."""
    if is_inference_sim_image(deployment.runtime.image):
        return 0
    replicas = max(1, int(deployment.runtime.replicas or 1))
    return replicas * gpu_count_per_pod(deployment)


def reported_gpu_count(recorded: object, tp: object, replicas: object) -> int | None:
    """Preserve an explicit physical count, using TP × replicas only for older results."""

    def count(value: object, minimum: int) -> int | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return int(number) if number.is_integer() and number >= minimum else None

    physical = count(recorded, 0)
    if physical is not None:
        return physical
    tensor_parallelism = count(tp, 1)
    copies = count(replicas, 1)
    return tensor_parallelism * copies if tensor_parallelism and copies else None


def gpu_count_per_replica(
    runtime: RuntimeSpec, *, model_gpus_per_pod: int | None = None
) -> int:
    minimum = (
        runtime.tensor_parallelism * runtime.pipeline_parallelism
        if model_gpus_per_pod is None
        else model_gpus_per_pod
    )
    if runtime.tensor_parallelism < 1 or runtime.pipeline_parallelism < 1:
        raise ValidationError(
            "runtime tensor and pipeline parallelism must be positive"
        )
    request = runtime.resources.requests.get(NVIDIA_GPU_RESOURCE)
    limit = runtime.resources.limits.get(NVIDIA_GPU_RESOURCE)
    if request is None and limit is None:
        return minimum
    request = request if request is not None else limit
    limit = limit if limit is not None else request
    if not all(re.fullmatch(r"[1-9][0-9]*", str(value)) for value in (request, limit)):
        raise ValidationError(
            "nvidia.com/gpu requests and limits must be positive integers"
        )
    if int(request) != int(limit):
        raise ValidationError("nvidia.com/gpu requests and limits must match")
    count = int(request)
    if count < minimum:
        raise ValidationError(
            f"nvidia.com/gpu reservation {count} is smaller than model parallelism "
            f"({minimum} GPUs per pod)"
        )
    if NVIDIA_GPU_RESOURCE in (
        *runtime.resources.remove_requests,
        *runtime.resources.remove_limits,
    ):
        raise ValidationError("nvidia.com/gpu cannot be both reserved and removed")
    return count


def gpu_count_per_pod(deployment: ResolvedDeployment) -> int:
    """Account for global TP/PP/DP distributed across ranked runtime pods."""
    runtime = deployment.runtime
    distributed = deployment.options.get("distributed") or {}
    if not (
        deployment.platform == "vllm"
        and deployment.mode == "raw-vllm"
        and distributed.get("enabled") is True
    ):
        return gpu_count_per_replica(runtime)

    dp = 1
    for index, arg in enumerate(runtime.vllm_args):
        if arg.startswith("--data-parallel-size="):
            value = arg.split("=", 1)[1]
        elif arg == "--data-parallel-size":
            value = (
                runtime.vllm_args[index + 1]
                if index + 1 < len(runtime.vllm_args)
                else ""
            )
        else:
            continue
        try:
            dp = int(value)
        except ValueError as exc:
            raise ValidationError(
                "distributed data parallelism must be a positive integer"
            ) from exc
    if dp < 1 or runtime.replicas < 2:
        raise ValidationError(
            "distributed raw-vllm requires positive DP and at least two nodes"
        )
    world_size = runtime.tensor_parallelism * runtime.pipeline_parallelism * dp
    if world_size < runtime.replicas or world_size % runtime.replicas:
        raise ValidationError(
            "distributed model GPU count must divide evenly across runtime pods"
        )
    return gpu_count_per_replica(
        runtime, model_gpus_per_pod=world_size // runtime.replicas
    )
