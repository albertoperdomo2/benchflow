from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from ..contracts.benchmark import (
    BenchmarkSource,
    EndpointBenchmark,
    NativeProcessWindow,
)
from . import runtime as runtime_module
from .common import load_process_window


def _configure_benchmark_runtime() -> dict[str, str]:
    runtime_root = Path("/tmp/benchflow-guidellm")
    home_dir = runtime_root / "home"
    hf_home = runtime_root / "huggingface"
    xdg_cache_home = runtime_root / "xdg-cache"
    docker_config = runtime_root / "docker"

    for path in (home_dir, hf_home, xdg_cache_home, docker_config):
        path.mkdir(parents=True, exist_ok=True)

    return {
        "HOME": str(home_dir),
        "DOCKER_CONFIG": str(docker_config),
        "HF_HOME": str(hf_home),
        "XDG_CACHE_HOME": str(xdg_cache_home),
        "HF_HUB_CACHE": str(hf_home / "hub"),
        "HF_XET_CACHE": str(hf_home / "xet"),
        "TRANSFORMERS_CACHE": str(hf_home / "transformers"),
    }


def run_benchmark(
    *,
    plan: BenchmarkSource,
    target: str,
    output_dir: Path,
    on_load_generator_launch: Callable[[], None] | None = None,
    on_measurement_start: Callable[[], None] | None = None,
    native_process: NativeProcessWindow | None = None,
) -> None:
    spec = plan.benchmark.guidellm
    before_warmup = None
    if spec.replay is not None and not isinstance(plan, EndpointBenchmark):
        from .gpu_preflight import run_fixed_gpu_preflight

        def before_warmup():
            run_fixed_gpu_preflight(plan, output_dir / "replay" / "gpu-preflight.json")

    environment = dict(os.environ)
    if not isinstance(plan, EndpointBenchmark):
        environment.update(_configure_benchmark_runtime())
    environment.update(plan.benchmark.env)
    environment["GUIDELLM_OUTPUT_DIR"] = str(output_dir)
    window = load_process_window(on_load_generator_launch, native_process)
    runtime_module.run_guidellm(
        target=target,
        model=plan.model.name,
        benchmark_args=spec.args,
        pre_warmup=spec.pre_warmup,
        replay=spec.replay,
        output_dir=str(output_dir),
        before_replay_warmup=before_warmup,
        on_measurement_start=on_measurement_start,
        **({"native_process": window} if window else {}),
        environment=environment,
    )
