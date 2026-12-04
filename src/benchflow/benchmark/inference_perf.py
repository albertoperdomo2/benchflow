from __future__ import annotations

import copy
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Callable

import yaml

from ..cluster import CommandError, require_command
from ..contracts.models import (
    InferencePerfBenchmarkSpec,
    ResolvedRunPlan,
    ValidationError,
)
from ..ui import detail, step
from .common import (
    BenchmarkRunFailed,
)

_ARTIFACT_ROOT = "benchmark"
_SUMMARY_FILENAME = "summary_lifecycle_metrics.json"


def is_inference_perf_artifact_paths(paths: set[str]) -> bool:
    """Recognize native Inference Perf lifecycle report artifacts."""
    return any(path.endswith(f"reports/{_SUMMARY_FILENAME}") for path in paths)


def _spec(plan: ResolvedRunPlan) -> InferencePerfBenchmarkSpec:
    if plan.benchmark.tool != "inference-perf":
        raise ValidationError("Inference Perf runner requires tool: inference-perf")
    return plan.benchmark.inference_perf


def _artifact_dir(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir.resolve()


def _runtime_environment() -> dict[str, str]:
    root = Path("/tmp/benchflow-inference-perf")
    home = root / "home"
    hf_home = root / "huggingface"
    xdg_cache = root / "xdg-cache"
    for path in (home, hf_home, xdg_cache):
        path.mkdir(parents=True, exist_ok=True)
    return {
        "HOME": str(home),
        "HF_HOME": str(hf_home),
        "XDG_CACHE_HOME": str(xdg_cache),
        "HF_HUB_CACHE": str(hf_home / "hub"),
        "TRANSFORMERS_CACHE": str(hf_home / "transformers"),
    }


def _mapping(value: Any, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValidationError(f"{field_name} must be a mapping")
    return copy.deepcopy(value)


def render_config(
    *, plan: ResolvedRunPlan, target: str, artifact_dir: Path
) -> dict[str, Any]:
    """Resolve a native Inference Perf config with BenchFlow-owned wiring."""
    config = copy.deepcopy(_spec(plan).config)
    model_name = plan.model.resolved_name()

    server = _mapping(config.get("server"), "benchmark.inference_perf.config.server")
    server.setdefault("type", "vllm")
    server["model_name"] = model_name
    server["base_url"] = target
    config["server"] = server

    tokenizer = _mapping(
        config.get("tokenizer"), "benchmark.inference_perf.config.tokenizer"
    )
    tokenizer.setdefault("pretrained_model_name_or_path", model_name)
    config["tokenizer"] = tokenizer

    storage = _mapping(config.get("storage"), "benchmark.inference_perf.config.storage")
    local_storage = _mapping(
        storage.get("local_storage"),
        "benchmark.inference_perf.config.storage.local_storage",
    )
    local_storage["path"] = str(artifact_dir / "reports")
    storage["local_storage"] = local_storage
    config["storage"] = storage
    return config


def _write_config(config: dict[str, Any], artifact_dir: Path) -> Path:
    path = artifact_dir / "inference-perf-config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _run_command(command: list[str], *, env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                command,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert process.stdout is not None
            for line in process.stdout:
                log_file.write(line)
                print(line, end="")
            exit_code = process.wait()
    except OSError as exc:
        raise CommandError(f"failed to execute {' '.join(command)}: {exc}") from exc
    if exit_code:
        raise CommandError(f"{' '.join(command)} exited with status {exit_code}")


def _load_summary(artifact_dir: Path) -> dict[str, Any] | None:
    path = artifact_dir / "reports" / _SUMMARY_FILENAME
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise BenchmarkRunFailed(f"Inference Perf summary is not a JSON object: {path}")
    return payload


def run_benchmark(
    *,
    plan: ResolvedRunPlan,
    target: str,
    output_dir: Path,
    on_load_generator_launch: Callable[[], None] | None = None,
    on_measurement_start: Callable[[], None] | None = None,
) -> None:
    require_command("inference-perf")
    artifact_dir = _artifact_dir(output_dir)
    benchmark_target = target or plan.deployment.target.base_url
    config = render_config(
        plan=plan, target=benchmark_target, artifact_dir=artifact_dir
    )
    config_path = _write_config(config, artifact_dir)
    log_path = artifact_dir / "logs" / "inference-perf.log"
    command = ["inference-perf", "--config_file", str(config_path)]
    environment = dict(os.environ)
    environment.update(_runtime_environment())
    environment.update(plan.benchmark.env)

    step(f"Preparing Inference Perf for {plan.model.resolved_name()}")
    detail(f"Target: {benchmark_target}")
    if on_load_generator_launch is not None:
        on_load_generator_launch()
    if on_measurement_start is not None:
        on_measurement_start()
    _run_command(command, env=environment, log_path=log_path)
    _load_summary(artifact_dir)
