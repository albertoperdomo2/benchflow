from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
from contextlib import nullcontext
import signal
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import requests

from ..benchmarks.readers import AIPERF_READER
from ..cluster import STDERR_FD, CommandError, require_command
from ..contracts.benchmark import (
    BenchmarkSource,
    EndpointBenchmark,
    NativeProcessWindow,
    benchmark_endpoint,
)
from ..contracts.models import AiperfBenchmarkSpec, ValidationError
from ..ui import detail, step
from .common import BenchmarkRunFailed, load_process_window
from .cli_args import render_cli_args


def _configure_aiperf_runtime() -> dict[str, str]:
    runtime_root = Path("/tmp/benchflow-aiperf")
    home_dir = runtime_root / "home"
    hf_home = runtime_root / "huggingface"
    xdg_cache_home = runtime_root / "xdg-cache"
    for path in (home_dir, hf_home, xdg_cache_home):
        path.mkdir(parents=True, exist_ok=True)
    return {
        "HOME": str(home_dir),
        "HF_HOME": str(hf_home),
        "XDG_CACHE_HOME": str(xdg_cache_home),
        "HF_HUB_CACHE": str(hf_home / "hub"),
        "TRANSFORMERS_CACHE": str(hf_home / "transformers"),
    }


def _aiperf_spec(plan: BenchmarkSource) -> AiperfBenchmarkSpec:
    if plan.benchmark.tool == "agentx":
        return plan.benchmark.agentx
    if plan.benchmark.tool != "aiperf":
        raise ValidationError(
            "AIPerf-compatible runner requires tool: aiperf or agentx"
        )
    return plan.benchmark.aiperf


def _dataset_cache_root() -> Path:
    root = Path("/tmp/benchflow-aiperf/datasets")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _dataset_filename(dataset_url: str, dataset_name: str) -> str:
    explicit = str(dataset_name or "").strip()
    if explicit:
        return explicit
    parsed = urlparse(dataset_url)
    name = Path(parsed.path).name
    return name or "dataset.jsonl"


def _download_dataset(*, dataset_url: str, dataset_name: str) -> Path:
    target_path = _dataset_cache_root() / _dataset_filename(dataset_url, dataset_name)
    if target_path.exists():
        detail(f"Using cached AIPerf dataset {target_path.name}")
        return target_path
    step(f"Downloading AIPerf dataset from {dataset_url}")
    with requests.get(dataset_url, stream=True, timeout=120) as response:
        response.raise_for_status()
        temp_path = target_path.with_suffix(target_path.suffix + ".download")
        with temp_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
        temp_path.replace(target_path)
    detail(f"Stored dataset at {target_path}")
    return target_path


def _cap_dataset_entries(dataset_path: Path, *, dataset_cap: int | None) -> Path:
    if dataset_cap is None:
        return dataset_path
    capped_path = dataset_path.with_name(
        f"{dataset_path.stem}-cap{dataset_cap}{dataset_path.suffix}"
    )
    if capped_path.exists():
        detail(f"Using cached trimmed AIPerf dataset {capped_path.name}")
        return capped_path
    step(f"Trimming AIPerf dataset to {dataset_cap} entries")
    written = 0
    with (
        dataset_path.open("r", encoding="utf-8") as src,
        capped_path.open("w", encoding="utf-8") as dst,
    ):
        for line in src:
            if not line.strip():
                continue
            dst.write(line)
            written += 1
            if written >= dataset_cap:
                break
    detail(f"Wrote capped dataset file with {written} entries")
    return capped_path


def _artifact_dir(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir.resolve()


def _run_subprocess(
    argv: list[str],
    *,
    env: dict[str, str],
    timeout: int | None = None,
    native_process: NativeProcessWindow | None = None,
) -> None:
    # Public dataset loaders currently cache downloads beneath a relative
    # .cache directory. Remote benchmark containers do not have a writable
    # default working directory, so give AIPerf a private writable workspace.
    # Keep it separate from the artifact directory to avoid uploading cached
    # dataset contents to MLflow.
    with tempfile.TemporaryDirectory(prefix="benchflow-aiperf-work-") as work_dir:
        if timeout is None and native_process is None:
            return_code = subprocess.run(
                argv,
                env=env,
                stdout=STDERR_FD,
                text=True,
                check=False,
                cwd=work_dir,
            ).returncode
        else:
            # AgentX starts worker processes. Stop the whole group when its
            # wall-clock budget expires or a local user interrupts the run.
            with subprocess.Popen(
                argv,
                env=env,
                stdout=STDERR_FD,
                text=True,
                cwd=work_dir,
                start_new_session=True,
            ) as process:
                try:
                    with (native_process or nullcontext)():
                        return_code = process.wait(timeout=timeout)
                except BaseException as exc:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=10)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        pass
                    finally:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
                    if not isinstance(exc, subprocess.TimeoutExpired):
                        raise
                    raise CommandError(
                        f"{argv[0]} exceeded max_seconds={timeout}"
                    ) from exc
    if return_code != 0:
        raise CommandError(f"{' '.join(argv)} exited with status {return_code}")


def _validate_agentx_summary(summary: dict[str, Any]) -> None:
    metadata = summary.get("metadata") or {}
    valid = metadata.get("submission_valid")
    reasons = metadata.get("submission_invalid_reasons") or []
    if valid is not True:
        raise BenchmarkRunFailed(
            "AgentX workload validation did not pass: "
            + (
                ", ".join(str(reason) for reason in reasons)
                or "metadata.submission_valid is not true"
            )
        )


def _build_command(
    *,
    plan: BenchmarkSource,
    target: str,
    artifact_dir: Path,
    dataset_path: Path,
    aiperf: AiperfBenchmarkSpec,
) -> list[str]:
    args = dict(aiperf.args)
    ui = str(args.pop("ui", "none"))
    target_path = (
        None if isinstance(plan, EndpointBenchmark) else plan.deployment.target.path
    )
    args.setdefault("endpoint_path", target_path or "/v1/chat/completions")
    args.setdefault("tokenizer", plan.model.name)
    command = [
        plan.benchmark.tool,
        "profile",
        "--model",
        plan.model.name,
        "--url",
        target,
        "--output-artifact-dir"
        if plan.benchmark.tool == "agentx"
        else "--artifact-dir",
        str(artifact_dir),
        "--ui",
        ui,
    ]
    if aiperf.dataset_url:
        command.extend(
            [
                "--input-file",
                str(dataset_path),
            ]
        )
    command.extend(
        render_cli_args(
            args,
            aliases={
                "endpoint_path": "endpoint",
                "dataset_type": "custom_dataset_type",
            },
        )
    )
    return command


def _write_command_artifact(artifact_dir: Path, command: list[str]) -> Path:
    command_path = artifact_dir / f"{command[0]}-command.txt"
    command_path.write_text(f"{shlex.join(command)}\n", encoding="utf-8")
    return command_path


def run_benchmark(
    *,
    plan: BenchmarkSource,
    target: str,
    output_dir: Path,
    on_load_generator_launch: Callable[[], None] | None = None,
    on_measurement_start: Callable[[], None] | None = None,
    native_process: NativeProcessWindow | None = None,
) -> None:
    tool = plan.benchmark.tool
    label = "AgentX" if tool == "agentx" else "AIPerf"
    require_command(tool)
    aiperf = _aiperf_spec(plan)
    benchmark_target = target or benchmark_endpoint(plan)
    artifact_dir = _artifact_dir(output_dir)
    benchmark_env = (
        {} if isinstance(plan, EndpointBenchmark) else _configure_aiperf_runtime()
    )
    benchmark_env.update(os.environ)
    benchmark_env.update(plan.benchmark.env)
    if output_dir is not None:
        benchmark_env["AIPERF_ARTIFACT_DIR"] = str(output_dir)
    dataset_path = Path("/tmp/benchflow-aiperf/public-dataset-placeholder.jsonl")
    public_dataset = str(aiperf.args.get("public_dataset", "") or "").strip()
    if aiperf.dataset_url:
        dataset_path = _cap_dataset_entries(
            _download_dataset(
                dataset_url=aiperf.dataset_url,
                dataset_name=aiperf.dataset_name,
            ),
            dataset_cap=aiperf.dataset_cap,
        )
    command = _build_command(
        plan=plan,
        target=benchmark_target,
        artifact_dir=artifact_dir,
        dataset_path=dataset_path,
        aiperf=aiperf,
    )
    _write_command_artifact(artifact_dir, command)

    step(f"Preparing {label} benchmark run for {plan.model.name}")
    detail(f"Target: {benchmark_target}")
    if public_dataset:
        detail(f"{label} public dataset: {public_dataset}")
    elif aiperf.dataset_url:
        detail(f"Dataset: {dataset_path}")
    else:
        detail("AIPerf dataset: synthetic")
    detail(f"Artifact directory: {artifact_dir}")
    window = load_process_window(on_load_generator_launch, native_process)
    if on_measurement_start is not None:
        on_measurement_start()
    _run_subprocess(
        command,
        env=benchmark_env,
        **({"native_process": window} if window else {}),
        **({"timeout": aiperf.max_seconds} if tool == "agentx" else {}),
    )
    paths = AIPERF_READER.files(artifact_dir)
    if not paths:
        raise BenchmarkRunFailed(f"{label} did not produce a summary in {artifact_dir}")
    summary = AIPERF_READER.read(paths[0])
    if tool == "agentx":
        _validate_agentx_summary(summary)
