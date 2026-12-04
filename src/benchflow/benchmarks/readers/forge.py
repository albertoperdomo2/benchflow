"""Read local Forge artifact trees for workload-aware OpenShift AI comparisons."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import yaml

from ...contracts import ValidationError
from .guidellm import GuideLLMReader


logger = logging.getLogger(__name__)

_COMPARISON_VERSION_TAG = "benchflow_tag"


def _load_yaml(path: str) -> dict[str, Any]:
    with Path(path).open() as stream:
        payload = yaml.safe_load(stream)
    return payload if isinstance(payload, dict) else {}


def _deployment_values(
    config: dict[str, Any], deployment_profile: str
) -> dict[str, Any]:
    deployments = config.get("deployments")
    if not isinstance(deployments, dict):
        return {}
    defaults = deployments.get("defaults")
    profiles = deployments.get("profiles")
    profile = profiles.get(deployment_profile) if isinstance(profiles, dict) else None
    values: dict[str, Any] = {}
    if isinstance(defaults, dict):
        values.update(defaults)
    if isinstance(profile, dict):
        values.update(profile)
    return values


def _workload_data_profile(config: dict[str, Any], workload: str) -> dict[str, Any]:
    """Return the static GuideLLM data-profile settings for a Forge workload."""
    workloads = config.get("workloads")
    benchmarks = workloads.get("benchmarks") if isinstance(workloads, dict) else None
    benchmark = benchmarks.get(workload) if isinstance(benchmarks, dict) else None
    args = benchmark.get("args") if isinstance(benchmark, dict) else None
    data = args.get("data") if isinstance(args, dict) else None

    if isinstance(data, dict):
        return {str(key): value for key, value in data.items() if value is not None}
    if not isinstance(data, str):
        return {}

    profile: dict[str, Any] = {}
    for item in data.split(","):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key:
            profile[key] = value
    return profile


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _compose_version(
    params: dict[str, Any], tags: dict[str, Any], model: str, deployment_profile: str
) -> str:
    base_version = str(
        params.get("version")
        or tags.get("version")
        or params.get("image_tag")
        or model
        or "unknown"
    ).strip()
    suffixes = [
        deployment_profile.strip(),
        str(tags.get(_COMPARISON_VERSION_TAG) or "").strip(),
    ]
    return "-".join([base_version, *(suffix for suffix in suffixes if suffix)])


def _validate_forge_runs(
    runs_data: list[dict[str, Any]], forge_workload: str | None
) -> list[dict[str, Any]]:
    if not runs_data:
        scope = f" matching Forge workload {forge_workload}" if forge_workload else ""
        raise ValidationError(f"No Forge tests found{scope}")
    workloads = {str(run_data["tags"]["forge_workload"]) for run_data in runs_data}
    if len(workloads) > 1:
        raise ValidationError(
            "Forge comparison reports require --forge-workload when a run contains "
            f"multiple workloads; available: {', '.join(sorted(workloads))}"
        )
    models = {str(run_data["params"]["model"]) for run_data in runs_data}
    if len(models) != 1:
        raise ValidationError(
            "Forge comparison reports require one model per report; "
            f"found: {', '.join(sorted(models))}"
        )
    return runs_data


def _local_test_directories(run_root: Path) -> list[Path]:
    for root in (
        run_root / "01__test",
        run_root / "artifacts/01__test",
        run_root / "benchmark/01__test",
        run_root / "benchmark/artifacts/01__test",
    ):
        if not root.is_dir():
            continue
        test_directories = sorted(
            path
            for path in root.iterdir()
            if path.is_dir() and re.fullmatch(r"\d+__llmd__.+", path.name)
        )
        if test_directories:
            return test_directories
    return []


def _local_run_roots(local_runs_dirs: list[Path]) -> list[Path]:
    run_roots: list[Path] = []
    for source_dir in local_runs_dirs:
        source_dir = source_dir.resolve()
        if not source_dir.is_dir():
            raise ValidationError(
                f"local Forge runs directory does not exist: {source_dir}"
            )
        if _local_test_directories(source_dir):
            run_roots.append(source_dir)
            continue
        children = sorted(path for path in source_dir.iterdir() if path.is_dir())
        discovered = [path for path in children if _local_test_directories(path)]
        if not discovered:
            raise ValidationError(
                f"local Forge runs directory {source_dir} does not contain run "
                "artifact directories with 01__test"
            )
        run_roots.extend(discovered)
    return run_roots


def _local_file(test_root: Path, candidates: tuple[str, ...], label: str) -> Path:
    for relative_path in candidates:
        path = test_root / relative_path
        if path.is_file():
            return path
    rendered = ", ".join(candidates)
    raise ValidationError(
        f"local Forge test {test_root.name} does not contain {label}; expected one of "
        f"{rendered}"
    )


def _local_accelerator(test_root: Path) -> str:
    candidates = sorted(
        path
        for path in test_root.rglob("namespace.pods.status*")
        if "__capture_llmisvc_state" in str(path)
    )
    if len(candidates) != 1:
        raise ValidationError(
            f"local Forge test {test_root.name} must contain exactly one captured "
            f"namespace.pods.status file; found {len(candidates)}"
        )
    pod_status = candidates[0].read_text(encoding="utf-8")
    accelerator_matches = re.findall(
        r"(?:^|-)gpu-(h\d+|a\d+(?:-\d+gb)?|mi\d+[a-z0-9]*|l\d+|b\d+)(?:-|\s|$)",
        pod_status,
        flags=re.IGNORECASE,
    )
    accelerators = {match.upper() for match in accelerator_matches}
    if len(accelerators) != 1:
        rendered = ", ".join(sorted(accelerators)) or "none"
        raise ValidationError(
            f"local Forge deployment node assignments for {test_root.name} must "
            f"identify exactly one GPU SKU; found {rendered}"
        )
    return accelerators.pop()


def _local_benchmark_paths(test_root: Path) -> list[Path]:
    index_paths = sorted(
        path
        for path in test_root.rglob("index.json")
        if "__run_guidellm_benchmark" in str(path) and path.parent.name == "results"
    )
    if len(index_paths) == 1:
        try:
            index_data = json.loads(index_paths[0].read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValidationError(
                f"invalid local Forge benchmark index {index_paths[0]}: {exc}"
            ) from exc
        result_paths = []
        for entry in index_data.get("runs", []):
            if not isinstance(entry, dict):
                continue
            local_path = str(entry.get("local_path") or "").strip()
            if local_path:
                result = (
                    index_paths[0].parent
                    / local_path.removeprefix("artifacts/results/")
                ).resolve()
                if not result.is_relative_to(test_root.resolve()):
                    raise ValidationError(
                        f"Forge benchmark index names a file outside its test: {local_path}"
                    )
                result_paths.append(result)
        return result_paths
    if len(index_paths) > 1:
        raise ValidationError(
            f"local Forge test {test_root.name} must contain exactly one GuideLLM "
            f"benchmark index; found {len(index_paths)}"
        )
    return sorted(
        path
        for path in test_root.rglob("benchmarks*.json")
        if "__run_guidellm_benchmark" in str(path)
    )


def fetch_local_runs(
    local_runs_dirs: list[Path],
    *,
    forge_workload: str | None = None,
    cache: Path,
) -> list[dict[str, Any]]:
    """Expand downloaded Forge MLflow artifact trees into report inputs.

    A local run directory is named after its base version because MLflow run
    parameters are not part of the artifact tree. Its child test directories
    retain the Forge deployment-profile suffix when composing report versions.
    """
    runs_data: list[dict[str, Any]] = []
    for run_root in _local_run_roots(local_runs_dirs):
        base_version = run_root.name
        test_roots = _local_test_directories(run_root)
        logger.info(
            "Expanding local Forge artifacts %s into %d test result(s)",
            run_root,
            len(test_roots),
        )
        for test_root in test_roots:
            labels_data = _load_yaml(
                str(
                    _local_file(
                        test_root,
                        ("__test_labels__.yaml", "000__llmd_test/__test_labels__.yaml"),
                        "test labels",
                    )
                )
            )
            labels = labels_data.get("labels")
            labels = labels if isinstance(labels, dict) else {}
            workload = str(labels.get("guidellm_loadshape") or "").strip()
            if forge_workload and workload != forge_workload:
                continue
            deployment_profile = str(labels.get("deployment_profile") or "").strip()
            config = _load_yaml(
                str(
                    _local_file(
                        test_root,
                        ("config.yaml", "000__llmd_test/config.yaml"),
                        "test configuration",
                    )
                )
            )
            workload_data_profile = _workload_data_profile(config, workload)
            prompt_tokens = _as_int(workload_data_profile.get("prompt_tokens"))
            output_tokens = _as_int(workload_data_profile.get("output_tokens"))
            if prompt_tokens is None or output_tokens is None:
                raise ValidationError(
                    f"Forge workload {workload} in local test {test_root.name} does "
                    "not define prompt_tokens and output_tokens"
                )
            deployment_values = _deployment_values(config, deployment_profile)
            result_paths = _local_benchmark_paths(test_root)
            if not result_paths:
                logger.warning(
                    "Skipping local Forge test %s because it has no GuideLLM results",
                    test_root.name,
                )
                continue
            benchmarks: list[dict[str, Any]] = []
            for result_path in result_paths:
                try:
                    payload = json.loads(result_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValidationError(
                        f"invalid local Forge benchmark result {result_path}: {exc}"
                    ) from exc
                result_benchmarks = payload.get("benchmarks")
                if isinstance(result_benchmarks, list):
                    benchmarks.extend(result_benchmarks)
            if not benchmarks:
                logger.warning(
                    "Skipping local Forge test %s because its GuideLLM results "
                    "contain no benchmark data",
                    test_root.name,
                )
                continue
            source_hash = hashlib.sha256(
                str(run_root.resolve()).encode("utf-8")
            ).hexdigest()[:12]
            cache_dir = cache / source_hash / test_root.name
            cache_dir.mkdir(parents=True, exist_ok=True)
            combined_path = cache_dir / "combined_benchmarks.json"
            combined_path.write_text(
                json.dumps({"benchmarks": benchmarks}), encoding="utf-8"
            )
            model = str(labels.get("model_name") or "unknown")
            runs_data.append(
                {
                    "run_id": f"local:{base_version}:{test_root.name}",
                    "params": {
                        "model": model,
                        "accelerator": _local_accelerator(test_root),
                        "tp": str(
                            _as_int(deployment_values.get("tensor_parallelism")) or 1
                        ),
                        "replicas": str(
                            _as_int(deployment_values.get("replicas")) or 1
                        ),
                        **workload_data_profile,
                    },
                    "tags": {
                        "deployment_profile": deployment_profile,
                        "forge_test_id": test_root.name,
                        "forge_workload": workload,
                    },
                    "artifact_uri": run_root.as_uri(),
                    "composed_version": _compose_version(
                        {"version": base_version}, {}, model, deployment_profile
                    ),
                    "artifact_path": str(combined_path),
                    "workload_data_profile": workload_data_profile,
                }
            )
    return runs_data


class ForgeResultReader(GuideLLMReader):
    """Read each archived test's GuideLLM data without mixing deployment arms."""

    def files(
        self, source: Path, *, allow_custom_name: bool = False
    ) -> tuple[Path, ...]:
        return tuple(
            path
            for test in _local_test_directories(source)
            for path in _local_benchmark_paths(test)
            if path.is_file()
        )

    def bundle_name(self, path: Path) -> str:
        return path.name

    def samples(self, path: Path, timestamp: int):
        from .base import MetricSample

        test = next(
            (p.name for p in path.parents if re.fullmatch(r"\d+__llmd__.+", p.name)),
            None,
        )
        if test is None:
            raise ValidationError(f"Missing Forge test identity for {path}")
        for sample in super().samples(path, timestamp):
            yield MetricSample(
                f"forge/{test}/{sample.key}",
                sample.value,
                sample.step,
                sample.timestamp,
            )
