from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path, PurePosixPath

from ..benchmarks.readers import AIPERF_READER, GUIDELLM_READER, INFERENCE_PERF_READER
from ..contracts import BundleManifest, ValidationError
from ..json_io import read_object, write_object


EVIDENCE_ROOTS = frozenset(
    {
        "metadata.json",
        "metadata",
        "deployment-ref.json",
        "metrics",
        "traces",
        "logs",
        "manifests",
        "rendered-manifests",
        "platform-state",
        "profiling",
        "runtime-artifacts",
        "reports",
        "benchmark",
        "results",
        "01__test",
        "artifacts",
    }
)


def _positive_int(value: object, key: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 1:
        raise ValidationError(f"{key} must be a positive integer")
    return value


def _strings(data: dict, key: str) -> dict[str, str]:
    mapping = data.get(key, {})
    if not isinstance(mapping, dict) or any(
        not isinstance(value, (str, int, float, bool)) for value in mapping.values()
    ):
        raise ValidationError(f"{key} must be an object with scalar values")
    return {name: str(value) for name, value in mapping.items()}


def _manifest(root: Path, data: dict) -> BundleManifest:
    version = data.get("schema_version")
    if type(version) is not int or version != 1:
        raise ValidationError(
            f"Unsupported bundle schema_version {version!r} in {root}"
        )
    for key in ("producer", "tool"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValidationError(f"bundle.json requires a nonempty {key}")
    evidence = data.get("evidence")
    if not isinstance(evidence, dict):
        raise ValidationError("bundle.json requires an evidence mapping")
    for name, relative in evidence.items():
        if not name or not isinstance(relative, str):
            raise ValidationError(f"Invalid evidence entry {name!r}")
        path = PurePosixPath(relative)
        if (
            not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or "\x00" in relative
            or "\\" in relative
            or path.parts[0] in {"bundle.json", "publish.json"}
        ):
            raise ValidationError(f"Invalid relative evidence path {relative!r}")
        source = root / path
        if not source.resolve().is_relative_to(root) or not source.exists():
            raise ValidationError(
                f"Missing evidence or path outside the bundle: {relative}"
            )
    optional = {}
    for key in ("model", "version_label", "accelerator", "outcome", "error_summary"):
        value = data.get(key)
        if value is not None and not isinstance(value, str):
            raise ValidationError(f"{key} must be a string")
        optional[key] = value
    return BundleManifest(
        producer=data["producer"],
        tool=data["tool"],
        evidence=dict(evidence),
        **optional,
        **{k: _positive_int(data.get(k), k) for k in ("gpu_count", "replicas", "tp")},
        **{
            k: _strings(data, k)
            for k in ("measurement_window", "grafana", "params", "tags", "steps")
        },
    )


def _section(data: dict, key: str) -> dict:
    value = data.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValidationError(f"Expected {key} to be an object in the saved run plan")
    return value


def _bundle_file(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.resolve().is_relative_to(root) or (
        path.is_symlink() and not path.is_file()
    ):
        raise ValidationError(f"Invalid file in bundle: {relative}")
    return path


def inspect_bundle(
    root: Path, *, tool: str | None = None, fallback_tool: str | None = None
) -> BundleManifest:
    """Describe the pre-manifest BenchFlow layout without writing into it."""
    root = root.resolve()
    if not root.is_dir():
        raise ValidationError(f"Bundle directory does not exist: {root}")
    metadata_file = _bundle_file(root, "metadata.json")
    metadata = read_object(metadata_file) if metadata_file.is_file() else {}
    plan_file = _bundle_file(root, "metadata/run-plan.json")
    plan = read_object(plan_file) if plan_file.is_file() else {}
    benchmark = _section(plan, "benchmark")
    tracking = _section(plan, "mlflow")
    deployment = _section(plan, "deployment")
    profiles = _section(plan, "profiles")
    runtime = _section(deployment, "runtime")
    tool = tool or benchmark.get("tool") or metadata.get("benchmark_tool")
    evidence = {
        child.name: child.name
        for child in sorted(root.iterdir())
        if child.name in EVIDENCE_ROOTS
    }
    for location in (root / "benchmark", root / "results", root):
        if not location.is_dir():
            continue
        aiperf = AIPERF_READER.files(location)
        guide = GUIDELLM_READER.files(location)
        inference = INFERENCE_PERF_READER.files(location)
        if aiperf or guide or inference:
            tool = tool or (
                "aiperf" if aiperf else "guidellm" if guide else "inference-perf"
            )
            if location == root and len(guide) > 1:
                raise ValidationError(
                    "Import split GuideLLM files with bflow bundle init"
                )
            evidence["benchmark"] = (
                location.name
                if location != root
                else (aiperf or guide or inference)[0].relative_to(root).as_posix()
            )
            break
    if tool is None:
        if "01__test" in evidence or (root / "artifacts" / "01__test").is_dir():
            tool = "forge"
        elif any(root.glob("**/reports/summary_lifecycle_metrics.json")):
            tool = "inference-perf"
        elif (root / "metrics" / "metrics_summary.json").is_file():
            tool = "unknown"
        elif fallback_tool and any(root.iterdir()):
            tool = fallback_tool
        else:
            raise ValidationError(f"Cannot determine the benchmark tool for {root}")
    model = metadata.get("model_name") or _section(plan, "model").get("name")
    if isinstance(model, list):
        model = model[0] if len(model) == 1 else None
    topology = {}
    for key, fallback in (
        ("replicas", runtime.get("replicas")),
        ("tp", runtime.get("tensor_parallelism")),
        ("gpu_count", None),
    ):
        value = metadata.get(key, fallback)
        if (
            isinstance(value, str)
            and value.strip().isascii()
            and value.strip().isdigit()
        ):
            value = int(value.strip())
        if type(value) is int and value > 0:
            topology[key] = value
    tags = _strings(tracking, "tags")
    for key in ("deployment", "benchmark", "metrics"):
        if profiles.get(key):
            tags.setdefault(f"{key}_profile", profiles[key])
    platform = metadata.get("platform") or deployment.get("platform")
    mode = metadata.get("mode") or deployment.get("mode")
    if platform and mode:
        tags.setdefault("deployment_type", f"{platform}-{mode}")
    archive_path = _bundle_file(root, "metrics/archive_index.json")
    archive = read_object(archive_path) if archive_path.is_file() else {}
    window = {
        k: archive[f"benchmark_{k}_time"]
        for k in ("start", "end")
        if archive.get(f"benchmark_{k}_time")
    }
    return _manifest(
        root,
        {
            "schema_version": 1,
            "producer": "benchflow",
            "tool": tool,
            "evidence": evidence,
            "model": model,
            "version_label": metadata.get("version") or tracking.get("version"),
            "accelerator": metadata.get("accelerator"),
            **topology,
            "tags": tags,
            "measurement_window": window,
            "grafana": metadata.get("grafana") or {},
            "params": {
                k: metadata[k]
                for k in (
                    "namespace",
                    "release",
                    "runtime_args",
                    "vllm_version",
                    "guidellm_version",
                )
                if metadata.get(k)
            },
        },
    )


def load_bundle(root: Path) -> BundleManifest:
    root = root.resolve()
    manifest = _bundle_file(root, "bundle.json")
    return (
        _manifest(root, read_object(manifest))
        if manifest.exists()
        else inspect_bundle(root)
    )


@contextmanager
def locked_bundle(root: Path):
    """Serialize bundle updates across tasks, retries and publication."""
    descriptor = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def write_manifest(root: Path, manifest: BundleManifest) -> None:
    root = root.resolve()
    data = manifest.to_dict()
    _manifest(root, data)
    write_object(root / "bundle.json", data)


def record_report(root: Path, output: Path) -> Path:
    """Include the conventional reports directory when the bundle owns the output."""
    root = root.resolve()
    if (root / "bundle.json").is_file() and output.resolve().is_relative_to(
        root / "reports"
    ):
        with locked_bundle(root):
            manifest = load_bundle(root)
            if "reports" not in manifest.evidence:
                write_manifest(
                    root,
                    replace(
                        manifest, evidence={**manifest.evidence, "reports": "reports"}
                    ),
                )
    return output
