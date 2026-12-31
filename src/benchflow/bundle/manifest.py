from __future__ import annotations

import fcntl
import logging
import os
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path, PurePosixPath
from uuid import UUID

from ..runtime_images import is_inference_sim_image
from ..benchmarks.registry import TOOLS
from ..contracts import BundleManifest, ValidationError
from ..contracts.endpoint import (
    TARGET_SOURCE_TAG,
    external_target,
    redirected_target,
    same_endpoint,
)
from ..gpu_resources import deployment_gpus
from ..json_io import read_object, write_object
from .profiling import profiling_tags, py_spy_directory


EVIDENCE_ROOTS = frozenset(
    {
        "metadata.json",
        "metadata",
        "collection",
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


def _hardware_count(value: object, key: str) -> int | None:
    if value is None:
        return None
    minimum = 0 if key == "gpu_count" else 1
    if type(value) is not int or value < minimum:
        qualifier = "nonnegative" if minimum == 0 else "positive"
        raise ValidationError(f"{key} must be a {qualifier} integer")
    return value


def _strings(data: dict, key: str) -> dict[str, str]:
    mapping = data.get(key, {})
    if not isinstance(mapping, dict) or any(
        not isinstance(value, (str, int, float, bool)) for value in mapping.values()
    ):
        raise ValidationError(f"{key} must be an object with scalar values")
    return {name: str(value) for name, value in mapping.items()}


def _archived_object(root: Path, name: str) -> dict:
    path = _bundle_file(root, name)
    if path.is_file():
        try:
            return read_object(path)
        except ValidationError:
            # Best-effort hardware recovery also serves interrupted bundles.
            return {}
    return {}


def _recorded_count(count: object, minimum: int) -> int | None:
    if isinstance(count, str) and count.strip().isascii() and count.strip().isdigit():
        count = int(count)
    return count if type(count) is int and count >= minimum else None


def _archived_allocation(plan: dict, deployment: dict) -> int | None:
    """Only sealed, complete deployments establish a reservation before artifact collection."""
    runtime = _section(deployment, "runtime")
    if plan.get("kind") != "RunPlan" or not {
        "replicas",
        "tensor_parallelism",
        "pipeline_parallelism",
        "resources",
    }.issubset(runtime):
        return None
    from ..loaders import load_resolved_deployment

    try:
        serving = load_resolved_deployment(
            deployment,
            model_name=_section(plan, "model").get("name", ""),
            coordination_namespace=_section(plan, "target_cluster").get(
                "coordination_namespace", ""
            ),
        )
        return deployment_gpus(serving)
    except (ValueError, TypeError, AttributeError):
        # Older archives can omit fields required by a current deployment.
        return None


def evidence_path(root: Path, name: str, relative: object) -> Path:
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
    return source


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
        evidence_path(root, name, relative)
    optional = {}
    for key in ("model", "version_label", "accelerator", "outcome", "error_summary"):
        value = data.get(key)
        if value is not None and not isinstance(value, str):
            raise ValidationError(f"{key} must be a string")
        optional[key] = value
    lifecycle = data.get("mlflow_lifecycle", {})
    if (
        not isinstance(lifecycle, dict)
        or lifecycle.keys() - {"start_time_ms", "end_time_ms"}
        or any(type(value) is not int or value < 0 for value in lifecycle.values())
        or (lifecycle and "start_time_ms" not in lifecycle)
    ):
        raise ValidationError(
            "mlflow_lifecycle requires nonnegative integer run timestamps in milliseconds"
        )
    if (
        "end_time_ms" in lifecycle
        and lifecycle["end_time_ms"] < lifecycle["start_time_ms"]
    ):
        raise ValidationError("MLflow run end precedes run start")
    topology = {
        key: _hardware_count(data.get(key), key)
        for key in ("gpu_count", "replicas", "tp")
    }
    tags = _strings(data, "tags")
    params = _strings(data, "params")
    for fields in (optional, tags, params):
        accelerator = fields.get("accelerator")
        if isinstance(accelerator, str) and accelerator.strip().lower() in {
            "",
            "unknown",
        }:
            fields.pop("accelerator", None)
    optional["accelerator"] = (
        optional.get("accelerator")
        or tags.get("accelerator")
        or params.get("accelerator")
    )
    inputs = evidence.get("metadata", "metadata")
    plan = _archived_object(root, f"{inputs}/run-plan.json")
    if (
        not plan
        and _archived_object(root, f"{inputs}/endpoint-benchmark.json").get("kind")
        == "EndpointBenchmark"
    ):
        # Older URL-only runs predate the external-target tag.
        tags[TARGET_SOURCE_TAG] = "external"
    deployment = _section(plan, "deployment")
    tracking = _section(plan, "mlflow")
    plan_tags = _section(tracking, "tags")
    planned_source = plan_tags.get(TARGET_SOURCE_TAG)
    if not planned_source and tags.get(TARGET_SOURCE_TAG) == "deployment-ref":
        planned_source = "deployment-ref"
    target = _section(deployment, "target")
    planned_external = external_target(
        planned_source,
        deploy=_section(plan, "stages").get("deploy"),
        discovery=target.get("discovery"),
    )
    external = planned_external or tags.get(TARGET_SOURCE_TAG) == "external"
    runtime = _section(deployment, "runtime")
    simulator = tags.get("runtime_kind") == "inference-sim" or is_inference_sim_image(
        runtime.get("image", "")
    )
    metadata = _archived_object(root, evidence.get("metadata.json", "metadata.json"))
    if topology["gpu_count"] is None:
        topology["gpu_count"] = _recorded_count(metadata.get("gpu_count"), 0)
    pp = _recorded_count(
        metadata.get("pipeline_parallelism", runtime.get("pipeline_parallelism")), 1
    )
    if pp is not None and not external:
        params.setdefault("pp", str(pp))
    grafana = _strings(data, "grafana")
    if external:
        # Older full Experiments copied the deployment profile into the archive
        # even when BenchFlow only sent requests to somebody else's server.
        topology.update(tp=None, replicas=None)
        redirected = bool(plan) and redirected_target(
            external=True,
            planned_external=planned_external,
            planned=target.get("base_url"),
            measured=params.get("target"),
        )
        if (simulator and topology["gpu_count"] == 0) or redirected:
            # A benchmark URL override can point away from an owned release.
            # In that case even a hardware count collected from the release is unrelated.
            topology["gpu_count"] = None
        optional["accelerator"] = None
        tags[TARGET_SOURCE_TAG] = "external"
        for key in (
            "tp",
            "pp",
            "replicas",
            "gpu_count",
            "accelerator",
            "runtime_args",
            "deployment_type",
            "runtime_kind",
            "pipeline_parallelism",
            "deployment_profile",
        ):
            params.pop(key, None)
            tags.pop(key, None)
        requested_profile = _section(plan, "profiles").get("deployment")
        if isinstance(requested_profile, str) and requested_profile.strip():
            tags["benchflow.plan.deployment_profile"] = requested_profile
        if plan and (redirected or not target.get("metrics_release_name")):
            grafana = {}
            for key in ("namespace", "release", "grafana_url"):
                params.pop(key, None)
                tags.pop(key, None)
        if planned_external and not tracking.get("version") and metadata.get("version"):
            # The old artifact collector derived a release version from the selected deployment.
            if optional["version_label"] == metadata["version"]:
                optional["version_label"] = None
            for fields in (params, tags):
                if fields.get("version") == metadata["version"]:
                    fields.pop("version")
        if redirected:
            optional["version_label"] = None
            for key in ("version", "vllm_version", "topology"):
                params.pop(key, None)
                tags.pop(key, None)
            if same_endpoint(
                params.get("target"), metadata.get("vllm_version_endpoint")
            ):
                if value := metadata.get("vllm_version"):
                    params["vllm_version"] = str(value)
    elif simulator:
        topology["gpu_count"] = 0
    elif topology["gpu_count"] is None and (
        planned_source == "deployment-ref"
        or _section(plan, "stages").get("deploy") is True
    ):
        topology["gpu_count"] = _archived_allocation(plan, deployment)
    capture = py_spy_directory(root, evidence)
    if capture is not None and "profiling" not in evidence:
        evidence = {
            **evidence,
            "profiling": capture.parent.relative_to(root).as_posix(),
        }
    tags = profiling_tags(capture, plan, tags)
    return BundleManifest(
        producer=data["producer"],
        tool=data["tool"],
        evidence=dict(evidence),
        mlflow_lifecycle=dict(lifecycle),
        grafana=grafana,
        tags=tags,
        params=params,
        **optional,
        **topology,
        **{k: _strings(data, k) for k in ("measurement_window", "steps")},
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


def trace_directory(root: Path, evidence: dict[str, str]) -> Path | None:
    """Find a saved trace summary and its corresponding raw spans."""
    relative = Path(evidence.get("traces", "traces"))
    root = root.resolve()
    if all(
        _bundle_file(root, str(relative / name)).is_file()
        for name in ("trace-summary.json", "traces.jsonl.gz")
    ):
        return root / relative
    return None


def inspect_bundle(
    root: Path,
    *,
    tool: str | None = None,
    fallback_tool: str | None = None,
    partial: bool = False,
) -> BundleManifest:
    """Describe the pre-manifest BenchFlow layout without writing into it."""
    root = root.resolve()
    if not root.is_dir():
        raise ValidationError(f"Bundle directory does not exist: {root}")

    def document(relative: str) -> dict:
        path = _bundle_file(root, relative)
        if path.is_file():
            try:
                return read_object(path)
            except ValidationError as exc:
                if not partial:
                    raise
                logging.getLogger(__name__).warning(
                    "Preserving unreadable partial evidence: %s", exc
                )
        return {}

    metadata = document("metadata.json")
    plan = document("metadata/run-plan.json")
    endpoint = {} if plan else document("metadata/endpoint-benchmark.json")
    endpoint_profile = _section(endpoint, "profile")
    benchmark = _section(plan, "benchmark") or _section(endpoint_profile, "spec")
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
        for name, entry in TOOLS.items():
            if tool and tool in TOOLS and entry.reader is not TOOLS[tool].reader:
                continue
            files = entry.reader.files(location)
            if not files:
                continue
            tool = tool or name
            if location == root and len(files) > 1 and entry.report_kind == "guidellm":
                raise ValidationError(
                    "Import split GuideLLM files with bflow bundle init"
                )
            if entry.report_kind != "forge":
                evidence["benchmark"] = (
                    location.name
                    if location != root
                    else files[0].relative_to(root).as_posix()
                )
            break
        else:
            continue
        break
    if tool is None:
        if "01__test" in evidence or (root / "artifacts" / "01__test").is_dir():
            tool = "forge"
        elif any(root.glob("**/reports/summary_lifecycle_metrics.json")):
            tool = "inference-perf"
        elif (
            (root / "metrics" / "metrics_summary.json").is_file()
            or py_spy_directory(root, evidence)
            or trace_directory(root, evidence)
        ):
            tool = "unknown"
        elif fallback_tool and any(root.iterdir()):
            tool = fallback_tool
        else:
            raise ValidationError(f"Cannot determine the benchmark tool for {root}")
    model = metadata.get("model_name") or _section(plan or endpoint, "model").get(
        "name"
    )
    if isinstance(model, list):
        model = model[0] if len(model) == 1 else None
    topology = {}
    for key, fallback in (
        ("replicas", runtime.get("replicas")),
        ("tp", runtime.get("tensor_parallelism")),
        ("gpu_count", None),
    ):
        value = _recorded_count(
            metadata.get(key, fallback), 0 if key == "gpu_count" else 1
        )
        if value is not None:
            topology[key] = value
    tags = _strings(tracking, "tags")
    if is_inference_sim_image(runtime.get("image", "")):
        tags["runtime_kind"] = "inference-sim"
    if profile_name := _section(endpoint_profile, "metadata").get("name"):
        tags["benchmark_profile"] = profile_name
    if endpoint:
        tags[TARGET_SOURCE_TAG] = "external"
    for key in ("deployment", "benchmark", "metrics"):
        if profiles.get(key):
            tags.setdefault(f"{key}_profile", profiles[key])
    platform = metadata.get("platform") or deployment.get("platform")
    mode = metadata.get("mode") or deployment.get("mode")
    if platform and mode:
        tags.setdefault("deployment_type", f"{platform}-{mode}")
    archive = document("metrics/archive_index.json")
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
            "accelerator": metadata.get("accelerator")
            or tags.get("accelerator")
            or _section(deployment, "options").get("accelerator"),
            **topology,
            "tags": tags,
            "measurement_window": window,
            "grafana": metadata.get("grafana") or {},
            "params": {"target": endpoint["endpoint"]}
            if endpoint.get("endpoint")
            else {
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


def read_publication_receipt(path: Path) -> dict:
    """Read an existing durable publication identity without contacting its store."""
    if path.is_symlink() or not path.is_file():
        raise ValidationError("A publication receipt must be a regular file")
    state = read_object(path)
    try:
        UUID(state["publication_id"])
        if not isinstance(state["files"], dict) or type(state["start_time"]) is not int:
            raise ValueError("invalid upload state")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValidationError(f"Invalid publication receipt {path}: {exc}") from exc
    return state


@contextmanager
def locked_bundle(root: Path):
    """Serialize bundle updates across tasks, retries and publication."""
    descriptor = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def write_manifest(root: Path, manifest: BundleManifest) -> BundleManifest:
    root = root.resolve()
    validated = _manifest(root, manifest.to_dict())
    write_object(root / "bundle.json", validated.to_dict())
    return validated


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
