"""Record immutable run inputs and the outcome of each producer in the shared bundle."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from ..bundle import inspect_bundle, load_bundle
from ..bundle.manifest import EVIDENCE_ROOTS, locked_bundle, write_manifest
from ..benchmarks.metrics import metric_history_path
from ..contracts import BundleManifest, ResolvedRunPlan, ValidationError
from ..contracts.benchmark import BenchmarkSource, EndpointBenchmark
from ..contracts.deployment import DeploymentSource
from ..contracts.endpoint import TARGET_SOURCE_TAG, has_serving_scope
from ..json_io import read_object, write_object
from ..ui import warning


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _same_benchmark_inputs(expected: dict, recorded: dict) -> bool:
    if expected == recorded:
        return True
    if "instrumentation" not in expected or "metrics" not in recorded:
        return False
    # Match the exact representation written by earlier standalone release
    # benchmarks. Never rewrite their archived inputs or relax owner checks.
    legacy = dict(expected)
    legacy["profiles"] = {
        **expected["profiles"],
        "metrics": expected["profiles"].get("metrics", ""),
    }
    legacy["metrics"] = {
        "prometheus_url": "",
        "query_step": "15s",
        "query_timeout": "30s",
        "verify_tls": False,
        "queries": {},
        **legacy.pop("instrumentation"),
    }
    return legacy == recorded


def collection_plan_for_release(
    owner: DeploymentSource, root: Path
) -> ResolvedRunPlan | None:
    """Verify the measured serving release, then select its execution collector when available."""
    plan_path = root / "metadata/run-plan.json"
    if not plan_path.exists():
        if isinstance(owner, ResolvedRunPlan) and not (root / "bundle.json").exists():
            return owner
        return None
    if plan_path.is_symlink() or plan_path.parent.is_symlink():
        raise ValidationError(
            "Expected the benchmark RunPlan inside the bundle metadata directory"
        )
    from ..contracts.models import BenchmarkProfile, Metadata
    from ..loaders import load_run_plan_data
    from ..plans import release_measurement_plan

    raw = read_object(plan_path)
    exact = isinstance(owner, ResolvedRunPlan) and owner.to_dict() == raw
    measured = owner if exact else load_run_plan_data(raw)
    if (root / "bundle.json").is_file() and not has_serving_scope(
        measured, load_bundle(root)
    ):
        raise ValidationError(
            "The measured endpoint has no association with this deployment reference. "
            "Select the endpoint's monitoring source or workload selector directly."
        )
    if exact:
        return measured
    workload = BenchmarkProfile(
        measured.api_version,
        "BenchmarkProfile",
        Metadata(measured.profiles.benchmark),
        measured.benchmark,
    )
    candidate = release_measurement_plan(owner, workload)
    if isinstance(owner, ResolvedRunPlan) and owner.replay is not None:
        from ..replay.locking import seal_release_measurement

        if measured.replay is None:
            raise ValidationError(
                "This benchmark bundle belongs to a different deployment or execution"
            )
        candidate = seal_release_measurement(candidate, owner, recorded=measured.replay)
    if not _same_benchmark_inputs(candidate.to_dict(), raw):
        raise ValidationError(
            "This benchmark bundle belongs to a different deployment or execution"
        )
    return candidate if isinstance(owner, ResolvedRunPlan) else None


def _available(plan: BenchmarkSource, root: Path) -> BundleManifest:
    try:
        return inspect_bundle(root, tool=plan.benchmark.tool)
    except ValidationError as exc:
        # A killed collector may leave an incomplete JSON file. Keep its bytes
        # and the failing stage's outcome so the finalizer can still publish.
        warning(f"Cannot read all collected metadata: {exc}")
        return BundleManifest(
            producer="benchflow",
            tool=plan.benchmark.tool,
            model=plan.model.resolved_name(),
            evidence={
                p.name: p.name for p in root.iterdir() if p.name in EVIDENCE_ROOTS
            },
            tags=(
                {"benchmark_profile": plan.profile.metadata.name}
                if isinstance(plan, EndpointBenchmark)
                else dict(plan.mlflow.tags)
            ),
            version_label=(plan.mlflow.version or None)
            if isinstance(plan, ResolvedRunPlan)
            else None,
        )


def prepare_bundle(plan: ResolvedRunPlan, root: Path) -> BundleManifest:
    root.mkdir(parents=True, exist_ok=True)
    with locked_bundle(root):
        return _prepared(plan, root)


def _prepared(plan: BenchmarkSource, root: Path) -> BundleManifest:
    directory = root / "metadata"
    if directory.is_symlink():
        raise ValidationError(
            f"Bundle metadata must use a directory inside the bundle: {root}"
        )
    standalone = isinstance(plan, EndpointBenchmark)
    name = "endpoint-benchmark.json" if standalone else "run-plan.json"
    other = "run-plan.json" if standalone else "endpoint-benchmark.json"
    if (directory / other).exists() or (
        standalone and (root / "deployment-ref.json").exists()
    ):
        raise ValidationError(
            f"The bundle already belongs to a different benchmark source: {root}"
        )
    directory.mkdir(parents=True, exist_ok=True)
    plan_path = directory / name
    if plan_path.is_symlink():
        raise ValidationError(f"Bundle inputs must use a regular file: {plan_path}")
    inputs = plan.to_dict()
    if not plan_path.exists():
        write_object(plan_path, inputs)
    elif not _same_benchmark_inputs(inputs, read_object(plan_path)):
        raise ValidationError(
            f"The bundle already belongs to a different {inputs['kind']}: {root}"
        )
    if (root / "bundle.json").is_file():
        return load_bundle(root)
    manifest = _available(plan, root)
    write_manifest(root, manifest)
    return manifest


def start_benchmark(
    plan: BenchmarkSource,
    root: Path,
    started: str,
    *,
    tags: dict[str, str] | None = None,
    target_url: str = "",
) -> None:
    """Claim the bundle for one benchmark attempt, preserving existing evidence on refusal."""
    root.mkdir(parents=True, exist_ok=True)
    with locked_bundle(root):
        manifest = (
            load_bundle(root)
            if (root / "bundle.json").exists()
            else _available(plan, root)
        )
        outputs = {"benchmark", "results", "metrics", "reports"}
        if location := manifest.evidence.get("benchmark"):
            outputs.add(location)
        has_outputs = any(
            p.is_symlink() or p.is_file() or (p.is_dir() and any(p.iterdir()))
            for p in (root / entry for entry in outputs)
        )
        if (
            has_outputs
            or manifest.producer != "benchflow"
            or {"benchmark", "collect-metrics", "finalize"}.intersection(manifest.steps)
            or manifest.measurement_window
            or manifest.mlflow_lifecycle
            or (root / "publish.json").exists()
            or metric_history_path(root, manifest).exists()
        ):
            raise ValidationError(
                f"Benchmark evidence or an existing attempt is recorded in {root}. "
                "Choose a fresh bundle for a new benchmark. Use mlflow publish to retry publication."
            )
        manifest = _prepared(plan, root)
        write_manifest(
            root,
            replace(
                manifest,
                steps={**manifest.steps, "benchmark": "running"},
                tags={**manifest.tags, **(tags or {})},
                params={
                    **manifest.params,
                    **({"target": target_url} if target_url else {}),
                },
                outcome="running",
                measurement_window={"start": started},
            ),
        )


def record_step(
    plan: BenchmarkSource,
    root: Path,
    step: str,
    status: str,
    *,
    outcome: str | None = None,
    error: str | None = None,
    window: dict[str, str] | None = None,
    params: dict | None = None,
    tags: dict | None = None,
) -> BundleManifest:
    root.mkdir(parents=True, exist_ok=True)
    with locked_bundle(root):
        previous = _prepared(plan, root)
        discovered = _available(plan, root)
        run_tags = {**previous.tags, **discovered.tags, **(tags or {})}
        if previous.tags.get(TARGET_SOURCE_TAG) == "external":
            run_tags[TARGET_SOURCE_TAG] = "external"
        steps = {**previous.steps, step: status}
        if outcome is None:
            if "cancelled" in steps.values():
                outcome = "cancelled"
            elif "failed" in steps.values():
                outcome = "failed"
            elif "running" in steps.values():
                outcome = "running"
            else:
                outcome = "succeeded"
                error = error or ""
        manifest = replace(
            previous,
            steps=steps,
            evidence={**previous.evidence, **discovered.evidence},
            version_label=discovered.version_label or previous.version_label,
            accelerator=discovered.accelerator or previous.accelerator,
            gpu_count=discovered.gpu_count
            if discovered.gpu_count is not None
            else previous.gpu_count,
            measurement_window=window
            if window is not None
            else previous.measurement_window,
            grafana=discovered.grafana or previous.grafana,
            tags=run_tags,
            params={**previous.params, **discovered.params, **(params or {})},
            outcome=outcome,
            error_summary=error if error is not None else previous.error_summary,
        )
        return write_manifest(root, manifest)
