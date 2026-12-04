"""Record immutable run inputs and the outcome of each producer in the shared bundle."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from ..bundle import inspect_bundle, load_bundle
from ..bundle.manifest import EVIDENCE_ROOTS, locked_bundle, write_manifest
from ..contracts import BundleManifest, ResolvedRunPlan, ValidationError
from ..json_io import read_object, write_object
from ..ui import warning


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _available(plan: ResolvedRunPlan, root: Path) -> BundleManifest:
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
            tags=dict(plan.mlflow.tags),
            version_label=plan.mlflow.version or None,
        )


def prepare_bundle(plan: ResolvedRunPlan, root: Path) -> BundleManifest:
    root.mkdir(parents=True, exist_ok=True)
    with locked_bundle(root):
        return _prepared(plan, root)


def _prepared(plan: ResolvedRunPlan, root: Path) -> BundleManifest:
    directory = root / "metadata"
    directory.mkdir(parents=True, exist_ok=True)
    plan_path = directory / "run-plan.json"
    if not plan_path.exists():
        write_object(plan_path, plan.to_dict())
    elif read_object(plan_path) != plan.to_dict():
        raise ValidationError(
            f"The bundle already belongs to a different RunPlan: {root}"
        )
    if (root / "bundle.json").is_file():
        return load_bundle(root)
    manifest = _available(plan, root)
    write_manifest(root, manifest)
    return manifest


def record_step(
    plan: ResolvedRunPlan,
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
            measurement_window=window
            if window is not None
            else previous.measurement_window,
            grafana=discovered.grafana or previous.grafana,
            tags={**previous.tags, **discovered.tags, **(tags or {})},
            params={**previous.params, **discovered.params, **(params or {})},
            outcome=outcome,
            error_summary=error if error is not None else previous.error_summary,
        )
        write_manifest(root, manifest)
        return manifest
