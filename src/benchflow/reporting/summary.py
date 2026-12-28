"""Summarize one local bundle without generating a report."""

from __future__ import annotations

from pathlib import Path

from ..bundle import load_bundle
from ..bundle.manifest import read_publication_receipt
from .comparison import recorded_workload
from .load_points import load_points
from .sources import ComparisonRun

_IDENTITY = (
    "tool",
    "model",
    "version_label",
    "outcome",
    "error_summary",
    "steps",
    "accelerator",
    "gpu_count",
    "replicas",
    "tp",
    "measurement_window",
)


def _evidence(path: Path) -> dict[str, object]:
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return {"files": len(files), "bytes": sum(p.stat().st_size for p in files)}


def bundle_summary(directory: Path) -> dict[str, object]:
    """Return the outcome, headline measurements and evidence held in a bundle."""
    root = directory.resolve()
    manifest = load_bundle(root)
    recorded = manifest.to_dict()
    run = ComparisonRun(root, manifest, manifest.version_label or root.name)
    summary: dict[str, object] = {
        "path": str(root),
        **{key: recorded[key] for key in _IDENTITY if key in recorded},
        "workload": recorded_workload(run),
        "points": [point.to_dict() for point in load_points(run)],
        "evidence": [
            {"name": name, "path": relative, **_evidence(root / relative)}
            for name, relative in sorted(manifest.evidence.items())
        ],
    }
    receipt = root / "publish.json"
    if receipt.is_file() and (
        run_id := read_publication_receipt(receipt).get("run_id")
    ):
        summary["mlflow_run_id"] = run_id
    return summary
