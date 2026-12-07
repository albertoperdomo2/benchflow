"""Append independently collected evidence to a portable bundle."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import errno
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory

from ..contracts import BundleManifest, ValidationError
from ..contracts.bundle import measurement_times
from ..json_io import read_object, write_object
from .manifest import load_bundle, locked_bundle, write_manifest


def _window(defaults: dict[str, str], start: str, end: str) -> dict[str, str]:
    start = start or defaults.get("start", "")
    end = end or defaults.get("end", "")
    if not start or not end:
        raise ValidationError(
            "Metrics collection needs a measurement window in the bundle or --start and --end"
        )
    measurement_times(start, end)
    return {"start": start, "end": end}


def write_collected_evidence(
    stage: Path, root: Path, keys: tuple[str, ...]
) -> dict[str, str]:
    """Replace completed files individually so a retry can recover a partial copy."""
    added = {}
    for key in keys:
        source = stage / key
        if not source.exists() and not source.is_symlink():
            continue
        if source.is_symlink() or not source.is_dir():
            raise ValidationError(f"Expected a collected directory for {key}")
        directory = root / key
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise ValidationError(f"Expected a bundle directory for {key}")
        for item in sorted(source.rglob("*")):
            target = directory / item.relative_to(source)
            if (
                item.is_symlink()
                or target.is_symlink()
                or not target.resolve().is_relative_to(directory.resolve())
            ):
                raise ValidationError(
                    f"Collection evidence must use regular files: {key}/{item.relative_to(source)}"
                )
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif item.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    item.replace(target)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    # The target Job download may be on another filesystem.
                    with NamedTemporaryFile(dir=target.parent, delete=False) as copy:
                        temporary = Path(copy.name)
                    try:
                        shutil.copyfile(item, temporary)
                        temporary.replace(target)
                    finally:
                        temporary.unlink(missing_ok=True)
                added[key] = key
            else:
                raise ValidationError(f"Invalid collection output: {item}")
    return added


def collect_into_bundle(
    bundle: Path,
    step: str,
    *,
    inputs: dict,
    evidence: tuple[str, ...],
    collect: Callable[[Path, dict[str, str]], None],
    start: str = "",
    end: str = "",
    require_window: bool = False,
) -> Path:
    """Capture a single source, resume interrupted attempts and preserve benchmark identity."""
    if bundle.is_symlink() or (bundle.exists() and not bundle.is_dir()):
        raise ValidationError(f"Choose a bundle directory: {bundle}")
    root = bundle.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with locked_bundle(root):
        manifest_path = root / "bundle.json"
        if manifest_path.is_symlink():
            raise ValidationError("Bundle manifest must be a regular file")
        entries = {p.name for p in root.iterdir()}
        release_files = {"rendered-manifests", "deployment-ref.json", "collection"}
        metadata = root / "metadata"
        if (
            metadata.is_dir()
            and not metadata.is_symlink()
            and {p.name for p in metadata.iterdir()} <= {"target-jobs.json"}
        ):
            release_files.add("metadata")
        if entries <= release_files | {".target-jobs.lock"}:
            previous = BundleManifest(
                producer="benchflow",
                tool="unknown",
                evidence={name: name for name in entries & release_files},
                tags={"benchflow.bundle_kind": "collection"},
            )
        else:
            previous = load_bundle(root)
        provenance = root / "collection"
        record = provenance / f"{step}.json"
        if (
            provenance.is_symlink()
            or (provenance.exists() and not provenance.is_dir())
            or record.is_symlink()
            or (record.exists() and not record.is_file())
            or previous.evidence.get("collection", "collection") != "collection"
        ):
            raise ValidationError(
                "Collection provenance must be stored inside the bundle's collection directory"
            )
        prior = read_object(record) if record.exists() else None
        defaults = previous.measurement_window
        if prior is not None:
            saved = prior.get("request")
            if not isinstance(saved, dict) or not isinstance(saved.get("window"), dict):
                raise ValidationError(f"Invalid collection request in {record}")
            defaults = saved["window"]
        window = _window(defaults, start, end) if require_window or start or end else {}
        request = {"inputs": inputs, "window": window}
        if prior is not None and prior.get("request") != request:
            raise ValidationError(
                f"This bundle already holds a different request for {step}. Choose a new bundle."
            )
        for key in evidence:
            dest = root / key
            if (
                previous.evidence.get(key, key) != key
                or dest.is_symlink()
                or (
                    dest.exists()
                    and (not dest.is_dir() or (prior is None and any(dest.iterdir())))
                )
            ):
                raise ValidationError(
                    f"Existing {key} evidence belongs to another collection in {root}"
                )
        if (
            prior
            and prior.get("status") == "succeeded"
            and previous.steps.get(step) == "succeeded"
        ):
            return root

        provenance.mkdir(exist_ok=True)
        standalone = previous.tags.get("benchflow.bundle_kind") == "collection"

        def finish(status: str, added: dict[str, str], error: str = "") -> None:
            steps = {**previous.steps, step: status}
            outcome = previous.outcome
            if standalone:
                outcome = next(
                    (
                        s
                        for s in ("cancelled", "failed", "running")
                        if s in steps.values()
                    ),
                    "succeeded",
                )
            summary = previous.error_summary
            if standalone:
                if outcome == "succeeded":
                    summary = None
                elif error:
                    summary = error
            write_object(
                record,
                {
                    "request": request,
                    "status": status,
                    **({"error": error} if error else {}),
                },
            )
            write_manifest(
                root,
                replace(
                    previous,
                    evidence={**previous.evidence, "collection": "collection", **added},
                    steps=steps,
                    outcome=outcome,
                    measurement_window=(previous.measurement_window or window)
                    if standalone
                    else previous.measurement_window,
                    error_summary=summary,
                ),
            )

        finish("running", {})
        with TemporaryDirectory(prefix=".bflow-collect-", dir=root) as tmp:
            stage = Path(tmp)
            try:
                try:
                    collect(stage, window)
                finally:
                    added = write_collected_evidence(stage, root, evidence)
                if not added:
                    raise ValidationError(f"{step} produced no evidence")
            except BaseException as exc:
                partial = {
                    key: key
                    for key in evidence
                    if (root / key).is_dir()
                    and any(
                        p.is_file() and not p.is_symlink()
                        for p in (root / key).rglob("*")
                    )
                }
                finish(
                    "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                    partial,
                    str(exc),
                )
                raise
            finish("succeeded", added)
    return root
