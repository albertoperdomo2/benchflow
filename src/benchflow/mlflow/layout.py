"""Translate between the local bundle layout and the historical MLflow artifact tree."""

from __future__ import annotations

import filecmp
import json
from dataclasses import replace
from itertools import chain
from pathlib import Path, PurePosixPath

from ..bundle.manifest import EVIDENCE_ROOTS
from ..contracts import BundleManifest, ValidationError
from ..json_io import read_object
from .artifacts import (
    artifact_path,
    _benchmark_workspace_artifact_root,
    _run_artifact_sizes,
)


INDEX = "metadata/bundle-artifacts.json"


def json_file(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def publish_files(
    root: Path, manifest: BundleManifest, scratch: Path
) -> dict[str, Path]:
    """Return MLflow destination -> source and an index for unambiguous downloads."""
    evidence = {p.name: p.name for p in root.iterdir() if p.name in EVIDENCE_ROOTS}
    evidence.update(manifest.evidence)
    selected = set(evidence.values())
    local: dict[str, Path] = {}
    empty_directories = set()
    for entry in selected:
        base = root / entry
        for path in chain((base,), base.rglob("*")):
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValidationError(
                    f"Bundle evidence must not contain symlinks: {path}"
                )
            relative = path.relative_to(root).as_posix()
            artifact_path(relative)
            if path.is_file():
                local[relative] = path
            elif path.is_dir() and not any(path.iterdir()):
                empty_directories.add(relative)

    if INDEX in local:
        raise ValidationError(f"{INDEX} is reserved for the MLflow artifact path index")
    mapped = {}
    # Non-benchmark files retain their local path. When two outputs target the
    # same legacy path, keep the benchmark file under its original benchmark/ path.
    remote = {
        key: path for key, path in local.items() if not key.startswith("benchmark/")
    }
    occupied = set(remote) | {"bundle.json", INDEX}
    directories = {
        parent.as_posix() for key in occupied for parent in PurePosixPath(key).parents
    }
    for name, path in sorted(local.items()):
        if not name.startswith("benchmark/"):
            continue
        relative = Path(name).relative_to("benchmark")
        destination = name
        if manifest.tool == "guidellm":
            prefix = _benchmark_workspace_artifact_root(relative)
            destination = (PurePosixPath(prefix) / relative).as_posix()
            if (
                destination in occupied
                or destination in directories
                or any(
                    p.as_posix() in occupied for p in PurePosixPath(destination).parents
                )
            ):
                destination = name
        remote[destination] = path
        occupied.add(destination)
        directories.update(p.as_posix() for p in PurePosixPath(destination).parents)
        if destination != name:
            mapped[destination] = name

    # Pipeline runs historically published the two pre-warmup files both
    # under warmup/ and alongside the other JSON results and console logs.
    if manifest.tool == "guidellm":
        for filename in ("pre_warmup_output.json", "pre_warmup_output_console.log"):
            source = f"benchmark/{filename}"
            alias = f"warmup/{filename}"
            if (
                source in local
                and alias not in occupied
                and alias not in directories
                and "warmup" not in occupied
            ):
                remote[alias] = local[source]
                mapped[alias] = source

    index = scratch / "bundle-artifacts.json"
    json_file(
        index,
        {
            "schema_version": 1,
            "paths": mapped,
            "empty_directories": sorted(empty_directories),
        },
    )
    rendered_manifest = scratch / "bundle.json"
    json_file(rendered_manifest, replace(manifest, evidence=evidence).to_dict())
    remote[INDEX] = index
    remote["bundle.json"] = rendered_manifest
    return remote


def _historical_path(remote: str) -> str:
    path = artifact_path(remote)
    prefix, *tail = path.parts
    if tail and prefix in {"results", "warmup"}:
        return PurePosixPath("benchmark", *tail).as_posix()
    if prefix == "replay":
        return f"benchmark/{remote}"
    if prefix == "logs" and len(tail) == 1 and path.suffix == ".log":
        return f"benchmark/{path.name}"
    return remote


def download_files(client, run_id: str, root: Path, cache: Path) -> None:
    sizes = _run_artifact_sizes(client, run_id)

    def fetch(name: str) -> Path:
        downloaded = Path(client.download_artifacts(run_id, name, dst_path=str(cache)))
        if (
            not downloaded.is_file()
            or downloaded.is_symlink()
            or not downloaded.resolve().is_relative_to(cache)
        ):
            raise ValidationError(
                f"MLflow did not download {name!r} into its staging directory"
            )
        return downloaded

    mapping = None
    if INDEX in sizes:
        index = read_object(fetch(INDEX))
        if (
            not isinstance(index, dict)
            or index.get("schema_version") != 1
            or not isinstance(index.get("paths"), dict)
        ):
            raise ValidationError("Unsupported MLflow artifact path index")
        empty = index.get("empty_directories", [])
        if not isinstance(empty, list):
            raise ValidationError("Invalid directory list in MLflow path index")
        for value in empty:
            if not isinstance(value, str) or artifact_path(value).parts[0] in {
                "bundle.json",
                "publish.json",
            }:
                raise ValidationError(f"Invalid empty bundle directory {value!r}")
            (root / value).mkdir(parents=True, exist_ok=True)
        mapping = index["paths"]
        for source, target in mapping.items():
            if (
                source not in sizes
                or not isinstance(target, str)
                or not target.startswith("benchmark/")
            ):
                raise ValidationError(f"Invalid MLflow bundle mapping for {source!r}")
            artifact_path(target)

    for name in sorted(sizes):
        if name == INDEX:
            continue
        local = (
            mapping.get(name, name) if mapping is not None else _historical_path(name)
        )
        if artifact_path(local).parts[0] == "publish.json":
            raise ValidationError(
                "MLflow artifacts cannot supply a local publication receipt"
            )
        dest = root / local
        src = fetch(name)
        if dest.exists():
            if not dest.is_file() or not filecmp.cmp(src, dest, shallow=False):
                raise ValidationError(f"Conflicting MLflow artifacts map to {local!r}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        src.replace(dest)
