"""Translate between the local bundle layout and the historical MLflow artifact tree."""

from __future__ import annotations

import filecmp
import json
from dataclasses import replace
from itertools import chain
from pathlib import Path, PurePosixPath

from ..bundle.manifest import EVIDENCE_ROOTS
from ..bundle.profiling import py_spy_directory
from ..contracts import BundleManifest, ValidationError
from ..json_io import read_object
from .artifacts import (
    artifact_path,
    _benchmark_workspace_artifact_root,
    _run_artifact_sizes,
)


INDEX = "metadata/bundle-artifacts.json"
_METADATA_FILE_ARTIFACT = "metadata/metadata"


def json_file(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def publish_files(
    root: Path, manifest: BundleManifest, scratch: Path, *, previous_paths=()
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
    mapped: dict[str, str] = {}
    remote = dict(local)
    occupied = set(local) | {"bundle.json", INDEX}
    directories = {
        parent.as_posix() for key in occupied for parent in PurePosixPath(key).parents
    } | empty_directories

    def add_alias(destination: str, source: str) -> bool:
        parents = {p.as_posix() for p in PurePosixPath(destination).parents}
        if destination in occupied or destination in directories or parents & occupied:
            return False
        remote[destination] = local[source]
        mapped[destination] = source
        occupied.add(destination)
        directories.update(parents)
        return True

    benchmark_root = Path(manifest.evidence.get("benchmark", "benchmark"))
    captures = py_spy_directory(root, evidence)
    benchmark_files = {}
    for name in sorted(local):
        source = Path(name)
        if captures is not None and (root / source).is_relative_to(captures):
            relative = (root / source).relative_to(captures)
            added = add_alias((Path("profiling/py-spy") / relative).as_posix(), name)
            # New uploads transfer the raw capture once. Preserve the native path in old receipts.
            if added and name not in previous_paths:
                del remote[name]
            continue
        if source == benchmark_root:
            relative = Path(source.name)
        elif source.is_relative_to(benchmark_root):
            relative = source.relative_to(benchmark_root)
        else:
            continue
        benchmark_files[relative.as_posix()] = name
        if relative.name.startswith("."):
            continue
        if manifest.tool != "guidellm":
            add_alias((Path("benchmark") / relative).as_posix(), name)
        prefix = _benchmark_workspace_artifact_root(relative)
        destination = (PurePosixPath(prefix) / relative).as_posix()
        # AIPerf, AgentX and Inference Perf logged native benchmark/ paths
        # directly. The workspace uploader added extension-based aliases for
        # every tool. GuideLLM wrote its JSON and console logs at the aliases.
        added = add_alias(destination, name)
        if manifest.tool == "guidellm" and source.is_relative_to("benchmark"):
            # Earlier receipts classified files below benchmark/ using their
            # physical path even if the manifest selected one nested file.
            physical = source.relative_to("benchmark")
            if physical != relative:
                old_alias = (
                    PurePosixPath(_benchmark_workspace_artifact_root(physical))
                    / physical
                )
                add_alias(old_alias.as_posix(), name)
            if added:
                del remote[name]

    # Pipeline runs historically published the two pre-warmup files both
    # under warmup/ and alongside the other JSON results and console logs.
    if manifest.tool == "guidellm":
        for filename in ("pre_warmup_output.json", "pre_warmup_output_console.log"):
            source = benchmark_files.get(filename)
            alias = f"warmup/{filename}"
            if source is not None:
                add_alias(alias, source)

    # MLflow needs metadata/ for its path index even when the local bundle
    # uses the literal name "metadata" for a file.
    if "metadata" in local:
        mapped[_METADATA_FILE_ARTIFACT] = "metadata"
        remote[_METADATA_FILE_ARTIFACT] = remote.pop("metadata")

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


def _historical_path(remote: str, sizes: dict[str, int]) -> str:
    path = artifact_path(remote)
    prefix, *tail = path.parts
    if path.parts[:2] == ("profiling", "py-spy") and f"benchmark/{remote}" in sizes:
        return f"benchmark/{remote}"
    if tail and prefix in {"results", "logs", "reports"}:
        native = PurePosixPath("benchmark", *tail).as_posix()
        if native in sizes:
            return native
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
        benchmark = PurePosixPath("benchmark")
        capture_root = None
        if "bundle.json" in sizes:
            portable = read_object(fetch("bundle.json")).get("evidence")
            if isinstance(portable, dict) and "profiling" in portable:
                capture_root = artifact_path(portable["profiling"])
                if capture_root.name != "py-spy":
                    capture_root /= "py-spy"
            if isinstance(portable, dict) and "benchmark" in portable:
                benchmark = artifact_path(portable["benchmark"])
                if benchmark.parts[0] in {"bundle.json", "publish.json"}:
                    raise ValidationError(
                        "Invalid benchmark evidence in MLflow bundle index"
                    )
        for source, target in mapping.items():
            target_path = artifact_path(target)
            source_path = artifact_path(source)
            capture_alias = (
                capture_root is not None
                and source_path.is_relative_to("profiling/py-spy")
                and target_path
                == capture_root / source_path.relative_to("profiling/py-spy")
            )
            if (
                source in {"bundle.json", INDEX}
                or source not in sizes
                or target == INDEX
                or not (
                    target_path.is_relative_to(benchmark)
                    or capture_alias
                    or (source, target) == (_METADATA_FILE_ARTIFACT, "metadata")
                )
            ):
                raise ValidationError(f"Invalid MLflow bundle mapping for {source!r}")

    for name in sorted(sizes):
        if name == INDEX:
            continue
        local = (
            mapping.get(name, name)
            if mapping is not None
            else _historical_path(name, sizes)
        )
        if artifact_path(local).parts[0] == "publish.json":
            raise ValidationError(
                "MLflow artifacts cannot supply a local publication receipt"
            )
        dest = root / local
        src = fetch(name)
        if dest.exists():
            if dest.is_file() and filecmp.cmp(src, dest, shallow=False):
                continue
            # An unindexed run can have both a native console file and a
            # different cluster log at the would-be alias. Keep both bytes.
            if mapping is not None or name == local or (root / name).exists():
                raise ValidationError(f"Conflicting MLflow artifacts map to {local!r}")
            dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        src.replace(dest)
