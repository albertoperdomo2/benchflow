"""Load named profiles from installed assets and additional catalog directories."""

from __future__ import annotations

import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..contracts.models import ValidationError
from ..resources import builtin_profiles


KINDS = {
    "DeploymentProfile": "deployment",
    "BenchmarkProfile": "benchmark",
    "MetricsProfile": "metrics",
    "ReportMetricsProfile": "report-metrics",
}


def read_document(path: Path) -> Any:
    try:
        return yaml.load(
            path.read_text(encoding="utf-8"),
            Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader),
        )
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValidationError(f"Cannot read {path}: {exc}") from exc


def read_mapping(path: Path) -> dict:
    data = read_document(path)
    if not isinstance(data, dict):
        raise ValidationError(f"{path} does not contain a mapping document")
    return data


def _merge(parent: dict, child: dict) -> dict:
    merged = deepcopy(parent)
    for key, value in child.items():
        if value is None:
            merged.pop(key, None)
        elif isinstance(value, dict):
            previous = parent.get(key)
            merged[key] = _merge(previous if isinstance(previous, dict) else {}, value)
        else:
            merged[key] = deepcopy(value)
    return merged


@dataclass(frozen=True)
class ProfileDocument:
    path: Path
    root: Path
    data: dict


def documents(
    extra: Path | None = None,
    *,
    kinds: tuple[str, ...] = (),
    selected: set[tuple[str, str]] | None = None,
) -> dict[tuple[str, str], ProfileDocument]:
    packaged = builtin_profiles().resolve()
    roots = [packaged]
    if extra is not None:
        roots.append(extra)
    else:
        roots.extend(
            Path(p)
            for p in os.environ.get("BENCHFLOW_PROFILES_PATH", "").split(os.pathsep)
            if p
        )
    source: dict[tuple[str, str], ProfileDocument] = {}
    resolved: dict[tuple[str, str], ProfileDocument] = {}
    duplicates: dict[tuple[str, str], Path] = {}
    for root in dict.fromkeys(path.expanduser().resolve() for path in roots):
        if not root.is_dir():
            raise ValidationError(f"Profiles directory does not exist: {root}")
        for path in sorted(root.rglob("*.yaml")):
            # The wheel organizes each kind in its own directory. Additional
            # catalogs can also be flat, so identify those documents by content.
            if (
                kinds
                and root == packaged
                and path.relative_to(root).parts[0] not in kinds
            ):
                continue
            raw = read_mapping(path)
            kind = raw.get("kind")
            if kind not in KINDS or (kinds and KINDS[kind] not in kinds):
                continue
            metadata = raw.get("metadata")
            name = metadata.get("name") if isinstance(metadata, dict) else None
            if not isinstance(name, str) or not name.strip():
                if selected is not None:
                    continue  # An unnamed document cannot be this profile or its parent.
                raise ValidationError(f"{path} needs a nonempty metadata.name")
            key = kind, name
            if key in source:
                duplicates[key] = path
                continue
            source[key] = ProfileDocument(path, root, raw)

    def resolve(key: tuple[str, str], trail: tuple[str, ...]) -> ProfileDocument:
        if key in resolved:
            return resolved[key]
        kind, name = key
        if key in duplicates:
            raise ValidationError(
                f"Duplicate {kind} {name!r} in {source[key].path} and {duplicates[key]}"
            )
        if name in trail:
            raise ValidationError(
                f"{kind} inheritance cycle: {' -> '.join((*trail, name))}"
            )
        if key not in source:
            raise ValidationError(f"Unknown parent {kind} {name!r} for {trail[-1]!r}")
        current = source[key]
        raw = current.data
        if "extends" in raw:
            parent = raw["extends"]
            if not isinstance(parent, str) or not parent.strip():
                raise ValidationError(
                    f"{current.path}: extends must name one parent profile"
                )
            parent_doc = resolve((kind, parent), (*trail, name))
            if not isinstance(raw.get("spec", {}), dict):
                raise ValidationError(f"Expected a spec mapping in {current.path}")
            raw = {k: v for k, v in raw.items() if k != "extends"}
            raw["spec"] = _merge(parent_doc.data["spec"], raw.get("spec", {}))
        if not isinstance(raw.get("spec"), dict):
            raise ValidationError(f"Expected a spec mapping in {current.path}")
        result = ProfileDocument(current.path, current.root, raw)
        resolved[key] = result
        return result

    return {
        key: resolve(key, ()) for key in source if selected is None or key in selected
    }


def file_document(path: Path) -> dict:
    raw = read_mapping(path)
    if "extends" not in raw:
        return raw
    path = path.resolve()
    if path.is_relative_to(builtin_profiles()):
        catalog = documents()
    else:
        roots = [
            Path(p).expanduser().resolve()
            for p in os.environ.get("BENCHFLOW_PROFILES_PATH", "").split(os.pathsep)
            if p
        ]
        if any(path.is_relative_to(root) for root in roots):
            catalog = documents()
        else:
            local = next(
                (
                    directory
                    for directory in path.parents
                    if directory.name == "profiles"
                ),
                path.parent,
            )
            catalog = documents(local)
    key = raw.get("kind"), (raw.get("metadata") or {}).get("name")
    if key not in catalog:
        raise ValidationError(f"Unknown profile kind or name in {path}")
    return catalog[key].data


def named_document(
    name: str, kind: str | None = None, extra: Path | None = None
) -> ProfileDocument:
    selected = (
        {(key, name) for key, label in KINDS.items() if label == kind} if kind else None
    )
    matches = [
        doc
        for (_, doc_name), doc in documents(
            extra, kinds=(kind,) if kind else (), selected=selected
        ).items()
        if doc_name == name
    ]
    if not matches:
        raise ValidationError(f"Unknown {kind or 'configuration'} profile: {name}")
    if len(matches) > 1:
        raise ValidationError(f"Profile {name!r} occurs in several kinds. Use --kind.")
    return matches[0]
