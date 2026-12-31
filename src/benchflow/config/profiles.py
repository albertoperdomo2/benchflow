"""Load named profiles from installed assets and additional catalog directories."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..contracts.models import ValidationError
from ..resources import builtin_profiles, checkout_profiles


AIPERF_REPORT_PROFILE = "cpu-kv-offload"

KINDS = {
    "DeploymentProfile": "deployment",
    "BenchmarkProfile": "benchmark",
    "MetricsProfile": "metrics",
    "ReportMetricsProfile": "report-metrics",
}


def read_document(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
        if text.lstrip()[:1] in ("{", "["):
            # YAML reads a JSON number such as 1e-09 as a string.
            try:
                return json.loads(text)
            except ValueError:
                pass
        return yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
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


def unknown_profile(kind: str | None, name: str) -> ValidationError:
    return ValidationError(
        f"Unknown {kind or 'configuration'} profile: {name}",
        code="not_found",
        next_command="bflow profiles list" + (f" --kind {kind}" if kind else ""),
    )


@dataclass(frozen=True)
class ProfileDocument:
    path: Path
    root: Path
    data: dict


def _roots(
    extra: Path | None, file: Path | None = None
) -> tuple[list[Path], Path | None]:
    directory = extra or os.environ.get("BENCHFLOW_PROFILES_DIR")
    user = (
        [Path(directory)]
        if directory
        else [
            Path(p)
            for p in os.environ.get("BENCHFLOW_PROFILES_PATH", "").split(os.pathsep)
            if p
        ]
    )
    installed = [checkout_profiles(), builtin_profiles()]
    roots = [p.expanduser().resolve() for p in [*user, *installed] if p is not None]
    siblings = None
    if file is not None and not any(file.is_relative_to(root) for root in roots):
        # A directly opened file may inherit from other files beside it. Recurse
        # only within a named catalog, never throughout an arbitrary parent like /tmp.
        nearby = next((p for p in file.parents if p.name == "profiles"), None)
        if nearby is None:
            siblings = nearby = file.parent
        roots.insert(len(user), nearby)
    # An explicit path or a symlink can identify a catalog already in the list.
    return list(dict.fromkeys(roots)), siblings


def _documents(
    extra: Path | None,
    kinds: tuple[str, ...],
    selected: set[tuple[str, str]] | None,
    file: Path | None = None,
) -> dict[tuple[str, str], ProfileDocument]:
    packaged = builtin_profiles().resolve()
    roots, siblings = _roots(extra, file)
    # Candidates are ordered from highest to lowest priority. Keep lower
    # definitions available for a same-name child that extends its base.
    source: dict[tuple[str, str], list[ProfileDocument]] = {}
    seen: set[Path] = set()
    explicit: ProfileDocument | None = None
    for root in roots:
        if not root.is_dir():
            raise ValidationError(f"Profiles directory does not exist: {root}")
        search = root.glob if root == siblings else root.rglob
        for path in sorted([*search("*.yaml"), *search("*.yml")]):
            directory = path.relative_to(root).parts[0]
            if (
                kinds
                and root == packaged
                and directory in KINDS.values()
                and directory not in kinds
            ):
                continue
            physical = path.resolve()
            if physical in seen:
                continue
            seen.add(physical)
            raw = read_mapping(path)
            kind = raw.get("kind")
            if kind not in KINDS or (kinds and KINDS[kind] not in kinds):
                continue
            metadata = raw.get("metadata")
            name = metadata.get("name") if isinstance(metadata, dict) else None
            if not isinstance(name, str) or not name.strip():
                if selected is not None:
                    continue
                raise ValidationError(f"{path} needs a nonempty metadata.name")
            document = ProfileDocument(path, root, raw)
            source.setdefault((kind, name), []).append(document)
            if physical == file:
                explicit = document

    resolved: dict[Path, ProfileDocument] = {}

    def resolve(
        current: ProfileDocument, trail: tuple[ProfileDocument, ...]
    ) -> ProfileDocument:
        if current.path in resolved:
            return resolved[current.path]
        raw = current.data
        kind, name = raw["kind"], raw["metadata"]["name"]
        if any(ancestor.path == current.path for ancestor in trail):
            chain = " -> ".join(d.data["metadata"]["name"] for d in (*trail, current))
            raise ValidationError(f"{kind} inheritance cycle: {chain}")
        versions = source[kind, name]
        by_root = {}
        for candidate in versions:
            if other := by_root.get(candidate.root):
                raise ValidationError(
                    f"Duplicate {kind} {name!r} in {other} and {candidate.path}"
                )
            by_root[candidate.root] = candidate.path
        if "extends" in raw:
            parent = raw["extends"]
            if not isinstance(parent, str) or not parent.strip():
                raise ValidationError(
                    f"{current.path}: extends must name one parent profile"
                )
            if parent == name:
                index = versions.index(current) + 1
                parent_doc = versions[index] if index < len(versions) else current
            else:
                parents = source.get((kind, parent))
                if not parents:
                    raise ValidationError(
                        f"Unknown parent {kind} {parent!r} for {name!r}"
                    )
                parent_doc = parents[0]
            base = resolve(parent_doc, (*trail, current))
            if not isinstance(raw.get("spec", {}), dict):
                raise ValidationError(f"Expected a spec mapping in {current.path}")
            raw = {k: v for k, v in raw.items() if k != "extends"}
            raw["spec"] = _merge(base.data["spec"], raw.get("spec", {}))
        if not isinstance(raw.get("spec"), dict):
            raise ValidationError(f"Expected a spec mapping in {current.path}")
        result = ProfileDocument(current.path, current.root, raw)
        resolved[current.path] = result
        return result

    if file is not None:
        if explicit is None:
            raise ValidationError(f"Unknown profile kind or name in {file}")
        return {
            (explicit.data["kind"], explicit.data["metadata"]["name"]): resolve(
                explicit, ()
            )
        }
    return {
        key: resolve(versions[0], ())
        for key, versions in source.items()
        if selected is None or key in selected
    }


def documents(
    extra: Path | None = None,
    *,
    kinds: tuple[str, ...] = (),
    selected: set[tuple[str, str]] | None = None,
) -> dict[tuple[str, str], ProfileDocument]:
    return _documents(extra, kinds, selected)


def file_document(path: Path, extra: Path | None = None) -> dict:
    raw = read_mapping(path)
    if "extends" not in raw:
        return raw
    kind = raw.get("kind")
    if kind not in KINDS:
        raise ValidationError(f"Unknown profile kind in {path}")
    docs = _documents(extra, (KINDS[kind],), set(), path.resolve())
    return next(iter(docs.values())).data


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
        raise unknown_profile(kind, name)
    if len(matches) > 1:
        raise ValidationError(f"Profile {name!r} occurs in several kinds. Use --kind.")
    return matches[0]
