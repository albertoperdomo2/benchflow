"""Freeze and verify the external router chart and the images inherited by a recipe."""

from __future__ import annotations

import os
import re
import tempfile
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import urlsplit

from ..cluster import require_command, run_command
from ..contracts import ValidationError
from ..contracts.replay import SHA256
from .git import checkout_commit
from .images import image_fields
from .input_store import cache_root, store_stream, verified_blob

_CHART_PATH = "router-chart.tgz"


def _chart_coordinates(source: str, version: str) -> None:
    if not isinstance(source, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._:/-]*", source
    ):
        raise ValidationError(
            "Expected a Helm chart reference without credentials or flags"
        )
    url = urlsplit(source)
    if url.scheme not in {"oci", "https"} or not url.netloc or not url.path.strip("/"):
        raise ValidationError(
            "Sealing an llm-d router requires its full OCI or HTTPS chart URL"
        )
    if not isinstance(version, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._+-]*", version
    ):
        raise ValidationError("Expected an explicit llm-d router chart version")


def validate_chart(git: dict) -> None:
    if not git:
        return
    chart = git.get("chart")
    if not isinstance(chart, dict) or set(chart) != {
        "source",
        "version",
        "path",
        "sha256",
        "size",
    }:
        raise ValidationError("Sealed llm-d source requires a router chart manifest")
    _chart_coordinates(chart["source"], chart["version"])
    if (
        chart["path"] != _CHART_PATH
        or not isinstance(chart["sha256"], str)
        or not SHA256.fullmatch(chart["sha256"])
        or type(chart["size"]) is not int
        or chart["size"] < 1
    ):
        raise ValidationError(
            "Invalid size, SHA-256 or path in the sealed llm-d chart manifest"
        )


def _pull_chart(
    source: str, version: str, root: Path, expected: dict | None = None
) -> dict:
    _chart_coordinates(source, version)
    if os.environ.get("BENCHFLOW_REPLAY_OFFLINE", "").lower() in {"1", "true", "yes"}:
        raise ValidationError(
            "Cannot fetch the llm-d router chart in offline replay. Import its verified replay pack."
        )
    require_command("helm")
    with tempfile.TemporaryDirectory(prefix="bflow-router-chart-") as directory:
        run_command(
            ["helm", "pull", source, "--version", version, "--destination", directory],
            capture_output=True,
        )
        archives = list(Path(directory).glob("*.tgz"))
        if len(archives) != 1 or archives[0].is_symlink() or not archives[0].is_file():
            raise ValidationError("Helm must return one router chart archive")
        with archives[0].open("rb") as stream:
            row = store_stream(stream, root, _CHART_PATH, expected)
    return {**row, "source": source, "version": version}


def chart_blob(git: dict, directory: Path | None = None) -> Path:
    validate_chart(git)
    row = git["chart"]
    root = cache_root(directory)
    path = root / "blobs/sha256" / row["sha256"]
    if not path.exists() and not path.is_symlink():
        _pull_chart(row["source"], row["version"], root, row)
    return verified_blob(root, row)


def prepare_llmd(
    plan, git: dict, cache_dir: Path, *, charts: dict | None = None
) -> tuple[dict, list[str]]:
    from ..deploy.llmd import _llmd_router_chart_settings, _render_checkout
    from ..kube import target_plan
    from ..platforms import platform_for

    with tempfile.TemporaryDirectory(prefix="bflow-seal-llmd-") as directory:
        work = Path(directory)
        checkout = work / "llm-d"
        revision = checkout_commit(
            git["url"], git["commit"], checkout, directory=cache_dir
        )
        source, version = _llmd_router_chart_settings(checkout, plan.deployment.gateway)
        key = source, version
        if charts is not None and key in charts:
            chart = charts[key]
        else:
            chart = _pull_chart(source, version, cache_dir)
            if charts is not None:
                charts[key] = chart
        git = {**git, "chart": chart}
        locked_path = chart_blob(git, cache_dir)
        context = (
            target_plan(plan)
            if platform_for(plan).render_needs_target(plan)
            else nullcontext(plan)
        )
        with context as scoped:
            docs = _render_checkout(
                scoped, work, checkout, revision, chart_path=locked_path
            )
    return git, sorted({entry[key] for entry, key in image_fields(docs)})


def export_chart(git: dict, directory: Path, cache_dir: Path | None = None) -> None:
    if git:
        with chart_blob(git, cache_dir).open("rb") as stream:
            store_stream(stream, directory, _CHART_PATH, git["chart"])


def verify_chart(git: dict, directory: Path) -> None:
    if git:
        validate_chart(git)
        verified_blob(directory, git["chart"])


def _kustomize_inputs(config):
    for field in (
        "resources",
        "bases",
        "components",
        "generators",
        "transformers",
        "configurations",
        "crds",
        "validators",
    ):
        for name in config.get(field, []):
            yield field, name
    for field in ("patches", "patchesJson6902", "replacements"):
        for entry in config.get(field, []):
            if isinstance(entry, dict) and "path" in entry:
                yield field, entry["path"]
    for entry in config.get("patchesStrategicMerge", []):
        if (
            isinstance(entry, str)
            and "\n" not in entry
            and not entry.lstrip().startswith("{")
        ):
            yield "patchesStrategicMerge", entry
    if isinstance(config.get("openapi"), dict) and "path" in config["openapi"]:
        yield "openapi", config["openapi"]["path"]
    # Built-in generator and patch specifications can also be external YAML files.
    if "path" in config:
        yield "path", config["path"]
    for generator in [
        config,
        *config.get("configMapGenerator", []),
        *config.get("secretGenerator", []),
    ]:
        for entry in generator.get("files", []):
            yield "files", entry.split("=", 1)[-1]
        for name in generator.get("envs", []):
            yield "envs", name
        if name := generator.get("env"):
            yield "env", name


def verify_local_overlays(checkout: Path, overlays: list[Path]) -> None:
    """Kustomize accepts remote bases and file URLs even in a local directory."""
    from ..config.profiles import read_mapping

    root = checkout.resolve()
    pending = list(overlays)
    visited = set()
    while pending:
        path = pending.pop().resolve()
        if path in visited:
            continue
        visited.add(path)
        if path.is_dir():
            manifest = next(
                (
                    path / name
                    for name in (
                        "kustomization.yaml",
                        "kustomization.yml",
                        "Kustomization",
                    )
                    if (path / name).is_file()
                ),
                None,
            )
        else:
            manifest = path
        if manifest is None or not manifest.resolve().is_relative_to(root):
            raise ValidationError(
                f"Sealed Kustomize overlay must be inside the llm-d checkout: {path}"
            )
        config = read_mapping(manifest)
        for field, name in _kustomize_inputs(config):
            if not isinstance(name, str) or not name:
                raise ValidationError(f"Invalid Kustomize {field} in {manifest}")
            member = (manifest.parent / name).resolve()
            if not member.is_relative_to(root) or not member.exists():
                raise ValidationError(
                    f"Sealed llm-d Kustomize {field} must be included in the recipe commit: {name}"
                )
            if member.is_dir() or field in {"generators", "transformers", "validators"}:
                pending.append(member)
