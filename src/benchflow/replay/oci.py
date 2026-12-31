"""Portable OCI layouts that preserve the registry manifest and every child digest."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

from ..contracts import ValidationError
from ..contracts.replay import SHA256
from .images import registry_transport, skopeo
from .input_store import hash_stream
from .runner_image import INDEX as _INDEX, MANIFEST as _MANIFEST, verify_runner_config


def _regular(path: Path) -> None:
    if path.is_symlink() or not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise ValidationError(f"Missing or unsafe OCI file {path}")


def _json(path: Path) -> dict:
    _regular(path)
    try:
        payload = json.loads(path.read_bytes())
        if not isinstance(payload, dict):
            raise ValueError
        return payload
    except (ValueError, UnicodeError) as exc:
        raise ValidationError(f"Invalid OCI JSON in {path.name}") from exc


def image_path(reference: str, root: Path) -> Path:
    registry_transport(reference)
    digest = reference.split("@sha256:")[1]
    result = root / "images" / digest
    if root.is_symlink() or result.parent.is_symlink() or result.is_symlink():
        raise ValidationError("Invalid OCI image directory in replay pack")
    return result


def verify_layout(reference: str, layout: Path, *, runner_platform: str = "") -> None:
    if any(
        path.is_symlink()
        for path in (layout, layout / "blobs", layout / "blobs/sha256")
    ):
        raise ValidationError("Unsafe OCI blob directory")
    if _json(layout / "oci-layout").get("imageLayoutVersion") != "1.0.0":
        raise ValidationError("Unsupported replay OCI layout")
    index = _json(layout / "index.json")
    roots = index.get("manifests")
    if (
        not isinstance(roots, list)
        or len(roots) != 1
        or not isinstance(roots[0], dict)
        or roots[0].get("digest") != reference.split("@")[1]
    ):
        raise ValidationError("OCI layout root differs from the locked image")
    visited = set()

    def verify(desc):
        if not isinstance(desc, dict):
            raise ValidationError("Invalid OCI descriptor in replay pack")
        kind, digest, size = desc.get("mediaType"), desc.get("digest"), desc.get("size")
        if (
            not isinstance(digest, str)
            or not digest.startswith("sha256:")
            or not SHA256.fullmatch(digest[7:])
            or type(size) is not int
            or size < 0
        ):
            raise ValidationError("Invalid OCI content descriptor in replay pack")
        key = digest, size, kind
        if key in visited:
            return
        path = layout / "blobs/sha256" / digest[7:]
        _regular(path)
        with path.open("rb") as f:
            if hash_stream(f) != (digest[7:], size):
                raise ValidationError(f"OCI blob does not match digest {digest}")
        visited.add(key)
        if kind in _INDEX | _MANIFEST:
            manifest = _json(path)
            if manifest.get("schemaVersion") != 2:
                raise ValidationError("Unsupported OCI manifest schema in replay pack")
            if kind in _INDEX:
                entries = manifest.get("manifests")
            else:
                layers = manifest.get("layers")
                entries = (
                    [manifest.get("config"), *layers]
                    if isinstance(layers, list)
                    else None
                )
            if not isinstance(entries, list) or not entries:
                raise ValidationError("Incomplete OCI replay image")
            for child in entries:
                verify(child)

    if roots[0].get("mediaType") not in _INDEX | _MANIFEST:
        raise ValidationError("Unsupported replay OCI image type")
    verify(roots[0])
    if runner_platform:
        if roots[0]["mediaType"] not in _MANIFEST:
            raise ValidationError("A packed runner must be one individual Linux image")
        blobs = layout / "blobs/sha256"
        image = _json(blobs / roots[0]["digest"][7:])
        verify_runner_config(
            _json(blobs / image["config"]["digest"][7:]), runner_platform
        )


def write_layout(source: str, reference: str, layout: Path) -> None:
    # containers/image's dir transport preserves both Docker and OCI manifest bytes.
    # An automatic Docker-to-OCI conversion would change the locked digest.
    layout.mkdir(parents=True)
    blobs = layout / "blobs/sha256"
    blobs.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=layout) as temp:
        dest = Path(temp)
        skopeo("copy", "--all", "--preserve-digests", source, f"dir:{dest}")
        manifest_file = dest / "manifest.json"
        manifest = _json(manifest_file)
        with manifest_file.open("rb") as f:
            sha, size = hash_stream(f)
        if f"sha256:{sha}" != reference.split("@")[1]:
            raise ValidationError(f"Downloaded OCI manifest differs from {reference}")
        kind = manifest.get("mediaType")
        if not kind:
            kind = (
                "application/vnd.oci.image.index.v1+json"
                if "manifests" in manifest
                else "application/vnd.oci.image.manifest.v1+json"
            )
        for item in dest.iterdir():
            if item.name == "version" or item.name.startswith("signature-"):
                continue
            _regular(item)
            with item.open("rb") as f:
                digest, _ = hash_stream(f)
            item.replace(blobs / digest)
    (layout / "oci-layout").write_text(json.dumps({"imageLayoutVersion": "1.0.0"}))
    descriptor = {
        "mediaType": kind,
        "digest": "sha256:" + sha,
        "size": size,
        "annotations": {"org.opencontainers.image.ref.name": "replay"},
    }
    (layout / "index.json").write_text(
        json.dumps({"schemaVersion": 2, "manifests": [descriptor]})
    )
    verify_layout(reference, layout)


def export_image(reference: str, directory: Path, cache: Path) -> None:
    layout = image_path(reference, directory)
    if layout.exists():
        verify_layout(reference, layout)
        return
    local = image_path(reference, cache)
    if local.exists():
        verify_layout(reference, local)
        layout.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local, layout, symlinks=True)
    elif os.environ.get("BENCHFLOW_REPLAY_OFFLINE", "").lower() in {"1", "yes", "true"}:
        raise ValidationError(f"Missing offline OCI layout for {reference}")
    else:
        write_layout(registry_transport(reference), reference, layout)
