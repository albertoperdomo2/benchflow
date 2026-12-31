"""Resolve registry references once and enforce the resulting digests during rendering."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess

from ..contracts import ValidationError

_REFERENCE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]*(?:@sha256:[0-9a-f]{64})?")


def image_repository(reference: str) -> str:
    name = reference.split("@")[0]
    prefix, slash, image = name.rpartition("/")
    return prefix + slash + image.split(":")[0]


def check_reference(reference: str, *, pinned=False) -> None:
    if (
        not isinstance(reference, str)
        or not _REFERENCE.fullmatch(reference)
        or "://" in reference
        or "//" in reference
        or reference.endswith(("/", ":"))
        or (pinned and "@" not in reference)
    ):
        raise ValidationError(
            f"Expected {'a SHA-256 image digest' if pinned else 'a container image reference'}: {reference!r}"
        )


def skopeo(*args: str) -> bytes:
    if not shutil.which("skopeo"):
        raise ValidationError(
            "Install skopeo to resolve image tags or copy images for offline replay",
            code="missing_tool",
        )
    result = subprocess.run(["skopeo", *args], capture_output=True)
    if result.returncode:
        raise ValidationError(
            f"skopeo {args[0]} failed: {result.stderr.decode(errors='replace').strip()}"
        )
    return result.stdout


def pin_image(reference: str) -> str:
    check_reference(reference)
    if "@" in reference:
        return reference
    manifest = skopeo("inspect", "--raw", f"docker://{reference}")
    return f"{reference}@sha256:{hashlib.sha256(manifest).hexdigest()}"


def registry_transport(reference: str) -> str:
    check_reference(reference, pinned=True)
    return f"docker://{image_repository(reference)}@{reference.split('@')[1]}"


def image_fields(value):
    """Yield the actual image fields in Kubernetes resources, including init containers."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "image" and isinstance(child, str) and child:
                yield value, key
            else:
                yield from image_fields(child)
    elif isinstance(value, list):
        for child in value:
            yield from image_fields(child)


def apply_image_pins(documents, pins: dict[str, str]) -> None:
    known = set(pins.values())
    for obj, key in image_fields(documents):
        reference = obj[key]
        if reference in pins:
            obj[key] = pins[reference]
        elif reference not in known:
            raise ValidationError(
                f"Rendered container image {reference!r} is missing from this RunPlan's replay lock"
            )
