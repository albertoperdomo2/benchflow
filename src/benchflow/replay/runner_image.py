"""Select one executable Linux image for every worker running a sealed experiment."""

import hashlib
import json
import re

from ..contracts import ValidationError
from . import images

INDEX = {
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
}
MANIFEST = {
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
}
_CONFIG = {
    "application/vnd.oci.image.config.v1+json",
    "application/vnd.docker.container.image.v1+json",
}
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_PLATFORM = re.compile(r"linux/[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)?")


def _digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _object(raw, label):
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise ValidationError(f"Invalid runner {label} JSON") from exc
    if not isinstance(value, dict):
        raise ValidationError(f"Invalid runner {label}")
    return value


def _verify_descriptor(raw, desc):
    if (
        not isinstance(desc, dict)
        or type(desc.get("size")) is not int
        or len(raw) != desc["size"]
        or _digest(raw) != desc.get("digest")
    ):
        raise ValidationError(
            "The runner image content differs from its OCI descriptor"
        )


def _select(index):
    if (
        index.get("schemaVersion") != 2
        or index.get("mediaType") not in {None, *INDEX}
        or not isinstance(index.get("manifests"), list)
    ):
        raise ValidationError("Invalid OCI runner image index")
    candidates = []
    for desc in index["manifests"]:
        if not isinstance(desc, dict):
            raise ValidationError("Invalid OCI runner index descriptor")
        platform = desc.get("platform") or {}
        if (
            isinstance(platform, dict)
            and desc.get("mediaType") in MANIFEST
            and platform.get("os") == "linux"
            and isinstance(platform.get("architecture"), str)
            and platform["architecture"] not in {"", "unknown"}
        ):
            candidates.append(desc)
    amd64 = [d for d in candidates if d["platform"]["architecture"] == "amd64"]
    generic = [d for d in amd64 if d["platform"].get("variant") in {None, "", "v1"}]
    chosen = generic or amd64 or candidates
    if len(chosen) != 1:
        raise ValidationError(
            "The runner index has no unambiguous Linux image. Supply one Linux image manifest digest."
        )
    desc = chosen[0]
    if (
        not _DIGEST.fullmatch(str(desc.get("digest")))
        or type(desc.get("size")) is not int
        or desc["size"] <= 0
    ):
        raise ValidationError("Invalid runner image descriptor in OCI index")
    return desc


def _platform(config, descriptor=None):
    if (
        config.get("os") != "linux"
        or not isinstance(config.get("architecture"), str)
        or config["architecture"] in {"", "unknown"}
    ):
        raise ValidationError("BenchFlow requires a Linux runner container image")
    variant = config.get("variant") or ""
    if descriptor:
        advertised = descriptor["platform"]
        if config["architecture"] != advertised["architecture"] or (
            variant and advertised.get("variant") and variant != advertised["variant"]
        ):
            raise ValidationError(
                "The runner image platform differs from its index descriptor"
            )
        variant = variant or advertised.get("variant") or ""
    if not isinstance(variant, str):
        raise ValidationError("Invalid Linux runner architecture variant")
    platform = "/".join(filter(None, ("linux", config["architecture"], variant)))
    if not _PLATFORM.fullmatch(platform):
        raise ValidationError("Invalid Linux runner architecture or variant")
    return platform


def pin_runner_image(reference: str) -> tuple[str, str, str]:
    """Return the individual image digest, Linux platform and original index proof."""
    images.check_reference(reference)
    source = (
        images.registry_transport(reference)
        if "@" in reference
        else f"docker://{reference}"
    )
    raw = images.skopeo("inspect", "--raw", source)
    if "@" in reference and _digest(raw) != reference.split("@")[1]:
        raise ValidationError(
            "Registry runner content differs from the requested digest"
        )
    original = _object(raw, "manifest")
    desc, proof = None, ""
    if original.get("mediaType") in INDEX or "manifests" in original:
        desc = _select(original)
        proof = raw.decode("utf-8")
        child = f"{images.image_repository(reference)}@{desc['digest']}"
        raw = images.skopeo("inspect", "--raw", images.registry_transport(child))
        _verify_descriptor(raw, desc)
    pinned = f"{reference.split('@')[0]}@{_digest(raw)}"
    manifest = _object(raw, "image manifest")
    config = manifest.get("config")
    if (
        manifest.get("schemaVersion") != 2
        or manifest.get("mediaType") not in {None, *MANIFEST}
        or not isinstance(manifest.get("layers"), list)
        or not isinstance(config, dict)
        or config.get("mediaType") not in _CONFIG
    ):
        raise ValidationError(
            "A runner must resolve to an OCI or Docker v2 image manifest"
        )
    body = images.skopeo(
        "inspect", "--raw", "--config", images.registry_transport(pinned)
    )
    _verify_descriptor(body, config)
    return pinned, _platform(_object(body, "configuration"), desc), proof


def verify_runner_selection(lock) -> str:
    """Return the proven index digest, if any, using only the archived metadata."""
    if (
        not isinstance(lock.runner_platform, str)
        or not _PLATFORM.fullmatch(lock.runner_platform)
        or not isinstance(lock.runner_index, str)
    ):
        raise ValidationError("Invalid sealed Linux runner platform")
    if not lock.runner_index:
        return ""
    data = lock.runner_index.encode("utf-8")
    desc = _select(_object(data, "index"))
    platform = desc["platform"]
    parts = lock.runner_platform.split("/")
    if (
        desc["digest"] != lock.runner_image.split("@")[1]
        or parts[1] != platform["architecture"]
        or (platform.get("variant") and parts[2:] != [platform["variant"]])
    ):
        raise ValidationError(
            "The sealed runner image or platform differs from its recorded index"
        )
    return _digest(data)


def verify_runner_config(config, platform):
    expected = platform.split("/")
    actual = _platform(config)
    if actual != platform and not (
        len(expected) == 3
        and not config.get("variant")
        and actual == "/".join(expected[:2])
    ):
        raise ValidationError(
            "The packed runner configuration differs from its sealed Linux platform"
        )


def runner_node_selector(platform: str) -> dict[str, str]:
    os_name, architecture, *_ = platform.split("/")
    return {"kubernetes.io/os": os_name, "kubernetes.io/arch": architecture}
