"""Portable integrity metadata for a resolved experiment and its execution inputs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any

from .models import ValidationError

SEALED_VERSION = "benchflow.io/v1alpha2"
LEGACY_VERSION = "benchflow.io/v1alpha1"
SHA256 = re.compile(r"[a-f0-9]{64}")


@dataclass(frozen=True)
class InputRequest:
    """An authoring-time repository, directory or file selected for a sealed plan."""

    kind: str
    location: str
    revision: str = ""
    cap: int | None = None


def fingerprint(value: Any) -> str:
    data = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(data).hexdigest()


def plan_fingerprint(raw: dict) -> str:
    return fingerprint({key: value for key, value in raw.items() if key != "replay"})


def source_fingerprint(raw: dict) -> str:
    # The logical selection survives a new mount of the same credential. The
    # per-document checksum still protects the exact locator and target Secret.
    body = {key: value for key, value in raw.items() if key != "replay"}
    if isinstance(target := body.get("target_cluster"), dict):
        body["target_cluster"] = {
            key: value for key, value in target.items() if key != "kubeconfig"
        }
    return fingerprint(body)


def bind_wire_digest(raw: dict) -> None:
    if "replay" in raw:
        raw["replay"]["plan_sha256"] = plan_fingerprint(raw)


@dataclass(frozen=True, slots=True)
class ReplayLock:
    version: int
    source_sha256: str
    runner_image: str
    runner_platform: str
    runner_index: str
    images: dict[str, str]
    git: dict
    platform: dict
    pipelines: dict[str, dict]
    inputs: dict
    digest: str

    @classmethod
    def create(
        cls,
        *,
        plan: dict,
        runner_image: str,
        runner_platform: str,
        runner_index: str,
        images: dict,
        git: dict,
        platform: dict,
        pipelines: dict,
        inputs: dict,
    ):
        fields = dict(
            version=1,
            source_sha256=source_fingerprint(plan),
            runner_image=runner_image,
            runner_platform=runner_platform,
            runner_index=runner_index,
            images=images,
            git=git,
            platform=platform,
            pipelines=pipelines,
            inputs=inputs,
        )
        return cls(**fields, digest=fingerprint(fields))

    @classmethod
    def from_plan(cls, raw: dict) -> ReplayLock | None:
        version = raw.get("api_version", raw.get("apiVersion", LEGACY_VERSION))
        if (
            "api_version" in raw
            and "apiVersion" in raw
            and raw["api_version"] != raw["apiVersion"]
        ):
            raise ValidationError("RunPlan API versions disagree")
        # dataclasses.asdict callers include the optional field as a JSON null.
        if version == LEGACY_VERSION and raw.get("replay") is None:
            return None
        if version != SEALED_VERSION:
            raise ValidationError(
                f"Unsupported RunPlan version or replay field: {version!r}"
            )
        lock = raw.get("replay")
        if (
            not isinstance(lock, dict)
            or type(lock.get("version")) is not int
            or lock["version"] != 1
        ):
            raise ValidationError("Sealed RunPlan requires replay metadata version 1")
        if lock.get("plan_sha256") != plan_fingerprint(raw):
            raise ValidationError("RunPlan content does not match replay.plan_sha256")
        fields = {
            key: value
            for key, value in lock.items()
            if key not in {"digest", "plan_sha256"}
        }
        if lock.get("digest") != fingerprint(fields):
            raise ValidationError("RunPlan replay digest mismatch")
        if not isinstance(fields.get("source_sha256"), str) or not SHA256.fullmatch(
            fields["source_sha256"]
        ):
            raise ValidationError("Invalid RunPlan replay source fingerprint")
        if not isinstance(fields.get("runner_image"), str) or not all(
            isinstance(fields.get(key), dict)
            for key in ("images", "git", "platform", "pipelines", "inputs")
        ):
            raise ValidationError("Invalid RunPlan replay dependencies")
        try:
            return cls(**fields, digest=lock["digest"])
        except TypeError as exc:
            raise ValidationError(
                "Unexpected fields in RunPlan replay metadata"
            ) from exc
