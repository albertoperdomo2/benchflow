"""Portable metadata for a directory of benchmark evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from .models import ValidationError


FINALIZED_AT_TAG = "benchflow.finalized_at"


def measurement_times(start: str, end: str) -> tuple[datetime, datetime]:
    try:
        start_time = datetime.fromisoformat(start)
        end_time = datetime.fromisoformat(end)
    except (TypeError, ValueError):
        raise ValidationError(
            "Measurement start and end must be ISO 8601 timestamps"
        ) from None
    if start_time.tzinfo is None or end_time.tzinfo is None:
        raise ValidationError(
            "Measurement timestamps require a time zone, such as Z or +00:00"
        )
    if end_time < start_time:
        raise ValidationError("Measurement end precedes start")
    return start_time.astimezone(timezone.utc), end_time.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class BundleManifest:
    producer: str
    tool: str
    evidence: dict[str, str]
    schema_version: int = 1
    model: str | None = None
    version_label: str | None = None
    accelerator: str | None = None
    gpu_count: int | None = None
    replicas: int | None = None
    tp: int | None = None
    outcome: str | None = None
    steps: dict[str, str] = field(default_factory=dict)
    error_summary: str | None = None
    measurement_window: dict[str, str] = field(default_factory=dict)
    grafana: dict[str, str] = field(default_factory=dict)
    params: dict[str, str] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    mlflow_lifecycle: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            key: value
            for key, value in asdict(self).items()
            if value is not None and (value != {} or key == "evidence")
        }
