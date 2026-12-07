"""Portable metadata for a directory of benchmark evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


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
