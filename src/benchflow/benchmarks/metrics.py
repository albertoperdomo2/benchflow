"""Read the recorded metric history or derive samples from native benchmark results."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

from ..contracts import BundleManifest, ValidationError
from .readers import MetricSample, get_result_reader

logger = logging.getLogger(__name__)
METRIC_HISTORY_PATH = "metadata/mlflow-metrics.json"


def metric_history_path(root: Path, manifest: BundleManifest) -> Path:
    return (
        root
        / manifest.evidence.get("metadata", "metadata")
        / Path(METRIC_HISTORY_PATH).name
    )


def read_metric_history(
    root: Path, manifest: BundleManifest, *, default_timestamp: int = 0
) -> Iterator[MetricSample]:
    """Recover exact archived history or derive load steps from the raw benchmark."""
    history = metric_history_path(root, manifest)
    if history.exists():
        try:
            rows = json.loads(history.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                raise ValueError("expected an array of metric samples")
            for row in rows:
                if not isinstance(row["key"], str) or not row["key"]:
                    raise ValueError("invalid metric key")
                if type(row["step"]) is not int or type(row["timestamp"]) is not int:
                    raise ValueError("expected integer metric step and timestamp")
                yield MetricSample(
                    row["key"], float(row["value"]), row["step"], row["timestamp"]
                )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError(
                f"Invalid metric history at {history}: {exc}"
            ) from exc
        return

    location = manifest.evidence.get("benchmark")
    reader = get_result_reader(manifest.tool)
    if reader is None or location is None:
        return
    partial = manifest.outcome in {"failed", "cancelled", "killed"}
    for path in reader.files(root / location):
        try:
            yield from reader.samples(path, default_timestamp, partial=partial)
        except (ValidationError, TypeError, ValueError) as exc:
            if not partial:
                raise
            logger.warning(
                "Cannot extract metrics from partial benchmark output %s: %s", path, exc
            )
