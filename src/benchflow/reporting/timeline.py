"""One elapsed-time origin for every series and phase in a local report."""

import json
from collections.abc import Iterable
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path

from ..contracts import ValidationError
from ..json_io import read_object


def recorded_window(index: dict, summary: dict, window: dict | None) -> tuple[str, str]:
    def recorded(bound: str) -> str:
        field = f"benchmark_{bound}_time"
        return str(
            (window or {}).get(bound) or index.get(field) or summary.get(field) or ""
        )

    return recorded("start"), recorded("end")


def start_timestamp(value: str) -> float | None:
    if not value:
        return None
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(f"Invalid benchmark start time: {value!r}") from exc
    return (stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)).timestamp()


def _earliest(values: Iterable[object]) -> float | None:
    earliest = None
    for value in values:
        try:
            timestamp = float(value)
        except (TypeError, ValueError):
            continue
        if isfinite(timestamp) and (earliest is None or timestamp < earliest):
            earliest = timestamp
    return earliest


def archive_origin(
    directory: Path, window: dict | None, *, phase_starts: Iterable[object] = ()
) -> float | None:
    """Use the recorded window, then native phase starts, then the earliest archived sample."""

    def document(name: str) -> dict:
        path = directory / name
        return read_object(path) if path.is_file() else {}

    start, _ = recorded_window(
        document("archive_index.json"), document("metrics_summary.json"), window
    )
    if start:
        return start_timestamp(start)
    phase = _earliest(phase_starts)
    if phase is not None:
        return phase

    def samples():
        for path in (directory / "raw").glob("*.json"):
            if not path.is_file() or not path.resolve().is_relative_to(
                directory.resolve()
            ):
                continue
            try:
                rows = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                continue  # An incomplete archive can still contain usable series.
            if isinstance(rows, list):
                yield from (
                    row.get("timestamp") for row in rows if isinstance(row, dict)
                )

    return _earliest(samples())


def elapsed_minutes(timestamp: float, origin: float) -> float:
    return (timestamp - origin) / 60.0
