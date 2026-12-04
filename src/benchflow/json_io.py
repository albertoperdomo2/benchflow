"""JSON object validation shared by on-disk bundle and benchmark readers."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .contracts import ValidationError


def read_object(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValidationError(f"Invalid JSON in {path}: {exc}") from exc
    except OSError as exc:
        raise ValidationError(f"Cannot read JSON from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"Expected a JSON object in {path}")
    return data


def write_object(path: Path, data: dict) -> None:
    """Replace a JSON record durably without exposing a partial write to other steps."""
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)
