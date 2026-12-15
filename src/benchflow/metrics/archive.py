"""Resume the completed queries of the same bundle collection and measurement window."""

import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..contracts import ValidationError
from ..json_io import write_object


def _file(directory: Path, relative: str) -> Path:
    path = directory / relative
    if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
        raise ValidationError(
            "Metrics archive files must remain within their directory"
        )
    return path


def _read(directory: Path, name: str) -> dict:
    path = _file(directory, name)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


@dataclass
class ArchivedQueries:
    directory: Path
    summary: dict
    index: dict
    resolved: dict
    completed: set[str]

    @classmethod
    def read(cls, directory: Path, queries: dict[str, str]):
        summary = _read(directory, "metrics_summary.json")
        index = _read(directory, "archive_index.json")
        resolved = _read(directory, "resolved_queries.json")
        if not (
            isinstance(summary.get("queries"), dict)
            and isinstance(summary.get("failures"), dict)
            and isinstance(index.get("metrics"), dict)
            and isinstance(summary.get("collection_end_time"), str)
        ):
            return cls(directory, summary, index, resolved, set())
        completed = {
            name
            for name in queries
            if name in summary.get("queries", {})
            and name not in summary.get("failures", {})
            and name in index.get("metrics", {})
            and name in resolved
            and all(
                _file(directory, f"{part}/{name}.json").is_file()
                for part in ("raw", "prometheus")
            )
        }
        return cls(directory, summary, index, resolved, completed)

    def include_in(self, directory: Path) -> None:
        """Include prior successful responses in the new archive before PVC cleanup."""
        if not self.completed:
            return
        directory.mkdir(parents=True, exist_ok=True)
        summary = _read(directory, "metrics_summary.json") or dict(self.summary)
        index = _read(directory, "archive_index.json") or dict(self.index)
        resolved = _read(directory, "resolved_queries.json") or dict(self.resolved)
        for name in self.completed:
            for part in ("raw", "prometheus"):
                destination = _file(directory, f"{part}/{name}.json")
                destination.parent.mkdir(exist_ok=True)
                shutil.copyfile(
                    _file(self.directory, f"{part}/{name}.json"), destination
                )
            summary.setdefault("queries", {})[name] = self.summary["queries"][name]
            summary.setdefault("failures", {}).pop(name, None)
            index.setdefault("metrics", {})[name] = self.index["metrics"][name]
            resolved[name] = self.resolved[name]
        summary["query_context"] = {
            **self.summary.get("query_context", {}),
            **summary.get("query_context", {}),
        }
        end = max(
            (self.summary["collection_end_time"], summary["collection_end_time"]),
            key=datetime.fromisoformat,
        )
        summary["collection_end_time"] = index["collection_end_time"] = end
        write_object(directory / "metrics_summary.json", summary)
        write_object(directory / "archive_index.json", index)
        write_object(directory / "resolved_queries.json", resolved)
