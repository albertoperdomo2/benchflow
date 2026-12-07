from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class MetricSample:
    key: str
    value: float
    step: int
    timestamp: int


class ResultReader(ABC):
    """Locate a tool's native JSON files and interpret their recorded measurements."""

    filenames: tuple[str, ...]
    split_pattern: str | None = None

    def files(
        self, source: Path, *, allow_custom_name: bool = False
    ) -> tuple[Path, ...]:
        if source.is_file():
            return (source,)
        if not source.is_dir():
            return ()
        for name in self.filenames:
            path = source / name
            if path.is_file():
                return (path,)
        if self.split_pattern:
            splits = tuple(
                sorted(
                    path for path in source.glob(self.split_pattern) if path.is_file()
                )
            )
            if splits:
                return splits
        if allow_custom_name:
            candidates = tuple(path for path in source.glob("*.json") if path.is_file())
            if len(candidates) == 1:
                return candidates
        return ()

    def bundle_name(self, path: Path) -> str:
        if path.name in self.filenames or (
            self.split_pattern and path.match(self.split_pattern)
        ):
            return path.name
        return self.filenames[0]

    @abstractmethod
    def read(self, path: Path) -> dict:
        """Read a native result file, raising ValidationError for an invalid payload."""

    @abstractmethod
    def samples(
        self, path: Path, timestamp: int, *, partial: bool = False
    ) -> Iterator[MetricSample]:
        """Yield recorded metric names, values and load steps."""
