"""One local input to a comparison, with its display identity and evidence paths."""

from dataclasses import dataclass
from pathlib import Path

from ..contracts import BundleManifest


@dataclass(frozen=True)
class ComparisonRun:
    root: Path
    manifest: BundleManifest
    label: str

    def evidence(self, key: str) -> Path | None:
        location = self.manifest.evidence.get(key)
        return self.root / location if location else None

    def matches_baseline(self, value: str) -> bool:
        if value in {self.label, self.manifest.version_label, self.root.name}:
            return True
        try:
            return Path(value).expanduser().resolve() == self.root
        except (OSError, RuntimeError):
            return False

    @property
    def partial(self) -> bool:
        return self.manifest.outcome in {"failed", "cancelled", "killed"}
