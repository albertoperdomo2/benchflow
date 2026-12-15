"""Installed resources and the checkout used to author BenchFlow profiles."""

import json
import tomllib
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname


def builtin_profiles() -> Path:
    return Path(__file__).with_name("assets") / "profiles"


def _checkout_profiles(root: Path) -> Path | None:
    profiles = root / "profiles"
    if not (root / "src/benchflow/__init__.py").is_file() or not profiles.is_dir():
        return None
    try:
        with (root / "pyproject.toml").open("rb") as stream:
            project = tomllib.load(stream).get("project")
    except (OSError, ValueError):
        return None
    if isinstance(project, dict) and project.get("name") == "benchflow":
        return profiles.resolve()
    return None


def checkout_profiles() -> Path | None:
    """Prefer the checkout being edited, then the checkout used for installation."""
    cwd = Path.cwd()
    for root in (cwd, *cwd.parents):
        profiles = _checkout_profiles(root)
        if profiles is not None:
            return profiles

    # Editable installs and a source tree on PYTHONPATH import src/benchflow.
    profiles = _checkout_profiles(Path(__file__).resolve().parents[2])
    if profiles is not None:
        return profiles
    # pip install /path/to/benchflow records its source directory (PEP 610).
    # An index install or wheel file has no source directory to follow.
    try:
        info = json.loads(
            metadata.distribution("benchflow").read_text("direct_url.json") or "{}"
        )
        if not isinstance(info, dict) or not isinstance(info.get("dir_info"), dict):
            return None
        url = urlsplit(info.get("url", ""))
        if url.scheme == "file" and url.netloc in ("", "localhost"):
            root = Path(url2pathname(url.path))
            if root.is_absolute():
                return _checkout_profiles(root)
    except (metadata.PackageNotFoundError, OSError, TypeError, ValueError):
        pass
    return None


def tekton_assets() -> Path:
    return Path(__file__).with_name("assets") / "tekton"
