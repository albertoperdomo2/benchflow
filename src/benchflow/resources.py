"""Installed resources used by command-line and in-cluster entry points."""

from pathlib import Path


def builtin_profiles() -> Path:
    return Path(__file__).with_name("assets") / "profiles"


def tekton_assets() -> Path:
    return Path(__file__).with_name("assets") / "tekton"
