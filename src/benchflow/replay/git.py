"""Immutable llm-d source checkouts and portable Git bundles."""

from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit

from ..cluster import require_command, run_command
from ..contracts import ValidationError
from .input_store import cache_root

COMMIT = re.compile(r"[a-f0-9]{40}(?:[a-f0-9]{24})?")


def validate_git_source(url: str) -> None:
    if not isinstance(url, str) or not url or url.startswith("-") or "::" in url:
        raise ValidationError("Invalid llm-d Git repository")
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"https", "ssh", "file", ""}
        or parsed.password
        or parsed.query
        or parsed.fragment
        or (parsed.scheme == "https" and parsed.username)
    ):
        raise ValidationError(
            "Use a Git repository without embedded credentials or query parameters"
        )


def _git(*args: str, cwd: Path | None = None) -> str:
    require_command("git")
    return run_command(["git", *args], cwd=cwd, capture_output=True).stdout.strip()


def resolve_commit(url: str, ref: str) -> str:
    validate_git_source(url)
    if COMMIT.fullmatch(ref):
        return ref
    if not ref or ref.startswith("-") or any(char in ref for char in " *?:[~^\\"):
        raise ValidationError(f"Invalid llm-d Git ref {ref!r}")
    refs = (
        [ref]
        if ref.startswith("refs/") or ref == "HEAD"
        else [f"refs/heads/{ref}", f"refs/tags/{ref}"]
    )
    patterns = [
        *refs,
        *(f"{name}^{{}}" for name in refs if name.startswith("refs/tags/")),
    ]
    entries = {}
    for line in _git("ls-remote", "--", url, *patterns).splitlines():
        commit, name = line.split("\t", 1)
        if name in patterns:
            entries[name] = commit
    matches = {
        entries.get(name + "^{}", entries[name]) for name in refs if name in entries
    }
    if len(matches) != 1 or not COMMIT.fullmatch(next(iter(matches), "")):
        raise ValidationError(
            f"Cannot resolve {ref!r} to one llm-d Git commit in {url}; specify the full branch, tag or commit"
        )
    return matches.pop()


def _bundle_path(commit: str, directory: Path) -> Path:
    if not COMMIT.fullmatch(commit):
        raise ValidationError("Invalid locked Git commit")
    path = directory / "git" / (commit + ".bundle")
    if directory.is_symlink() or path.parent.is_symlink() or path.is_symlink():
        raise ValidationError("A replay Git bundle must be a regular file in its cache")
    return path


def checkout_commit(
    url: str, commit: str, destination: Path, *, directory: Path | None = None
) -> str:
    """Fetch only the recorded commit or take it from a local replay bundle."""
    validate_git_source(url)
    bundle = _bundle_path(commit, cache_root(directory))
    _git("init", "--quiet", str(destination))
    if not bundle.exists() and os.environ.get(
        "BENCHFLOW_REPLAY_OFFLINE", ""
    ).lower() in {"1", "yes", "true"}:
        raise ValidationError(
            f"Missing llm-d bundle for {commit} in the offline replay cache"
        )
    source, ref = (
        (str(bundle), "refs/heads/replay") if bundle.exists() else (url, commit)
    )
    _git(
        "-c",
        "fetch.fsckObjects=true",
        "fetch",
        "--quiet",
        "--no-tags",
        "--",
        source,
        ref,
        cwd=destination,
    )
    actual = _git("rev-parse", "FETCH_HEAD^{commit}", cwd=destination)
    if actual != commit:
        raise ValidationError(
            f"Fetched llm-d revision differs from the sealed commit {commit}"
        )
    _git("checkout", "--quiet", "--detach", actual, cwd=destination)
    return actual


def verify_git(pins: dict, directory: Path) -> None:
    if not pins:
        return
    path = _bundle_path(pins["commit"], directory)
    if not path.is_file():
        raise ValidationError(f"Missing llm-d source bundle for {pins['commit']}")
    with tempfile.TemporaryDirectory() as work:
        repo = Path(work)
        _git("init", "--quiet", "--bare", str(repo))
        _git("bundle", "verify", str(path.resolve()), cwd=repo)
        _git(
            "-c",
            "fetch.fsckObjects=true",
            "fetch",
            "--quiet",
            str(path.resolve()),
            "refs/heads/replay",
            cwd=repo,
        )
        if _git("rev-parse", "FETCH_HEAD^{commit}", cwd=repo) != pins["commit"]:
            raise ValidationError(
                "Git bundle does not contain the recorded llm-d commit"
            )


def export_git(pins: dict, directory: Path, *, cache_dir: Path | None = None) -> None:
    if not pins:
        return
    commit = pins["commit"]
    path = _bundle_path(commit, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify_git(pins, directory)
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        repo = Path(temp) / "recipe"
        checkout_commit(pins["url"], commit, repo, directory=cache_dir)
        _git("update-ref", "refs/heads/replay", commit, cwd=repo)
        built = Path(temp) / "replay.bundle"
        _git("bundle", "create", str(built.resolve()), "refs/heads/replay", cwd=repo)
        os.replace(built, path)
