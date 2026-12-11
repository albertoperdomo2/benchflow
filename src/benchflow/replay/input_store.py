"""Content-addressed files and immutable snapshots used by sealed workers."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path, PurePosixPath

from ..contracts import ValidationError


_SHA = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_BLOCK = 4 * 1024 * 1024


_selected_cache = ContextVar("benchflow_replay_cache", default=None)


@contextmanager
def use_cache(directory: Path):
    handle = _selected_cache.set(directory.resolve())
    try:
        yield
    finally:
        _selected_cache.reset(handle)


def cache_root(directory: Path | None = None) -> Path:
    if directory is not None:
        return Path(directory).expanduser().absolute()
    if selected := _selected_cache.get():
        return selected
    if location := os.environ.get("BENCHFLOW_REPLAY_CACHE"):
        return Path(location).expanduser().absolute()
    return (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "benchflow"
        / "replay"
    )


def snapshot_key(source: dict) -> str:
    encoded = json.dumps(
        source, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def safe_name(name: object) -> str:
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or any(ord(char) < 32 or ord(char) == 127 for char in name)
    ):
        raise ValidationError("Invalid path in a sealed input manifest")
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or path.as_posix() != name
        or any(part in {"", ".", "..", ".git", ".cache"} for part in name.split("/"))
    ):
        raise ValidationError(
            "A sealed input file must have a relative repository path"
        )
    return name


def validate_source(source: dict) -> None:
    if not isinstance(source, dict) or source.get("kind") not in {
        "huggingface",
        "file",
    }:
        raise ValidationError("Unsupported sealed input source")
    keys = {"kind", "files"}
    if source["kind"] == "huggingface":
        from huggingface_hub.utils import HFValidationError, validate_repo_id

        keys.update(("repo", "repo_type", "revision"))
        try:
            validate_repo_id(source.get("repo"))
        except (HFValidationError, TypeError):
            raise ValidationError("Invalid sealed Hugging Face repository ID") from None
        if source.get("repo_type") not in {"model", "dataset"} or not _COMMIT.fullmatch(
            str(source.get("revision", ""))
        ):
            raise ValidationError(
                "Sealed Hugging Face inputs require an immutable repository commit"
            )
    if set(source) != keys:
        raise ValidationError("Unexpected fields in a sealed input source")
    files = source.get("files")
    if not isinstance(files, list) or not files:
        raise ValidationError("A sealed input requires a nonempty file manifest")
    names = set()
    for row in files:
        if not isinstance(row, dict) or row.keys() != {"path", "size", "sha256"}:
            raise ValidationError("Sealed files require path, size and SHA-256")
        name = safe_name(row["path"])
        if (
            name in names
            or type(row["size"]) is not int
            or row["size"] < 0
            or not isinstance(row["sha256"], str)
            or not _SHA.fullmatch(row["sha256"])
        ):
            raise ValidationError(
                "Invalid or duplicate file in a sealed input manifest"
            )
        names.add(name)
    if any(str(p) in names for name in names for p in PurePosixPath(name).parents):
        raise ValidationError("Sealed input file and directory names collide")


def _directory(root: Path, parts=(), *, create: bool) -> Path:
    path = root
    for index, part in enumerate(("", *parts)):
        if index:
            path = path / part
        if create:
            path.mkdir(parents=index == 0, exist_ok=True)
        if path.is_symlink() or not path.is_dir():
            raise ValidationError(
                f"Sealed input cache requires a real directory: {path}"
            )
    return path


def hash_stream(source, destination=None) -> tuple[str, int]:
    size = 0
    digest = hashlib.sha256()
    while block := source.read(_BLOCK):
        size += len(block)
        digest.update(block)
        if destination is not None:
            destination.write(block)
    return digest.hexdigest(), size


def _regular(path: Path):
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        raise ValidationError(f"Missing or unsafe sealed input file: {path}") from None
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise ValidationError(f"Sealed input is not a regular file: {path}")
    return os.fdopen(descriptor, "rb")


class _ChecksumMismatch(ValidationError):
    pass


def _check(row: dict, result) -> None:
    if result != (row["sha256"], row["size"]):
        raise _ChecksumMismatch(
            f"Size or SHA-256 mismatch for sealed input {row['path']!r} ({row['sha256']})"
        )


def verified_blob(root: Path, row: dict) -> Path:
    path = _directory(root, ("blobs", "sha256"), create=False) / row["sha256"]
    with _regular(path) as file:
        _check(row, hash_stream(file))
    return path


def store_stream(
    stream,
    root: Path,
    name: str,
    expected: dict | None = None,
    *,
    clone_local_file: bool = False,
) -> dict:
    directory = _directory(root, ("blobs", "sha256"), create=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
        temporary = Path(out.name)
    try:
        with temporary.open("w+b") as out:
            cloned = False
            if clone_local_file and hasattr(fcntl, "FICLONE"):
                try:
                    # A copy-on-write clone can isolate hundreds of GB on a local
                    # model PVC without allocating a second copy of its blocks.
                    fcntl.ioctl(out.fileno(), fcntl.FICLONE, stream.fileno())
                    cloned = True
                except OSError as exc:
                    if exc.errno not in {
                        errno.EXDEV,
                        errno.ENOTTY,
                        errno.EINVAL,
                        errno.EOPNOTSUPP,
                        errno.EPERM,
                        errno.ENOSYS,
                    }:
                        raise
            if cloned:
                out.seek(0)
                digest, size = hash_stream(out)
            else:
                digest, size = hash_stream(stream, out)
            out.flush()
            os.fsync(out.fileno())
        row = {"path": safe_name(name), "sha256": digest, "size": size}
        if expected is not None:
            _check(expected, (digest, size))
        target = directory / digest
        try:
            # Atomic publication of complete data. Concurrent writers can only
            # publish the same bytes under this name.
            temporary.chmod(0o444)
            os.link(temporary, target)
        except FileExistsError:
            verified_blob(root, row)
        return row
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _hf_file(source: dict, name: str, cache: Path):
    from huggingface_hub import hf_hub_download

    # A worker may have a small writable container layer and no writable HOME.
    # Perform multi-GB LFS transfers on the operator's input volume and release
    # temporary SDK data as soon as the hashed blob has been published.
    directory = _directory(cache, ("downloads",), create=True)
    with tempfile.TemporaryDirectory(dir=directory) as incoming:
        try:
            path = hf_hub_download(
                repo_id=source["repo"],
                repo_type=source["repo_type"],
                revision=source["revision"],
                filename=name,
                local_dir=incoming,
                token=os.environ.get("HF_TOKEN"),
            )
        except Exception:
            # Remote client exceptions can contain signed download URLs.
            raise ValidationError(
                f"Could not retrieve sealed file {name!r} from {source['repo']} at {source['revision']}"
            ) from None
        with Path(path).open("rb") as file:
            yield file


def obtain_blob(source: dict, row: dict, root: Path, *, existing_model=None) -> Path:
    directory = _directory(root, ("blobs", "sha256"), create=True)
    blob = directory / row["sha256"]
    if blob.exists() or blob.is_symlink():
        return verified_blob(root, row)
    if existing_model:
        mount, directory = existing_model
        # Hub snapshot directories commonly symlink files to sibling blobs. Only
        # follow those links when their targets remain on this same mounted PVC.
        candidate = (directory / row["path"]).resolve()
        if not candidate.is_relative_to(mount.resolve()):
            raise ValidationError(
                f"Existing model file escapes the mounted cache: {row['path']}"
            )
        if candidate.is_file() and candidate.stat().st_size == row["size"]:
            try:
                with _regular(candidate) as incoming:
                    store_stream(
                        incoming, root, row["path"], row, clone_local_file=True
                    )
                return blob
            except _ChecksumMismatch:
                # Another revision can share this layout. Use the pinned origin/pack
                # for just this file and leave the operator's original intact.
                pass
    if packed := os.environ.get("BENCHFLOW_REPLAY_INPUT_PACK"):
        with _regular(verified_blob(Path(packed), row)) as handle:
            store_stream(handle, root, row["path"], row)
        return blob
    if source["kind"] != "huggingface":
        raise ValidationError(
            f"Missing sealed blob {row['sha256']}. Preload the input pack in BENCHFLOW_REPLAY_CACHE."
        )
    if os.environ.get("BENCHFLOW_REPLAY_OFFLINE", "").lower() in {"1", "true", "yes"}:
        raise ValidationError(
            f"Missing sealed blob {row['sha256']} in the offline replay cache"
        )
    with _hf_file(source, row["path"], root) as file:
        store_stream(file, root, row["path"], row)
    return blob


@contextmanager
def snapshot_lock(target: Path):
    _directory(target.parent, create=True)
    path = target.parent / f".{target.name}.lock"
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o660)
    except FileExistsError:
        fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
    else:
        os.fchmod(fd, 0o660)
    with os.fdopen(fd, "rb") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def verify_snapshot(source: dict, target: Path) -> None:
    if target.is_symlink() or not target.is_dir():
        raise ValidationError(f"Invalid sealed snapshot: {target}")
    expected = {row["path"]: row for row in source["files"]}
    observed = set()
    for folder, dirs, files in os.walk(target):
        parent = Path(folder)
        if any((parent / name).is_symlink() for name in dirs):
            raise ValidationError(f"Unexpected symlink in sealed snapshot {target}")
        for name in files:
            path = parent / name
            relative = path.relative_to(target).as_posix()
            if relative not in expected:
                raise ValidationError(f"Unexpected file in sealed snapshot: {relative}")
            with _regular(path) as file:
                _check(expected[relative], hash_stream(file))
            observed.add(relative)
    if expected.keys() != observed:
        raise ValidationError(f"Missing files in sealed snapshot {target}")


def materialize(
    source: dict,
    *,
    cache: Path,
    target: Path | None = None,
    existing_model: tuple[Path, Path] | None = None,
) -> Path:
    validate_source(source)
    target = (
        target
        if target is not None
        else _directory(cache, ("snapshots",), create=True) / snapshot_key(source)
    )
    with snapshot_lock(target):
        if target.exists() or target.is_symlink():
            verify_snapshot(source, target)
            return target
        temp = Path(
            tempfile.mkdtemp(dir=target.parent, prefix=f".{target.name}-partial-")
        )
        try:
            for row in source["files"]:
                blob = obtain_blob(source, row, cache, existing_model=existing_model)
                out = temp / row["path"]
                out.parent.mkdir(parents=True, exist_ok=True)
                try:
                    # Input snapshots on the models claim share already verified
                    # read-only blobs, including weights used by several revisions.
                    os.link(blob, out, follow_symlinks=False)
                except OSError as exc:
                    if exc.errno not in {errno.EXDEV, errno.EPERM, errno.ENOTSUP}:
                        raise
                    with _regular(blob) as src, out.open("xb") as dst:
                        _check(row, hash_stream(src, dst))
                    out.chmod(0o444)
            # A serving pod can run under a different OpenShift UID from the
            # download Job. Its PVC mount controls access to the snapshot.
            temp.chmod(0o755)
            os.rename(temp, target)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    return target
