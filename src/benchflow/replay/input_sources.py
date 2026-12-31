"""Resolve a mutable input once and record the bytes workers must consume."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from ..contracts import ValidationError
from . import input_store as store


def tokenizer_file(name: str) -> bool:
    # Preserve configs, vocabularies, templates and custom tokenizer code. Omit
    # inference weights and training artifacts from client-only workloads.
    filename = Path(name).name.lower()
    return (
        filename.startswith(
            (
                "tokeniz",
                "special_tokens",
                "added_tokens",
                "vocab",
                "merges",
                "spiece",
                "sentencepiece",
                "chat_template",
                "tekken",
                "processor_config",
                "preprocessor_config",
            )
        )
        or filename in {"config.json", "generation_config.json"}
        or filename.endswith((".py", ".jinja", ".tiktoken", ".model", ".spm"))
    )


def tokenizer_assets(source: dict) -> bool:
    return any(
        tokenizer_file(row["path"])
        and Path(row["path"]).name not in {"config.json", "generation_config.json"}
        for row in source["files"]
    )


def hf_source(
    repo: str,
    *,
    repo_type: str,
    revision: str,
    tokenizer_only: bool,
    cache: Path,
    origins: dict,
) -> dict:
    from huggingface_hub import HfApi
    from huggingface_hub.utils import HFValidationError, validate_repo_id

    try:
        validate_repo_id(repo)
    except (TypeError, HFValidationError):
        raise ValidationError(
            "Sealing requires a Hugging Face repository ID or an explicit local input path"
        ) from None
    key = ("hub", repo_type, repo, revision or "main")
    if key not in origins:
        try:
            origins[key] = HfApi().repo_info(
                repo_id=repo,
                repo_type=repo_type,
                revision=revision or "main",
                files_metadata=True,
                token=os.environ.get("HF_TOKEN"),
            )
        except Exception:
            raise ValidationError(
                f"Could not resolve the immutable {repo_type} revision for {repo}"
            ) from None
    info = origins[key]
    commit = info.sha
    if (
        not isinstance(commit, str)
        or not re.fullmatch(r"[a-f0-9]{40}", commit)
        or (re.fullmatch(r"[a-f0-9]{40}", revision) and revision != commit)
    ):
        raise ValidationError(f"No matching immutable commit returned for {repo}")
    source = {
        "kind": "huggingface",
        "repo_type": repo_type,
        "repo": repo,
        "revision": commit,
        "files": [],
    }
    for entry in sorted(info.siblings or [], key=lambda item: item.rfilename):
        name = store.safe_name(entry.rfilename)
        if tokenizer_only and not tokenizer_file(name):
            continue
        size = entry.size
        lfs = getattr(entry, "lfs", None)
        checksum = (
            lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        )
        if checksum and re.fullmatch(r"[a-f0-9]{64}", checksum) and type(size) is int:
            row = {"path": name, "size": size, "sha256": checksum}
        else:
            with store._hf_file(source, name, cache) as stream:
                row = store.store_stream(stream, cache, name)
            if size is not None and row["size"] != size:
                raise ValidationError(f"Size mismatch for {name} in pinned {repo}")
            git_id = getattr(entry, "blob_id", None)
            if git_id and not lfs:
                # The Hub identifies ordinary (non-LFS) files by Git blob ID.
                # Verify that identity before promoting locally computed SHA-256.
                digest = hashlib.sha1(
                    f"blob {row['size']}\0".encode(), usedforsecurity=False
                )
                with store.verified_blob(cache, row).open("rb") as handle:
                    while chunk := handle.read(4 * 1024 * 1024):
                        digest.update(chunk)
                if digest.hexdigest() != git_id:
                    raise ValidationError(
                        f"Git blob ID mismatch for {name} in pinned {repo}"
                    )
        source["files"].append(row)
    store.validate_source(source)
    if tokenizer_only and not tokenizer_assets(source):
        raise ValidationError(
            f"No tokenizer files available at pinned revision of {repo}"
        )
    return source


def local_directory(path: Path, cache: Path, *, tokenizer_only: bool) -> dict:
    if (
        path.is_symlink()
        or not path.is_dir()
        or cache.resolve().is_relative_to(path.resolve())
    ):
        raise ValidationError(
            "Supply a local input directory outside the replay cache without symlinks"
        )
    rows = []
    for folder, dirs, files in os.walk(path):
        parent = Path(folder)
        dirs[:] = sorted(d for d in dirs if d not in {".git", ".cache"})
        if any((parent / name).is_symlink() for name in dirs):
            raise ValidationError("Local sealed inputs cannot contain symlinks")
        for name in sorted(files):
            f = parent / name
            relative = store.safe_name(f.relative_to(path).as_posix())
            if tokenizer_only and not tokenizer_file(relative):
                continue
            with store._regular(f) as stream:
                if stream.read(43).startswith(
                    b"version https://git-lfs.github.com/spec/v1"
                ):
                    raise ValidationError(
                        "Local model or dataset contains an unresolved Git LFS pointer. Materialize its contents before sealing"
                    )
                stream.seek(0)
                rows.append(store.store_stream(stream, cache, relative))
    source = {"kind": "file", "files": sorted(rows, key=lambda row: row["path"])}
    store.validate_source(source)
    if tokenizer_only and not tokenizer_assets(source):
        raise ValidationError("No tokenizer assets in the local directory")
    return source


def local_identifier(value: str) -> bool:
    return value.startswith(("/", "./", "../", "~"))


def source_location(value: str):
    parsed = urlsplit(value)
    if parsed.scheme and (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValidationError(
            "Supply an HTTP(S) dataset URL without credentials, query or fragment, or use a local file"
        )
    return parsed


@contextmanager
def _open_dataset(value: str):
    parsed = source_location(value)
    if not parsed.scheme:
        with store._regular(Path(value).expanduser()) as handle:
            yield handle
        return
    import requests

    try:
        with requests.get(value, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            response.raw.decode_content = True
            yield response.raw
    except requests.RequestException:
        raise ValidationError(
            "Could not retrieve dataset bytes for the replay cache"
        ) from None


def data_file(value: str, cache: Path, cap: int | None, origins: dict) -> dict:
    parsed = source_location(value)
    suffix = "".join(Path(parsed.path).suffixes[-2:])
    if not re.fullmatch(r"(?:\.[a-zA-Z0-9]{1,10}){0,2}", suffix):
        raise ValidationError("Unsupported sealed dataset file extension")
    key = ("file", value)
    if key not in origins:
        with _open_dataset(value) as handle:
            origins[key] = store.store_stream(handle, cache, "data" + suffix)
    row = origins[key]
    if cap is not None:
        if type(cap) is not int or cap <= 0:
            raise ValidationError("dataset_cap requires a positive integer")
        import tempfile

        with (
            store.verified_blob(cache, row).open("rb") as source,
            tempfile.TemporaryFile() as output,
        ):
            count = 0
            import io

            for line in io.TextIOWrapper(source, encoding="utf-8"):
                if not line.strip():
                    continue
                output.write(line.encode("utf-8"))
                count += 1
                if count == cap:
                    break
            if count == 0:
                raise ValidationError("Cannot seal an empty capped dataset")
            output.seek(0)
            row = store.store_stream(output, cache, row["path"])
    return {"kind": "file", "files": [row]}


def check_native_configs(source: dict, cache: Path) -> None:
    for row in source["files"]:
        if row["path"] not in {
            "config.json",
            "tokenizer_config.json",
            "processor_config.json",
        }:
            continue
        path = store.obtain_blob(source, row, cache)
        try:
            with path.open(encoding="utf-8") as handle:
                config = json.load(handle)
        except (ValueError, UnicodeError):
            raise ValidationError(f"Invalid JSON in sealed {row['path']}") from None
        if not isinstance(config, dict):
            raise ValidationError(f"Invalid sealed {row['path']}")
        # A Transformers auto_map value such as other/repo--module.Class
        # asks for another repository even when the primary snapshot is local.
        if "--" in json.dumps(config.get("auto_map", {})):
            raise ValidationError(
                "Model/tokenizer configuration selects code from an external repository. Supply a self-contained snapshot"
            )
