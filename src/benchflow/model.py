from __future__ import annotations

import os
import json
import secrets
import shutil
import time
from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
from pathlib import Path
from typing import Iterator

from .cluster import CommandError
from .contracts.deployment import DeploymentSource
from .contracts.model_cache import ModelCacheRequest, model_storage
from .contracts.models import (
    ModelSpec,
    ModelStorageSpec,
    model_storage_relative_path,
)
from .ui import detail, step, success, warning


_MODEL_CACHE_LOCK_POLL_SECONDS = 5


def _cache_access_error(path: Path, exc: OSError) -> CommandError:
    return CommandError(
        "model cache is not writable: "
        f"path={path}, uid={os.geteuid()}, gid={os.getegid()}: {exc}. "
        "Provision the backing volume for the workload UID/GID and SELinux "
        "context before retrying"
    )


@contextmanager
def _model_cache_lock(target_dir: Path) -> Iterator[None]:
    """Serialize population of one model cache on the backing filesystem."""
    parent = target_dir.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
        lock_path = parent / f".{target_dir.name}.benchflow.lock"
        flags = os.O_RDWR | os.O_NOFOLLOW
        try:
            fd = os.open(lock_path, flags | os.O_CREAT | os.O_EXCL, 0o660)
        except FileExistsError:
            fd = os.open(lock_path, flags)
        else:
            os.fchmod(fd, 0o660)
        lock_file = os.fdopen(fd, "rb")
    except OSError as exc:
        raise _cache_access_error(parent, exc) from exc

    waiting_reported = False
    try:
        while True:
            try:
                flock(lock_file.fileno(), LOCK_EX | LOCK_NB)
                break
            except BlockingIOError:
                if not waiting_reported:
                    detail(f"Waiting for another download to populate {target_dir}")
                    waiting_reported = True
                time.sleep(_MODEL_CACHE_LOCK_POLL_SECONDS)
        yield
    finally:
        flock(lock_file.fileno(), LOCK_UN)
        lock_file.close()


def _remove_directory(path: Path) -> None:
    try:
        shutil.rmtree(path)
    except OSError as exc:
        raise _cache_access_error(path, exc) from exc


def _configure_huggingface_runtime() -> Path:
    cache_root = Path("/tmp/benchflow-hf")
    home_dir = cache_root / "home"
    hf_home = cache_root / "huggingface"
    xdg_cache_home = cache_root / "xdg-cache"

    for path in (home_dir, hf_home, xdg_cache_home):
        path.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HOME", str(home_dir))
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache_home))
    os.environ.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    os.environ.setdefault("HF_XET_CACHE", str(hf_home / "xet"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hf_home / "transformers"))

    return hf_home / "hub"


def _usable_file(path: Path, volume: Path | None) -> bool:
    if not path.is_file() or not path.stat().st_size:
        return False
    if volume is not None and not path.resolve().is_relative_to(volume):
        raise CommandError(f"Existing model file escapes the mounted cache: {path}")
    return True


def _has_model_weights(target_dir: Path, volume: Path | None) -> bool:
    for index in (
        *target_dir.glob("*.safetensors.index.json"),
        *target_dir.glob("*.bin.index.json"),
    ):
        try:
            if not _usable_file(index, volume):
                return False
            shards = set(json.loads(index.read_bytes())["weight_map"].values())
            if not shards or not all(
                isinstance(shard, str)
                and not Path(shard).is_absolute()
                and ".." not in Path(shard).parts
                and _usable_file(target_dir / shard, volume)
                for shard in shards
            ):
                return False
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            return False
    for pattern in ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf"):
        if any(_usable_file(path, volume) for path in target_dir.glob(pattern)):
            return True
    return False


def _has_tokenizer_files(target_dir: Path, volume: Path | None) -> bool:
    if not target_dir.is_dir():
        return False
    if _usable_file(target_dir / "tokenizer.json", volume):
        return True
    if not _usable_file(target_dir / "tokenizer_config.json", volume):
        return False
    if _usable_file(target_dir / "tokenizer.model", volume):
        return True
    return _usable_file(target_dir / "vocab.json", volume) and _usable_file(
        target_dir / "merges.txt", volume
    )


def _is_complete_model_cache(target_dir: Path, volume: Path | None = None) -> bool:
    if not target_dir.is_dir():
        return False
    if not _usable_file(target_dir / "config.json", volume):
        return False
    if not _has_model_weights(target_dir, volume):
        return False
    if not _has_tokenizer_files(target_dir, volume):
        return False
    return True


_OWNER_FILE = ".benchflow-model.json"


def _recorded_model(path: Path) -> str | None:
    marker = path / _OWNER_FILE
    if path.is_symlink() or marker.is_symlink() or not marker.is_file():
        return None
    try:
        record = json.loads(marker.read_bytes())
        if (
            isinstance(record, dict)
            and record.get("version") == 1
            and isinstance(record.get("model"), str)
        ):
            return record["model"]
    except (ValueError, OSError):
        pass
    return None


def download_model(
    plan: DeploymentSource | ModelCacheRequest,
    *,
    models_storage_path: Path,
    skip_if_exists: bool = True,
) -> Path:
    if getattr(plan, "replay", None) is not None:
        from .replay.inputs import materialize_model

        return materialize_model(plan, models_storage_path)
    return download_model_files(
        plan.model,
        model_storage(plan),
        models_storage_path=models_storage_path,
        skip_if_exists=skip_if_exists,
        managed_storage=True,
    )


def download_model_files(
    model: ModelSpec,
    storage: ModelStorageSpec,
    *,
    models_storage_path: Path,
    skip_if_exists: bool = True,
    managed_storage: bool = False,
) -> Path:
    name = model.resolved_name()
    target_dir = models_storage_path / model_storage_relative_path(storage, model)
    step(f"Preparing model cache for {name}")
    detail(f"Target directory: {target_dir}")
    volume = models_storage_path.resolve()
    if not target_dir.resolve().is_relative_to(volume):
        raise CommandError(
            f"Model directory escapes the selected storage volume: {target_dir}"
        )
    # Existing operator-managed directories can be mounted read-only. Reuse does
    # not require creating a lock or changing the directory's files or metadata.
    owner = _recorded_model(target_dir)
    if owner and owner != name:
        raise CommandError(
            f"Model cache {target_dir} belongs to {owner}, requested {name}"
        )
    root_layout = target_dir.resolve() == volume
    backup = (
        None
        if root_layout
        else target_dir.with_name(f".{target_dir.name}.benchflow-backup")
    )
    if (
        skip_if_exists
        and _is_complete_model_cache(target_dir, volume)
        and not (owner and backup and backup.exists())
    ):
        success(f"Using existing model at {target_dir}")
        return target_dir
    if backup is None:
        raise CommandError(
            "The model is at the PVC root. Provide complete existing weights or choose a model subdirectory for downloading."
        )
    with _model_cache_lock(target_dir):
        if backup.exists() or backup.is_symlink():
            if _recorded_model(backup) != name:
                raise CommandError(
                    f"Cannot recover an unrecognized cache backup: {backup}"
                )
            if target_dir.exists():
                if _recorded_model(target_dir) != name:
                    raise CommandError(
                        f"Cannot replace an unrecognized model directory: {target_dir}"
                    )
                _remove_directory(backup)
            else:
                backup.rename(target_dir)
        # A concurrent matrix child may have completed the cache while this
        # process waited for the filesystem lock, so check only after locking.
        complete = _is_complete_model_cache(target_dir, volume)
        owner = _recorded_model(target_dir)
        if owner and owner != name:
            raise CommandError(
                f"Model cache {target_dir} belongs to {owner}, requested {name}"
            )
        if skip_if_exists and complete:
            success(
                "Skipping download; complete cached model already exists at "
                f"{target_dir}"
            )
            return target_dir
        if (
            target_dir.is_symlink()
            or target_dir.exists()
            and (not target_dir.is_dir() or any(target_dir.iterdir()) and owner != name)
        ):
            raise CommandError(
                f"Choose a fresh model cache directory. An existing entry would be replaced at {target_dir}"
            )

        staging_dir = target_dir.parent / (
            f".{target_dir.name}.benchflow-partial-{secrets.token_hex(4)}"
        )
        try:
            options = {}
            if managed_storage:
                options["cache_dir"] = str(_configure_huggingface_runtime())
                options["etag_timeout"] = float(os.environ["HF_HUB_ETAG_TIMEOUT"])
                detail(f"Hugging Face cache directory: {options['cache_dir']}")
                detail(
                    "Hugging Face timeouts: "
                    f"download={os.environ['HF_HUB_DOWNLOAD_TIMEOUT']}s, "
                    f"etag={os.environ['HF_HUB_ETAG_TIMEOUT']}s"
                )
            from huggingface_hub import snapshot_download

            step(f"Downloading {name}")

            snapshot_download(
                repo_id=name,
                local_dir=str(staging_dir),
                token=os.environ.get("HF_TOKEN"),
                **options,
            )
            if not _is_complete_model_cache(staging_dir, volume):
                raise CommandError(
                    f"Downloaded model has incomplete config, tokenizer or weights: {staging_dir}"
                )
            with (staging_dir / _OWNER_FILE).open("x") as marker:
                json.dump({"model": name, "version": 1}, marker)
            try:
                if target_dir.exists() and any(target_dir.iterdir()):
                    if _recorded_model(target_dir) != name:
                        raise CommandError(
                            f"Preserving unrecognized model directory at {target_dir}"
                        )
                    warning(f"Replacing the BenchFlow-managed cache at {target_dir}")
                    target_dir.rename(backup)
                staging_dir.replace(target_dir)
                if backup.exists():
                    _remove_directory(backup)
            except OSError as exc:
                if backup.exists() and not target_dir.exists():
                    backup.rename(target_dir)
                raise _cache_access_error(target_dir, exc) from exc
        except CommandError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CommandError(f"failed to download model {name}: {exc}") from exc
        finally:
            if staging_dir.exists():
                _remove_directory(staging_dir)

        success(f"Downloaded model weights to {target_dir}")

    return target_dir
