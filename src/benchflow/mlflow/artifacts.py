"""Artifact paths and retry semantics shared by MLflow publishers."""

from __future__ import annotations

import os
import time
from pathlib import Path, PurePosixPath

from ..contracts import ValidationError
from ..ui import detail, warning

MLFLOW_MULTIPART_MINIMUM_FILE_SIZE = 64 * 1024 * 1024
MLFLOW_MULTIPART_CHUNK_SIZE = 64 * 1024 * 1024
MLFLOW_UPLOAD_ATTEMPTS = 3


_TRANSIENT_MLFLOW_ERROR_MARKERS = (
    "connection aborted",
    "connection refused",
    "connection reset",
    "gateway timeout",
    "max retries exceeded",
    "read timed out",
    "remote end closed connection",
    "responseerror",
    "service unavailable",
    "temporarily unavailable",
    "timeout",
    "too many 429",
    "too many 500",
    "too many 502",
    "too many 503",
    "too many 504",
)


def _configure_resilient_artifact_uploads() -> None:
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", "true")
    os.environ.setdefault(
        "MLFLOW_MULTIPART_UPLOAD_MINIMUM_FILE_SIZE",
        str(MLFLOW_MULTIPART_MINIMUM_FILE_SIZE),
    )
    os.environ.setdefault(
        "MLFLOW_MULTIPART_UPLOAD_CHUNK_SIZE", str(MLFLOW_MULTIPART_CHUNK_SIZE)
    )
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "600")


def is_transient_mlflow_error(exc: BaseException) -> bool:
    message = str(exc).strip().lower()
    return any(marker in message for marker in _TRANSIENT_MLFLOW_ERROR_MARKERS)


def _benchmark_workspace_artifact_root(relative_path: Path) -> str:
    if relative_path.parts[:2] == ("profiling", "py-spy"):
        return ""
    if relative_path.parts and relative_path.parts[0] == "replay":
        # Keep the manifest, request bodies and audits together for verification.
        return ""
    if relative_path.parts and relative_path.parts[0] in {
        "pprof",
        "diagnostics",
        "profiling",
    }:
        # Keep capture metadata, logs and event streams together instead of
        # splitting one diagnostic capture across artifact roots by extension.
        return "benchmark"
    suffix = relative_path.suffix.lower()
    if suffix == ".log":
        return "logs"
    if suffix in {".html", ".htm"}:
        return "reports"
    if suffix in {".json", ".csv"}:
        return "results"
    return "benchmark"


def artifact_path(value: str) -> PurePosixPath:
    if not isinstance(value, str) or "\x00" in value:
        raise ValidationError(f"Invalid MLflow artifact path {value!r}")
    path = PurePosixPath(value)
    if (
        not path.parts
        or path.is_absolute()
        or path.as_posix() != value
        or ".." in path.parts
        or "\\" in value
    ):
        raise ValidationError(f"Invalid MLflow artifact path {value!r}")
    return path


def _run_artifact_sizes(client, mlflow_run_id: str) -> dict[str, int]:
    pending = [""]
    discovered: dict[str, int] = {}
    while pending:
        current_path = pending.pop()
        for entry in client.list_artifacts(mlflow_run_id, current_path):
            path = artifact_path(entry.path)
            if path.parent != PurePosixPath(current_path):
                raise ValidationError(
                    f"Invalid MLflow artifact listing under {current_path!r}: {entry.path!r}"
                )
            if entry.is_dir:
                pending.append(entry.path)
            else:
                discovered[entry.path] = int(entry.file_size or 0)
    return discovered


def _committed_artifact_size(
    client,
    *,
    mlflow_run_id: str,
    remote_path: str,
) -> int | None:
    parent = str(Path(remote_path).parent.as_posix())
    if parent == ".":
        parent = ""
    for entry in client.list_artifacts(mlflow_run_id, parent):
        if not entry.is_dir and entry.path == remote_path:
            return int(entry.file_size or 0)
    return None


def _upload_artifact_with_recovery(
    client,
    *,
    mlflow_run_id: str,
    file_path: Path,
    artifact_dir: str,
    remote_path: str,
    verify_ambiguous_size: bool = True,
) -> None:
    expected_size = file_path.stat().st_size
    for attempt in range(1, MLFLOW_UPLOAD_ATTEMPTS + 1):
        try:
            client.log_artifact(
                mlflow_run_id,
                str(file_path),
                artifact_path=artifact_dir or None,
            )
            return
        except Exception as exc:  # noqa: BLE001
            try:
                committed_size = _committed_artifact_size(
                    client,
                    mlflow_run_id=mlflow_run_id,
                    remote_path=remote_path,
                )
            except Exception:  # noqa: BLE001
                committed_size = None
            if verify_ambiguous_size and committed_size == expected_size:
                detail(f"MLflow committed {remote_path} despite an ambiguous response")
                return
            if not is_transient_mlflow_error(exc) or attempt >= MLFLOW_UPLOAD_ATTEMPTS:
                raise
            delay = 30 * attempt
            warning(
                f"Transient MLflow error uploading {remote_path}; "
                f"retrying in {delay}s: {exc}"
            )
            time.sleep(delay)
