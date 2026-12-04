"""Download tracked Prometheus archives and serve their dashboard locally."""

from __future__ import annotations

import hashlib
import shutil
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..contracts import ValidationError
from ..plotting import REPORT_COLOR_PALETTE
from ..reporting.metrics import (
    ViewerRunData,
    load_metrics_archive,
    write_dashboard_page,
)
from ..ui import detail, step, success

DEFAULT_METRICS_VIEWER_PORT = 8765
_CACHE_ROOT = Path("/tmp/benchflow-metrics-viewer")
_METRICS_CACHE_FILES = (
    "archive_index.json",
    "metrics_summary.json",
    "resolved_queries.json",
)


def _metrics_cache_ready(metrics_dir: Path) -> bool:
    return metrics_dir.exists() and all(
        (metrics_dir / name).exists() for name in _METRICS_CACHE_FILES
    )


def _cache_dir_for_run(mlflow_run_id: str) -> Path:
    return _CACHE_ROOT / "runs" / mlflow_run_id


def _download_metrics_artifacts(
    *,
    mlflow_run_id: str,
    mlflow_tracking_uri: str | None = None,
) -> tuple[Any, Path]:
    from mlflow.store.artifact.artifact_repository_registry import (
        get_artifact_repository,
    )

    from ..mlflow_compat import create_mlflow_client, configure_mlflow_tracking

    tracking_uri = str(mlflow_tracking_uri or "").strip()
    configure_mlflow_tracking(tracking_uri)
    client = create_mlflow_client(tracking_uri)
    run = client.get_run(mlflow_run_id)
    cache_dir = _cache_dir_for_run(mlflow_run_id)
    metrics_dir = cache_dir / "metrics"

    if _metrics_cache_ready(metrics_dir):
        detail(f"Using cached metrics artifacts for MLflow run {mlflow_run_id}")
        return run, metrics_dir

    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    step(f"Downloading MLflow metrics artifacts for run {mlflow_run_id}")
    repo = get_artifact_repository(run.info.artifact_uri)
    try:
        downloaded_path = repo.download_artifacts("metrics", dst_path=str(cache_dir))
    except Exception as exc:  # noqa: BLE001
        raise ValidationError(
            f"failed to download metrics artifacts for MLflow run {mlflow_run_id}: {exc}"
        ) from exc

    downloaded_dir = Path(downloaded_path)
    if not _metrics_cache_ready(downloaded_dir):
        raise ValidationError(
            f"MLflow run {mlflow_run_id} does not contain a complete BenchFlow metrics artifact tree"
        )
    return run, downloaded_dir


def _load_viewer_run_data(
    *,
    mlflow_run_id: str,
    mlflow_tracking_uri: str | None,
    color: str,
) -> ViewerRunData:
    run, metrics_dir = _download_metrics_artifacts(
        mlflow_run_id=mlflow_run_id,
        mlflow_tracking_uri=mlflow_tracking_uri,
    )
    return load_metrics_archive(
        str(run.info.run_id),
        metrics_dir,
        dict(run.data.params or {}),
        dict(run.data.tags or {}),
        color,
    )


def _viewer_output_dir(mlflow_run_ids: list[str]) -> Path:
    key = hashlib.sha1(",".join(mlflow_run_ids).encode("utf-8")).hexdigest()[:12]
    output_dir = _CACHE_ROOT / "views" / key
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _load_dashboard_run_data(
    *,
    mlflow_run_ids: list[str],
    mlflow_tracking_uri: str | None = None,
) -> list[ViewerRunData]:
    if not mlflow_run_ids:
        raise ValidationError("at least one MLflow run ID is required")
    return [
        _load_viewer_run_data(
            mlflow_run_id=run_id,
            mlflow_tracking_uri=mlflow_tracking_uri,
            color=REPORT_COLOR_PALETTE[index % len(REPORT_COLOR_PALETTE)],
        )
        for index, run_id in enumerate(mlflow_run_ids)
    ]


def generate_mlflow_metrics_dashboard_report(
    *,
    mlflow_run_ids: list[str],
    mlflow_tracking_uri: str | None = None,
    output_file: str | Path,
) -> str:
    run_data = _load_dashboard_run_data(
        mlflow_run_ids=mlflow_run_ids,
        mlflow_tracking_uri=mlflow_tracking_uri,
    )
    html_path = write_dashboard_page(
        run_data=run_data,
        output_file=output_file,
    )
    success(
        f"Wrote metrics HTML report for {len(mlflow_run_ids)} MLflow run(s) to {html_path}"
    )
    return str(html_path)


def serve_mlflow_metrics_dashboard(
    *,
    mlflow_run_ids: list[str],
    mlflow_tracking_uri: str | None = None,
) -> str:
    run_data = _load_dashboard_run_data(
        mlflow_run_ids=mlflow_run_ids,
        mlflow_tracking_uri=mlflow_tracking_uri,
    )
    html_path = write_dashboard_page(
        run_data=run_data, output_file=_viewer_output_dir(mlflow_run_ids) / "index.html"
    )

    handler = partial(SimpleHTTPRequestHandler, directory=str(html_path.parent))
    try:
        server = ThreadingHTTPServer(
            ("127.0.0.1", DEFAULT_METRICS_VIEWER_PORT), handler
        )
    except OSError as exc:
        raise ValidationError(
            f"unable to bind metrics viewer to http://127.0.0.1:{DEFAULT_METRICS_VIEWER_PORT}: {exc}"
        ) from exc

    url = f"http://127.0.0.1:{DEFAULT_METRICS_VIEWER_PORT}/"
    mode = "comparison" if len(mlflow_run_ids) > 1 else "viewer"
    success(f"Serving metrics {mode} for {len(mlflow_run_ids)} MLflow run(s) at {url}")
    try:
        if webbrowser.open(url):
            detail("Opened metrics viewer in the default browser")
        else:
            detail("Unable to auto-open the browser; open the viewer URL manually")
    except Exception:
        detail("Unable to auto-open the browser; open the viewer URL manually")
    detail("Press Ctrl-C to stop the local server")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        detail("Stopping metrics viewer")
    finally:
        server.server_close()
    return url
