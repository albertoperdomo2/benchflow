"""Publish a local bundle and recreate one from an MLflow run."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime
from itertools import batched
from pathlib import Path
from urllib.parse import urlencode
from uuid import UUID, uuid4

from mlflow.entities import Metric
from mlflow.exceptions import MlflowException

from ..benchmarks.metrics import METRIC_HISTORY_PATH, MetricSample, read_metric_history
from ..bundle import inspect_bundle, load_bundle
from ..bundle.manifest import write_manifest
from ..json_io import read_object
from ..contracts import ValidationError
from ..mlflow_compat import create_mlflow_client
from .artifacts import (
    _configure_resilient_artifact_uploads,
    _run_artifact_sizes,
    _upload_artifact_with_recovery,
)
from .layout import download_files, json_file, publish_files


PUBLICATION_TAG = "benchflow.publication_id"
_STATUSES = {
    "succeeded": "FINISHED",
    "finished": "FINISHED",
    "success": "FINISHED",
    "failed": "FAILED",
    "cancelled": "KILLED",
    "killed": "KILLED",
}


def _milliseconds(value: str | None) -> int | None:
    if not value:
        return None
    try:
        timestamp = datetime.fromisoformat(value)
        if timestamp.tzinfo is None:
            raise ValueError("timezone required")
        return int(timestamp.timestamp() * 1000)
    except ValueError as exc:
        raise ValidationError(
            f"Invalid measurement timestamp {value!r}: {exc}"
        ) from exc


@contextmanager
def _locked_bundle(root: Path):
    # A directory lock survives atomic replacement of publish.json and is
    # released by the OS even when the publishing process is killed.
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _save_receipt(path: Path, receipt: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(json.dumps(receipt, sort_keys=True).encode() + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
        # Persist the renamed directory entry before issuing the next remote write.
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        tmp.unlink(missing_ok=True)


def _receipt(path: Path, uri: str, experiment: str, start: int | None) -> dict:
    # Remember which store owns the run without persisting credentials in a URI.
    target = hashlib.sha256(
        (uri.rstrip("/") + "\0" + os.getenv("MLFLOW_WORKSPACE", "")).encode()
    ).hexdigest()
    if path.is_symlink():
        raise ValidationError("A publication receipt must be a regular file")
    if path.exists():
        state = read_object(path)
        if (state.get("tracking_id"), state.get("experiment")) != (target, experiment):
            raise ValidationError(
                f"{path} belongs to another MLflow tracking destination or experiment"
            )
        try:
            UUID(state["publication_id"])
            if (
                not isinstance(state["files"], dict)
                or type(state["start_time"]) is not int
            ):
                raise ValueError("invalid upload state")
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValidationError(f"Invalid publication receipt {path}: {exc}") from exc
        return state
    state = {
        "publication_id": str(uuid4()),
        "tracking_id": target,
        "experiment": experiment,
        "start_time": start if start is not None else time.time_ns() // 1_000_000,
        "files": {},
    }
    _save_receipt(path, state)
    return state


def _find_or_create_run(client, state: dict, tags: dict[str, str]):
    exp = client.get_experiment_by_name(state["experiment"])
    if exp is None:
        try:
            experiment_id = client.create_experiment(state["experiment"])
        except MlflowException as exc:
            # Another publisher may be creating the same experiment concurrently.
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            exp = client.get_experiment_by_name(state["experiment"])
            if exp is None:
                raise
            experiment_id = exp.experiment_id
    else:
        experiment_id = exp.experiment_id

    publication_id = state["publication_id"]
    if state.get("run_id"):
        run = client.get_run(state["run_id"])
        if (
            run.info.experiment_id != experiment_id
            or run.data.tags.get(PUBLICATION_TAG) != publication_id
        ):
            raise ValidationError(
                "MLflow run does not match the saved publication identity"
            )
        return run
    matches = client.search_runs(
        [experiment_id],
        filter_string=f"tags.`{PUBLICATION_TAG}` = '{publication_id}'",
        max_results=2,
    )
    if len(matches) > 1:
        raise ValidationError(
            f"Multiple MLflow runs match publication {publication_id}"
        )
    if matches:
        return matches[0]
    return client.create_run(
        experiment_id,
        start_time=state["start_time"],
        tags={**tags, PUBLICATION_TAG: publication_id},
    )


def _fingerprints(files: dict[str, Path]) -> dict[str, str]:
    result = {}
    for name, file in files.items():
        with file.open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def _publish_metrics(client, run, samples) -> None:
    grouped = defaultdict(list)
    for sample in samples:
        grouped[sample.key].append(sample)
    for key, series in grouped.items():
        history = (
            client.get_metric_history(run.info.run_id, key)
            if key in run.data.metrics
            else ()
        )
        existing = {
            (row.step, row.timestamp, float(row.value).hex()) for row in history
        }
        pending = []
        for sample in series:
            identity = (sample.step, sample.timestamp, sample.value.hex())
            if identity not in existing:
                pending.append(Metric(key, sample.value, sample.timestamp, sample.step))
                existing.add(identity)
        for batch in batched(pending, 1000):
            client.log_batch(run.info.run_id, metrics=list(batch))


def _publish(root: Path, *, tracking_uri: str, experiment: str, scratch: Path) -> str:
    if (root / "bundle.json").is_symlink():
        raise ValidationError("The bundle manifest must be a regular file")
    manifest = load_bundle(root)
    status = _STATUSES.get((manifest.outcome or "succeeded").lower())
    if not status:
        raise ValidationError(
            f"Publishing requires a terminal outcome (succeeded, failed or cancelled). Found {manifest.outcome!r}."
        )
    start = _milliseconds(manifest.measurement_window.get("start"))
    end = _milliseconds(manifest.measurement_window.get("end"))
    if start is not None and end is not None and end < start:
        raise ValidationError("Measurement end precedes measurement start")
    receipt_path = root / "publish.json"
    files = publish_files(root, manifest, scratch)
    hashes = _fingerprints(files)
    state = _receipt(
        receipt_path, tracking_uri, experiment, start if start is not None else end
    )
    missing = state["files"].keys() - hashes
    if missing:
        raise ValidationError(
            f"Previously published files are missing from the source bundle: {', '.join(sorted(missing))}"
        )
    if (
        state.get("status") == status
        and state["files"] == hashes
        and state.get("run_id")
    ):
        return state["run_id"]

    samples = list(
        read_metric_history(
            root,
            manifest,
            default_timestamp=end if end is not None else state["start_time"],
        )
    )
    history_digest = hashlib.sha256(
        json.dumps(
            sorted(
                (row.key, row.step, row.timestamp, row.value.hex()) for row in samples
            )
        ).encode()
    ).hexdigest()
    if state.get("metrics_digest", history_digest) != history_digest:
        raise ValidationError(
            "The bundle metric history differs from the history already published to this MLflow run"
        )
    params = {**manifest.params, "benchmark_tool": manifest.tool}
    for key, value in (
        ("model", manifest.model),
        ("tp", manifest.tp),
        ("replicas", manifest.replicas),
        ("gpu_count", manifest.gpu_count),
        ("version", manifest.version_label),
    ):
        if value is not None:
            params.setdefault(key, str(value))
    tags = {
        "mlflow.source.name": "bflow",
        "mlflow.source.type": "LOCAL",
        **manifest.tags,
        "benchmark_tool": manifest.tool,
        PUBLICATION_TAG: state["publication_id"],
    }
    for key in (
        "model",
        "version",
        "deployment_type",
        "vllm_version",
        "guidellm_version",
    ):
        if key in params:
            tags.setdefault(key, params[key])
    tags["benchflow.final_status"] = status

    _configure_resilient_artifact_uploads()
    client = create_mlflow_client(tracking_uri)
    run = _find_or_create_run(client, state, tags)
    for key, value in params.items():
        if key in run.data.params and value != run.data.params[key]:
            raise ValidationError(
                f"MLflow parameter {key!r} already has another value in this run"
            )
    run_id = run.info.run_id
    state["run_id"] = run_id
    state.pop("status", None)
    _save_receipt(receipt_path, state)
    sizes = _run_artifact_sizes(client, run_id)
    for name, file in files.items():
        if (
            state["files"].get(name) == hashes[name]
            and sizes.get(name) == file.stat().st_size
        ):
            continue
        _upload_artifact_with_recovery(
            client,
            mlflow_run_id=run_id,
            file_path=file,
            artifact_dir=name.rpartition("/")[0],
            remote_path=name,
            verify_ambiguous_size=name not in sizes
            or sizes[name] != file.stat().st_size,
        )
        state["files"][name] = hashes[name]
        _save_receipt(receipt_path, state)

    grafana = manifest.grafana
    if (
        all(grafana.get(k) for k in ("base_url", "namespace", "release"))
        and start is not None
        and end is not None
    ):
        query = urlencode(
            {
                "var-run_id": run_id,
                "var-namespace": grafana["namespace"],
                "var-release": grafana["release"],
                "from": start,
                "to": end,
            }
        )
        tags["grafana_url"] = f"{grafana['base_url'].rstrip('/')}/d/benchflow?{query}"
    for key, value in params.items():
        if run.data.params.get(key) != value:
            client.log_param(run_id, key, value)
    for key, value in tags.items():
        if run.data.tags.get(key) != value:
            client.set_tag(run_id, key, value)
    if samples:
        state["metrics_digest"] = history_digest
        _save_receipt(receipt_path, state)
        _publish_metrics(client, run, samples)
    if run.info.status != status or (end is not None and run.info.end_time != end):
        client.set_terminated(run_id, status=status, end_time=end)
    state.update(status=status, files=hashes)
    _save_receipt(receipt_path, state)
    return run_id


def publish_bundle(root: Path, *, tracking_uri: str, experiment: str) -> str:
    """Publish evidence while holding one durable identity for this bundle and destination."""
    if not tracking_uri.strip() or not experiment.strip():
        raise ValidationError("A tracking URI and MLflow experiment are required")
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValidationError(f"Bundle directory does not exist: {root}")
    with _locked_bundle(root), tempfile.TemporaryDirectory() as scratch:
        return _publish(
            root,
            tracking_uri=tracking_uri,
            experiment=experiment,
            scratch=Path(scratch),
        )


def _save_history(client, run, root: Path) -> None:
    rows = []
    for key in sorted(run.data.metrics):
        for metric in client.get_metric_history(run.info.run_id, key):
            row = asdict(MetricSample(key, metric.value, metric.step, metric.timestamp))
            if not math.isfinite(metric.value):
                row["value"] = str(metric.value)
            rows.append(row)
    if rows:
        path = root / METRIC_HISTORY_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        json_file(path, rows)


def download_bundle(run_id: str, out: Path, *, tracking_uri: str) -> Path:
    """Recover a run into a new or empty directory. Expose the result after validation."""
    if not tracking_uri.strip():
        raise ValidationError("An MLflow tracking URI is required")
    out = Path(out)
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValidationError(f"Download needs a new or empty directory: {out}")
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    client = create_mlflow_client(tracking_uri)
    run = client.get_run(run_id)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "bundle"
        cache = Path(tmp) / "download"
        staged.mkdir()
        cache.mkdir()
        download_files(client, run_id, staged, cache)
        _save_history(client, run, staged)
        tags = dict(run.data.tags)
        params = dict(run.data.params)
        if (staged / "bundle.json").exists():
            manifest = load_bundle(staged)
        else:
            tool = tags.get("benchmark_tool") or params.get("benchmark_tool")
            if not any(staged.iterdir()):
                tool = tool or "unknown"
            manifest = inspect_bundle(staged, tool=tool, fallback_tool="unknown")
        outcome = {
            "FINISHED": "succeeded",
            "FAILED": "failed",
            "KILLED": "cancelled",
        }.get(run.info.status, run.info.status.lower())
        scale = {}
        for key in ("tp", "replicas", "gpu_count"):
            value = params.get(key) or tags.get(key)
            if (
                getattr(manifest, key) is None
                and value
                and value.isdigit()
                and int(value) > 0
            ):
                scale[key] = int(value)
        manifest = replace(
            manifest,
            **scale,
            evidence={
                **{
                    child.name: child.name
                    for child in staged.iterdir()
                    if child.name != "bundle.json"
                },
                **manifest.evidence,
            },
            accelerator=manifest.accelerator
            or params.get("accelerator")
            or tags.get("accelerator"),
            params={**manifest.params, **params},
            tags={**manifest.tags, **tags},
            outcome=outcome,
            model=manifest.model or params.get("model") or tags.get("model"),
            version_label=manifest.version_label
            or params.get("version")
            or tags.get("version"),
        )
        write_manifest(staged, manifest)
        os.replace(staged, out)
    return out
