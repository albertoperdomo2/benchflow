"""Publish a local bundle and recreate one from an MLflow run."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import datetime
from itertools import batched
from pathlib import Path
from urllib.parse import urlencode
from uuid import uuid4

from mlflow.entities import Metric
from mlflow.exceptions import MlflowException

from ..benchmarks.metrics import MetricSample, metric_history_path, read_metric_history
from ..bundle import inspect_bundle, load_bundle
from ..bundle.manifest import locked_bundle, read_publication_receipt, write_manifest
from ..json_io import write_object
from ..contracts import ValidationError
from ..contracts.bundle import FINALIZED_AT_TAG
from ..mlflow_compat import configure_mlflow_tracking, create_mlflow_client
from .artifacts import (
    _configure_resilient_artifact_uploads,
    _run_artifact_sizes,
    _upload_artifact_with_recovery,
)
from .layout import download_files, json_file, publish_files


PUBLICATION_TAG = "benchflow.publication_id"
_PUBLICATION_VERSION = 2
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


def _receipt(path: Path, uri: str, experiment: str, start: int | None) -> dict:
    # Remember which store owns the run without persisting credentials in a URI.
    target = hashlib.sha256(
        (uri.rstrip("/") + "\0" + os.getenv("MLFLOW_WORKSPACE", "")).encode()
    ).hexdigest()
    if path.is_symlink():
        raise ValidationError("A publication receipt must be a regular file")
    if path.exists():
        state = read_publication_receipt(path)
        if (state.get("tracking_id"), state.get("experiment")) != (target, experiment):
            raise ValidationError(
                f"{path} belongs to another MLflow tracking destination or experiment"
            )
        return state
    state = {
        "publication_version": _PUBLICATION_VERSION,
        "publication_id": str(uuid4()),
        "tracking_id": target,
        "experiment": experiment,
        "start_time": start if start is not None else time.time_ns() // 1_000_000,
        "files": {},
    }
    write_object(path, state)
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
    digests = {}
    for file in set(files.values()):
        with file.open("rb") as stream:
            digests[file] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {name: digests[file] for name, file in files.items()}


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


def _metric_digest(samples: list[MetricSample]) -> str:
    rows = sorted(
        (row.key, row.step, row.timestamp, row.value.hex()) for row in samples
    )
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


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
    # A tracking run can include setup and cleanup outside the benchmark window.
    run_start = manifest.mlflow_lifecycle.get(
        "start_time_ms", start if start is not None else end
    )
    run_end = manifest.mlflow_lifecycle.get("end_time_ms", end)
    if run_start == 0 or run_end == 0:
        raise ValidationError(
            "The MLflow client treats a zero run timestamp as unspecified"
        )
    receipt_path = root / "publish.json"
    state = (
        _receipt(receipt_path, tracking_uri, experiment, run_start)
        if receipt_path.exists()
        else None
    )
    if (
        (state or FINALIZED_AT_TAG in manifest.tags)
        and (finalized := _STATUSES.get(manifest.steps.get("finalize", "")))
        and finalized != status
    ):
        # Older execution snapshots could replace the outcome after the
        # finalizer had already published it. Keep the original tracking run.
        raise ValidationError(
            f"The bundle outcome {manifest.outcome!r} conflicts with its finalized "
            f"MLflow status {finalized}. Retrieve the execution again "
            "with bflow experiment results or download the original MLflow run."
        )
    files = publish_files(
        root, manifest, scratch, previous_paths=state["files"] if state else ()
    )
    hashes = _fingerprints(files)
    if state is None:
        # A misconfigured destination must not claim the bundle.
        configure_mlflow_tracking(tracking_uri)
        state = _receipt(receipt_path, tracking_uri, experiment, run_start)
    if run_start is not None and run_start != state["start_time"]:
        raise ValidationError(
            "The bundle run start differs from its existing MLflow publication"
        )
    missing = state["files"].keys() - hashes
    if missing:
        raise ValidationError(
            f"Previously published files are missing from the source bundle: {', '.join(sorted(missing))}"
        )
    if (
        state.get("status") == status
        and state.get("publication_version") == _PUBLICATION_VERSION
        and state["files"] == hashes
        and state.get("run_id")
    ):
        return state["run_id"]

    default_time = end if end is not None else state["start_time"]
    samples = list(read_metric_history(root, manifest, default_timestamp=default_time))
    history_digest = _metric_digest(samples)
    saved_digest = state.get("metrics_digest", history_digest)
    if saved_digest != history_digest:
        # A v1 receipt may have committed the sweep at the common measurement
        # end. Resume those exact rows, including after an ambiguous log_batch.
        if (
            manifest.tool == "guidellm"
            and (
                state.get("publication_version") is None
                or state.get("legacy_metric_timestamps")
            )
            and not metric_history_path(root, manifest).exists()
        ):
            samples = [replace(row, timestamp=default_time) for row in samples]
            history_digest = _metric_digest(samples)
            state["legacy_metric_timestamps"] = True
        if saved_digest != history_digest:
            raise ValidationError(
                "The bundle metric history differs from the history already published to this MLflow run"
            )
    tool_metadata = (
        {"benchmark_tool": manifest.tool} if manifest.tool != "unknown" else {}
    )
    params = {**manifest.params, **tool_metadata}
    for key, value in (
        ("model", manifest.model),
        ("tp", manifest.tp),
        ("replicas", manifest.replicas),
        ("gpu_count", manifest.gpu_count),
        ("version", manifest.version_label),
        ("accelerator", manifest.accelerator or manifest.tags.get("accelerator")),
    ):
        if value is not None:
            params.setdefault(key, str(value))
    if manifest.tags.get("runtime_kind") == "inference-sim":
        params["gpu_count"] = "0"
    tags = {
        "mlflow.source.name": "bflow",
        "mlflow.source.type": "LOCAL",
        **manifest.tags,
        **tool_metadata,
        PUBLICATION_TAG: state["publication_id"],
    }
    for key in (
        "model",
        "version",
        "deployment_type",
        "vllm_version",
        "guidellm_version",
        "accelerator",
    ):
        if key in params:
            tags.setdefault(key, params[key])
    tags["benchflow.final_status"] = status
    if manifest.error_summary:
        tags.setdefault("benchflow.finalizer_reason", manifest.error_summary)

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
    write_object(receipt_path, state)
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
        write_object(receipt_path, state)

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
        write_object(receipt_path, state)
        _publish_metrics(client, run, samples)
    if run.info.status != status or (
        run_end is not None and run.info.end_time != run_end
    ):
        client.set_terminated(run_id, status=status, end_time=run_end)
    state.update(status=status, files=hashes, publication_version=_PUBLICATION_VERSION)
    write_object(receipt_path, state)
    return run_id


def publish_bundle(root: Path, *, tracking_uri: str, experiment: str) -> str:
    """Publish evidence while holding one durable identity for this bundle and destination."""
    if not tracking_uri.strip() or not experiment.strip():
        raise ValidationError("A tracking URI and MLflow experiment are required")
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValidationError(f"Bundle directory does not exist: {root}")
    with locked_bundle(root), tempfile.TemporaryDirectory() as scratch:
        return _publish(
            root,
            tracking_uri=tracking_uri,
            experiment=experiment,
            scratch=Path(scratch),
        )


def _save_history(client, run, path: Path) -> None:
    rows = []
    for key in sorted(run.data.metrics):
        for metric in client.get_metric_history(run.info.run_id, key):
            row = asdict(MetricSample(key, metric.value, metric.step, metric.timestamp))
            if not math.isfinite(metric.value):
                row["value"] = str(metric.value)
            rows.append(row)
    # An empty archive distinguishes an untracked native result from a new
    # bundle whose metrics should be derived from its benchmark files.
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
        tags = dict(run.data.tags)
        params = dict(run.data.params)
        if (staged / "bundle.json").exists():
            manifest = load_bundle(staged)
        else:
            tool = tags.get("benchmark_tool") or params.get("benchmark_tool")
            if not any(staged.iterdir()):
                tool = tool or "unknown"
            manifest = inspect_bundle(
                staged,
                tool=tool,
                fallback_tool="unknown",
                partial=run.info.status in {"FAILED", "KILLED", "RUNNING"},
            )
        history = metric_history_path(staged, manifest)
        _save_history(client, run, history)
        if (staged / manifest.evidence.get("metadata", "metadata")).is_file():
            manifest = replace(
                manifest,
                evidence={
                    **manifest.evidence,
                    "mlflow-metric-history": history.relative_to(staged).as_posix(),
                },
            )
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
                and int(value) >= (0 if key == "gpu_count" else 1)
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
            mlflow_lifecycle={
                key: value
                for key, value in (
                    ("start_time_ms", run.info.start_time),
                    ("end_time_ms", run.info.end_time),
                )
                if value is not None
            },
            outcome=outcome,
            model=manifest.model or params.get("model") or tags.get("model"),
            version_label=manifest.version_label
            or params.get("version")
            or tags.get("version"),
        )
        write_manifest(staged, manifest)
        os.replace(staged, out)
    return out
