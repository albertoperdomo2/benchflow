from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from benchflow import remote_jobs
from benchflow.mlflow import artifacts
from benchflow.cluster import CommandError


class _ArtifactEntry:
    def __init__(self, path: str, size: int, *, is_dir: bool = False) -> None:
        self.path = path
        self.file_size = size
        self.is_dir = is_dir


def test_transient_kubernetes_webhook_failure_is_retryable() -> None:
    error = CommandError(
        'failed calling webhook "mpod.kb.io": no endpoints available for service '
        '"kueue-webhook-service"'
    )

    assert remote_jobs.is_transient_kubernetes_error(error)


def test_remote_cleanup_path_must_be_a_job_result_descendant() -> None:
    assert (
        remote_jobs._validated_remote_results_path(
            "/benchmark-results/remote-jobs/benchflow-artifacts-123/artifacts"
        )
        == "/benchmark-results/remote-jobs/benchflow-artifacts-123/artifacts"
    )
    for unsafe_path in (
        "/benchmark-results/remote-jobs",
        "/benchmark-results",
        "/tmp/artifacts",
        "relative/artifacts",
    ):
        with pytest.raises(CommandError, match="refusing to delete"):
            remote_jobs._validated_remote_results_path(unsafe_path)


def test_ambiguous_create_accepts_an_existing_named_resource(monkeypatch) -> None:
    create_calls = 0

    def fail_create(*_args, **_kwargs) -> None:
        nonlocal create_calls
        create_calls += 1
        raise CommandError("error from server (Timeout): response deadline exceeded")

    monkeypatch.setattr(remote_jobs, "create_manifest", fail_create)
    monkeypatch.setattr(
        remote_jobs,
        "_resource_payload_or_none",
        lambda **_kwargs: {"metadata": {"name": "durable-job"}},
    )

    remote_jobs._create_manifest_idempotently(
        "kind: Job",
        namespace="benchflow",
        kind="job",
        name="durable-job",
    )

    assert create_calls == 1


def test_ambiguous_mlflow_upload_is_success_when_exact_size_was_committed(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "trace.jsonl"
    artifact.write_bytes(b"trace payload")

    class Client:
        def log_artifact(self, *_args, **_kwargs) -> None:
            raise RuntimeError("too many 504 error responses")

        def list_artifacts(self, _run_id: str, path: str):
            assert path == "runtime-artifacts/oracle-trace"
            return [
                _ArtifactEntry(
                    "runtime-artifacts/oracle-trace/trace.jsonl",
                    artifact.stat().st_size,
                )
            ]

    artifacts._upload_artifact_with_recovery(
        Client(),
        mlflow_run_id="run-123",
        file_path=artifact,
        artifact_dir="runtime-artifacts/oracle-trace",
        remote_path="runtime-artifacts/oracle-trace/trace.jsonl",
    )


def test_artifact_pipeline_tasks_have_bounded_retries() -> None:
    pipeline_path = Path(__file__).resolve().parents[1] / "tekton/pipelines/e2e.yaml"
    pipeline = yaml.safe_load(pipeline_path.read_text(encoding="utf-8"))
    tasks = {task["name"]: task for task in pipeline["spec"]["tasks"]}
    finally_tasks = {task["name"]: task for task in pipeline["spec"]["finally"]}

    for task_name in ("collect-artifacts", "collect-metrics"):
        assert tasks[task_name]["retries"] == 2
    for task in tasks.values():
        assert not (
            task.get("onError") == "continue" and int(task.get("retries", 0)) > 0
        )
    assert list(finally_tasks) == ["finalize"]
