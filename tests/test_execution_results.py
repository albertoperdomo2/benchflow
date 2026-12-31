import json
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from click.testing import CliRunner

from benchflow.bundle import load_bundle
from benchflow.cli import cli
from benchflow.cluster import CommandError, command_deadline
from benchflow.contracts import ValidationError
from benchflow.json_io import read_object
from benchflow.orchestration import results
from benchflow import remote_jobs


def execution(name, **labels):
    return {
        "metadata": {
            "name": name,
            "labels": {"benchflow.io/experiment": "sweep", **labels},
        },
        "spec": {
            "taskRunTemplate": {"serviceAccountName": "custom-runner"},
            "workspaces": [
                {
                    "name": "results",
                    "subPath": "evidence",
                    "persistentVolumeClaim": {"claimName": "team-results"},
                }
            ],
        },
        "status": {
            "pipelineSpec": {
                "params": [
                    {"name": "BENCHFLOW_IMAGE", "default": "image@sha256:pinned"}
                ]
            }
        },
    }


def copy_logs(volume, *, remote_path, local_dir):
    assert (volume.namespace, volume.claim, volume.service_account) == (
        "team",
        "team-results",
        "custom-runner",
    )
    assert volume.kubeconfig == "" and volume.image == "image@sha256:pinned"
    assert remote_path == "/benchmark-results/evidence/child"
    (local_dir / "logs").mkdir(parents=True)
    (local_dir / "logs/worker.log").write_text("interrupted")


def test_command_retrieves_partial_evidence_without_tracking_or_run_plan(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(results, "get_execution", lambda *_: execution("child"))
    monkeypatch.setattr(results, "copy_results_volume", copy_logs)
    target = tmp_path / "retrieved"
    target.mkdir()
    result = CliRunner().invoke(
        cli,
        ["experiment", "results", "child", "--namespace", "team", "-o", str(target)],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    assert load_bundle(target).evidence == {"logs": "logs"}
    assert (target / "logs/worker.log").read_text() == "interrupted"
    with pytest.raises(ValidationError, match="empty or new"):
        results.fetch_execution_results("team", "child", target)


def test_failed_copy_preserves_output(monkeypatch, tmp_path):
    monkeypatch.setattr(results, "get_execution", lambda *_: execution("child"))

    def fail(volume, **kwargs):
        copy_logs(volume, **kwargs)
        raise CommandError("PVC unavailable")

    monkeypatch.setattr(results, "copy_results_volume", fail)
    target = tmp_path / "empty"
    target.mkdir()
    with pytest.raises(CommandError, match="PVC unavailable"):
        results.fetch_execution_results("team", "child", target)
    assert list(target.iterdir()) == []


def test_partial_matrix_keeps_available_children_and_names_failures(
    monkeypatch, tmp_path
):
    parent = execution(
        "parent",
        **{
            "benchflow.io/platform": "matrix",
            "benchflow.io/mode": "matrix",
            "benchflow.io/matrix-size": "3",
        },
    )
    monkeypatch.setattr(results, "get_execution", lambda *_: parent)

    def children(namespace, *, label_selector):
        assert (namespace, label_selector) == (
            "team",
            "benchflow.io/parent-execution=parent",
        )
        return [execution("unavailable"), execution("child")]

    monkeypatch.setattr(results, "list_execution_payloads", children)

    def copy(volume, **kwargs):
        if kwargs["remote_path"].endswith("unavailable"):
            raise CommandError("PVC unavailable")
        copy_logs(volume, **kwargs)

    monkeypatch.setattr(results, "copy_results_volume", copy)
    dest = tmp_path / "matrix"
    with pytest.raises(CommandError, match="matrix.json"):
        results.fetch_execution_results("team", "parent", dest)
    index = read_object(dest / "matrix.json")
    assert index["expected"] == 3 and not index["complete"]
    assert (
        index["children"][0]["path"] == "child"
        and index["children"][1]["error"] == "PVC unavailable"
    )
    assert load_bundle(dest / "child").evidence["logs"] == "logs"
    assert not (dest / "unavailable").exists()


def test_reader_mounts_claim_read_only_without_cluster_credentials(monkeypatch):
    create = Mock()
    monkeypatch.setattr(remote_jobs, "_create_manifest_idempotently", create)
    volume = remote_jobs.ResultsVolume(
        "team", "results", "team-runner", "pinned", "experiment"
    )
    remote_jobs._create_reader_pod(volume, pod_name="read-evidence", read_only=True)
    spec = yaml.safe_load(create.call_args.args[0])["spec"]
    assert not spec["automountServiceAccountToken"]
    assert spec["volumes"][0]["persistentVolumeClaim"] == {
        "claimName": "results",
        "readOnly": True,
    }
    assert spec["containers"][0]["volumeMounts"][0]["readOnly"]
    assert 600 < spec["activeDeadlineSeconds"] <= 86400
    with command_deadline(time.monotonic() + 10):
        remote_jobs._create_reader_pod(volume, pod_name="read-evidence", read_only=True)
    assert (
        0
        < yaml.safe_load(create.call_args.args[0])["spec"]["activeDeadlineSeconds"]
        <= 10
    )


@pytest.mark.parametrize(
    ("tekton", "cancelled", "expected"),
    [
        ("True", False, "succeeded"),
        ("False", False, "failed"),
        ("False", True, "cancelled"),
        ("Unknown", False, "running"),
    ],
)
@pytest.mark.parametrize("with_manifest", [False, True])
def test_snapshot_recovers_execution_outcome(
    monkeypatch, tmp_path, tekton, cancelled, expected, with_manifest
):
    run = execution("child")
    run["metadata"]["uid"] = "run-uid"
    run["status"]["conditions"] = [
        {"type": "Succeeded", "status": tekton, "message": "execution detail"}
    ]
    if cancelled:
        run["spec"]["status"] = "CancelledRunFinally"
    monkeypatch.setattr(results, "get_execution", lambda *_: run)

    def copy(volume, **kwargs):
        copy_logs(volume, **kwargs)
        assert volume.owner_reference["uid"] == "run-uid"
        if with_manifest:
            (kwargs["local_dir"] / "bundle.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "producer": "benchflow",
                        "tool": "guidellm",
                        "outcome": "succeeded",
                        "steps": {"benchmark": "succeeded"},
                        "evidence": {"logs": "logs"},
                    }
                )
            )

    monkeypatch.setattr(results, "copy_results_volume", copy)
    root = results.fetch_execution_results("team", "child", tmp_path / "out")
    manifest = load_bundle(root)
    assert manifest.outcome == expected
    assert manifest.evidence["logs"] == "logs" and (root / "logs/worker.log").is_file()
    if expected in {"failed", "cancelled"}:
        assert manifest.error_summary == "execution detail"
    if expected == "running":
        from benchflow.mlflow import publish_bundle

        with pytest.raises(ValidationError, match="terminal"):
            publish_bundle(
                root,
                tracking_uri=f"sqlite:///{tmp_path / 'unused.db'}",
                experiment="offline",
            )


def test_corrupt_manifest_preserves_original_and_verified_partial_evidence(
    monkeypatch, tmp_path
):
    run = execution("child")
    run["status"]["conditions"] = [
        {"type": "Succeeded", "status": "False", "reason": "Timeout"}
    ]
    monkeypatch.setattr(results, "get_execution", lambda *_: run)

    def copy(volume, **kwargs):
        copy_logs(volume, **kwargs)
        (kwargs["local_dir"] / "bundle.json").write_text('{"schema_version":')

    monkeypatch.setattr(results, "copy_results_volume", copy)
    root = tmp_path / "out"
    with pytest.raises(CommandError, match="partial evidence"):
        results.fetch_execution_results("team", "child", root)
    manifest = load_bundle(root)
    assert manifest.outcome == "failed"
    assert (
        root / manifest.evidence["original_manifest"]
    ).read_text() == '{"schema_version":'
    assert (root / "logs/worker.log").read_text() == "interrupted"


def test_active_execution_remains_unpublishable_after_final_checkpoint(tmp_path):
    status_path = tmp_path / "pipelinerun-status.json"
    status_path.write_text("original evidence")
    (tmp_path / "bundle.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "producer": "benchflow",
                "tool": "guidellm",
                "evidence": {"original": status_path.name},
                "outcome": "succeeded",
                "tags": {"benchflow.finalized_at": "2025-01-01T00:00:00Z"},
                "steps": {"finalize": "succeeded"},
            }
        )
    )
    outcome, _ = results._snapshot_manifest(tmp_path, execution("child"))
    assert outcome == load_bundle(tmp_path).outcome == "running"
    assert status_path.read_text() == "original evidence"
    (observation,) = tmp_path.glob("pipelinerun-status-*.json")
    assert read_object(observation)["status"] == "Pending"


@pytest.mark.parametrize("receipt", ["valid", "missing", "damaged"])
def test_legacy_finalizer_needs_evidence_it_reached_publication(tmp_path, receipt):
    root = tmp_path / "child"
    root.mkdir()
    (root / "bundle.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "producer": "benchflow",
                "tool": "guidellm",
                "evidence": {},
                "outcome": "succeeded",
                "steps": {"finalize": "succeeded"},
            }
        )
    )
    if receipt == "valid":
        # A tracking outage may leave the durable ID without a remote run ID.
        (root / "publish.json").write_text(
            json.dumps(
                {
                    "publication_id": "63c40486-5c3c-4a2d-b7f5-b620251005d3",
                    "files": {},
                    "start_time": 1234,
                }
            )
        )
    elif receipt == "damaged":
        (root / "publish.json").write_text("{")
    run = execution("child")
    run["status"]["conditions"] = [
        {"type": "Succeeded", "status": "False", "reason": "Timeout"}
    ]
    outcome, _ = results._snapshot_manifest(root, run)
    assert outcome == ("succeeded" if receipt == "valid" else "failed")
    assert read_object(root / "pipelinerun-status.json")["status"] == "Timeout"


def test_duplicate_matrix_indices_and_active_snapshots_are_incomplete(
    monkeypatch, tmp_path
):
    parent = execution(
        "matrix",
        **{
            "benchflow.io/platform": "matrix",
            "benchflow.io/mode": "matrix",
            "benchflow.io/matrix-size": "2",
        },
    )
    kids = [
        execution(name, **{"benchflow.io/matrix-index": "1"})
        for name in ("alpha", "beta")
    ]
    monkeypatch.setattr(results, "get_execution", lambda *_: parent)
    monkeypatch.setattr(results, "list_execution_payloads", lambda *a, **kw: kids)

    def copy(volume, *, local_dir, **kwargs):
        (local_dir / "logs").mkdir(parents=True)
        (local_dir / "logs/available").write_text("partial")

    monkeypatch.setattr(results, "copy_results_volume", copy)
    out = tmp_path / "out"
    with pytest.raises(CommandError, match="matrix.json"):
        results.fetch_execution_results("team", "matrix", out)
    index = read_object(out / "matrix.json")
    assert not index["complete"] and index["missing_indices"] == [2]
    assert [r["outcome"] for r in index["children"]] == ["running", "running"]
    assert (out / "alpha/logs/available").is_file() and (
        out / "beta/logs/available"
    ).is_file()


@pytest.mark.parametrize("copy_failed", [False, True])
def test_cleanup_timeout_preserves_copy_outcome(monkeypatch, tmp_path, copy_failed):
    volume = remote_jobs.ResultsVolume("team", "pvc", "runner", "image", "experiment")
    monkeypatch.setattr(remote_jobs, "require_any_command", lambda *_: "kubectl")
    monkeypatch.setattr(remote_jobs.shutil, "which", lambda *_: None)
    monkeypatch.setattr(remote_jobs, "_create_reader_pod", lambda *a, **kw: None)
    monkeypatch.setattr(remote_jobs, "_wait_for_reader_pod", lambda *a, **kw: None)
    diagnostics = []
    monkeypatch.setattr(remote_jobs, "warning", diagnostics.append)

    def copy(*a, local_dir, **kw):
        if copy_failed:
            raise CommandError("original missing evidence")
        (local_dir / "worker.log").write_text("retrieved")

    monkeypatch.setattr(remote_jobs, "_copy_remote_results_directory_with_oc_cp", copy)

    def cleanup(args, **kw):
        assert "delete" in args
        raise CommandError("cleanup timeout")

    monkeypatch.setattr(remote_jobs, "run_command", cleanup)

    def fetch():
        return remote_jobs.copy_results_volume(
            volume, remote_path="/benchmark-results/run", local_dir=tmp_path
        )

    if copy_failed:
        with pytest.raises(CommandError, match="original missing evidence"):
            fetch()
    else:
        fetch()
        assert (tmp_path / "worker.log").read_text() == "retrieved"
    assert (
        "Delete pod/benchflow-reader-" in diagnostics[-1]
        and "cleanup timeout" in diagnostics[-1]
    )


def test_execution_role_can_fetch_local_results_for_remote_runs():
    assets = (
        Path(__file__).resolve().parents[1]
        / "src/benchflow/assets/bootstrap/rbac/execution-runner.yaml"
    )
    role = next(
        doc for doc in yaml.safe_load_all(assets.read_text()) if doc["kind"] == "Role"
    )

    def permitted(resource):
        return {
            verb
            for rule in role["rules"]
            if rule["apiGroups"] == [""] and resource in rule["resources"]
            for verb in rule["verbs"]
        }

    assert {"create", "get", "delete"} <= permitted("pods")
    assert {"get", "create"} <= permitted("pods/exec")
