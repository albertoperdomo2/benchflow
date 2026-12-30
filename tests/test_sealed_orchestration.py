"""Reconstruct the runner and Tekton definitions exclusively from archived inputs."""

from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from benchflow import remote_jobs
from benchflow.commands.inputs import single_plan
from benchflow.contracts import ValidationError
from benchflow.contracts.transport import run_plan_argument, unpack_run_plan
from benchflow.kube import executors
from benchflow.kueue import KUEUE_SKIP_RESERVATION_LABEL
from benchflow.loaders import load_run_plan_data
from benchflow.orchestration import matrix_payloads, rerun, service, stages, tekton
from benchflow.replay import inputs, locking


@pytest.fixture
def sealed(tmp_path, monkeypatch, replay_origins):
    base = single_plan(Path("experiments/smoke/qwen3-06b-vllm-smoke.yaml"))
    base = replace(
        base,
        stages=replace(base.stages, benchmark=False, download=False),
        execution=replace(base.execution, namespace="experiments"),
        target_cluster=replace(
            base.target_cluster, name="west", kubeconfig_secret="west-creds"
        ),
    )

    def pin(ref):
        return ref.split("@")[0] + "@sha256:" + hashlib.sha256(ref.encode()).hexdigest()

    def hub(repo, **kw):
        return {
            "kind": "huggingface",
            "repo": repo,
            "revision": "a" * 40,
            "repo_type": kw["repo_type"],
            "files": [{"path": "model.safetensors", "size": 1, "sha256": "c" * 64}],
        }

    monkeypatch.setattr(locking, "pin_image", pin)
    monkeypatch.setattr(inputs, "hf_source", hub)
    return locking.seal_plans(
        [base], benchflow_image="registry.test/runner", cache_dir=tmp_path
    )[0]


def test_frozen_single_survives_archive_scoping_and_runner_drift(
    sealed, tmp_path, monkeypatch
):
    start = service.render_execution_manifest(sealed)
    pipeline = start["spec"]["pipelineSpec"]
    assert start["spec"]["taskRunTemplate"]["podTemplate"]["nodeSelector"] == {
        "kubernetes.io/os": "linux",
        "kubernetes.io/arch": "amd64",
    }
    assert pipeline == sealed.replay.pipelines["benchflow-e2e"]
    assert all(
        "taskRef" not in call and "taskSpec" in call
        for call in pipeline["tasks"] + pipeline["finally"]
    )
    for task in pipeline["tasks"]:
        if task["name"] in {"platform-setup", "deploy", "download-model", "benchmark"}:
            (step,) = task["taskSpec"]["steps"]
            if task["name"] in {"platform-setup", "deploy"}:
                root = "$(workspaces.replay-cache.path)"
                replay_cache = {"name": "replay-cache", "workspace": "results"}
                assert replay_cache in task["workspaces"]
            else:
                root = "/models-storage"
                mount = {"name": "models-storage", "mountPath": root}
                assert mount in step["volumeMounts"]
            env = {item["name"]: item.get("value") for item in step["env"]}
            assert env["BENCHFLOW_REPLAY_CACHE"] == f"{root}/.benchflow-replay"
    assert "pipelineRef" not in start["spec"]
    assert (
        tekton.pipeline_parameter(start, "BENCHFLOW_IMAGE")
        == sealed.replay.runner_image
    )
    monkeypatch.setattr(
        tekton, "_get_pipeline", lambda *_: pytest.fail("read mutable Pipeline")
    )
    names = tekton._pipeline_task_names(start)
    assert names == [c["name"] for c in pipeline["tasks"] + pipeline["finally"]]
    historical = {
        "metadata": {"namespace": "team"},
        "spec": {"pipelineRef": {"name": "changed"}},
        "status": {"pipelineSpec": pipeline},
    }
    assert tekton._pipeline_task_names(historical) == names

    queued, concrete = service._materialize_execution_name(start, "experiments")
    arg = tekton.pipeline_parameter(queued, "RUN_PLAN")
    assert len(arg) < 128 * 1024 and '"encoding":"gzip+base64"' in arg
    worker = load_run_plan_data(json.loads(arg))
    assert worker.replay.digest == sealed.replay.digest
    assert worker.deployment.release_name != sealed.deployment.release_name
    assert worker.target_cluster.kubeconfig_secret == "west-creds"
    assert queued["metadata"]["labels"]["benchflow.io/requested-gpus"] == "1"
    assert queued["metadata"]["annotations"]["benchflow.io/setup-key"]
    saved = tmp_path / "prior.json"
    saved.write_text(json.dumps(queued))
    again = rerun.render_rerun("experiments", str(saved), "all")
    assert again["spec"]["pipelineSpec"] == pipeline
    second, name = service._materialize_execution_name(again, "experiments")
    assert name != concrete
    child = load_run_plan_data(
        json.loads(tekton.pipeline_parameter(second, "RUN_PLAN"))
    )
    assert (
        child.replay.digest == sealed.replay.digest
        and child.deployment.release_name != worker.deployment.release_name
    )
    with pytest.raises(ValidationError, match="runner image"):
        rerun.render_rerun_manifest(queued, benchflow_image="other/runner:latest")
    with pytest.raises(ValidationError, match="namespace"):
        service._materialize_execution_name(start, "other")
    bad = deepcopy(start)
    bad["metadata"]["labels"][KUEUE_SKIP_RESERVATION_LABEL] = "true"
    with pytest.raises(ValidationError, match="label"):
        service._materialize_execution_name(bad, "experiments")
    bad = deepcopy(start)
    bad["spec"]["taskRunSpecs"] = [
        {"pipelineTaskName": "benchmark", "serviceAccountName": "different"}
    ]
    with pytest.raises(ValidationError, match="taskRunSpecs"):
        service._materialize_execution_name(bad, "experiments")

    raw = worker.to_dict()
    raw["metadata"]["labels"]["literal"] = "$(BENCHFLOW_IMAGE)"
    encoded = run_plan_argument(raw)
    assert (
        "$(BENCHFLOW_IMAGE)" not in encoded
        and unpack_run_plan(json.loads(encoded)) == raw
    )
    with pytest.raises(ValidationError, match="compressed"):
        unpack_run_plan({"replay": {"encoding": "gzip+base64", "snapshot": "invalid"}})


def test_matrix_stores_one_template_set_and_children_recover_it(sealed, monkeypatch):
    matrix = service.render_matrix_execution_manifest([sealed, sealed])
    assert (
        matrix["spec"]["taskRunTemplate"]["podTemplate"]["nodeSelector"][
            "kubernetes.io/arch"
        ]
        == "amd64"
    )
    assert matrix["spec"]["pipelineSpec"] == sealed.replay.pipelines["benchflow-matrix"]
    raw = matrix["metadata"]["annotations"][matrix_payloads.RUN_PLANS_ANNOTATION]
    transport = json.loads(raw)
    assert "pipelines" in transport and all(
        "pipelines" not in p["replay"] for p in transport["plans"]
    )
    assert rerun.render_rerun_manifest(matrix)["spec"] == matrix["spec"]
    monkeypatch.setattr(rerun, "get_execution", lambda *_: matrix)
    monkeypatch.setattr(
        rerun, "summarize_execution", lambda *_: {"finished": True, "succeeded": False}
    )
    monkeypatch.setattr(
        rerun,
        "list_execution_payloads",
        lambda *a, **k: pytest.fail(
            "the full archive includes never-submitted children"
        ),
    )
    assert (
        rerun.render_rerun("experiments", "past-matrix", "all")["spec"]
        == matrix["spec"]
    )
    captured = []
    monkeypatch.setattr(
        matrix_payloads,
        "create_manifest",
        lambda raw, _: captured.append(json.loads(raw)),
    )
    matrix_payloads.create_matrix_run_plans_configmap(
        namespace="experiments", execution_name="previous", run_plans_json=raw
    )
    recovered = [
        load_run_plan_data(p)
        for p in json.loads(
            matrix_payloads.decode_matrix_run_plans_configmap(captured[0])
        )
    ]
    waiting = []
    monkeypatch.setattr(
        service,
        "submit_execution_manifest",
        lambda manifest, ns: (waiting.append(manifest), "child" + str(len(waiting)))[1],
    )
    monkeypatch.setattr(service, "_wait_for_matrix_children", lambda *a, **k: None)
    service.run_matrix_supervisor(recovered, child_execution_name="benchflow-e2e")
    assert len(waiting) == 2
    for manifest in waiting:
        assert (
            manifest["spec"]["pipelineSpec"] == sealed.replay.pipelines["benchflow-e2e"]
        )
        assert (
            tekton.pipeline_parameter(manifest, "BENCHFLOW_IMAGE")
            == sealed.replay.runner_image
        )
        assert (
            manifest["metadata"]["labels"]["benchflow.io/kueue-skip-reservation"]
            == "false"
        )
    altered = replace(sealed, replay=replace(sealed.replay, runner_image="different"))
    with pytest.raises(ValidationError, match="share one sealed runner"):
        service.render_matrix_execution_manifest([sealed, altered])


def test_matrix_keeps_each_sealed_childs_deploy_timeout(sealed):
    fields = asdict(sealed.replay)
    for derived in ("version", "source_sha256", "digest"):
        del fields[derived]
    deploy = next(
        t
        for t in fields["pipelines"]["benchflow-e2e"]["tasks"]
        if t["name"] == "deploy"
    )
    deploy["timeout"] = "8h"
    extended = replace(
        sealed, replay=sealed.replay.create(plan=sealed.to_dict(), **fields)
    )
    children = [sealed, extended, extended]
    matrix = service.render_matrix_execution_manifest(children)
    packed = json.loads(
        matrix["metadata"]["annotations"][matrix_payloads.RUN_PLANS_ANNOTATION]
    )
    assert len(packed["pipeline_sets"]) == 1
    recovered = [
        load_run_plan_data(p) for p in matrix_payloads.expand_matrix_payload(packed)
    ]
    for child, original in zip(recovered, children, strict=True):
        assert child.replay == original.replay
        assert (
            service.render_execution_manifest(child)["spec"]["pipelineSpec"]
            == original.replay.pipelines["benchflow-e2e"]
        )
    packed["pipeline_sets"].clear()
    with pytest.raises(ValidationError, match="pipeline set"):
        matrix_payloads.expand_matrix_payload(packed)


def test_actual_job_and_cache_mount_use_sealed_runner(sealed, monkeypatch, tmp_path):
    runner = sealed.replay.runner_image
    captures = []
    monkeypatch.setenv("BENCHFLOW_REMOTE_IMAGE", "wrong:latest")
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "test")
    monkeypatch.delenv("BENCHFLOW_TARGET_JOB", raising=False)
    assert isinstance(
        executors.select_executor(
            sealed,
            network=True,
            endpoint="https://outside.test",
            require_replay_cache=True,
        ),
        executors.TargetJobExecutor,
    )
    monkeypatch.setattr(
        remote_jobs,
        "_create_manifest_idempotently",
        lambda text, **kw: captures.append(yaml.safe_load(text)),
    )
    remote_jobs._create_remote_job(
        sealed, job_kind="benchmark", job_name="test", args=[]
    )
    pod = captures[0]["spec"]["template"]["spec"]
    assert pod["nodeSelector"] == {
        "kubernetes.io/os": "linux",
        "kubernetes.io/arch": "amd64",
    }
    container = pod["containers"][0]
    assert container["image"] == runner
    assert {e["name"]: e.get("value") for e in container["env"]}[
        "BENCHFLOW_REPLAY_CACHE"
    ] == "/models-storage/.benchflow-replay"
    assert pod["volumes"] == [
        {
            "name": "models-storage",
            "persistentVolumeClaim": {
                "claimName": sealed.deployment.model_storage.pvc_name
            },
        }
    ]
    assert container["volumeMounts"] == [
        {"name": "models-storage", "mountPath": "/models-storage"}
    ]
    captured = []
    monkeypatch.setattr(
        remote_jobs, "copy_results_volume", lambda volume, **_: captured.append(volume)
    )
    remote_jobs.copy_remote_results_directory(
        sealed, remote_path="/unused", local_dir=tmp_path
    )
    assert captured[0].image == runner
    assert captured[0].runner_platform == "linux/amd64"
    paths = {
        f"stage_{name}_path": tmp_path / name
        for name in ("download", "deploy", "wait", "benchmark", "collect")
    }
    stages.resolve_run_plan_stages(sealed, **paths)
    assert (
        not sealed.stages.download
        and paths["stage_download_path"].read_text() == "true"
    )
