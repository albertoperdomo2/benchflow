from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchflow import model
from benchflow.models import ModelSpec, ModelStorageSpec


def _plan() -> SimpleNamespace:
    return SimpleNamespace(
        model=ModelSpec(name="org/model"),
        deployment=SimpleNamespace(model_storage=ModelStorageSpec()),
    )


def _write_complete_model(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"weights")
    (path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (path / "tokenizer.json").write_text("{}", encoding="utf-8")


def test_download_publishes_complete_model_atomically(
    monkeypatch, tmp_path: Path
) -> None:
    downloaded_to: list[Path] = []

    def snapshot_download(**kwargs: object) -> None:
        destination = Path(str(kwargs["local_dir"]))
        downloaded_to.append(destination)
        _write_complete_model(destination)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=snapshot_download),
    )

    target = model.download_model(_plan(), models_storage_path=tmp_path)

    assert target == tmp_path / "models/org-model"
    assert model._is_complete_model_cache(target)
    assert downloaded_to[0] != target
    assert ".benchflow-partial-" in downloaded_to[0].name
    assert not downloaded_to[0].exists()


def test_download_rechecks_complete_cache_after_lock(
    monkeypatch, tmp_path: Path
) -> None:
    target = tmp_path / "models/org-model"
    _write_complete_model(target)

    def unexpected_download(**_kwargs: object) -> None:
        raise AssertionError("complete model cache should not be downloaded again")

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=unexpected_download),
    )

    assert model.download_model(_plan(), models_storage_path=tmp_path) == target


def test_local_model_command_uses_the_caller_cache_and_preserves_existing_files(
    tmp_path, monkeypatch
):
    import huggingface_hub
    from benchflow.cli import main
    from benchflow.commands import model as command

    def unexpected_plan(*_, **__):
        raise AssertionError("A local model download must not resolve an experiment")

    calls = []

    def snapshot(**kwargs):
        calls.append(kwargs)
        _write_complete_model(Path(kwargs["local_dir"]))

    monkeypatch.setattr(command, "single_plan", unexpected_plan)
    monkeypatch.setattr(model, "_configure_huggingface_runtime", unexpected_plan)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "my-hub-cache"))
    args = [
        "model",
        "download",
        "--model",
        "org/model",
        "--models-storage-path",
        str(tmp_path),
    ]
    assert main(args) == 0
    assert main(args) == 0
    assert len(calls) == 1
    assert calls[0]["repo_id"] == "org/model"
    assert "cache_dir" not in calls[0]
    assert model._is_complete_model_cache(tmp_path / "models/org-model")
    unrelated = tmp_path / "models/org-other"
    unrelated.mkdir()
    (unrelated / "notes").write_text("keep")
    assert (
        main(
            [
                "model",
                "download",
                "--model",
                "org/other",
                "--models-storage-path",
                str(tmp_path),
            ]
        )
        == 1
    )
    assert (unrelated / "notes").read_text() == "keep"
    assert len(calls) == 1


@pytest.mark.parametrize(
    "use_profile,models_pvc,expected_directory",
    [
        (False, None, "models/org-model"),
        (True, None, "weights/published/org-model"),
        (False, "models-storage", "models/org-model"),
    ],
)
def test_target_download_uses_the_registered_claim_and_reloads_the_worker_request(
    tmp_path, monkeypatch, use_profile, models_pvc, expected_directory
):
    """Run the worker command against a simulated PVC without a profile catalog."""
    import json
    from contextlib import nullcontext
    import huggingface_hub
    from click.testing import CliRunner
    from benchflow.cli import cli
    from benchflow.kube import executors, namespaces

    profiles = tmp_path / "profiles"
    profile = profiles / "custom.yaml"
    profile_flags = []
    if use_profile:
        profiles.mkdir()
        profile.write_text(
            "kind: DeploymentProfile\nmetadata: {name: tenant-vllm}\nextends: vllm\n"
            "spec: {model_storage: {cache_dir: /weights, model_subpath: published/org-model}}\n"
        )
        profile_flags = [
            "--deployment-profile",
            "tenant-vllm",
            "--profiles-dir",
            str(profiles),
        ]
    pvc = tmp_path / "volume"
    pvc.mkdir()
    bundle = tmp_path / "logs"
    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "control-context"))
    monkeypatch.delenv("BENCHFLOW_TARGET_JOB", raising=False)
    monkeypatch.setattr(namespaces.shutil, "which", lambda binary: binary)

    def config(namespace, name):
        assert (namespace, name) == ("team-runs", namespaces.CONFIG_NAME)
        return {
            "resources": json.dumps(
                {"hf_secret": "team-hf", "mlflow_secret": "unused/secret"}
            ),
            "target.east": json.dumps(
                {
                    "secret": "east-access",
                    "deployment_namespace": "gpu-models",
                    "coordination_namespace": "platform",
                }
            ),
            "workload.east.gpu-models": json.dumps(
                {
                    "models_pvc": "east-weights",
                    "target_results_pvc": "east-archive",
                    "target_service_account": "east-runner",
                }
            ),
        }

    monkeypatch.setattr(namespaces, "config_data", config)
    monkeypatch.setattr(executors, "target_plan", lambda plan: nullcontext(plan))
    monkeypatch.setattr(
        model, "_configure_huggingface_runtime", lambda: tmp_path / "hf"
    )
    monkeypatch.setenv("HF_HUB_ETAG_TIMEOUT", "1")
    monkeypatch.setenv("HF_HUB_DOWNLOAD_TIMEOUT", "1")
    snapshots = []

    def fetch(**kw):
        snapshots.append(kw["repo_id"])
        _write_complete_model(Path(kw["local_dir"]))

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)

    def target_job(scoped, *, job_kind, args, volumes, volume_mounts, **kw):
        assert job_kind == "model-download"
        assert scoped.target_cluster.kubeconfig_secret == "east-access"
        assert scoped.resources.target_service_account == "east-runner"
        assert scoped.namespace == "gpu-models"
        assert volumes == [
            {
                "name": "models-storage",
                "persistentVolumeClaim": {"claimName": models_pvc or "east-weights"},
            }
        ]
        assert volume_mounts == [
            {"name": "models-storage", "mountPath": "/models-storage"}
        ]
        assert args[:2] == ["model", "download"] and "--no-skip-if-exists" in args
        raw = json.loads(args[args.index("--run-plan-json") + 1])
        assert raw["kind"] == "ModelCacheRequest"
        assert (
            not {"deployment", "benchmark", "metrics", "instrumentation"} & raw.keys()
        )
        assert raw["resources"] == {
            "hf_secret": "team-hf",
            "target_service_account": "east-runner",
        }
        assert (
            raw["target_cluster"]["kubeconfig_secret"]
            == raw["target_cluster"]["kubeconfig"]
            == ""
        )
        assert args[args.index("--models-storage-path") + 1] == "/models-storage"
        args = list(args)
        args[args.index("--models-storage-path") + 1] = str(pvc)
        if use_profile:
            profile.unlink()
        with monkeypatch.context() as worker:
            worker.setenv("BENCHFLOW_TARGET_JOB", "1")
            assert CliRunner().invoke(cli, args, catch_exceptions=False).exit_code == 0

    monkeypatch.setattr(executors, "run_remote_job", target_job)
    result = CliRunner().invoke(
        cli,
        [
            "model",
            "download",
            "--model",
            "org/model",
            *profile_flags,
            *(["--models-pvc", models_pvc] if models_pvc else []),
            "--cluster",
            "east",
            "--namespace",
            "team-runs",
            "--bundle",
            str(bundle),
            "--no-skip-if-exists",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    assert result.output.strip().endswith(f"/models-storage/{expected_directory}")
    assert snapshots == ["org/model"] and model._is_complete_model_cache(
        pvc / expected_directory
    )
    journal = json.loads((bundle / "metadata/target-jobs.json").read_text())
    assert len(journal) == 1
    entry = next(iter(journal.values()))
    assert entry["job_kind"] == "model-download" and entry["materialized"]


def test_target_model_options_do_not_replace_the_local_cache_form(tmp_path, capsys):
    from benchflow.cli import main

    for args, message in (
        (["--namespace", "team"], "--model"),
        (["--model", "org/model", "--models-pvc", "wrong/namespace"], "PVC name"),
        (
            [
                "--model",
                "org/model",
                "--models-pvc",
                "weights",
                "--deployment-profile",
                "vllm",
            ],
            "either --deployment-profile or --models-pvc",
        ),
        (
            [
                "--model",
                "org/model",
                "--namespace",
                "team",
                "--profiles-dir",
                str(tmp_path),
            ],
            "--deployment-profile",
        ),
        (
            [
                "--model",
                "org/model",
                "--deployment-profile",
                "vllm",
                "--models-storage-path",
                str(tmp_path),
            ],
            "--models-storage-path",
        ),
        (["--model", "org/model"], "--models-storage-path"),
    ):
        assert main(["model", "download", *args]) != 0
        assert message in capsys.readouterr().err


def test_direct_target_download_mounts_the_named_claim_without_profiles(
    tmp_path, monkeypatch
):
    import json
    import yaml
    from click.testing import CliRunner
    from benchflow import remote_jobs
    from benchflow.cli import cli

    kubeconfig = tmp_path / "target.yaml"
    kubeconfig.touch()
    monkeypatch.delenv("BENCHFLOW_TARGET_JOB", raising=False)
    monkeypatch.setattr(
        "benchflow.kube.namespaces.config_data",
        lambda *args: pytest.fail("A direct cache should use its target kubeconfig"),
    )
    jobs = []

    def create(raw, *, kind, namespace, name):
        assert (kind, namespace) == ("job", "weights-ns")
        jobs.append(yaml.safe_load(raw))

    def finish(source, *, job_name, timeout_seconds):
        assert source.target_cluster.kubeconfig == str(kubeconfig)
        return remote_jobs.RemoteJobResult(job_name, "test-model-worker")

    monkeypatch.setattr(remote_jobs, "_create_manifest_idempotently", create)
    monkeypatch.setattr(remote_jobs, "wait_for_remote_job", finish)
    result = CliRunner().invoke(
        cli,
        [
            "model",
            "download",
            "--model",
            "org/model",
            "--namespace",
            "weights-ns",
            "--models-pvc",
            "team.weights",
            "--target-kubeconfig",
            str(kubeconfig),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    (job,) = jobs
    spec = job["spec"]["template"]["spec"]
    assert spec["serviceAccountName"] == "default"
    hf_token = next(
        entry for entry in spec["containers"][0]["env"] if entry["name"] == "HF_TOKEN"
    )
    assert hf_token["valueFrom"]["secretKeyRef"] == {
        "name": "huggingface-token",
        "key": "HF_TOKEN",
        "optional": True,
    }
    assert [
        volume["persistentVolumeClaim"]["claimName"] for volume in spec["volumes"]
    ] == ["team.weights"]
    args = spec["containers"][0]["args"]
    request = json.loads(args[args.index("--run-plan-json") + 1])
    assert (
        request["storage"]["pvc_name"] == "team.weights"
        and request["namespace"] == "weights-ns"
    )
    assert not {"deployment", "profiles", "benchmark", "metrics"} & request.keys()


def test_target_cache_uses_packaged_lmcache_storage_without_a_serving_image(
    tmp_path, monkeypatch
):
    import json
    import yaml
    from click.testing import CliRunner
    from benchflow import remote_jobs
    from benchflow.commands.model import model_group

    config = tmp_path / "direct-kubeconfig"
    config.touch()
    bundle = tmp_path / "job"
    monkeypatch.delenv("BENCHFLOW_TARGET_JOB", raising=False)
    created = []

    def create(raw, *, kind, namespace, name):
        assert (kind, namespace) == ("job", "weights-ns")
        prefix, digest = name.rsplit("-", 1)
        assert prefix == "benchflow-model-download-example-model-rhoai"
        assert len(digest) == 12
        created.append(yaml.safe_load(raw))

    monkeypatch.setattr(remote_jobs, "_create_manifest_idempotently", create)

    def finish(source, *, job_name, timeout_seconds):
        assert source.target_cluster.kubeconfig == str(config)
        assert not timeout_seconds and job_name == created[0]["metadata"]["name"]
        return remote_jobs.RemoteJobResult(job_name, "test-model-worker")

    monkeypatch.setattr(remote_jobs, "wait_for_remote_job", finish)
    runner = CliRunner()
    result = runner.invoke(
        model_group,
        [
            "download",
            "--deployment-profile",
            "rhoai-lmcache-smoke",
            "--model",
            "example/model",
            "--target-kubeconfig",
            str(config),
            "--namespace",
            "weights-ns",
            "--bundle",
            str(bundle),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0 and result.output.strip().endswith(
        "/models-storage/models/example-model"
    )
    (job,) = created
    metadata = job["metadata"]
    assert (
        metadata["labels"]["benchflow.io/release"]
        == "example-model-rhoai-lmcache-smoke"
    )
    assert job["spec"]["template"]["metadata"]["labels"] == metadata["labels"]
    spec = job["spec"]["template"]["spec"]
    assert spec["volumes"] == [
        {
            "name": "models-storage",
            "persistentVolumeClaim": {"claimName": "models-storage"},
        }
    ]
    args = spec["containers"][0]["args"][1:]
    raw = json.loads(args[args.index("--run-plan-json") + 1])
    assert raw["kind"] == "ModelCacheRequest" and "deployment" not in raw
    assert raw["storage"] == {
        "pvc_name": "models-storage",
        "cache_dir": "/models",
        "model_subpath": "",
    }
    assert raw["target_cluster"]["kubeconfig"] == ""
    from benchflow.config.deployment import request_for_model_cache
    from benchflow.kube.executors import recover_target_jobs

    journal = bundle / "metadata/target-jobs.json"
    records = json.loads(journal.read_text())
    assert records[metadata["name"]]["materialized"]
    # Recover an interrupted caller against the same physical Job and claim.
    records[metadata["name"]]["materialized"] = False
    journal.write_text(json.dumps(records))
    job["status"] = {"active": 1}
    request = request_for_model_cache(
        "rhoai-lmcache-smoke",
        model="example/model",
        namespace="weights-ns",
        target_kubeconfig=config,
    )
    stopped = []
    monkeypatch.setattr(remote_jobs, "_resource_payload_or_none", lambda **_: job)
    monkeypatch.setattr(remote_jobs, "require_any_command", lambda *_: "test-kubectl")
    monkeypatch.setattr(remote_jobs, "run_command", lambda cmd: stopped.append(cmd))
    recover_target_jobs(request, bundle)
    assert stopped[0][1:6] == ["delete", "job", metadata["name"], "-n", "weights-ns"]
    assert json.loads(journal.read_text())[metadata["name"]]["materialized"]
    # Resume a journal written before name truncation started removing final hyphens.
    prefix, digest = metadata["name"].rsplit("-", 1)
    legacy_job = f"{prefix}--{digest}"
    journal.write_text(
        json.dumps({legacy_job: {**records[metadata["name"]], "materialized": False}})
    )
    job["metadata"]["name"] = legacy_job
    recover_target_jobs(request, bundle)
    assert stopped[-1][1:6] == ["delete", "job", legacy_job, "-n", "weights-ns"]
    assert json.loads(journal.read_text())[legacy_job]["materialized"]
    pvc = tmp_path / "pvc"
    _write_complete_model(pvc / "models/example-model")
    args[args.index("--models-storage-path") + 1] = str(pvc)
    monkeypatch.setenv("BENCHFLOW_TARGET_JOB", "1")
    assert (
        runner.invoke(model_group, args, catch_exceptions=False)
        .output.strip()
        .endswith(str(pvc / "models/example-model"))
    )

    # Jobs sealed with a deployment-only request by older clients still finish.
    from benchflow.config.deployment import request_for_deployment

    legacy = request_for_deployment(
        "vllm", model="example/model", namespace="weights-ns", target_kubeconfig=config
    )
    args[args.index("--run-plan-json") + 1] = remote_jobs.remote_run_plan_json(legacy)
    assert (
        runner.invoke(model_group, args, catch_exceptions=False)
        .output.strip()
        .endswith(str(pvc / "models/example-model"))
    )
