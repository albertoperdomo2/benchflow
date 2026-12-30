"""Exercise pre-existing namespaces, claims and model layouts without external services."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from subprocess import CompletedProcess

from click.testing import CliRunner
import pytest
import yaml

from benchflow import bootstrap_resources, bootstrap_roles as roles
from benchflow.cli import cli
from benchflow.cluster import CommandError
from benchflow.contracts import ValidationError
from benchflow.contracts.models import ModelSpec, ModelStorageSpec
from benchflow.contracts.transport import unpack_run_plan
from benchflow.install import BootstrapContext, BootstrapOptions
from benchflow.kube import namespaces
from benchflow.model import download_model_files
from benchflow.replay import input_store


def command(*args):
    result = CliRunner().invoke(cli, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output.strip()


class StorageAPI(BootstrapContext):
    def __init__(self, path, objects, namespace, *, target_kubeconfig="", **kwargs):
        super().__init__(
            path,
            BootstrapOptions(
                namespace=namespace, target_kubeconfig=target_kubeconfig, **kwargs
            ),
        )
        self.cluster = Path(target_kubeconfig).stem if target_kubeconfig else "control"
        self.objects = objects
        self.created = []
        self.raced = None

    def _oc_json(self, op, kind, name, *args, **kwargs):
        assert op == "get" and "--ignore-not-found" in args
        namespace = args[args.index("-n") + 1] if "-n" in args else ""
        return self.objects.get((self.cluster, namespace, kind, name), {})

    def _oc(self, op, *args, **kwargs):
        assert op == "create"
        doc = json.loads(kwargs["input_text"])
        metadata = doc["metadata"]
        key = self.cluster, metadata.get("namespace", ""), doc["kind"], metadata["name"]
        self.created.append(key)
        if self.raced is not None:
            self.objects[key] = self.raced
            return CompletedProcess([], 1, "", "AlreadyExists")
        assert key not in self.objects
        self.objects[key] = doc
        return CompletedProcess([], 0, json.dumps(doc), "")

    def _apply_documents(self, docs, **kwargs):
        assert all(
            doc["kind"] not in {"PersistentVolumeClaim", "Namespace"} for doc in docs
        )

    def ensure_storage_class(self, *_):
        pytest.fail("A reused PVC must retain its class")

    def default_storage_class(self):
        pytest.fail("Reusing the claims must not require a default StorageClass")


@pytest.fixture
def onboarded_storage(tmp_path, monkeypatch):
    targets = {
        name: json.dumps(
            {"secret": f"{name}-access", "coordination_namespace": "target-system"}
        )
        for name in ("east", "west")
    }
    maps = {("control", roles.TARGETS_NAME): targets}
    objects = {}
    for cluster, ns, claims in [
        ("control", "team-runs", ["team.outputs"]),
        ("east", "gpu-models", ["east.archive", "existing.model.weights"]),
        ("west", "west-models", ["west.archive", "west.weights"]),
    ]:
        objects[cluster, "", "Namespace", ns] = {
            "metadata": {"name": ns, "uid": ns, "labels": {"team": "research"}}
        }
        for claim in claims:
            objects[cluster, ns, "PersistentVolumeClaim", claim] = {
                "metadata": {
                    "name": claim,
                    "namespace": ns,
                    "uid": claim,
                    "annotations": {"owner": "research"},
                },
                "spec": {
                    "volumeName": "existing-pv",
                    "storageClassName": "existing-slow-storage",
                    "accessModes": ["ReadWriteOnce"],
                    "resources": {"requests": {"storage": "900Gi"}},
                },
                "status": {"phase": "Bound"},
            }
    original = deepcopy(objects)
    for name in targets:
        (tmp_path / f"{name}.conf").write_text("fake credential")
    monkeypatch.setattr(
        roles,
        "_ctx",
        lambda ns, kubeconfig="", **kw: StorageAPI(
            tmp_path, objects, ns, target_kubeconfig=kubeconfig, **kw
        ),
    )
    monkeypatch.setattr(
        roles, "_mapping", lambda ctx, name: maps.get((ctx.options.namespace, name))
    )
    monkeypatch.setattr(
        roles,
        "_patch",
        lambda ctx, name, values: maps.setdefault(
            (ctx.options.namespace, name), {}
        ).update(values),
    )
    monkeypatch.setattr(roles, "EXECUTION", (roles.CLAIMS,))
    monkeypatch.setattr(roles, "WORKLOAD", (roles.CLAIMS,))
    monkeypatch.setattr(
        roles,
        "_target_credential",
        lambda ctx, target, temp: str(
            tmp_path / (target["secret"].removesuffix("-access") + ".conf")
        ),
    )
    monkeypatch.setattr(roles, "_install_credential", lambda *_: None)
    monkeypatch.setattr(roles, "_distribute_secrets", lambda *_: None)
    for _ in range(2):
        command(
            "bootstrap",
            "--control-namespace",
            "control",
            "namespace",
            "team-runs",
            "--target",
            "east",
            "--deployment-namespace",
            "gpu-models",
            "--models-pvc",
            "existing.model.weights",
            "--results-pvc",
            "team.outputs",
            "--target-results-pvc",
            "east.archive",
            "--models-storage-class",
            "only-for-new-claims",
            "--models-size",
            "1Ti",
            "--runner",
            "research-runner",
            "--hf-secret",
            "our-model-token",
            "--mlflow-secret",
            "our-tracking-token",
            "--target-service-account",
            "east-runner",
        )
        assert objects == original
    before = dict(maps["team-runs", roles.CONFIG_NAME])
    base = ("bootstrap", "--control-namespace", "control", "namespace", "team-runs")
    command(
        *base,
        "--target",
        "west",
        "--deployment-namespace",
        "west-models",
        "--models-pvc",
        "west.weights",
        "--target-results-pvc",
        "west.archive",
        "--target-service-account",
        "west-runner",
    )
    settings = maps["team-runs", roles.CONFIG_NAME]
    assert {key: settings[key] for key in before} == before
    assert (
        json.loads(settings["workload.west.west-models"])["models_pvc"]
        == "west.weights"
    )
    expected = dict(settings)
    command(*base)
    command(*base, "--target", "west")
    command(*base, "--target", "east")
    assert maps["team-runs", roles.CONFIG_NAME] == expected
    assert objects == original
    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "control.conf"))
    monkeypatch.setattr(namespaces.shutil, "which", lambda name: name)
    monkeypatch.setattr(namespaces, "current_namespace", lambda: "team-runs")
    monkeypatch.setattr(
        namespaces, "config_data", lambda ns, name: maps.get((ns, name))
    )
    return maps


def test_public_commands_use_onboarded_claim_and_verify_preloaded_model(
    tmp_path, monkeypatch, onboarded_storage, replay_origins
):
    from benchflow.commands import experiment
    from benchflow.config.deployment import request_for_model_cache
    from benchflow.loaders import load_run_plan_data
    from benchflow.remote_jobs import remote_run_plan_json

    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "model.yaml").write_text(
        "kind: DeploymentProfile\nmetadata: {name: published-model}\nextends: vllm\nspec: {model_storage: {cache_dir: published, model_subpath: snapshots/v1, mount_path: /weights}}\n"
    )
    for cluster, workload, claim in (
        ("west", "west-models", "west.weights"),
        ("east", "gpu-models", "existing.model.weights"),
    ):
        request = request_for_model_cache(
            "published-model",
            model="org/model",
            profiles_dir=profiles,
            namespace="team-runs",
            cluster=cluster,
        )
        assert (
            request.namespace,
            request.storage.pvc_name,
            request.resources.hf_secret,
            request.resources.target_service_account,
        ) == (workload, claim, "our-model-token", f"{cluster}-runner")
    preview = Path(
        command(
            "deploy",
            "render",
            "--model",
            "org/model",
            "--deployment-profile",
            "published-model",
            "--profiles-dir",
            str(profiles),
            "--namespace",
            "team-runs",
            "--cluster",
            "east",
            "-o",
            str(tmp_path / "preview"),
        )
    )
    rendered = next(
        doc
        for doc in yaml.safe_load_all(preview.read_text())
        if doc["kind"] == "Deployment"
    )
    pod = rendered["spec"]["template"]["spec"]
    assert rendered["metadata"]["namespace"] == "gpu-models"
    assert (
        pod["volumes"][0]["persistentVolumeClaim"]["claimName"]
        == "existing.model.weights"
    )
    assert "--model=/weights/published/snapshots/v1" in pod["containers"][0]["args"]
    assert {"name": "HF_HOME", "value": "/weights/published"} in pod["containers"][0][
        "env"
    ]

    source = tmp_path / "experiment.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "kind": "Experiment",
                "metadata": {"name": "existing-model"},
                "spec": {
                    "model": {"name": "org/model"},
                    "deployment_profile": "published-model",
                    "benchmark_profile": "guidellm-smoke",
                    "metrics_profile": "default",
                    "execution": {"namespace": "team-runs"},
                    "stages": {"download": False, "benchmark": False, "collect": False},
                },
            }
        )
    )
    runs = []

    def submit(manifest, namespace):
        assert namespace == "team-runs"
        runs.append(manifest)
        return "existing-model-1"

    monkeypatch.setattr(experiment, "submit_execution_manifest", submit)
    assert (
        command(
            "experiment",
            "run",
            str(source),
            "--profiles-dir",
            str(profiles),
            "--cluster",
            "east",
            "--benchflow-image",
            "test/benchflow:v1",
        )
        == "existing-model-1"
    )
    spec = runs[0]["spec"]
    workspaces = {w["name"]: w for w in spec["workspaces"]}
    assert workspaces["results"]["persistentVolumeClaim"]["claimName"] == "team.outputs"
    # A foreign claim cannot be mounted on management.
    assert all(
        "emptyDir" in task["podTemplate"]["volumes"][0] for task in spec["taskRunSpecs"]
    )
    raw = unpack_run_plan(
        json.loads(next(p["value"] for p in spec["params"] if p["name"] == "RUN_PLAN"))
    )
    saved = load_run_plan_data(raw)
    assert saved.deployment.model_storage.pvc_name == "existing.model.weights"
    assert (
        saved.resources.target_results_pvc == "east.archive"
        and saved.deployment.namespace == "gpu-models"
    )
    assert saved.replay.inputs["model_cache_subpath"] == "snapshots/v1"
    volume = tmp_path / "pvc"
    old = volume / "published/snapshots/v1"
    old.mkdir(parents=True)
    (old / "config.json").write_bytes(b"{}")
    (old / "tokenizer.json").write_bytes(b'{"version":"1.0"}')
    blobs = volume / "old-hub-blobs"
    blobs.mkdir()
    (blobs / "weights").write_bytes(b"weights")
    (old / "model.safetensors").symlink_to(blobs / "weights")
    (old / "team-notes").write_text("keep on the existing PVC")
    monkeypatch.setenv("BENCHFLOW_TARGET_JOB", "1")
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(volume / ".benchflow-replay"))
    monkeypatch.setenv("BENCHFLOW_REPLAY_OFFLINE", "1")
    monkeypatch.setattr(
        input_store,
        "_hf_file",
        lambda *a: pytest.fail("preloaded model attempted an external download"),
    )
    argv = [
        "model",
        "download",
        "--run-plan-json",
        remote_run_plan_json(saved),
        "--models-storage-path",
        str(volume),
    ]
    snapshot = Path(command(*argv).splitlines()[-1])
    assert (
        snapshot == volume / "published" / saved.deployment.model_storage.model_subpath
    )
    assert (snapshot / "model.safetensors").read_bytes() == b"weights"
    assert (old / "team-notes").read_text() == "keep on the existing PVC" and not (
        snapshot / "team-notes"
    ).exists()
    (blobs / "weights").write_bytes(b"drifted")
    monkeypatch.setattr(
        input_store,
        "snapshot_lock",
        lambda *_: pytest.fail("Reading a completed snapshot tried to write its PVC"),
    )
    assert Path(command(*argv).splitlines()[-1]) == snapshot
    assert (snapshot / "model.safetensors").read_bytes() == b"weights"


def test_existing_pvc_concurrent_create_and_failed_read(tmp_path, monkeypatch):
    ctx = StorageAPI(tmp_path, {}, "models", install_results_storage=False)
    other = {
        "metadata": {"name": "models-storage", "uid": "operator"},
        "spec": {"storageClassName": "operator-class"},
    }
    ctx.raced = other
    monkeypatch.setattr(ctx, "default_storage_class", lambda: "local")
    bootstrap_resources.apply_workspace_pvcs(ctx)
    assert list(ctx.objects.values()) == [other]
    assert len(ctx.created) == 1
    bootstrap_resources.apply_workspace_pvcs(ctx)
    assert len(ctx.created) == 1

    def forbidden(*args, **kwargs):
        raise CommandError("Forbidden reading team storage")

    monkeypatch.setattr(ctx, "_oc_json", forbidden)
    with pytest.raises(CommandError, match="Forbidden"):
        bootstrap_resources.apply_workspace_pvcs(ctx)
    with pytest.raises(CommandError, match="Forbidden"):
        ctx.ensure_namespace("models")
    assert len(ctx.created) == 1


def test_root_layout_and_incomplete_operator_data_remain_intact(tmp_path, monkeypatch):
    import huggingface_hub

    volume = tmp_path / "volume"
    volume.mkdir()
    model = ModelSpec("org/model")
    storage = ModelStorageSpec.from_dict({"cache_dir": "/", "model_subpath": "."})
    (volume / "config.json").write_text("{}")
    (volume / "tokenizer.json").write_text("{}")
    (volume / "model-01.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda **k: pytest.fail("preloaded bytes were fetched again"),
    )
    assert (
        download_model_files(
            model, storage, models_storage_path=volume, managed_storage=True
        )
        == volume
    )
    assert sorted(p.name for p in volume.iterdir()) == [
        "config.json",
        "model-01.safetensors",
        "tokenizer.json",
    ]
    custom = volume / "custom"
    custom.mkdir()
    for p in volume.glob("*.*"):
        (custom / p.name).write_bytes(p.read_bytes())
    (custom / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {"a": "model-01.safetensors", "b": "missing.safetensors"}}
        )
    )
    for force in [False, True]:
        with pytest.raises(CommandError, match="existing entry"):
            download_model_files(
                model,
                replace(storage, model_subpath="custom"),
                models_storage_path=volume,
                skip_if_exists=not force,
                managed_storage=True,
            )
        assert (custom / "model-01.safetensors").read_bytes() == b"weights"
    with pytest.raises(ValidationError, match="storage root"):
        ModelStorageSpec.from_dict({"cache_dir": "/existing/../unrelated"})


@pytest.mark.parametrize(
    "state",
    [
        {"metadata": {"deletionTimestamp": "2026-01-01"}},
        {"status": {"phase": "Lost"}},
        {"spec": {"volumeMode": "Block"}},
    ],
)
def test_unusable_existing_claim_is_preserved(tmp_path, state):
    obj = {"metadata": {"name": "models-storage"}, **state}
    objects = {("control", "tenant", "PersistentVolumeClaim", "models-storage"): obj}
    ctx = StorageAPI(tmp_path, objects, "tenant", install_results_storage=False)
    with pytest.raises(CommandError, match="PVC tenant/models-storage"):
        bootstrap_resources.apply_workspace_pvcs(ctx)
    assert not ctx.created and list(objects.values()) == [obj]


def test_force_refresh_recovers_owned_cache_without_replacing_someone_elses(
    tmp_path, monkeypatch
):
    import huggingface_hub

    volume = tmp_path / "models"
    model = ModelSpec("org/first")
    storage = ModelStorageSpec.from_dict(
        {"cache_dir": "/", "model_subpath": "released"}
    )
    content = [b"first"]

    def fetch(**kw):
        target = Path(kw["local_dir"])
        target.mkdir()
        (target / "tokenizer.json").write_text("{}")
        (target / "config.json").write_text("{}")
        (target / "model.safetensors").write_bytes(content[-1])

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)
    target = download_model_files(model, storage, models_storage_path=volume)
    with pytest.raises(CommandError, match="belongs to org/first"):
        download_model_files(
            ModelSpec("org/second"), storage, models_storage_path=volume
        )
    content.append(b"second")
    rename = Path.replace

    def fail(source, dst):
        if dst == target:
            raise OSError("simulated publish failure")
        return rename(source, dst)

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "replace", fail)
        with pytest.raises(CommandError, match="simulated publish failure"):
            download_model_files(
                model, storage, models_storage_path=volume, skip_if_exists=False
            )
    assert (target / "model.safetensors").read_bytes() == b"first"
    assert (
        download_model_files(
            model, storage, models_storage_path=volume, skip_if_exists=False
        )
        == target
    )
    assert (target / "model.safetensors").read_bytes() == b"second"


def test_verified_local_model_reflink_hashes_the_isolated_bytes(tmp_path, monkeypatch):
    import hashlib
    import os

    data = b"original weight bytes"
    old = tmp_path / "old"
    old.write_bytes(data)
    expected = {
        "path": "weights.safetensors",
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
    }
    calls = []

    def clone(destination, operation, source):
        calls.append(operation)
        os.pwrite(destination, os.pread(source, len(data), 0), 0)
        old.write_bytes(b"changed source")

    monkeypatch.setattr(input_store.fcntl, "FICLONE", 1234, raising=False)
    monkeypatch.setattr(input_store.fcntl, "ioctl", clone)
    with old.open("rb") as src:
        input_store.store_stream(
            src,
            tmp_path / "cache",
            "weights.safetensors",
            expected,
            clone_local_file=True,
        )
    assert calls == [1234]
    assert input_store.verified_blob(tmp_path / "cache", expected).read_bytes() == data
