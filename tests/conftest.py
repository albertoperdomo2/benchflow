"""Isolate local tests from the operator's profile catalogs and tracking store."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.fixture
def discovered_serving_endpoint(monkeypatch):
    """Run managed capture tests through the same endpoint discovery used by Tekton."""
    monkeypatch.setattr(
        "benchflow.toolbox.platform.resolve_target_url",
        lambda *_args, **_kwargs: ("http://serving.test", "/v1/models"),
    )


def pytest_configure(config):
    # MLflow initializes background workers during test collection. Set its
    # defaults before importing test modules or starting a native subprocess.
    store = TemporaryDirectory(prefix="benchflow-test-tracking-")
    environment = pytest.MonkeyPatch()
    config.add_cleanup(store.cleanup)
    config.add_cleanup(environment.undo)
    for name in (
        "BENCHFLOW_NAMESPACE",
        "BENCHFLOW_CLUSTER",
        "BENCHFLOW_PROFILES_DIR",
        "BENCHFLOW_PROFILES_PATH",
        "MLFLOW_WORKSPACE",
        "MLFLOW_WORKSPACE_STORE_URI",
        "MLFLOW_REGISTRY_URI",
        "MLFLOW_TRACKING_TOKEN",
        "MLFLOW_TRACKING_USERNAME",
        "MLFLOW_TRACKING_PASSWORD",
        "MLFLOW_TRACKING_INSECURE_TLS",
    ):
        environment.delenv(name, raising=False)
    environment.setenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{Path(store.name) / 'tracking.db'}"
    )
    environment.setenv("MLFLOW_DISABLE_TELEMETRY", "true")


@pytest.fixture
def replay_origins(tmp_path, monkeypatch):
    """A local OCI layout and Hub snapshot behind the same resolver interfaces."""
    import hashlib
    import json
    from types import SimpleNamespace
    import huggingface_hub
    from benchflow.replay import images

    cache = tmp_path / "replay-cache"
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(cache))
    files = {
        "tokenizer.json": b'{"version":"1.0"}',
        "config.json": b"{}",
        "model.safetensors": b"weights",
    }
    fixture = tmp_path / "hub-origin"
    fixture.mkdir()
    for name, value in files.items():
        (fixture / name).write_bytes(value)
    rows = [
        SimpleNamespace(
            rfilename=k, size=len(v), lfs={"sha256": hashlib.sha256(v).hexdigest()}
        )
        for k, v in files.items()
    ]

    def repo_info(_api, **kwargs):
        if kwargs["repo_type"] == "dataset":
            import pyarrow as pa
            import pyarrow.parquet as pq

            name = "data/train-000.parquet"
            file = fixture / name
            file.parent.mkdir(exist_ok=True)
            pq.write_table(pa.table({"trajectory": ["example"]}), file)
            data = file.read_bytes()
            return SimpleNamespace(
                sha="a" * 40,
                siblings=[
                    SimpleNamespace(
                        rfilename=name,
                        size=len(data),
                        lfs={"sha256": hashlib.sha256(data).hexdigest()},
                    )
                ],
            )
        return SimpleNamespace(sha="a" * 40, siblings=rows)

    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", repo_info)
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda **k: str(fixture / k["filename"])
    )

    layout = tmp_path / "source-image"
    blobs = layout / "blobs/sha256"
    blobs.mkdir(parents=True)

    def blob(content, media):
        data = json.dumps(content, separators=(",", ":")).encode()
        digest = hashlib.sha256(data).hexdigest()
        (blobs / digest).write_bytes(data)
        return {"mediaType": media, "digest": "sha256:" + digest, "size": len(data)}

    config = blob(
        {
            "architecture": "amd64",
            "os": "linux",
            "rootfs": {"type": "layers", "diff_ids": []},
            "config": {},
        },
        "application/vnd.oci.image.config.v1+json",
    )
    media = "application/vnd.oci.image.manifest.v1+json"
    manifest = blob(
        {"schemaVersion": 2, "mediaType": media, "config": config, "layers": []}, media
    )
    manifest["annotations"] = {"org.opencontainers.image.ref.name": "replay"}
    (layout / "index.json").write_text(
        json.dumps({"schemaVersion": 2, "manifests": [manifest]})
    )
    (layout / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')
    raw = (blobs / manifest["digest"][7:]).read_bytes()

    def registry(*args):
        assert args[:2] == ("inspect", "--raw")
        if "--config" in args:
            return (blobs / config["digest"][7:]).read_bytes()
        return raw

    monkeypatch.setattr(images, "skopeo", registry)
    return cache, layout, manifest["digest"]


@pytest.fixture
def rhoai_inventory(monkeypatch):
    """Versioned KServe presets from a fake system and workload namespace."""
    from copy import deepcopy
    from benchflow.commands.inputs import single_plan
    from benchflow.replay import rhoai

    plan = single_plan(
        Path("experiments/smoke/qwen3-06b-rhoai-distributed-default-smoke.yaml")
    )
    ns = plan.deployment.namespace
    system = rhoai.RHOAI_APPLICATIONS_NAMESPACE
    prefix = "v3-5-0-kserve-config-llm-"

    def preset(ns, role, spec):
        return {
            "metadata": {
                "name": prefix + role,
                "namespace": ns,
                "resourceVersion": "1",
            },
            "spec": spec,
        }

    runtime = {
        "template": {
            "containers": [
                {"name": "main", "image": "test/runtime:upstream"},
                {"name": "sidecar", "image": "test/sidecar:1", "args": ["preserve"]},
            ],
            "initContainers": [{"name": "init", "image": "test/init:1"}],
        }
    }
    scheduler = {
        "router": {
            "scheduler": {
                "template": {
                    "containers": [
                        {
                            "name": "epp",
                            "image": "test/epp:1",
                            "args": ["serve"],
                            "livenessProbe": {"tcpSocket": {"port": 5555}},
                        }
                    ]
                },
                "config": {"ref": {"name": "epp-config", "key": "scheduler.yaml"}},
            }
        }
    }
    local = deepcopy(runtime)
    local["template"]["containers"][0]["image"] = "test/runtime:local"
    sets = {
        system: [
            preset(system, "template", runtime),
            preset(system, "scheduler", scheduler),
            preset(system, "router-route", {"router": {"route": {}}}),
            preset(
                system,
                "template-cpu",
                {"template": {"containers": [{"name": "main", "image": "unused:cpu"}]}},
            ),
        ],
        ns: [preset(ns, "template", local)],
    }
    for rows in sets.values():
        release36 = deepcopy(rows)
        for obj in release36:
            obj["metadata"]["name"] = obj["metadata"]["name"].replace(
                "v3-5-0-", "v3-6-0-"
            )
        rows.extend(release36)
    config = {"data": {"scheduler.yaml": "profiles: [one]", "unused": "a"}}
    calls = []

    def query(argv):
        calls.append(tuple(argv))
        if argv[2] == "--raw":
            assert argv[3] == "/apis/serving.kserve.io/v1alpha1"
            return {"resources": [{"name": "llminferenceservices"}]}
        namespace = argv[argv.index("-n") + 1]
        if argv[2] == "configmap":
            assert argv[3] == "epp-config" and namespace == ns
            return config
        assert argv[2] == "llminferenceserviceconfigs.serving.kserve.io"
        return {"items": sets[namespace]}

    monkeypatch.setattr(rhoai, "require_any_command", lambda *args: "kubectl")
    monkeypatch.setattr(rhoai, "run_json_command", query)
    return plan, sets, config, calls
