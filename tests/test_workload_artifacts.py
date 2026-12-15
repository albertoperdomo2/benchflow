import json
import os
import subprocess
from types import SimpleNamespace

import pytest
import yaml

from benchflow import cluster
from benchflow.bundle import load_bundle
from benchflow.contracts import ValidationError
from benchflow.contracts.models import ClusterTargetSpec
from benchflow.toolbox.artifacts import (
    collect_release_artifacts,
    collect_workload_artifacts,
)


def _pod(name="vllm-selected", **labels):
    return {
        "metadata": {"name": name, "namespace": "serve", "labels": labels},
        "spec": {
            "containers": [
                {"name": "main", "env": [{"name": "CUSTOM", "value": "private-value"}]}
            ],
            "initContainers": [{"name": "init"}],
        },
    }


@pytest.fixture
def api(monkeypatch, tmp_path):
    """Keep Kubernetes command lines and kubeconfig selection, replace only their transport."""
    api = SimpleNamespace(
        pods=[_pod(app="chosen"), _pod("unrelated", app="other")],
        server="https://target.example.test",
        ca="public-ca-a",
        logs_denied=False,
        offline=False,
        calls=[],
    )
    kubeconfig = tmp_path / "target.yaml"
    kubeconfig.touch()
    api.config = kubeconfig
    monkeypatch.setenv("KUBECONFIG", "caller-config")
    monkeypatch.setattr(
        cluster.shutil, "which", lambda name: name if name == "kubectl" else None
    )

    def run(argv, *, env=None, check=True, **_):
        assert argv[0] == "kubectl"
        api.calls.append((argv, (env or os.environ)["KUBECONFIG"]))
        args = argv[1:]
        output, error = "", ""
        if args[:2] == ["config", "view"]:
            assert (
                args[-1]
                == 'jsonpath={.clusters[0].cluster.server}{"\\n"}{.clusters[0].cluster.certificate-authority-data}'
            )
            output = f"{api.server}\n{api.ca}"
        elif api.offline:
            error = "target is unavailable"
        elif args[:2] == ["get", "pods"]:
            pods = api.pods
            if "-l" in args:
                # This fake API implements only the exact selector exercised here.
                selector = args[args.index("-l") + 1]
                assert selector == "app=chosen"
                pods = [
                    pod
                    for pod in pods
                    if pod["metadata"]["labels"].get("app") == "chosen"
                ]
            output = json.dumps({"items": pods})
        elif args[:2] == ["get", "deployments"]:
            output = json.dumps({"items": []})  # llm-d's router alias lookup
        elif args[:2] == ["describe", "pod"]:
            output = f"Name: {args[2]}\nAPI_KEY: private-value\n"
        elif args[0] == "logs":
            container = args[args.index("-c") + 1]
            if container == "main" and api.logs_denied:
                error = "forbidden: pods/log"
            elif "--previous" in args and container == "init":
                error = "no previous container"
            else:
                output = f"{args[1]} {container} {'previous' if '--previous' in args else 'current'}\n"
        else:
            pytest.fail(f"unexpected Kubernetes query {args}")
        result = subprocess.CompletedProcess(
            argv, int(bool(error)), stdout=output, stderr=error
        )
        if check:
            result.check_returncode()
        return result

    monkeypatch.setattr(cluster.subprocess, "run", run)
    return api


def _collect(root, **kwargs):
    return collect_workload_artifacts(
        bundle=root, namespace="serve", selector="app=chosen", **kwargs
    )


def test_selector_snapshot_uses_only_chosen_pods_and_credentials(tmp_path, api):
    root = _collect(tmp_path / "out", target_kubeconfig=api.config)
    assert all(credential == str(api.config) for _, credential in api.calls)
    assert os.environ["KUBECONFIG"] == "caller-config"
    assert not any("unrelated" in call for call, _ in api.calls)
    for call, _ in api.calls:
        if call[1] != "config":
            assert call[call.index("-n") + 1] == "serve"
    assert (
        root / "logs/model/vllm-selected_main.log"
    ).read_text() == "vllm-selected main current\n"
    assert (root / "logs/model/vllm-selected_main.previous.log").exists()
    assert (root / "logs/model/vllm-selected_init.log").exists()
    assert not (root / "logs/model/vllm-selected_init.previous.log").exists()
    assert [file.name for file in (root / "manifests/pods").iterdir()] == [
        "vllm-selected.yaml"
    ]
    snapshot = yaml.safe_load((root / "manifests/pods/vllm-selected.yaml").read_text())
    assert snapshot["kind"] == "Pod"
    assert snapshot["spec"]["containers"][0]["env"][0]["value"] == "<redacted>"
    assert (
        "private-value"
        not in (root / "logs/pod-describes/vllm-selected.txt").read_text()
    )
    manifest = load_bundle(root)
    assert manifest.steps == {"collect-artifacts": "succeeded"}
    assert manifest.evidence == {
        "manifests": "manifests",
        "logs": "logs",
        "collection": "collection",
    }
    assert manifest.tool == "unknown" and manifest.model is None
    record = (root / "collection/collect-artifacts.json").read_text()
    assert str(api.config) not in record and api.server not in record
    assert json.loads(record)["request"]["inputs"]["selector"] == "app=chosen"


@pytest.mark.parametrize(
    ("offline", "error"), [(False, "No pods match"), (True, "target is unavailable")]
)
def test_unavailable_or_empty_selection_records_failure(tmp_path, api, offline, error):
    api.pods = []
    api.offline = offline
    root = tmp_path / "empty"
    with pytest.raises(cluster.CommandError, match=error):
        _collect(root)
    manifest = load_bundle(root)
    assert manifest.outcome == "failed" and error in manifest.error_summary
    assert manifest.evidence == {"collection": "collection"}
    assert all(credential == "caller-config" for _, credential in api.calls)


def test_partial_artifacts_can_resume_only_for_the_recorded_selection(tmp_path, api):
    api.logs_denied = True
    root = tmp_path / "partial"
    with pytest.raises(
        cluster.CommandError, match="partial evidence.*vllm-selected/main: forbidden"
    ):
        _collect(root)
    assert (root / "manifests/pods/vllm-selected.yaml").is_file()
    assert not (root / "logs/model/vllm-selected_main.log").exists()
    assert load_bundle(root).steps == {"collect-artifacts": "failed"}

    with pytest.raises(ValidationError, match="different request"):
        collect_workload_artifacts(namespace="serve", selector="app=other", bundle=root)
    api.server = "https://different.example.test"
    with pytest.raises(ValidationError, match="different request"):
        _collect(root)
    api.server = "https://target.example.test"
    api.ca = "public-ca-b"
    with pytest.raises(ValidationError, match="different request"):
        _collect(root)
    api.ca = "public-ca-a"
    api.logs_denied = False
    _collect(root)
    assert load_bundle(root).outcome == "succeeded"
    assert (
        root / "logs/model/vllm-selected_main.log"
    ).read_text() == "vllm-selected main current\n"
    api.calls.clear()
    _collect(root)
    assert all(call[1] == "config" for call, _ in api.calls)


@pytest.mark.parametrize("platform", ["vllm", "rhoai", "llm-d"])
def test_deployment_only_snapshot_uses_scoped_target_and_release(
    tmp_path, api, platform
):
    release = "my-release"
    # Operator-generated RHOAI pods can identify their CR through a KServe label.
    api.pods = [
        _pod("predictor-01", **{"serving.kserve.io/inferenceservice": release}),
        _pod("my-release-other-01", **{"benchflow.io/release": "other"}),
    ]
    request = SimpleNamespace(
        deployment=SimpleNamespace(
            platform=platform, release_name=release, namespace="serve", gateway="istio"
        ),
        target_cluster=ClusterTargetSpec(kubeconfig=str(api.config)),
    )
    root = collect_release_artifacts(request, bundle=tmp_path / "release")
    assert [file.name for file in (root / "manifests/pods").iterdir()] == [
        "predictor-01.yaml"
    ]
    assert all(credential == str(api.config) for _, credential in api.calls)
    assert (
        json.loads((root / "collection/collect-artifacts.json").read_text())["request"][
            "inputs"
        ]["release"]
        == release
    )
