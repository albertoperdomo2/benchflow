from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from benchflow.loaders import ProfileCatalog, load_experiment
from benchflow.matrix import resolve_experiment_matrix
from benchflow.rhoai_mooncake import (
    render_rhoai_mooncake_manifests,
    rhoai_mooncake_store_sidecar,
)

ROOT = Path(__file__).resolve().parents[1]


def _helper(name):
    path = ROOT / "src/benchflow/assets/images/vllm-mooncake" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"mooncake_image_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "cuda,expected",
    [
        ("12.8", "mooncake-transfer-engine"),
        ("13.0", "mooncake-transfer-engine-cuda13"),
    ],
)
def test_cuda_package_matches_base_and_all_other_packages_are_preserved(
    tmp_path, monkeypatch, cuda, expected
):
    installer = _helper("install")
    before = {
        "vllm": "0.32.0",
        "torch": "2.13.0",
        "nvidia-nccl-cu13": "2.30.7",
        "mooncake-transfer-engine-non-cuda": "0.3.13",
    }
    after = {
        k: v for k, v in before.items() if not k.startswith("mooncake-transfer-engine")
    }
    after[expected] = "0.3.14"
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(cuda=cuda))
    )
    monkeypatch.setattr(installer, "PROVENANCE_PATH", tmp_path / "record.json")
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    with (
        patch.object(installer, "installed_versions", side_effect=[before, after]),
        patch.object(installer.shutil, "which", return_value="/bin/tool"),
        patch.object(installer.shutil, "rmtree"),
        patch.object(installer.subprocess, "run", side_effect=run),
        patch.object(installer, "check_requirements"),
        patch.object(
            installer.metadata,
            "distribution",
            return_value=SimpleNamespace(
                files=[], read_text=lambda _: "Tag: cp312-cp312-manylinux_2_28_x86_64"
            ),
        ),
    ):
        installer.install("0.3.14")
    uninstall = next(c for c in commands if c[:3] == ["uv", "pip", "uninstall"])
    install = next(c for c in commands if c[:3] == ["uv", "pip", "install"])
    assert "mooncake-transfer-engine-non-cuda" in uninstall
    assert "--no-deps" in install and "--only-binary=:all:" in install
    assert install[-1] == f"{expected}==0.3.14"
    assert commands.index(uninstall) < commands.index(install)
    provenance = json.loads((tmp_path / "record.json").read_text())
    assert provenance["mooncake_distribution"] == expected
    assert provenance["base_packages"]["torch"] == "2.13.0"


@pytest.mark.parametrize("cuda", ["11.8", "14.0", ""])
def test_unsupported_cuda_is_rejected(cuda):
    with pytest.raises(RuntimeError, match="CUDA 12 or 13"):
        _helper("install").mooncake_package(cuda)


def test_missing_or_incompatible_dependency_is_not_silently_installed():
    installer = _helper("install")
    with (
        patch.object(
            installer.metadata,
            "requires",
            return_value=["aiohttp>=3.9", "unused; extra == 'optional'"],
        ),
        patch.object(installer.metadata, "version", return_value="3.8.0"),
        pytest.raises(RuntimeError, match="base image does not satisfy.*aiohttp"),
    ):
        installer.check_requirements("mooncake-transfer-engine")


def test_install_rejects_any_change_to_base_python_packages(tmp_path, monkeypatch):
    installer = _helper("install")
    before = {"vllm": "0.32.0", "torch": "2.13.0"}
    after = {**before, "torch": "2.12.0", "mooncake-transfer-engine-cuda13": "0.3.14"}
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(cuda="13.0"))
    )
    monkeypatch.setattr(installer, "PROVENANCE_PATH", tmp_path / "record.json")
    with (
        patch.object(installer, "installed_versions", side_effect=[before, after]),
        patch.object(installer.shutil, "which", return_value="/bin/tool"),
        patch.object(installer.subprocess, "run"),
        pytest.raises(RuntimeError, match="changed base packages: torch"),
    ):
        installer.install("0.3.14")
    assert not (tmp_path / "record.json").exists()


@pytest.mark.parametrize(
    "exit_code,missing", [(0, False), (1, False), (1, True), (127, True), (-11, False)]
)
def test_help_validation_accepts_gflags_but_rejects_loaders_and_crashes(
    exit_code, missing
):
    check = _helper("check")
    output = "\n".join(
        "-" + flag + " (option)" for flag in check.FLAGS["mooncake_master"]
    )
    if missing:
        output = "error loading shared libraries: libcudart.so.13"
    with patch.object(
        check.subprocess,
        "run",
        return_value=subprocess.CompletedProcess([], exit_code, output, ""),
    ):
        if missing or exit_code not in {0, 1}:
            with pytest.raises(RuntimeError, match="help check"):
                check.check_flags("/tmp/mooncake_master", {})
        else:
            check.check_flags("/tmp/mooncake_master", {})


def test_image_check_and_nvme_launcher_match_published_client_flags(tmp_path):
    fixture = json.loads(
        (ROOT / "tests/fixtures/mooncake-client-0.3.14-flags.json").read_text()
    )
    # These flags were recorded from the released executable, independently of
    # our required set; generating help from FLAGS would conceal this mistake.
    declared = set(fixture["flags"])
    check = _helper("check")
    output = "\n".join(f"-{name} (option)" for name in sorted(declared))
    with patch.object(
        check.subprocess,
        "run",
        return_value=subprocess.CompletedProcess([], 1, output, ""),
    ):
        check.check_flags("/tmp/mooncake_client", {})

    raw = yaml.safe_load(
        (ROOT / "experiments/rhoai/offloading/mooncake-offloading.yaml").read_text()
    )
    raw["spec"]["deployment_profile"] = ["mooncake-nvme"]
    path = tmp_path / "nvme.yaml"
    path.write_text(yaml.safe_dump(raw))
    plan = resolve_experiment_matrix(
        load_experiment(path), ProfileCatalog.load(ROOT / "profiles")
    )[0]
    sidecar = rhoai_mooncake_store_sidecar(plan)
    used = set(re.findall(r"--([a-z][a-z0-9_]*)=", sidecar["args"][0]))
    assert used <= declared, f"unsupported mooncake_client flags: {used - declared}"
    assert "device_names" in used and "device_name" not in used
    config = json.loads(
        render_rhoai_mooncake_manifests(plan)[0]["data"]["mooncake_config.json"]
    )
    assert "device_name" in config  # vLLM's JSON configuration remains singular.


@pytest.mark.parametrize("lease_ttl_ms", [None, 60000])
def test_master_discovers_python_and_cuda_variant_paths(tmp_path, lease_ttl_ms):
    plan = resolve_experiment_matrix(
        load_experiment(ROOT / "experiments/rhoai/offloading/mooncake-offloading.yaml"),
        ProfileCatalog.load(ROOT / "profiles"),
    )[0]
    if lease_ttl_ms is not None:
        plan.deployment.options["mooncake_store"]["kv_lease_ttl_ms"] = lease_ttl_ms
    master = render_rhoai_mooncake_manifests(plan)[2]
    script = master["spec"]["template"]["spec"]["containers"][0]["args"][0]
    # Execute the real rendered script against a fake package under an arbitrary
    # Python location, with CUDA 13 auditwheel libraries and a pre-existing path.
    site = tmp_path / "python3.13/site-packages"
    package = site / "mooncake"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    libraries = site / "mooncake_transfer_engine_cuda13.libs"
    libraries.mkdir()
    (package / "mooncake_master").write_text(
        '#!/bin/sh\nprintf "%s\\n" "$LD_LIBRARY_PATH" "$@"\n'
    )
    binary = tmp_path / "mooncake_master"
    result = subprocess.run(
        ["/bin/sh", "-ec", script.replace("/tmp/mooncake_master", str(binary))],
        env={
            "PATH": os.environ["PATH"],
            "PYTHONPATH": str(site),
            "LD_LIBRARY_PATH": "/base/lib",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines()[0] == f"{package}:{libraries}:/base/lib"
    assert "--rpc_port=50051" in result.stdout
    lease_flags = [
        arg
        for arg in result.stdout.splitlines()
        if arg.startswith("--default_kv_lease_ttl=")
    ]
    assert lease_flags == (
        [] if lease_ttl_ms is None else [f"--default_kv_lease_ttl={lease_ttl_ms}"]
    )


def test_complete_cpu_check_exercises_native_copies_and_console_entrypoint(
    tmp_path, monkeypatch
):
    check = _helper("check")
    package = tmp_path / "mooncake"
    package.mkdir()
    binaries = {}
    for name, flags in check.FLAGS.items():
        path = package / name
        path.write_text(
            "#!/bin/sh\n"
            + "\n".join(f"echo '-{flag} (option)'" for flag in sorted(flags))
            + "\nexit 1\n"
        )
        path.chmod(0o755)
        binaries[name] = str(path)
    record = tmp_path / "build.json"
    record.write_text(
        json.dumps(
            {
                "mooncake_distribution": "mooncake-transfer-engine-cuda13",
                "requested_mooncake_version": "0.3.14",
                "wheel_metadata": "Tag: wheel",
                "base_packages": {"torch": "2.13.0"},
            }
        )
    )
    monkeypatch.setattr(check, "PROVENANCE_PATH", record)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(version=SimpleNamespace(cuda="13.0"), __version__="2.13.0"),
    )
    monkeypatch.setitem(
        sys.modules, "mooncake.engine", SimpleNamespace(TransferEngine=object)
    )
    monkeypatch.setitem(
        sys.modules, "mooncake.store", SimpleNamespace(MooncakeDistributedStore=object)
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.config",
        SimpleNamespace(KVTransferConfig=lambda **kwargs: SimpleNamespace(**kwargs)),
    )
    loaded = []

    def connector(config):
        loaded.append(config.kv_connector)
        return object

    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.kv_transfer.kv_connector.factory",
        SimpleNamespace(
            KVConnectorFactory=SimpleNamespace(get_connector_class=connector)
        ),
    )
    with (
        patch.object(
            check,
            "find_spec",
            return_value=SimpleNamespace(submodule_search_locations=[str(package)]),
        ),
        patch.object(check.shutil, "which", side_effect=binaries.get),
        patch.object(
            check.metadata,
            "version",
            side_effect={
                "torch": "2.13.0",
                "vllm": "0.32.0",
                "mooncake-transfer-engine-cuda13": "0.3.14",
            }.get,
        ),
    ):
        result = check.check()
    assert result["mooncake"] == "0.3.14"
    assert loaded == ["MooncakeStoreConnector"]
    assert (
        result["native_sha256"]["mooncake_master"]
        == hashlib.sha256((package / "mooncake_master").read_bytes()).hexdigest()
    )


def test_driver_stub_is_confined_to_validation_subprocess(tmp_path, monkeypatch):
    check = _helper("check")
    cuda = tmp_path / "cuda"
    stub = cuda / "cuda-13.0/targets/x86_64-linux/lib/stubs/libcuda.so"
    stub.parent.mkdir(parents=True)
    stub.write_bytes(b"stub")
    record = tmp_path / "build.json"
    record.write_text(json.dumps({"cuda": "13.0"}))
    monkeypatch.setattr(check, "CUDA_DIRECTORY", cuda)
    monkeypatch.setattr(check, "PROVENANCE_PATH", record)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/base/lib")
    monkeypatch.setattr(sys, "argv", ["check.py"])
    paths = []

    def run(command, **kwargs):
        assert command[-1] == "--check"
        assert kwargs["env"]["LD_LIBRARY_PATH"].endswith(":/base/lib")
        path = Path(kwargs["env"]["LD_LIBRARY_PATH"].split(":")[0]) / "libcuda.so.1"
        assert path.read_bytes() == b"stub"
        paths.append(path)

    with patch.object(check.subprocess, "run", side_effect=run):
        check.main()
    assert os.environ["LD_LIBRARY_PATH"] == "/base/lib"
    assert len(paths) == 1 and not paths[0].exists()
