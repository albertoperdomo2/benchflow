from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from benchflow.loaders import ProfileCatalog, load_experiment, load_run_plan_data
from benchflow.matrix import resolve_experiment_matrix
from benchflow.contracts import ValidationError
from benchflow.renderers.deployment import render_rhoai_manifest
from benchflow.rhoai_mooncake import (
    render_rhoai_mooncake_manifests,
    rhoai_mooncake_spec,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def plans():
    return resolve_experiment_matrix(
        load_experiment(
            ROOT
            / "experiments/rhoai/offloading/nemotron253-hbm-mooncake-multinode.yaml"
        ),
        ProfileCatalog.load(ROOT / "profiles"),
    )


def test_missing_arms_match_native_serving_and_workload_controls(plans):
    def common_args(args):
        return [a for a in args if not a.startswith("--kv-transfer-config=")]

    native = resolve_experiment_matrix(
        load_experiment(
            ROOT / "experiments/rhoai/offloading/nemotron253-native-fs-multinode.yaml"
        ),
        ProfileCatalog.load(ROOT / "profiles"),
    )[0]
    assert len(plans) == 6
    assert [p.benchmark.aiperf.args["concurrency"] for p in plans] == [32, 64] * 3
    for p in plans:
        r = p.deployment.runtime
        assert r.replicas == 2
        for field in (
            "image",
            "tensor_parallelism",
            "pipeline_parallelism",
            "shared_memory_size",
            "resources",
            "affinity",
            "placement",
        ):
            assert getattr(r, field) == getattr(native.deployment.runtime, field)
        assert common_args(r.vllm_args) == common_args(
            native.deployment.runtime.vllm_args
        )
        args = dict(p.benchmark.aiperf.args)
        args["concurrency"] = 32
        assert args == native.benchmark.aiperf.args
        for term in r.affinity["nodeAffinity"][
            "requiredDuringSchedulingIgnoredDuringExecution"
        ]["nodeSelectorTerms"]:
            assert any(
                e["operator"] == "NotIn"
                and "diadochos-hqxzk-gpu-h100-lljhv" in e["values"]
                for e in term["matchExpressions"]
            )
    assert all(rhoai_mooncake_spec(p) is None for p in plans[:2])
    assert all(
        not any(
            a.startswith("--kv-transfer-config=")
            for a in p.deployment.runtime.vllm_args
        )
        for p in plans[:2]
    )


def test_cephfs_store_uses_shared_pvc_with_private_process_directories(plans):
    p = load_run_plan_data(plans[4].to_dict())
    r = p.deployment.runtime
    spec = rhoai_mooncake_spec(p)
    assert not r.host_paths
    assert r.pvc_mounts[0].create
    assert r.pvc_mounts[0].access_modes == ["ReadWriteMany"]
    assert r.pvc_mounts[0].size == "6Ti"
    assert spec.volume_name == "cephfs-kv-cache"
    assert int(spec.offload_size_limit_bytes) * r.replicas == 6 * 1024**4
    pod = render_rhoai_manifest(p)["spec"]["template"]
    volume = next(v for v in pod["volumes"] if v["name"] == spec.volume_name)
    assert volume["persistentVolumeClaim"]["claimName"] == r.pvc_mounts[0].claim_name
    sidecar = next(c for c in pod["containers"] if c["name"] == "mooncake-store")
    assert sidecar["volumeMounts"] == [
        {"name": "cephfs-kv-cache", "mountPath": "/mnt/cephfs-kv-cache"}
    ]
    assert f"/{p.deployment.release_name}/$POD_NAME" in sidecar["args"][0]
    assert '--host="$MOONCAKE_LOCAL_HOSTNAME"' in sidecar["args"][0]
    assert sidecar["resources"]["requests"].get("nvidia.com/gpu", "0") == "0"
    env = {e["name"]: e.get("value") for e in sidecar["env"]}
    assert env["MC_TCP_ADMISSION_TIMEOUT_MS"] == "60000"
    assert env["MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS"] == "60000"
    assert env["MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE"] == str(3 * 1024**4)
    assert "VLLM_MOONCAKE_STORE_TIER_LOG" not in env
    assert "USER" not in env
    model = next(c for c in pod["containers"] if c["name"] == "main")
    model_env = {e["name"]: e for e in model["env"]}
    names = [e["name"] for e in model["env"]]
    assert names.index("MOONCAKE_STORE_HOST") < names.index(
        "MOONCAKE_PREFERRED_SEGMENT"
    )
    assert (
        model_env["MOONCAKE_STORE_HOST"]["valueFrom"]["fieldRef"]["fieldPath"]
        == "status.podIP"
    )
    assert (
        model_env["MOONCAKE_PREFERRED_SEGMENT"]["value"]
        == "$(MOONCAKE_STORE_HOST):50053"
    )
    master = render_rhoai_mooncake_manifests(p)[2]
    assert master["spec"]["replicas"] == 1
    assert master["spec"]["template"]["spec"]["affinity"] == r.affinity


@pytest.mark.parametrize("bad", ["readonly", "missing", "wrong_path", "ambiguous"])
def test_cephfs_store_rejects_invalid_mounts_before_deploy(plans, bad):
    p = deepcopy(plans[4])
    raw = p.deployment.options["mooncake_store"]
    if bad == "readonly":
        p.deployment.runtime.pvc_mounts[0].read_only = True
    elif bad == "missing":
        raw["volume_name"] = "missing"
    elif bad == "wrong_path":
        raw["offload_path"] = "/wrong-path"
    else:
        raw["host_path_name"] = "also-set"
    with pytest.raises(ValidationError):
        render_rhoai_manifest(p)


def test_legacy_nvme_mount_reference_remains_compatible(plans):
    p = deepcopy(plans[2])
    raw = p.deployment.options["mooncake_store"]
    original = render_rhoai_manifest(p)
    raw["host_path_name"] = raw.pop("volume_name")
    assert render_rhoai_manifest(p) == original
