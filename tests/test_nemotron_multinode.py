"""Exercise the two study profiles through ordinary resolution, rendering and target workers."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import shutil

import pytest
import yaml

from benchflow import node_exclusive, remote_jobs
from benchflow.config.deployment import request_for_model_cache
from benchflow.contracts import ValidationError
from benchflow.contracts.model_cache import ModelCacheRequest
from benchflow.kueue import requested_gpus
from benchflow.loaders import ProfileCatalog, load_experiment, load_run_plan_data
from benchflow.matrix import resolve_experiment_matrix
from benchflow.orchestration.service import render_execution_manifest
from benchflow.platforms import rhoai_dra as dra
from benchflow.renderers.deployment import render_rhoai_manifest
from benchflow.replay import locking, oci, pack, rhoai

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "experiments/rhoai/offloading/nemotron253-native-fs-multinode.yaml"
NODES = ["diadochos-hqxzk-gpu-h100-mt46x", "diadochos-hqxzk-gpu-h100-gjfjh"]
PROTECTED = "diadochos-hqxzk-gpu-h100-lljhv"
TEMPLATE = "qwen3-tp8-gpus"


@pytest.fixture(scope="module")
def cells():
    return resolve_experiment_matrix(
        load_experiment(MATRIX), ProfileCatalog.load(ROOT / "profiles")
    )


def rules(pod):
    return pod["affinity"]["nodeAffinity"][
        "requiredDuringSchedulingIgnoredDuringExecution"
    ]["nodeSelectorTerms"][0]["matchExpressions"]


def test_native_matrix_renders_dra_and_scopes_scratch_to_the_serving_release(cells):
    assert len(cells) == 8
    for index, cell in enumerate(cells):
        plan = load_run_plan_data(cell.to_dict())
        runtime = plan.deployment.runtime
        assert requested_gpus(plan) == 8 * runtime.replicas
        assert runtime.replicas == 1 + (index // 2) % 2
        assert plan.benchmark.aiperf.args["concurrency"] == [32, 64][index % 2]
        assert plan.benchmark.aiperf.args["benchmark_duration"] == 1800
        assert plan.execution.mode == "sequential"
        cfg = next(
            arg for arg in runtime.vllm_args if arg.startswith("--kv-transfer-config=")
        )
        conf = json.loads(cfg.split("=", 1)[1])["kv_connector_extra_config"]
        assert (
            conf["cpu_bytes_to_use"] == 256 * 1024**3 and conf["blocks_per_chunk"] == 1
        )
        service = render_rhoai_manifest(plan)
        pod = service["spec"]["template"]
        assert pod["topologySpreadConstraints"][0]["minDomains"] == 2
        assert pod["resourceClaims"] == [
            {"name": "gpus", "resourceClaimTemplateName": TEMPLATE}
        ]
        main = next(c for c in pod["containers"] if c["name"] == "main")
        assert (
            main["resources"]["requests"]["nvidia.com/gpu"]
            == main["resources"]["limits"]["nvidia.com/gpu"]
            == "0"
        )
        assert main["resources"]["claims"] == [{"name": "gpus"}]
        assert {rule["operator"]: rule["values"] for rule in rules(pod)} == {
            "In": NODES,
            "NotIn": [PROTECTED],
        }
        assert rules(service["spec"]["router"]["scheduler"]["template"])[-1][
            "values"
        ] == [PROTECTED]
        if index < 4:
            scratch = next(
                m for m in main["volumeMounts"] if m["name"] == "nvme-kv-cache"
            )
            assert scratch["subPath"] == plan.deployment.release_name
        else:
            assert runtime.pvc_mounts[0].create and runtime.pvc_mounts[
                0
            ].access_modes == ["ReadWriteMany"]


def claim_template():
    return {
        "apiVersion": "resource.k8s.io/v1",
        "spec": {
            "spec": {
                "devices": {
                    "requests": [
                        {
                            "name": "one-replica",
                            "exactly": {"deviceClassName": dra.DRIVER, "count": 8},
                        }
                    ]
                }
            }
        },
    }


def test_target_preflight_allows_only_ready_free_nodes_from_named_resource_pools(
    cells, monkeypatch
):
    plan = cells[2]
    assert plan.deployment.runtime.replicas == 2
    reads = []
    sleeps = []

    def read(cmd):
        kind = cmd[2]
        if kind.startswith("resourceclaimtemplate"):
            assert cmd[3:6] == [TEMPLATE, "-n", plan.deployment.namespace]
            return claim_template()
        if kind == "nodes":
            return {
                "items": [
                    {
                        "metadata": {
                            "name": node,
                            "labels": {"benchflow.io/placement-pool": "h100-benchflow"},
                        },
                        "spec": {},
                        "status": {"conditions": [{"type": "Ready", "status": "True"}]},
                    }
                    for node in [*NODES, PROTECTED]
                ]
            }
        if kind.startswith("resourceslices"):
            return {
                "items": [
                    {
                        "spec": {
                            "driver": dra.DRIVER,
                            "pool": {"name": "pool-" + node},
                            "nodeName": node,
                            "devices": [{"name": str(i)} for i in range(8)],
                        }
                    }
                    for node in [*NODES, PROTECTED]
                ]
            }
        if kind.startswith("resourceclaims"):
            reads.append(kind)
            if len(reads) == 1:
                return {
                    "items": [
                        {
                            "status": {
                                "allocation": {
                                    "devices": {
                                        "results": [
                                            {
                                                "driver": dra.DRIVER,
                                                "pool": "pool-" + NODES[1],
                                                "device": "7",
                                            }
                                        ]
                                    }
                                }
                            }
                        }
                    ]
                }
            return {"items": []}
        if kind == "pods" and len(reads) == 2:
            return {
                "items": [
                    {
                        "status": {"phase": "Pending"},
                        "spec": {
                            "nodeName": NODES[0],
                            "initContainers": [
                                {"resources": {"requests": {"nvidia.com/gpu": "1"}}}
                            ],
                        },
                    }
                ]
            }
        assert kind == "pods"
        return {"items": []}

    monkeypatch.setattr(dra, "run_json_command", read)
    monkeypatch.setattr(node_exclusive, "run_json_command", read)
    monkeypatch.setattr(dra, "require_any_command", lambda *args: "kubectl")
    monkeypatch.setattr(dra.time, "sleep", sleeps.append)
    assert dra.wait_for_gpu_nodes(plan) == NODES
    assert sleeps == [30, 30]


def test_gpu_template_count_and_registered_helper_placement(cells, monkeypatch):
    plan = cells[0]
    invalid = claim_template()
    invalid["spec"]["spec"]["devices"]["requests"][0]["exactly"]["count"] = 1
    monkeypatch.setattr(dra, "run_json_command", lambda cmd: invalid)
    with pytest.raises(ValidationError, match="exactly 8"):
        dra.claim_template_manifest(plan, "kubectl")
    objects = []
    monkeypatch.setattr(
        remote_jobs,
        "_create_manifest_idempotently",
        lambda body, **kw: objects.append(yaml.safe_load(body)),
    )
    monkeypatch.setattr("benchflow.kube.namespaces.config_data", lambda *args: None)
    request = request_for_model_cache(
        plan.profiles.deployment,
        model=plan.model.resolved_name(),
        namespace="test-namespace",
    )
    worker = ModelCacheRequest.from_dict(request.to_dict())
    assert worker.excluded_helper_nodes == [PROTECTED]
    for source in (plan, worker):
        remote_jobs._create_remote_job(
            source,
            job_name="helper",
            job_kind="model-download",
            args=["model", "download"],
        )
        assert rules(objects[-1]["spec"]["template"]["spec"])[-1]["values"] == [
            PROTECTED
        ]
    preview = render_execution_manifest(plan)
    assert rules(preview["spec"]["taskRunTemplate"]["podTemplate"])[-1]["values"] == [
        PROTECTED
    ]
    assert (
        next(
            t for t in preview["spec"]["pipelineSpec"]["tasks"] if t["name"] == "deploy"
        )["timeout"]
        == "8h"
    )
    foreign = replace(
        plan,
        target_cluster=replace(plan.target_cluster, kubeconfig_secret="other-cluster"),
    )
    assert "affinity" not in render_execution_manifest(foreign)["spec"][
        "taskRunTemplate"
    ].get("podTemplate", {})


def test_pod_exclusion_keeps_each_existing_affinity_term():
    terms = [
        {"matchExpressions": [{"key": k, "operator": "Exists"}]}
        for k in ("pool", "zone")
    ]
    pod = {
        "affinity": {
            "nodeAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": terms
                }
            }
        }
    }
    for _ in range(2):
        dra.exclude_helper_nodes(pod, [PROTECTED])
    for term, key in zip(terms, ("pool", "zone"), strict=True):
        assert term["matchExpressions"] == [
            {"key": key, "operator": "Exists"},
            {"key": dra.HOSTNAME, "operator": "NotIn", "values": [PROTECTED]},
        ]


def test_sealed_rhoai_records_the_installed_dra_template_and_specialized_pipeline(
    cells, rhoai_inventory, replay_origins, monkeypatch, tmp_path
):
    plan = cells[2]
    template = claim_template()
    monkeypatch.setattr(dra, "run_json_command", lambda cmd: deepcopy(template))
    # The fixture includes installed RHOAI 3.6 presets and local immutable origins.
    # Skip the full WEKA corpus here. This exercise seals deployment inputs only.
    plan = replace(
        plan,
        stages=replace(plan.stages, benchmark=False),
        deployment=replace(
            plan.deployment,
            runtime=replace(plan.deployment.runtime, image="test/nemotron:local"),
        ),
    )
    (sealed,) = locking.seal_plans([plan], benchflow_image="test/benchflow:v1")
    restored = load_run_plan_data(sealed.to_dict())
    record = restored.replay.platform["gpu_claim_template"]
    assert record["sha256"] and record["manifest"]["spec"] == template["spec"]
    assert record["manifest"]["metadata"] == {
        "name": TEMPLATE,
        "namespace": plan.deployment.namespace,
    }
    assert (
        next(
            t
            for t in restored.replay.pipelines["benchflow-e2e"]["tasks"]
            if t["name"] == "deploy"
        )["timeout"]
        == "8h"
    )
    rhoai.verify_rhoai(restored)
    cache, layout, _ = replay_origins
    shutil.copytree(layout, oci.image_path(restored.replay.runner_image, cache))
    pack.write_pack([restored], tmp_path / "portable")
    monkeypatch.setenv("BENCHFLOW_REPLAY_OFFLINE", "1")
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(tmp_path / "empty-cache"))
    (imported,) = pack.read_pack(tmp_path / "portable")
    assert imported.replay.platform["gpu_claim_template"] == record
    assert imported.replay.digest == restored.replay.digest
    template["spec"]["spec"]["devices"]["requests"][0]["exactly"]["selectors"] = [
        {"cel": {"expression": 'device.attributes["example.com"].model == "another"'}}
    ]
    with pytest.raises(ValidationError, match="GPU claim template"):
        rhoai.verify_rhoai(restored)
