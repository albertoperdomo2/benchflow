from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace


from benchflow.loaders import ProfileCatalog, load_experiment
from benchflow.matrix import resolve_experiment_matrix
from benchflow.renderers.deployment import render_rhoai_manifest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "nemotron_study_runtime", ROOT / "scripts/nemotron_multinode_runtime.py"
)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def test_matrix_preserves_serving_controls_and_spreads_replicas():
    experiment = load_experiment(
        ROOT / "experiments/rhoai/offloading/nemotron253-native-fs-multinode.yaml"
    )
    plans = resolve_experiment_matrix(
        experiment, ProfileCatalog.load(ROOT / "profiles")
    )
    assert len(plans) == 8
    assert ["cephfs" in p.profiles.deployment for p in plans] == [False] * 4 + [
        True
    ] * 4
    for plan in plans:
        runtime = plan.deployment.runtime
        assert runtime.tensor_parallelism == 8
        assert runtime.pipeline_parallelism == 1
        assert "--gpu-memory-utilization=0.8" in runtime.vllm_args
        assert runtime.env["PYTHONHASHSEED"] == "0"
        assert plan.benchmark.aiperf.args["benchmark_duration"] == 1800
        config = json.loads(
            next(
                a for a in runtime.vllm_args if a.startswith("--kv-transfer-config=")
            ).split("=", 1)[1]
        )["kv_connector_extra_config"]
        assert config["cpu_bytes_to_use"] == 256 * 1024**3
        assert config["blocks_per_chunk"] == 1
        selected = list(adapter.ALLOWED_NODES[: runtime.replicas])
        manifest = adapter.adapt_manifest(render_rhoai_manifest(plan), selected)
        pod = manifest["spec"]["template"]
        assert pod["topologySpreadConstraints"][0]["minDomains"] == 2
        assert pod["resourceClaims"] == [
            {"name": "gpus", "resourceClaimTemplateName": adapter.CLAIM_TEMPLATE}
        ]
        main = next(c for c in pod["containers"] if c["name"] == "main")
        assert main["resources"]["claims"] == [{"name": "gpus"}]
        assert main["resources"]["limits"]["nvidia.com/gpu"] == "0"
        if "cephfs" in plan.profiles.deployment:
            assert not runtime.host_paths
            assert runtime.pvc_mounts[0].create
            assert runtime.pvc_mounts[0].access_modes == ["ReadWriteMany"]
        else:
            assert runtime.host_paths[0].cleanup
            assert runtime.host_paths[0].host_path.endswith("/nemotron-multinode")


def test_helper_exclusion_preserves_each_existing_node_affinity_term():
    pod = {
        "affinity": {
            "nodeAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": [
                        {"matchExpressions": [{"key": "pool", "operator": "Exists"}]},
                        {"matchExpressions": [{"key": "zone", "operator": "Exists"}]},
                    ]
                }
            }
        }
    }
    adapter.exclude_protected_node(pod)
    terms = pod["affinity"]["nodeAffinity"][
        "requiredDuringSchedulingIgnoredDuringExecution"
    ]["nodeSelectorTerms"]
    for term, original in zip(terms, ("pool", "zone"), strict=True):
        assert term["matchExpressions"][0]["key"] == original
        assert term["matchExpressions"][-1] == {
            "key": "kubernetes.io/hostname",
            "operator": "NotIn",
            "values": [adapter.PROTECTED_NODE],
        }


def test_two_replica_deployment_waits_for_other_users_dra_claim(monkeypatch):
    import benchflow.cluster

    claim_reads = 0
    sleeps = []

    def read(args):
        nonlocal claim_reads
        if "nodes" in args:
            return {
                "items": [
                    {
                        "metadata": {"name": node},
                        "spec": {},
                        "status": {"conditions": [{"type": "Ready", "status": "True"}]},
                    }
                    for node in adapter.ALLOWED_NODES
                ]
            }
        if "resourceclaims" in args:
            claim_reads += 1
            if claim_reads == 1:
                return {
                    "items": [
                        {
                            "status": {
                                "allocation": {
                                    "devices": {
                                        "results": [
                                            {
                                                "driver": "gpu.nvidia.com",
                                                "pool": adapter.ALLOWED_NODES[1],
                                            }
                                        ]
                                    }
                                }
                            }
                        }
                    ]
                }
        return {"items": []}

    monkeypatch.setattr(benchflow.cluster, "require_any_command", lambda *a: "oc")
    monkeypatch.setattr(benchflow.cluster, "run_json_command", read)
    monkeypatch.setattr(adapter.time, "sleep", sleeps.append)
    plan = SimpleNamespace(
        deployment=SimpleNamespace(runtime=SimpleNamespace(replicas=2))
    )
    assert adapter.wait_for_gpu_nodes(plan) == list(adapter.ALLOWED_NODES)
    assert sleeps == [30]
    assert claim_reads == 2
