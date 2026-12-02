from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from benchflow.loaders import ProfileCatalog, load_experiment, load_run_plan_data
from benchflow.matrix import resolve_experiment_matrix
from benchflow.models import ValidationError
from benchflow.orchestration import tekton as _tekton  # noqa: F401
from benchflow.kueue import requested_gpus, requested_gpus_for_matrix
from benchflow.renderers.deployment import render_rhaiis_raw_vllm_manifests


ROOT = Path(__file__).resolve().parents[1]


def plans():
    return resolve_experiment_matrix(
        load_experiment(
            ROOT / "experiments/rhaiis/inkling2-kv-offload-regression.yaml"
        ),
        ProfileCatalog.load(ROOT / "profiles"),
    )


def test_two_cases_differ_only_in_native_cpu_connector():
    off, on = plans()
    off_runtime, on_runtime = off.deployment.runtime, deepcopy(on.deployment.runtime)
    connector = [
        arg for arg in on_runtime.vllm_args if arg.startswith("--kv-transfer-config=")
    ]
    assert len(connector) == 1
    assert '"kv_connector":"OffloadingConnector"' in connector[0]
    assert '"spec_name":"CPUOffloadingSpec"' in connector[0]
    assert '"cpu_bytes_to_use":68719476736' in connector[0]
    on_runtime.vllm_args.remove(connector[0])
    assert off_runtime == on_runtime
    assert off.benchmark == on.benchmark
    assert off.metrics == on.metrics
    assert off.execution.mode == on.execution.mode == "sequential"
    assert off.stages.download and off.stages.cleanup
    assert on.stages.download and on.stages.cleanup


def test_ranked_pods_share_model_pvc_and_reserve_eight_total_gpus():
    for plan in plans():
        restored = load_run_plan_data(plan.to_dict())
        manifests = render_rhaiis_raw_vllm_manifests(restored)
        sts = next(item for item in manifests if item["kind"] == "StatefulSet")
        assert sts["spec"]["replicas"] == 2
        pod = sts["spec"]["template"]["spec"]
        container = pod["containers"][0]
        assert "--tensor-parallel-size=8" in container["args"]
        assert "--nnodes=2" in container["args"]
        assert "--data-parallel-size=1" in container["args"]
        assert container["resources"]["requests"]["nvidia.com/gpu"] == "4"
        assert container["resources"]["limits"]["nvidia.com/gpu"] == "4"
        assert requested_gpus(plan) == 8
        pvc = next(
            volume for volume in pod["volumes"] if volume["name"] == "model-storage"
        )
        assert pvc["persistentVolumeClaim"]["claimName"] == "models-storage"
        assert pod["affinity"]["podAntiAffinity"][
            "requiredDuringSchedulingIgnoredDuringExecution"
        ]
        allowed = pod["affinity"]["nodeAffinity"][
            "requiredDuringSchedulingIgnoredDuringExecution"
        ]["nodeSelectorTerms"][0]["matchExpressions"][0]["values"]
        assert len(allowed) == 2
        assert all("mt46x" not in node for node in allowed)
    assert requested_gpus_for_matrix(plans()) == 8


def test_distributed_world_must_fit_the_node_count_and_local_reservation():
    plan = plans()[0]
    plan.deployment.runtime.replicas = 3
    with pytest.raises(ValidationError, match="divide evenly"):
        requested_gpus(plan)
    plan.deployment.runtime.replicas = 2
    plan.deployment.runtime.resources.requests["nvidia.com/gpu"] = "3"
    plan.deployment.runtime.resources.limits["nvidia.com/gpu"] = "3"
    with pytest.raises(ValidationError, match="smaller than model parallelism"):
        render_rhaiis_raw_vllm_manifests(plan)


@pytest.mark.parametrize("case", [0, 1], ids=["hbm", "cpu"])
@pytest.mark.parametrize("rank", [0, 1], ids=["leader", "worker"])
def test_distributed_launch_dispatches_through_serve_cli(tmp_path, case, rank):
    plan = plans()[case]
    sts = render_rhaiis_raw_vllm_manifests(plan)[0]
    container = sts["spec"]["template"]["spec"]["containers"][0]
    # Execute the rendered shell wrapper with harmless CLI recorders. Stubbing
    # both entrypoints also keeps a regression from launching a real server.
    for executable in ("vllm", "python3"):
        recorder = tmp_path / executable
        recorder.write_text(
            f"#!{sys.executable}\n"
            "import json, pathlib, sys\n"
            "print(json.dumps([pathlib.Path(sys.argv[0]).name, *sys.argv[1:]]))\n"
        )
        recorder.chmod(0o755)
    result = subprocess.run(
        [*container["command"], *container["args"]],
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.defpath}",
            "HOSTNAME": f"{sts['metadata']['name']}-{rank}",
        },
        check=True,
        capture_output=True,
        text=True,
    )
    argv = json.loads(result.stdout)
    assert argv[:2] == ["vllm", "serve"]
    assert f"--node-rank={rank}" in argv
    assert ("--headless" in argv) == (rank > 0)
    assert "--nnodes=2" in argv
    assert "--tensor-parallel-size=8" in argv
    assert "--data-parallel-size=1" in argv
    assert "--served-model-name=thinkingmachines/Inkling-2-Small" in argv
    assert all(arg in argv for arg in plan.deployment.runtime.vllm_args)


def test_existing_distributed_dp_keeps_its_gpu_reservation():
    plan = resolve_experiment_matrix(
        load_experiment(ROOT / "experiments/rhaiis/kimi-k3-tp8-dp4-ep32.yaml"),
        ProfileCatalog.load(ROOT / "profiles"),
    )[0]
    assert requested_gpus(plan) == 32
    sts = render_rhaiis_raw_vllm_manifests(plan)[0]
    assert (
        sts["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"][
            "nvidia.com/gpu"
        ]
        == "8"
    )


def test_diagnostics_preserve_offload_histograms_and_both_nodes():
    plan = plans()[0]
    assert plan.metrics.query_step == "5s"
    queries = plan.metrics.queries
    assert "vllm_all_raw" in queries
    assert "kv_offload_load_bytes_total" in queries
    assert "kv_offload_store_bytes_total" in queries
    for name in [
        "node_pressure_raw",
        "node_vmstat_raw",
        "gpu_all_raw",
        "container_restarts",
        "node_network_raw",
        "node_infiniband_raw",
    ]:
        assert name in queries
    assert "mt46x" not in queries["gpu_all_raw"]
