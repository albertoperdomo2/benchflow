from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner

from benchflow.cli import cli
from benchflow.cleanup.rhoai import _delete_mooncake_resources
from benchflow.loaders import ProfileCatalog, load_experiment
from benchflow.matrix import resolve_experiment_matrix
from benchflow.renderers.deployment import (
    render_rhoai_manifest,
    write_deployment_assets,
)
from benchflow.rhoai_mooncake import render_rhoai_mooncake_manifests
from benchflow.rhoai_gateway import (
    RhoaiGatewayConfiguration,
    render_rhoai_release_gateway,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=[("qwen36", 2, 64), ("nemotron253", 8, 256)])
def cohort(request):
    slug, tp, gib = request.param
    experiment = load_experiment(
        ROOT / f"experiments/rhoai/offloading/{slug}-native-mooncake-cpu.yaml"
    )
    plans = resolve_experiment_matrix(
        experiment, ProfileCatalog.load(ROOT / "profiles")
    )
    assert len(plans) == 3
    return plans, tp, gib


def _connector(plan):
    return json.loads(
        next(
            arg.split("=", 1)[1]
            for arg in plan.deployment.runtime.vllm_args
            if arg.startswith("--kv-transfer-config=")
        )
    )


def test_cpu_pool_budget_is_total_across_all_tp_ranks(cohort):
    plans, tp, gib = cohort
    hbm, native, mooncake = plans
    native_bytes = _connector(native)["kv_connector_extra_config"]["cpu_bytes_to_use"]
    config = json.loads(
        render_rhoai_mooncake_manifests(mooncake)[0]["data"]["mooncake_config.json"]
    )
    assert (
        native_bytes
        == int(config["global_segment_size"].removesuffix("GB")) * 1024**3 * tp
    )
    assert native_bytes == gib * 1024**3
    assert config["local_buffer_size"] == "4GB"
    assert not config["enable_offload"]
    assert config["protocol"] == "tcp"
    assert _connector(native)["kv_connector_extra_config"]["secondary_tiers"] == []


def test_pairs_share_serving_and_workload_controls(cohort):
    plans, tp, _ = cohort
    hbm, native, mooncake = plans
    assert hbm.model == native.model == mooncake.model
    assert hbm.benchmark == native.benchmark == mooncake.benchmark
    assert hbm.metrics == native.metrics == mooncake.metrics
    assert native.benchmark.aiperf.args["concurrency"] == 32
    assert native.benchmark.aiperf.args["benchmark_duration"] == 1800
    assert native.benchmark.aiperf.args["random_seed"] == 42
    assert native.benchmark.aiperf.args["public_dataset"].endswith("060826")
    for plan in plans:
        assert plan.execution.mode == "sequential"
        assert plan.deployment.platform_version == "RHOAI-3.6.0"
        assert plan.mlflow.tags["rhoai_build"] == "3.6.0-RC2"
        assert plan.mlflow.tags["rhoai_catalog_source"] == "rhods-fragment-catalog"
        assert plan.mlflow.tags["rhoai_operator_image"].endswith(
            "@sha256:1256ab2e82f24b784fc67a186c78bccc13bf51e9f563e9289964659f3233dd43"
        )
        assert plan.deployment.runtime.tensor_parallelism == tp
        assert plan.deployment.runtime.pipeline_parallelism == 1
        assert plan.deployment.runtime.replicas == 1
        assert plan.deployment.runtime.node_selector == {
            "kubernetes.io/hostname": "diadochos-hqxzk-gpu-h100-lljhv"
        }
        assert plan.stages.cleanup
    # Compare dataclass fields rather than only the original YAML: this catches
    # model-default and RunPlan-resolution drift between the two profiles.
    baseline = asdict(hbm.deployment.runtime)
    left, right = asdict(native.deployment.runtime), asdict(mooncake.deployment.runtime)
    left["vllm_args"] = [
        a for a in left["vllm_args"] if not a.startswith("--kv-transfer-config=")
    ]
    right["vllm_args"] = [
        a for a in right["vllm_args"] if not a.startswith("--kv-transfer-config=")
    ]
    assert baseline == left == right


def test_hbm_baseline_has_no_external_cache_in_rendered_deployment(cohort):
    plans, _, _ = cohort
    baseline = plans[0]
    assert not any(
        arg.startswith(("--kv-transfer-config", "--kv-offloading-", "--cpu-offload-gb"))
        for arg in baseline.deployment.runtime.vllm_args
    )
    assert "mooncake_store" not in baseline.deployment.options
    assert render_rhoai_mooncake_manifests(baseline) == []
    pod = render_rhoai_manifest(baseline)["spec"]["template"]
    assert len(pod["containers"]) == 1
    assert not any(
        env["name"] == "MOONCAKE_CONFIG_PATH"
        for container in pod["containers"]
        for env in container.get("env", [])
    )
    assert "cpu_kv_gib" not in baseline.mlflow.tags


@pytest.mark.parametrize("slug", ["qwen36", "nemotron253"])
def test_cli_can_launch_only_the_missing_hbm_arm(slug):
    result = CliRunner().invoke(
        cli,
        [
            "experiment",
            "render-pipelinerun",
            str(ROOT / f"experiments/rhoai/offloading/{slug}-native-mooncake-cpu.yaml"),
            "--repo-root",
            str(ROOT),
            "--deployment-profile",
            f"rhoai-hbm-{slug}-comparison",
            "--name",
            f"{slug}-hbm-baseline",
            "--mlflow-tag",
            "comparison_arm=hbm-only",
            "--mlflow-tag",
            "cpu_kv_gib=0",
            "--benchflow-image",
            "ghcr.io/albertoperdomo2/benchflow:main-c3ee318",
        ],
    )
    assert result.exit_code == 0, result.output
    manifest = yaml.safe_load(result.output)
    params = {p["name"]: p["value"] for p in manifest["spec"]["params"]}
    assert "RUN_PLAN" in params  # Single baseline, rather than the three-arm matrix.
    plan = json.loads(params["RUN_PLAN"])
    assert plan["profiles"]["deployment"] == f"rhoai-hbm-{slug}-comparison"
    assert plan["mlflow"]["tags"]["comparison_arm"] == "hbm-only"
    assert plan["mlflow"]["tags"]["cpu_kv_gib"] == "0"
    assert not any(
        arg.startswith("--kv-transfer-config")
        for arg in plan["deployment"]["runtime"]["vllm_args"]
    )


def test_master_placement_and_metrics_are_scoped_and_cleanup_removes_them(
    cohort, tmp_path
):
    plans, tp, _ = cohort
    mooncake = plans[2]
    config, service, master, monitor = render_rhoai_mooncake_manifests(mooncake)
    pod = master["spec"]["template"]["spec"]
    assert pod["nodeSelector"] == mooncake.deployment.runtime.node_selector
    assert pod["containers"][0]["resources"]["requests"] == {
        "cpu": "1",
        "memory": "512Mi",
    }
    assert (
        monitor["spec"]["selector"]["matchLabels"]
        == master["spec"]["template"]["metadata"]["labels"]
    )
    assert monitor["spec"]["podMetricsEndpoints"][0]["port"] in {
        port["name"] for port in pod["containers"][0]["ports"]
    }
    assert monitor["spec"]["podMetricsEndpoints"][0]["relabelings"][0] == {
        "targetLabel": "benchflow_release",
        "replacement": mooncake.deployment.release_name,
    }
    assert _connector(mooncake)["kv_connector"] == "MooncakeStoreConnector"
    manifest = render_rhoai_manifest(mooncake)
    assert manifest["spec"]["template"]["nodeSelector"] == pod["nodeSelector"]
    assert manifest["spec"]["template"]["containers"][0]["resources"]["limits"][
        "nvidia.com/gpu"
    ] == str(tp)
    # All four support manifests must survive the real CLI artifact render path.
    gateway = render_rhoai_release_gateway(
        mooncake,
        RhoaiGatewayConfiguration(
            namespace="openshift-ingress",
            gateway_class_name="openshift-ai-inference",
            labels={},
            listener={
                "hostname": "inference.apps.example.com",
                "protocol": "HTTPS",
                "port": 443,
            },
        ),
    )
    written = write_deployment_assets(mooncake, tmp_path, rhoai_release_gateway=gateway)
    rendered = [
        yaml.safe_load(path.read_text()) for path in written if path.suffix == ".yaml"
    ]
    assert any(
        doc.get("kind") == "PodMonitor"
        and doc["metadata"]["name"] == master["metadata"]["name"]
        for doc in rendered
    )
    with patch("benchflow.cleanup.rhoai.run_command") as command:
        _delete_mooncake_resources(mooncake, kubectl_cmd="oc", namespace="benchflow")
    assert any(
        call.args[0][2:4] == ["podmonitor", master["metadata"]["name"]]
        for call in command.call_args_list
    )
