from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner

from benchflow.cli import cli
from benchflow.cleanup.rhoai import _delete_mooncake_resources
from benchflow.loaders import ProfileCatalog, load_experiment, load_run_plan_data
from benchflow.models import ValidationError
from benchflow.matrix import resolve_experiment_matrix
from benchflow.renderers.deployment import (
    render_rhoai_manifest,
    write_deployment_assets,
)
from benchflow.rhoai_mooncake import (
    render_rhoai_mooncake_manifests,
    rhoai_mooncake_spec,
)
from benchflow.rhoai_gateway import (
    RhoaiGatewayConfiguration,
    render_rhoai_release_gateway,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=[("qwen36", 2, 64), ("nemotron253", 8, 256)])
def nvme_cohort(request):
    slug, tp, gib = request.param
    experiment = load_experiment(
        ROOT / f"experiments/rhoai/offloading/{slug}-native-mooncake-nvme.yaml"
    )
    plans = resolve_experiment_matrix(
        experiment, ProfileCatalog.load(ROOT / "profiles")
    )
    assert len(plans) == 2
    return plans, tp, gib


def test_nvme_arms_match_controls_and_deploy_the_storage_path(nvme_cohort):
    (native, mooncake), tp, gib = nvme_cohort
    assert native.model == mooncake.model
    assert native.benchmark == mooncake.benchmark
    assert native.metrics == mooncake.metrics
    assert native.execution.mode == mooncake.execution.mode == "sequential"
    left, right = asdict(native.deployment.runtime), asdict(mooncake.deployment.runtime)
    for runtime in (left, right):
        runtime["vllm_args"] = [
            arg
            for arg in runtime["vllm_args"]
            if not arg.startswith("--kv-transfer-config=")
        ]
        runtime["env"].pop("VLLM_MOONCAKE_STORE_TIER_LOG", None)
        runtime["host_paths"][0].pop("cleanup")
    assert left == right
    assert native.deployment.runtime.tensor_parallelism == tp
    assert native.deployment.runtime.node_selector == {
        "kubernetes.io/hostname": "diadochos-hqxzk-gpu-h100-lljhv"
    }
    assert native.deployment.runtime.host_paths[0].cleanup
    assert not mooncake.deployment.runtime.host_paths[0].cleanup
    assert (
        native.deployment.runtime.service_account_name == "benchflow-hostpath-runtime"
    )
    config = _connector(native)["kv_connector_extra_config"]
    assert config["cpu_bytes_to_use"] == gib * 1024**3
    assert config["secondary_tiers"] == [
        {
            "type": "fs",
            "root_dir": "/mnt/nvme-kv-cache",
            "n_read_threads": 16,
            "n_write_threads": 16,
        }
    ]
    rendered = render_rhoai_manifest(mooncake)
    pod = rendered["spec"]["template"]
    assert pod["runtimeClassName"] == "nvidia-legacy"
    store = next(c for c in pod["containers"] if c["name"] == "mooncake-store")
    restore_gib = 2 * tp * 4  # Headroom over all ranks' 4 GiB transfer buffers.
    assert store["resources"] == {
        "requests": {"cpu": "8", "memory": f"{gib + restore_gib + 16}Gi"},
        "limits": {"memory": f"{gib + restore_gib + 48}Gi"},
    }
    env = {e["name"]: e.get("value") for e in store["env"]}
    assert env["NVIDIA_VISIBLE_DEVICES"] == "none"
    assert env["NVIDIA_DRIVER_CAPABILITIES"] == "compute,utility"
    assert "nvidia.com/gpu" not in store["resources"]["requests"]
    assert "nvidia.com/gpu" not in store["resources"]["limits"]
    assert env["MOONCAKE_GLOBAL_SEGMENT_SIZE"] == f"{gib}GB"
    assert env["MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES"] == str(4 * 1024**4)
    assert env["MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES"] == str(restore_gib * 1024**3)
    assert "--device_names=" in store["args"][0]
    assert mooncake.deployment.release_name in store["args"][0]
    assert "runtimeClassName" not in render_rhoai_manifest(native)["spec"]["template"]
    model = next(c for c in pod["containers"] if c["name"] != "mooncake-store")
    assert any(e["name"] == "MOONCAKE_PREFERRED_SEGMENT" for e in model["env"])
    assert not any(
        e["name"] == "MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES" for e in model["env"]
    )
    support = render_rhoai_mooncake_manifests(mooncake)
    cfg = json.loads(support[0]["data"]["mooncake_config.json"])
    assert cfg["enable_offload"] and cfg["global_segment_size"] == "0"
    assert cfg["mode"] == "standalone-store" and cfg["protocol"] == "tcp"
    script = support[2]["spec"]["template"]["spec"]["containers"][0]["args"][0]
    assert "--enable_offload" in script and "--offload_on_evict" in script
    assert "--default_kv_lease_ttl=60000" in script
    watermark = 0.9 if tp == 2 else 0.99
    assert f"--eviction_high_watermark_ratio={watermark}" in script
    for metric in ("nvme_device_raw", "nvme_filesystem_raw", "nvme_container_io_raw"):
        assert metric in mooncake.metrics.queries
    assert "nvme7n1" in mooncake.metrics.queries["nvme_device_raw"]
    assert mooncake.metrics.query_step == "15s"


def test_restore_buffer_override_survives_run_plan_and_changes_only_store(nvme_cohort):
    (_, plan), _, _ = nvme_cohort
    plan = deepcopy(plan)
    value = plan.deployment.options["mooncake_store"].pop(
        "offload_local_buffer_size_bytes"
    )
    original = render_rhoai_manifest(plan)
    support = render_rhoai_mooncake_manifests(plan)
    assert rhoai_mooncake_spec(plan).offload_local_buffer_size_bytes is None

    plan.deployment.options["mooncake_store"]["offload_local_buffer_size_bytes"] = value
    roundtrip = load_run_plan_data(asdict(plan))
    assert rhoai_mooncake_spec(roundtrip).offload_local_buffer_size_bytes == value
    rendered = render_rhoai_manifest(roundtrip)
    store = next(
        c
        for c in rendered["spec"]["template"]["containers"]
        if c["name"] == "mooncake-store"
    )
    env = {e["name"]: e.get("value") for e in store["env"]}
    assert env["MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES"] == str(value)
    store["env"] = [
        e
        for e in store["env"]
        if e["name"] != "MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES"
    ]
    assert rendered == original
    assert render_rhoai_mooncake_manifests(roundtrip) == support


@pytest.mark.parametrize(
    "value", [None, 0, -1, True, 1.5, "16Gi", "17179869184", 2**63]
)
def test_restore_buffer_rejects_invalid_sizes(nvme_cohort, value):
    (_, plan), _, _ = nvme_cohort
    plan = deepcopy(plan)
    plan.deployment.options["mooncake_store"]["offload_local_buffer_size_bytes"] = value
    with pytest.raises(
        ValidationError, match="offload_local_buffer_size_bytes must be"
    ):
        render_rhoai_manifest(plan)


def test_restore_buffer_rejects_embedded_mode():
    experiment = load_experiment(
        ROOT / "experiments/rhoai/offloading/qwen36-native-mooncake-cpu.yaml"
    )
    plan = resolve_experiment_matrix(
        experiment, ProfileCatalog.load(ROOT / "profiles")
    )[-1]
    plan.deployment.options["mooncake_store"]["offload_local_buffer_size_bytes"] = (
        16 * 1024**3
    )
    with pytest.raises(ValidationError, match="only for standalone-store mode"):
        render_rhoai_manifest(plan)


@pytest.mark.parametrize("resources", [[], {"requests": []}, {"limits": {"memory": 3}}])
def test_nvme_store_rejects_malformed_resource_requirements(nvme_cohort, resources):
    (_, plan), _, _ = nvme_cohort
    plan = deepcopy(plan)
    plan.deployment.options["mooncake_store"]["resources"] = resources
    with pytest.raises(ValidationError, match="mooncake_store.resources"):
        rhoai_mooncake_spec(plan)


@pytest.fixture(params=["cpu", "nvme"])
def mooncake_lease_plan(request):
    experiment = load_experiment(
        ROOT
        / f"experiments/rhoai/offloading/qwen36-native-mooncake-{request.param}.yaml"
    )
    plan = resolve_experiment_matrix(
        experiment, ProfileCatalog.load(ROOT / "profiles")
    )[-1]
    # Exercise optional-field behavior independently of the comparison defaults.
    plan.deployment.options["mooncake_store"].pop("kv_lease_ttl_ms", None)
    return plan


def test_kv_lease_override_changes_only_master_and_survives_run_plan(
    mooncake_lease_plan,
):
    plan = mooncake_lease_plan
    original = render_rhoai_mooncake_manifests(plan)
    assert rhoai_mooncake_spec(plan).kv_lease_ttl_ms is None
    script = original[2]["spec"]["template"]["spec"]["containers"][0]["args"][0]
    assert "--default_kv_lease_ttl" not in script

    plan.deployment.options["mooncake_store"]["kv_lease_ttl_ms"] = 60000
    roundtrip = load_run_plan_data(asdict(plan))
    assert rhoai_mooncake_spec(roundtrip).kv_lease_ttl_ms == 60000
    rendered = render_rhoai_mooncake_manifests(roundtrip)
    script = rendered[2]["spec"]["template"]["spec"]["containers"][0]["args"][0]
    assert script.count("--default_kv_lease_ttl=60000") == 1
    rendered[2]["spec"]["template"]["spec"]["containers"][0]["args"][0] = (
        script.replace(" --default_kv_lease_ttl=60000", "")
    )
    assert rendered == original


@pytest.mark.parametrize(
    "value", [None, 0, -1, True, False, 1.5, "60000", {}, [], 2**64]
)
def test_kv_lease_rejects_invalid_values_before_rendering(mooncake_lease_plan, value):
    plan = mooncake_lease_plan
    plan.deployment.options["mooncake_store"]["kv_lease_ttl_ms"] = value
    with pytest.raises(
        ValidationError, match="kv_lease_ttl_ms must be a positive integer"
    ):
        render_rhoai_mooncake_manifests(plan)


@pytest.mark.parametrize("value", [0, 0.9, 1])
def test_eviction_watermark_changes_only_master_and_survives_run_plan(
    mooncake_lease_plan, value
):
    plan = mooncake_lease_plan
    plan.deployment.options["mooncake_store"].pop("eviction_high_watermark_ratio", None)
    original = render_rhoai_mooncake_manifests(plan)
    model = render_rhoai_manifest(plan)
    assert rhoai_mooncake_spec(plan).eviction_high_watermark_ratio is None
    script = original[2]["spec"]["template"]["spec"]["containers"][0]["args"][0]
    default_flag = " --eviction_high_watermark_ratio=0.99"
    if rhoai_mooncake_spec(plan).is_nvme:
        assert default_flag in script
    else:
        assert "--eviction_high_watermark_ratio" not in script

    plan.deployment.options["mooncake_store"]["eviction_high_watermark_ratio"] = value
    roundtrip = load_run_plan_data(asdict(plan))
    assert rhoai_mooncake_spec(roundtrip).eviction_high_watermark_ratio == value
    assert render_rhoai_manifest(roundtrip) == model
    rendered = render_rhoai_mooncake_manifests(roundtrip)
    script = rendered[2]["spec"]["template"]["spec"]["containers"][0]["args"][0]
    override_flag = f" --eviction_high_watermark_ratio={float(value)}"
    assert script.count("--eviction_high_watermark_ratio=") == 1
    assert override_flag in script
    script = (
        script.replace(override_flag, default_flag)
        if rhoai_mooncake_spec(roundtrip).is_nvme
        else script.replace(override_flag, "")
    )
    rendered[2]["spec"]["template"]["spec"]["containers"][0]["args"][0] = script
    assert rendered == original


@pytest.mark.parametrize(
    "value",
    [None, -0.01, 1.01, True, False, "0.9", {}, [], float("nan"), float("inf")],
)
def test_eviction_watermark_rejects_invalid_values(mooncake_lease_plan, value):
    plan = mooncake_lease_plan
    plan.deployment.options["mooncake_store"]["eviction_high_watermark_ratio"] = value
    with pytest.raises(ValidationError, match="eviction_high_watermark_ratio must be"):
        render_rhoai_mooncake_manifests(plan)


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
    assert "runtimeClassName" not in pod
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
    assert "--default_kv_lease_ttl=60000" in pod["containers"][0]["args"][0]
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
    assert "runtimeClassName" not in manifest["spec"]["template"]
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
