from pathlib import Path
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from benchflow.deploy.llmd import _patch_recipe_modelserver_overlay, _patch_values
from benchflow.benchmark.gpu_preflight import _DEVICE_PROBE, run_fixed_gpu_preflight
from benchflow.cluster import CommandError
from benchflow.gpu_resources import gpu_count_per_replica
from benchflow.loaders import ProfileCatalog, load_experiment
from benchflow.matrix import resolve_experiment_matrix
from benchflow.models import (
    ResolvedRunPlan,
    RuntimeResourcesSpec,
    RuntimeSpec,
    ValidationError,
)
from benchflow.orchestration import tekton as _tekton  # noqa: F401
from benchflow.kueue import requested_gpus, requested_gpus_for_matrix
from benchflow.renderers.deployment import _runtime_resource_requirements


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def plan(tmp_path: Path) -> ResolvedRunPlan:
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(
        """apiVersion: benchflow.io/v1alpha1
kind: Experiment
metadata:
  name: llmd-gpu-resources-test
spec:
  model:
    name: Qwen/Qwen3.6-35B-A3B
  deployment_profile: llm-d-optimized-baseline-scalability
  benchmark_profile: aiperf-smoke
  metrics_profile: detailed
  namespace: benchflow
""",
        encoding="utf-8",
    )
    return resolve_experiment_matrix(
        load_experiment(experiment_path),
        ProfileCatalog.load(REPO_ROOT / "profiles"),
    )[0]


def _recipe_overlay(tmp_path: Path) -> Path:
    overlay_dir = tmp_path / "modelserver"
    overlay_dir.mkdir()
    (overlay_dir / "kustomization.yaml").write_text(
        "resources: []\nlabels: []\n",
        encoding="utf-8",
    )
    (overlay_dir / "patch-vllm.yaml").write_text(
        """apiVersion: apps/v1
kind: Deployment
metadata:
  name: decode
spec:
  template:
    spec:
      containers:
        - name: modelserver
          resources:
            requests:
              cpu: "8"
              memory: 96Gi
              nvidia.com/gpu: 2
            limits:
              cpu: "16"
              memory: 128Gi
              nvidia.com/gpu: 2
""",
        encoding="utf-8",
    )
    return overlay_dir


def test_recipe_gpu_allocation_follows_tensor_parallelism(
    tmp_path: Path, plan: ResolvedRunPlan
) -> None:
    plan.deployment.runtime.tensor_parallelism = 8
    plan.deployment.runtime.pipeline_parallelism = 1
    overlay_dir = _recipe_overlay(tmp_path)

    _patch_recipe_modelserver_overlay(plan, overlay_dir, router_chart=True)

    rendered_patch = yaml.safe_load(
        (overlay_dir / "patch-vllm.yaml").read_text(encoding="utf-8")
    )
    resources = rendered_patch["spec"]["template"]["spec"]["containers"][0]["resources"]
    assert resources["requests"] == {
        "cpu": "8",
        "memory": "96Gi",
        "nvidia.com/gpu": "8",
    }
    assert resources["limits"] == {
        "cpu": "16",
        "memory": "128Gi",
        "nvidia.com/gpu": "8",
    }


@pytest.mark.parametrize("layout", ["recipe", "helm"])
def test_whole_node_reservation_keeps_model_parallelism_and_cuda_uuid_selection(
    tmp_path: Path, plan: ResolvedRunPlan, layout: str
) -> None:
    """Both deployment paths must retain the allocated-eight, TP-two contract."""
    runtime = plan.deployment.runtime
    runtime.tensor_parallelism = 2
    runtime.replicas = 1
    runtime.resources.requests["nvidia.com/gpu"] = "8"
    runtime.resources.limits["nvidia.com/gpu"] = "8"
    pair = "GPU-aaaaaaaa-1111-2222-3333-444444444444,GPU-bbbbbbbb-1111-2222-3333-444444444444"
    runtime.env["CUDA_VISIBLE_DEVICES"] = pair
    if layout == "recipe":
        overlay_dir = _recipe_overlay(tmp_path)
        _patch_recipe_modelserver_overlay(plan, overlay_dir, router_chart=True)
        patch = yaml.safe_load((overlay_dir / "patch-vllm.yaml").read_text())
        container = patch["spec"]["template"]["spec"]["containers"][0]
    else:
        values_file = tmp_path / "values.yaml"
        values_file.write_text("decode:\n  containers:\n    - name: vllm\n")
        values = _patch_values(plan, values_file)
        container = values["decode"]["containers"][0]
        assert values["decode"]["parallelism"]["tensor"] == 2
    for kind in ("requests", "limits"):
        assert container["resources"][kind]["nvidia.com/gpu"] == "8"
    assert [
        entry for entry in container["env"] if entry["name"] == "CUDA_VISIBLE_DEVICES"
    ] == [{"name": "CUDA_VISIBLE_DEVICES", "value": pair}]
    args = container["args"]
    if "--tensor-parallel-size" in args:
        assert args[args.index("--tensor-parallel-size") + 1] == "2"
    else:
        assert "--tensor-parallel-size=2" in args
    assert (
        _runtime_resource_requirements(plan, include_gpu=True)["limits"][
            "nvidia.com/gpu"
        ]
        == "8"
    )
    assert requested_gpus(plan) == 8
    assert requested_gpus_for_matrix([plan, plan]) == 8


@pytest.mark.parametrize(
    ("requested", "limit", "message"),
    [
        ("8", "2", "must match"),
        ("1", "1", "smaller than model parallelism"),
        ("2.5", "2.5", "positive integers"),
        ("0", "0", "positive integers"),
        ("-2", "-2", "positive integers"),
    ],
)
def test_invalid_physical_gpu_reservation_is_rejected(
    requested: str | None, limit: str | None, message: str
) -> None:
    runtime = RuntimeSpec(
        tensor_parallelism=2,
        resources=RuntimeResourcesSpec(
            requests={"nvidia.com/gpu": requested} if requested is not None else {},
            limits={"nvidia.com/gpu": limit} if limit is not None else {},
        ),
    )
    with pytest.raises(ValidationError, match=message):
        gpu_count_per_replica(runtime)


def test_default_gpu_admission_accounts_for_pipeline_stages(
    plan: ResolvedRunPlan,
) -> None:
    plan.deployment.runtime.tensor_parallelism = 2
    plan.deployment.runtime.pipeline_parallelism = 2
    plan.deployment.runtime.replicas = 3
    assert requested_gpus(plan) == 12


@pytest.mark.parametrize("kind", ["requests", "limits"])
def test_single_gpu_resource_field_is_mirrored_in_rendered_allocation(
    plan: ResolvedRunPlan, kind: str
) -> None:
    plan.deployment.runtime.tensor_parallelism = 2
    getattr(plan.deployment.runtime.resources, kind)["nvidia.com/gpu"] = "8"
    resources = _runtime_resource_requirements(plan, include_gpu=True)
    assert resources["requests"]["nvidia.com/gpu"] == "8"
    assert resources["limits"]["nvidia.com/gpu"] == "8"
    assert requested_gpus(plan) == 8


def _fixed_gpu_inputs(plan: ResolvedRunPlan) -> tuple[dict, dict, dict]:
    uuids = [f"GPU-00000000-1111-2222-3333-{i:012d}" for i in range(8)]
    runtime = plan.deployment.runtime
    runtime.tensor_parallelism = 2
    runtime.replicas = 1
    runtime.resources.requests["nvidia.com/gpu"] = "8"
    runtime.resources.limits["nvidia.com/gpu"] = "8"
    runtime.env["CUDA_VISIBLE_DEVICES"] = ",".join(uuids[:2])
    runtime.image = "example.test/vllm@sha256:" + "a" * 64
    runtime.affinity = {
        "nodeAffinity": {
            "requiredDuringSchedulingIgnoredDuringExecution": {
                "nodeSelectorTerms": [
                    {
                        "matchFields": [
                            {
                                "key": "metadata.name",
                                "operator": "In",
                                "values": ["h200"],
                            }
                        ]
                    }
                ]
            }
        }
    }
    container = {
        "name": "modelserver",
        "image": runtime.image,
        "resources": {kind: {"nvidia.com/gpu": "8"} for kind in ("requests", "limits")},
        "env": [
            {
                "name": "CUDA_VISIBLE_DEVICES",
                "value": runtime.env["CUDA_VISIBLE_DEVICES"],
            }
        ],
    }
    pod = {
        "metadata": {
            "name": "model-pod",
            "uid": "pod-uid",
            "labels": {"benchflow.io/release": plan.deployment.release_name},
        },
        "spec": {"nodeName": "h200", "containers": [container]},
        "status": {
            "phase": "Running",
            "conditions": [{"type": "Ready", "status": "True"}],
            "containerStatuses": [
                {
                    "name": "modelserver",
                    "ready": True,
                    "restartCount": 0,
                    "imageID": runtime.image,
                }
            ],
        },
    }
    node = {
        "metadata": {"labels": {}},
        "status": {
            kind: {"nvidia.com/gpu": "8"} for kind in ("capacity", "allocatable")
        },
    }
    probe = {
        "visible_gpus": [
            {"uuid": uuid, "mig_mode": "Disabled", "pci_bus_id": str(i)}
            for i, uuid in enumerate(uuids)
        ],
        "cuda_uuids": [uuid.removeprefix("GPU-") for uuid in uuids[:2]],
        "cuda_visible_devices": runtime.env["CUDA_VISIBLE_DEVICES"],
        "cpu_affinity": [0, 1],
    }
    return pod, node, probe


def test_fixed_gpu_preflight_archives_actual_cuda_identity_before_warmup(
    tmp_path: Path, plan: ResolvedRunPlan
) -> None:
    pod, node, probe = _fixed_gpu_inputs(plan)
    output = tmp_path / "replay" / "gpu-preflight.json"
    with (
        patch(
            "benchflow.benchmark.gpu_preflight.require_any_command", return_value="oc"
        ),
        patch(
            "benchflow.benchmark.gpu_preflight.run_json_command",
            side_effect=[{"items": [pod]}, node, probe],
        ) as command,
    ):
        result = run_fixed_gpu_preflight(plan, output)
    assert result["passed"] is True
    assert (
        json.loads(output.read_text())["device_probe"]["cuda_uuids"]
        == probe["cuda_uuids"]
    )
    assert [call.args[0][1] for call in command.call_args_list] == [
        "get",
        "get",
        "exec",
    ]
    assert command.call_args_list[-1].args[0][-1] == _DEVICE_PROBE


@pytest.mark.parametrize(
    "failure",
    [
        "wrong-gpu",
        "shared-node",
        "wrong-image",
        "restarted",
        "mig",
        "missing-gpu",
        "duplicate-pod",
    ],
)
def test_fixed_gpu_preflight_rejects_drift_and_keeps_failure_evidence(
    tmp_path: Path, plan: ResolvedRunPlan, failure: str
) -> None:
    pod, node, probe = _fixed_gpu_inputs(plan)
    pods = {"items": [pod]}
    if failure == "wrong-gpu":
        probe["cuda_uuids"] = list(reversed(probe["cuda_uuids"]))
    elif failure == "shared-node":
        node["metadata"]["labels"]["nvidia.com/gpu.sharing-strategy"] = "time-slicing"
    elif failure == "wrong-image":
        pod["status"]["containerStatuses"][0]["imageID"] = "sha256:" + "b" * 64
    elif failure == "restarted":
        pod["status"]["containerStatuses"][0]["restartCount"] = 1
    elif failure == "mig":
        probe["visible_gpus"][0]["mig_mode"] = "Enabled"
    elif failure == "missing-gpu":
        probe["visible_gpus"].pop()
    elif failure == "duplicate-pod":
        pods["items"].append(pod)
    output = tmp_path / "replay" / "gpu-preflight.json"
    with (
        patch(
            "benchflow.benchmark.gpu_preflight.require_any_command", return_value="oc"
        ),
        patch(
            "benchflow.benchmark.gpu_preflight.run_json_command",
            side_effect=[pods, node, probe],
        ),
        pytest.raises(CommandError, match="GPU replay preflight"),
    ):
        run_fixed_gpu_preflight(plan, output)
    result = json.loads(output.read_text())
    assert result["passed"] is False
    assert result["error"]


def test_device_probe_reads_cuda_uuid_properties_and_visible_allocation(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            device_count=lambda: 2,
            get_device_properties=lambda index: SimpleNamespace(
                uuid=f"cuda-uuid-{index}"
            ),
        )
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "first,second")
    with (
        patch.dict("sys.modules", {"torch": torch}),
        patch(
            "subprocess.check_output",
            return_value="GPU-first, 0000:17:00.0, Disabled\nGPU-second, 0000:28:00.0, Disabled\n",
        ),
        patch("os.sched_getaffinity", return_value={1, 2}, create=True),
    ):
        exec(_DEVICE_PROBE, {})
    result = json.loads(capsys.readouterr().out)
    assert result["cuda_uuids"] == ["cuda-uuid-0", "cuda-uuid-1"]
    assert result["visible_gpus"][0] == {
        "uuid": "GPU-first",
        "pci_bus_id": "0000:17:00.0",
        "mig_mode": "Disabled",
    }
