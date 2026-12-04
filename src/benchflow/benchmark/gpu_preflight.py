"""Fail closed before replay when the reserved GPU placement differs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

from ..cluster import CommandError, require_any_command, run_json_command
from ..gpu_resources import NVIDIA_GPU_RESOURCE, gpu_count_per_replica
from ..contracts.models import ResolvedRunPlan


_DEVICE_PROBE = """
import csv, json, os, subprocess, torch
rows = csv.reader(subprocess.check_output([
    "nvidia-smi", "--query-gpu=uuid,pci.bus_id,mig.mode.current",
    "--format=csv,noheader,nounits",
], text=True).splitlines())
print(json.dumps({
    "visible_gpus": [dict(zip(("uuid", "pci_bus_id", "mig_mode"),
                             [value.strip() for value in row])) for row in rows],
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    "nvidia_visible_devices": os.environ.get("NVIDIA_VISIBLE_DEVICES", ""),
    "cuda_uuids": [str(torch.cuda.get_device_properties(i).uuid)
                   for i in range(torch.cuda.device_count())],
    "cpu_affinity": sorted(os.sched_getaffinity(0)),
}))
"""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CommandError(f"GPU replay preflight: {message}")


def _fixed_node(plan: ResolvedRunPlan) -> str:
    terms = (
        plan.deployment.runtime.affinity.get("nodeAffinity", {})
        .get("requiredDuringSchedulingIgnoredDuringExecution", {})
        .get("nodeSelectorTerms", [])
    )
    _require(len(terms) == 1, "requires one exact node-affinity term")
    fields = [
        field
        for field in terms[0].get("matchFields", [])
        if field.get("key") == "metadata.name" and field.get("operator") == "In"
    ]
    _require(
        len(fields) == 1 and len(fields[0].get("values", [])) == 1,
        "requires one exact metadata.name node affinity",
    )
    return str(fields[0]["values"][0])


def _uuid(value: str) -> str:
    return value.lower().removeprefix("gpu-")


def run_fixed_gpu_preflight(plan: ResolvedRunPlan, output_path: Path) -> dict[str, Any]:
    """Archive placement evidence or its failure before any warmup requests."""
    evidence: dict[str, Any] = {
        "passed": False,
        "checks": "fixed-physical-gpu-replay-v1",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        runtime = plan.deployment.runtime
        count = gpu_count_per_replica(runtime)
        model_devices = runtime.tensor_parallelism * runtime.pipeline_parallelism
        expected_uuids = runtime.env.get("CUDA_VISIBLE_DEVICES", "").split(",")
        _require(
            plan.deployment.platform == "llm-d" and runtime.replicas == 1,
            "requires one llm-d model replica",
        )
        _require(
            count > model_devices,
            "requires a whole-node reservation larger than TP x PP",
        )
        _require(
            len(expected_uuids) == model_devices
            and len(set(expected_uuids)) == model_devices,
            "CUDA_VISIBLE_DEVICES must name exactly one UUID per model GPU",
        )
        _require(
            all(
                re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", value) for value in expected_uuids
            ),
            "CUDA_VISIBLE_DEVICES must contain full physical GPU UUIDs",
        )
        _require(
            re.search(r"@sha256:[0-9a-f]{64}$", runtime.image) is not None,
            "requires a runtime image pinned to a digest",
        )
        node_name = _fixed_node(plan)
        digest = runtime.image.rsplit("@", 1)[1]
        evidence.update(
            expected_node=node_name,
            reserved_gpu_count=count,
            expected_cuda_uuids=expected_uuids,
            expected_image=runtime.image,
        )
        kubectl = require_any_command("oc", "kubectl")
        namespace = plan.deployment.namespace
        release = plan.deployment.release_name
        payload = run_json_command(
            [kubectl, "get", "pods", "-n", namespace, "-o", "json"]
        )
        candidates = []
        for pod in payload.get("items", []):
            labels = pod.get("metadata", {}).get("labels", {})
            if not (
                labels.get("benchflow.io/release") == release
                or labels.get("llm-d.ai/model") == release
            ):
                continue
            for container in pod.get("spec", {}).get("containers", []):
                if (
                    container.get("resources", {})
                    .get("limits", {})
                    .get(NVIDIA_GPU_RESOURCE)
                ):
                    candidates.append((pod, container))
        _require(
            len(candidates) == 1, "expected exactly one release-owned GPU container"
        )
        pod, container = candidates[0]
        pod_name = pod["metadata"]["name"]
        evidence.update(
            pod=pod_name,
            pod_uid=pod["metadata"].get("uid"),
            container=container["name"],
            actual_node=pod.get("spec", {}).get("nodeName"),
            actual_gpu_resources={
                kind: container.get("resources", {})
                .get(kind, {})
                .get(NVIDIA_GPU_RESOURCE)
                for kind in ("requests", "limits")
            },
        )
        _require(
            not pod["metadata"].get("deletionTimestamp"), "model pod is terminating"
        )
        _require(
            pod.get("spec", {}).get("nodeName") == node_name,
            "model pod is on another node",
        )
        _require(
            pod.get("status", {}).get("phase") == "Running", "model pod is not Running"
        )
        _require(
            any(
                c.get("type") == "Ready" and c.get("status") == "True"
                for c in pod.get("status", {}).get("conditions", [])
            ),
            "model pod is not Ready",
        )
        for kind in ("requests", "limits"):
            _require(
                str(
                    container.get("resources", {})
                    .get(kind, {})
                    .get(NVIDIA_GPU_RESOURCE)
                )
                == str(count),
                f"model pod {kind} does not reserve all {count} GPUs",
            )
        _require(
            container.get("image") == runtime.image,
            "model pod image differs from pinned image",
        )
        cuda_env = [
            e.get("value")
            for e in container.get("env", [])
            if e.get("name") == "CUDA_VISIBLE_DEVICES"
        ]
        _require(
            cuda_env == [",".join(expected_uuids)],
            "model pod CUDA UUID environment differs or is duplicated",
        )
        statuses = [
            s
            for s in pod.get("status", {}).get("containerStatuses", [])
            if s.get("name") == container["name"]
        ]
        _require(
            len(statuses) == 1 and statuses[0].get("ready") is True,
            "model container is not Ready",
        )
        status = statuses[0]
        evidence.update(
            image_id=status.get("imageID"), restart_count=status.get("restartCount")
        )
        _require(status.get("restartCount") == 0, "model container has restarted")
        _require(
            str(status.get("imageID", "")).endswith(digest),
            "observed runtime image digest differs",
        )
        node = run_json_command([kubectl, "get", "node", node_name, "-o", "json"])
        labels = node.get("metadata", {}).get("labels", {})
        evidence["node_gpu_resources"] = {
            kind: node.get("status", {}).get(kind, {}).get(NVIDIA_GPU_RESOURCE)
            for kind in ("capacity", "allocatable")
        }
        evidence["node_gpu_labels"] = {
            k: v for k, v in labels.items() if k.startswith("nvidia.com/")
        }
        for kind in ("capacity", "allocatable"):
            value = node.get("status", {}).get(kind, {}).get(NVIDIA_GPU_RESOURCE)
            _require(
                str(value) == str(count),
                f"node GPU {kind} differs from whole-node reservation",
            )
        _require(
            labels.get("nvidia.com/gpu.sharing-strategy", "none") == "none"
            and str(labels.get("nvidia.com/gpu.replicas", "1")) == "1"
            and "SHARED" not in labels.get("nvidia.com/gpu.product", ""),
            "GPU sharing is enabled",
        )
        probe = run_json_command(
            [
                kubectl,
                "exec",
                "-n",
                namespace,
                pod_name,
                "-c",
                container["name"],
                "--",
                "python",
                "-c",
                _DEVICE_PROBE,
            ]
        )
        evidence["device_probe"] = probe
        visible = probe.get("visible_gpus", [])
        _require(
            len(visible) == count and len({g.get("uuid") for g in visible}) == count,
            "visible physical GPU count differs from reservation",
        )
        _require(
            all(g.get("mig_mode") == "Disabled" for g in visible),
            "MIG is enabled or unavailable",
        )
        _require(
            probe.get("cuda_visible_devices") == ",".join(expected_uuids),
            "runtime CUDA environment differs",
        )
        _require(
            [_uuid(v) for v in probe.get("cuda_uuids", [])]
            == [_uuid(v) for v in expected_uuids],
            "actual CUDA device UUIDs differ from selected model GPUs",
        )
        _require(
            set(map(_uuid, expected_uuids)).issubset(
                {_uuid(g["uuid"]) for g in visible}
            ),
            "selected CUDA GPUs are not in the allocated visible set",
        )
        evidence["passed"] = True
        return evidence
    except Exception as exc:
        evidence["error"] = str(exc)
        if isinstance(exc, CommandError):
            raise
        raise CommandError(f"GPU replay preflight: {exc}") from exc
    finally:
        output_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
