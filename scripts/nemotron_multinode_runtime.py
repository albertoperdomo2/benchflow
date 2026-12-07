"""Study-scoped deployment adapter for the released BenchFlow control image.

Install with --install-pipeline in the management-cluster context. The normal
BenchFlow tasks still own deployment, benchmarking, collection, and cleanup.
This adapter is deliberately limited to the Nemotron offloading studies;
it is not general BenchFlow DRA support.
"""

from __future__ import annotations

from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys
import time

import yaml

STUDY = "nemotron-native-fs-multinode"
SUPPORTED_STUDIES = {STUDY, "nemotron-hbm-mooncake-multinode"}
PIPELINE = "benchflow-e2e-nemotron-multinode"
CONFIGMAP = "benchflow-nemotron-multinode-runtime"
ALLOWED_NODES = (
    "diadochos-hqxzk-gpu-h100-mt46x",
    "diadochos-hqxzk-gpu-h100-gjfjh",
)
PROTECTED_NODE = "diadochos-hqxzk-gpu-h100-lljhv"
CLAIM_TEMPLATE = "qwen3-tp8-gpus"


def exclude_protected_node(pod: dict) -> None:
    required = (
        pod.setdefault("affinity", {})
        .setdefault("nodeAffinity", {})
        .setdefault("requiredDuringSchedulingIgnoredDuringExecution", {})
    )
    terms = required.setdefault("nodeSelectorTerms", [{}])
    for term in terms:
        term.setdefault("matchExpressions", []).append(
            {
                "key": "kubernetes.io/hostname",
                "operator": "NotIn",
                "values": [PROTECTED_NODE],
            }
        )


def adapt_manifest(manifest: dict, selected_nodes: list[str]) -> dict:
    manifest = deepcopy(manifest)
    pod = manifest["spec"]["template"]
    required = pod["affinity"]["nodeAffinity"][
        "requiredDuringSchedulingIgnoredDuringExecution"
    ]
    for term in required["nodeSelectorTerms"]:
        for expression in term["matchExpressions"]:
            if (
                expression["key"] == "kubernetes.io/hostname"
                and expression["operator"] == "In"
            ):
                expression["values"] = selected_nodes
    main = next(c for c in pod["containers"] if c["name"] == "main")
    for scope in ("requests", "limits"):
        # Explicit zero prevents a serving preset reintroducing a legacy GPU
        # request. DRA reserves all eight devices through the claim instead.
        main["resources"].setdefault(scope, {})["nvidia.com/gpu"] = "0"
    main["resources"]["claims"] = [{"name": "gpus"}]
    pod["resourceClaims"] = [
        {"name": "gpus", "resourceClaimTemplateName": CLAIM_TEMPLATE}
    ]
    scheduler = manifest["spec"]["router"].setdefault("scheduler", {})
    template = scheduler.setdefault("template", {"containers": [{"name": "main"}]})
    exclude_protected_node(template)
    manifest["metadata"].setdefault("annotations", {}).update(
        {
            "benchflow.io/study-runtime": STUDY,
            "benchflow.io/selected-gpu-nodes": json.dumps(selected_nodes),
        }
    )
    return manifest


def wait_for_gpu_nodes(plan) -> list[str]:
    from benchflow.cluster import require_any_command, run_json_command

    kubectl = require_any_command("oc", "kubectl")
    needed = plan.deployment.runtime.replicas
    deadline = time.monotonic() + 6 * 3600
    while True:
        nodes = run_json_command([kubectl, "get", "nodes", "-o", "json"])
        claims = run_json_command(
            [kubectl, "get", "resourceclaims", "-A", "-o", "json"]
        )
        pods = run_json_command([kubectl, "get", "pods", "-A", "-o", "json"])
        occupied = {
            device["pool"]
            for claim in claims.get("items", [])
            for device in claim.get("status", {})
            .get("allocation", {})
            .get("devices", {})
            .get("results", [])
            if device.get("driver") == "gpu.nvidia.com"
        }
        for pod in pods.get("items", []):
            if pod.get("status", {}).get("phase") not in {"Running", "Pending"}:
                continue
            if any(
                int(c.get("resources", {}).get("limits", {}).get("nvidia.com/gpu", 0))
                for c in pod["spec"].get("containers", [])
            ):
                occupied.add(pod["spec"].get("nodeName", ""))
        ready = {
            node["metadata"]["name"]
            for node in nodes.get("items", [])
            if not node["spec"].get("unschedulable")
            and any(
                c["type"] == "Ready" and c["status"] == "True"
                for c in node.get("status", {}).get("conditions", [])
            )
        }
        available = [n for n in ALLOWED_NODES if n in ready and n not in occupied]
        if len(available) >= needed:
            return available[:needed]
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Timed out waiting for {needed} free permitted H100 nodes"
            )
        print(
            f"Waiting for {needed} permitted GPU nodes; free={available}; "
            f"occupied={sorted(set(ALLOWED_NODES) & occupied)}. No GPUs deployed yet.",
            flush=True,
        )
        time.sleep(30)


def install_runtime() -> None:
    rhoai = importlib.import_module("benchflow.deploy.rhoai")
    original_render = rhoai.render_rhoai_manifest

    def render(plan):
        if plan.mlflow.tags.get("study") not in SUPPORTED_STUDIES:
            raise RuntimeError("Nemotron study pipeline received an unrelated RunPlan")
        selected = wait_for_gpu_nodes(plan)
        return adapt_manifest(original_render(plan), selected)

    rhoai.render_rhoai_manifest = render

    remote = importlib.import_module("benchflow.remote_jobs")
    original_create = remote._create_manifest_idempotently

    def create(manifest_yaml, *, namespace, kind, name):
        if kind == "job":
            manifest = yaml.safe_load(manifest_yaml)
            pod = manifest["spec"]["template"]["spec"]
            exclude_protected_node(pod)
            manifest_yaml = yaml.safe_dump(manifest, sort_keys=False)
        return original_create(manifest_yaml, namespace=namespace, kind=kind, name=name)

    remote._create_manifest_idempotently = create


def install_pipeline() -> None:
    from benchflow.cluster import require_any_command, run_command, run_json_command

    kubectl = require_any_command("oc", "kubectl")
    namespace = "benchflow"
    configmap = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": CONFIGMAP, "namespace": namespace},
        "data": {"runtime.py": Path(__file__).read_text()},
    }
    pipeline = run_json_command(
        [kubectl, "get", "pipeline", "benchflow-e2e", "-n", namespace, "-o", "json"]
    )
    pipeline = {
        "apiVersion": pipeline["apiVersion"],
        "kind": "Pipeline",
        "metadata": {"name": PIPELINE, "namespace": namespace},
        "spec": pipeline["spec"],
    }
    for task in [*pipeline["spec"]["tasks"], *pipeline["spec"].get("finally", [])]:
        task_spec = run_json_command(
            [
                kubectl,
                "get",
                "task",
                task["taskRef"]["name"],
                "-n",
                namespace,
                "-o",
                "json",
            ]
        )["spec"]
        wrapped = False
        for step in task_spec["steps"]:
            if step.get("command") == ["bflow"]:
                step["command"] = ["python3", "/study/runtime.py"]
                step.setdefault("volumeMounts", []).append(
                    {"name": "study-runtime", "mountPath": "/study", "readOnly": True}
                )
                wrapped = True
        if wrapped:
            task_spec.setdefault("volumes", []).append(
                {"name": "study-runtime", "configMap": {"name": CONFIGMAP}}
            )
        task.pop("taskRef")
        task["taskSpec"] = task_spec
        if task["name"] == "deploy":
            task["timeout"] = "8h"
    for manifest in (configmap, pipeline):
        run_command(
            [kubectl, "apply", "-f", "-"],
            input_text=yaml.safe_dump(manifest, sort_keys=False),
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--install-pipeline"]:
        install_pipeline()
    else:
        install_runtime()
        from benchflow.cli import main

        raise SystemExit(main(sys.argv[1:]))
