"""Per-replica NVIDIA ResourceClaims and placement for RHOAI model and helper pods."""

from __future__ import annotations

from collections import defaultdict
import time

from ..cluster import CommandError, require_any_command, run_json_command
from ..contracts.models import ValidationError, node_names, resource_name
from ..gpu_resources import gpu_count_per_pod
from ..node_exclusive import gpu_workload_nodes
from ..placement import runtime_node_selector
from ..ui import detail

HOSTNAME = "kubernetes.io/hostname"
DRIVER = "gpu.nvidia.com"


def gpu_claim(plan):
    deployment = getattr(plan, "deployment", None)
    if getattr(deployment, "platform", None) == "rhoai":
        return deployment.options.get("gpu_claim")
    return None


def validate_gpu_claim(plan):
    claim = gpu_claim(plan)
    if claim is None:
        return
    deployment = plan.deployment
    if (
        deployment.mode == "isvc"
        or deployment.runtime.placement.mode != "topology-spread"
    ):
        raise ValidationError(
            "gpu_claim requires an RHOAI LLMInferenceService with topology-spread placement"
        )
    resource_name(claim.get("template", ""), "gpu_claim.template")
    nodes = node_names(claim.get("nodes", []), "gpu_claim.nodes")
    excluded = node_names(
        claim.get("exclude_helpers_from", []), "gpu_claim.exclude_helpers_from"
    )
    if len(nodes) < deployment.runtime.replicas or set(nodes) & set(excluded):
        raise ValidationError(
            "gpu_claim.nodes must include a distinct permitted host for each replica"
        )


def _limit_nodes(pod, operator, nodes):
    if not nodes:
        return
    affinity = pod.setdefault("affinity", {}).setdefault("nodeAffinity", {})
    required = affinity.setdefault("requiredDuringSchedulingIgnoredDuringExecution", {})
    # Add an AND constraint to every existing OR term, leaving matchFields intact.
    for term in required.setdefault("nodeSelectorTerms", [{}]):
        rule = {"key": HOSTNAME, "operator": operator, "values": list(nodes)}
        expressions = term.setdefault("matchExpressions", [])
        if rule not in expressions:
            expressions.append(rule)


def exclude_helper_nodes(pod, nodes):
    _limit_nodes(pod, "NotIn", nodes)


def apply_serving_affinity(pod, claim):
    _limit_nodes(pod, "In", claim.get("nodes", []))
    exclude_helper_nodes(pod, claim.get("exclude_helpers_from", []))


def helper_exclusions(plan):
    return (gpu_claim(plan) or {}).get(
        "exclude_helpers_from", getattr(plan, "excluded_helper_nodes", ())
    )


def apply_gpu_claim(plan, service):
    claim = gpu_claim(plan)
    if claim is None:
        return
    spec = service["spec"]
    pod = spec["template"]
    apply_serving_affinity(pod, claim)
    main = next(
        container for container in pod["containers"] if container["name"] == "main"
    )
    resources = main.setdefault("resources", {})
    # KServe may supply a legacy GPU request via its serving preset. Explicit
    # zeros override it while the ResourceClaim requests the physical devices.
    for scope in ("requests", "limits"):
        resources.setdefault(scope, {})["nvidia.com/gpu"] = "0"
    resources["claims"] = [{"name": "gpus"}]
    pod["resourceClaims"] = [
        {"name": "gpus", "resourceClaimTemplateName": claim["template"]}
    ]
    # Isolate native scratch from concurrent or retained runs sharing the hostPath.
    scratch = {
        mount.name for mount in plan.deployment.runtime.host_paths if mount.cleanup
    }
    for mount in main.get("volumeMounts", []):
        if mount["name"] in scratch:
            mount["subPath"] = plan.deployment.release_name
    scheduler = spec["router"].setdefault("scheduler", {})
    helper = scheduler.setdefault("template", {"containers": [{"name": "main"}]})
    exclude_helper_nodes(helper, helper_exclusions(plan))


def validate_selected_nodes(plan, nodes):
    claim = gpu_claim(plan)
    node_names(nodes, "recorded GPU placement")
    if len(nodes) != plan.deployment.runtime.replicas or not set(nodes) <= set(
        claim["nodes"]
    ):
        raise ValidationError(
            "Recorded GPU placement is outside the profile's allowed nodes"
        )


def bind_gpu_nodes(docs, plan, nodes):
    """Narrow the reviewed candidates after admission without changing the saved plan."""
    validate_selected_nodes(plan, nodes)
    service = next(
        (
            doc
            for doc in docs
            if doc.get("kind") == "LLMInferenceService"
            and doc.get("metadata", {}).get("name") == plan.deployment.release_name
        ),
        None,
    )
    if service is None:
        raise ValidationError(
            "The reviewed manifests contain no model service for the recorded GPU placement"
        )
    pod = service["spec"]["template"]
    _limit_nodes(pod, "In", nodes)
    service["metadata"].setdefault("annotations", {})[
        "benchflow.io/selected-gpu-nodes"
    ] = ",".join(nodes)


def claim_template_manifest(plan, kubectl):
    claim = gpu_claim(plan)
    obj = run_json_command(
        [
            kubectl,
            "get",
            "resourceclaimtemplate.resource.k8s.io",
            claim["template"],
            "-n",
            plan.deployment.namespace,
            "-o",
            "json",
        ]
    )
    manifest = {
        "apiVersion": obj["apiVersion"],
        "kind": "ResourceClaimTemplate",
        "metadata": {"name": claim["template"], "namespace": plan.deployment.namespace},
        "spec": obj.get("spec", {}),
    }
    validate_claim_template(plan, manifest)
    return manifest


def validate_claim_template(plan, manifest):
    claim = gpu_claim(plan)
    if (
        not isinstance(manifest, dict)
        or set(manifest) != {"apiVersion", "kind", "metadata", "spec"}
        or manifest["kind"] != "ResourceClaimTemplate"
        or manifest["apiVersion"]
        not in {
            "resource.k8s.io/v1",
            "resource.k8s.io/v1beta2",
            "resource.k8s.io/v1beta1",
        }
        or manifest["metadata"]
        != {"name": claim["template"], "namespace": plan.deployment.namespace}
        or not isinstance(manifest["spec"], dict)
    ):
        raise ValidationError("Invalid sealed RHOAI ResourceClaimTemplate manifest")
    spec = manifest["spec"]
    claim_spec = spec.get("spec")
    devices = claim_spec.get("devices") if isinstance(claim_spec, dict) else None
    requests = devices.get("requests") if isinstance(devices, dict) else None
    request = {}
    if (
        isinstance(requests, list)
        and len(requests) == 1
        and isinstance(requests[0], dict)
    ):
        request = requests[0].get("exactly", requests[0])
    count = gpu_count_per_pod(plan.deployment)
    if (
        not isinstance(request, dict)
        or request.get("deviceClassName") != DRIVER
        or request.get("allocationMode", "ExactCount") != "ExactCount"
        or type(request.get("count", 1)) is not int
        or request.get("count", 1) != count
    ):
        raise ValidationError(
            f"ResourceClaimTemplate {claim['template']!r} must request exactly {count} {DRIVER} devices per replica"
        )


def wait_for_gpu_nodes(plan, *, timeout=6 * 3600):
    """Wait on the selected target without changing other users' Pods or claims."""
    kubectl = require_any_command("oc", "kubectl")
    claim_template_manifest(plan, kubectl)
    allowed = gpu_claim(plan)["nodes"]
    needed = plan.deployment.runtime.replicas
    count = gpu_count_per_pod(plan.deployment)
    selector = runtime_node_selector(plan)
    deadline = time.monotonic() + timeout
    while True:
        nodes = run_json_command([kubectl, "get", "nodes", "-o", "json"])["items"]
        ready = {
            node["metadata"]["name"]
            for node in nodes
            if not node.get("spec", {}).get("unschedulable")
            and any(
                c.get("type") == "Ready" and c.get("status") == "True"
                for c in node.get("status", {}).get("conditions", [])
            )
            and all(
                node["metadata"].get("labels", {}).get(key) == value
                for key, value in selector.items()
            )
        }
        slices = run_json_command(
            [kubectl, "get", "resourceslices.resource.k8s.io", "-o", "json"]
        )["items"]
        device_nodes = {}
        pool_nodes = defaultdict(set)
        devices = defaultdict(set)
        for item in slices:
            spec = item["spec"]
            node = spec.get("nodeName")
            if spec.get("driver") != DRIVER or node not in allowed:
                continue
            pool = spec["pool"]["name"]
            pool_nodes[pool].add(node)
            for device in spec.get("devices", []):
                key = (pool, device["name"])
                device_nodes[key] = node
                devices[node].add(key)
        claims = run_json_command(
            [kubectl, "get", "resourceclaims.resource.k8s.io", "-A", "-o", "json"]
        )["items"]
        occupied = gpu_workload_nodes(kubectl, include_claims=False)
        for item in claims:
            allocation = item.get("status", {}).get("allocation") or {}
            for choice in allocation.get("devices", {}).get("results", []):
                if choice.get("driver") == DRIVER:
                    node = device_nodes.get((choice["pool"], choice.get("device")))
                    occupied.update(
                        [node] if node else pool_nodes.get(choice["pool"], ())
                    )
        available = [
            node
            for node in allowed
            if node in ready and node not in occupied and len(devices[node]) >= count
        ]
        if len(available) >= needed:
            return available[:needed]
        if time.monotonic() >= deadline:
            raise CommandError(
                f"Timed out waiting for {needed} free permitted NVIDIA GPU nodes for {plan.deployment.release_name}"
            )
        detail(
            f"Waiting for {needed} permitted GPU nodes. Currently available: {', '.join(available) or 'none'}"
        )
        time.sleep(30)
