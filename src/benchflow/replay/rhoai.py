"""Resolve the KServe presets used by BenchFlow's single-node RHOAI serving resource."""

from dataclasses import replace
import json
import re

from ..cluster import CommandError, require_any_command, run_json_command
from ..contracts import ValidationError
from ..contracts.replay import SHA256, fingerprint
from ..kube import target_plan
from ..platforms.rhoai_dra import (
    gpu_claim,
    claim_template_manifest,
    validate_claim_template,
)
from ..setup.rhoai import RHOAI_APPLICATIONS_NAMESPACE
from .images import image_fields

# BenchFlow renders one workload template and manages both its scheduler and its route.
# KServe combines those three presets before applying the service's own PodSpec.
_ROLES = ("template", "scheduler", "router-route")
_RESOURCE = "llminferenceserviceconfigs.serving.kserve.io"
_SYSTEM_CONFIG = "inferenceservice-config"
_SERVING_API = "serving.kserve.io/v1alpha1"


def _presets(namespace):
    try:
        payload = run_json_command(
            [
                require_any_command("oc", "kubectl"),
                "get",
                _RESOURCE,
                "-n",
                namespace,
                "-o",
                "json",
            ]
        )
    except CommandError as exc:
        raise ValidationError(
            f"Cannot read RHOAI LLMInferenceServiceConfig presets in {namespace}. Install the selected RHOAI version and grant the target runner list access before sealing or replay."
        ) from exc
    return {entry["metadata"]["name"]: entry for entry in payload["items"]}


def _select(inventory, role, version):
    suffix = "kserve-config-llm-" + role
    candidates = [
        name
        for name in inventory
        if name == suffix or re.fullmatch(r"v\d+-\d+-\d+-" + suffix, name)
    ]
    declared = re.search(r"(?<!\d)(\d+)\.(\d+)\.(\d+)", version)
    versioned = f"v{'-'.join(declared.groups())}-{suffix}" if declared else None
    if versioned in candidates:
        return versioned
    if candidates == [suffix] or (not declared and len(candidates) == 1):
        return candidates[0]
    raise ValidationError(
        f"Cannot select one installed RHOAI {role} preset for {version or 'the requested platform'}. "
        f"Candidates: {', '.join(sorted(candidates)) or 'none'}. Check the installed platform version and its LLMInferenceServiceConfig resources."
    )


def _config_identity(namespace, name, key=""):
    try:
        obj = run_json_command(
            [
                require_any_command("oc", "kubectl"),
                "get",
                "configmap",
                name,
                "-n",
                namespace,
                "-o",
                "json",
            ]
        )
    except CommandError as exc:
        raise ValidationError(
            f"Cannot read the installed RHOAI serving ConfigMap {namespace}/{name}"
        ) from exc
    content = {field: obj.get(field, {}) for field in ("data", "binaryData")}
    if key:
        content = {
            field: {key: values[key]}
            for field, values in content.items()
            if key in values
        }
        if not content:
            raise ValidationError(
                f"RHOAI scheduler ConfigMap {namespace}/{name} is missing the referenced key {key!r}"
            )
    return {
        "namespace": namespace,
        "name": name,
        "key": key,
        "sha256": fingerprint(content),
    }


def _snapshot(plan):
    namespace = plan.deployment.namespace
    try:
        api = run_json_command(
            [
                require_any_command("oc", "kubectl"),
                "get",
                "--raw",
                f"/apis/{_SERVING_API}",
            ]
        )
    except CommandError as exc:
        raise ValidationError(
            f"The target must serve {_SERVING_API} LLMInferenceService for this deployment profile. Install the selected RHOAI version first."
        ) from exc
    if "llminferenceservices" not in {
        resource.get("name") for resource in api.get("resources", [])
    }:
        raise ValidationError(
            f"The target does not serve the {_SERVING_API} LLMInferenceService rendered by this deployment profile"
        )
    # KServe uses a workload-namespace preset in preference to the system
    # namespace object of the same name.
    inventory = _presets(RHOAI_APPLICATIONS_NAMESPACE)
    if namespace != RHOAI_APPLICATIONS_NAMESPACE:
        inventory.update(_presets(namespace))
    names = [
        _select(inventory, role, plan.deployment.platform_version) for role in _ROLES
    ]
    presets = []
    containers = {}
    visited = set()
    scheduler_config = {}
    uses_global_config = False

    def observe(name, trail):
        nonlocal scheduler_config, uses_global_config
        if name in trail or name not in inventory:
            raise ValidationError(f"Unresolvable RHOAI preset dependency {name!r}")
        if name in visited:
            return
        obj = inventory[name]
        spec = obj.get("spec") or {}
        uses_global_config |= ".GlobalConfig" in json.dumps(spec)
        if (
            spec.get("worker")
            or spec.get("prefill")
            or (spec.get("router", {}).get("scheduler") or {})
            .get("tokenizer", {})
            .get("template")
        ):
            raise ValidationError(
                f"RHOAI preset {name} would introduce a separate worker, prefill or tokenizer workload that this serving profile does not seal"
            )
        for ref in spec.get("baseRefs", []):
            if not isinstance(ref, dict) or set(ref) != {"name"}:
                raise ValidationError(f"Unsupported RHOAI preset dependency in {name}")
            observe(ref["name"], (*trail, name))
        visited.add(name)
        annotations = {
            k: v
            for k, v in (obj["metadata"].get("annotations") or {}).items()
            if "kserve.io/" in k or "opendatahub.io/" in k
        }
        presets.append(
            {
                "name": name,
                "namespace": obj["metadata"]["namespace"],
                "sha256": fingerprint({"spec": spec, "annotations": annotations}),
            }
        )
        scheduler = (spec.get("router") or {}).get("scheduler") or {}
        if config := scheduler.get("config"):
            scheduler_config = config
        for scope, pod in (
            ("runtime", spec.get("template") or {}),
            ("scheduler", scheduler.get("template") or {}),
        ):
            for kind in ("containers", "initContainers"):
                for container in pod.get(kind, []):
                    if ref := container.get("image"):
                        if not isinstance(ref, str):
                            raise ValidationError(
                                f"RHOAI preset {name} has an unresolved image for {scope}/{container['name']}"
                            )
                        containers[f"{scope}/{kind}/{container['name']}"] = ref

    for name in names:
        observe(name, ())
    # Newer KServe installations ship the default EndpointPickerConfig as a
    # separate well-known preset. Older releases include it with the scheduler.
    epp = names[1] + "-eppconfig-default"
    if (
        epp in inventory
        and not scheduler_config
        and not plan.deployment.options.get("epp_config")
    ):
        observe(epp, ())
        names.append(epp)
    ref = scheduler_config.get("ref") or {}
    if ref and (
        not isinstance(ref, dict)
        or set(ref) - {"name", "key", "optional"}
        or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", str(ref.get("name", "")))
        or not isinstance(ref.get("key"), str)
        or not ref["key"]
    ):
        raise ValidationError(
            "The installed RHOAI scheduler requires a literal ConfigMap name and key"
        )
    claim = {}
    if gpu_claim(plan):
        manifest = claim_template_manifest(plan, require_any_command("oc", "kubectl"))
        claim["gpu_claim_template"] = {
            "manifest": manifest,
            "sha256": fingerprint(manifest),
        }
    return {
        **claim,
        "base_refs": names,
        "presets": presets,
        "containers": containers,
        "scheduler_config": _config_identity(namespace, ref["name"], ref["key"])
        if ref
        else {},
        "system_config": _config_identity(RHOAI_APPLICATIONS_NAMESPACE, _SYSTEM_CONFIG)
        if uses_global_config
        else {},
    }


def _scheduler_name(containers):
    for name in ("main", "epp"):
        if f"scheduler/containers/{name}" in containers:
            return name
    raise ValidationError(
        "The installed RHOAI scheduler preset has no supported main or epp container image"
    )


def prepare_rhoai(plan):
    """Seal the installed presets used by a BenchFlow LLMInferenceService."""
    if plan.deployment.mode == "isvc":
        from ..renderers.deployment import _rhoai_validate_isvc

        _rhoai_validate_isvc(plan)
        return plan, {}
    from ..renderers.deployment import render_rhoai_manifest
    from ..rhoai_mooncake import render_rhoai_mooncake_manifests

    with target_plan(plan) as scoped:
        state = _snapshot(scoped)
    containers = state["containers"]
    runtime = plan.deployment.runtime.image or containers.get("runtime/containers/main")
    if not runtime:
        raise ValidationError(
            "The installed RHOAI workload preset has no main container image. Set the profile's runtime.image."
        )
    scheduler = (
        plan.deployment.scheduler_image
        or containers[f"scheduler/containers/{_scheduler_name(containers)}"]
    )
    plan = replace(
        plan,
        deployment=replace(
            plan.deployment,
            runtime=replace(plan.deployment.runtime, image=runtime),
            scheduler_image=scheduler,
        ),
    )
    selected = dict(containers)
    selected["runtime/containers/main"] = runtime
    selected[f"scheduler/containers/{_scheduler_name(containers)}"] = scheduler
    for key, image in selected.items():
        if "{{" in image or "$(" in image:
            raise ValidationError(
                f"The RHOAI image for {key} is a template expression. Set an explicit runtime/scheduler image or use a preset with literal sidecar images before sealing."
            )
    explicit = [render_rhoai_manifest(plan), *render_rhoai_mooncake_manifests(plan)]
    state["images"] = sorted(
        set(selected.values()) | {obj[key] for obj, key in image_fields(explicit)}
    )
    return plan, state


def validate_rhoai(plan, state):
    if plan.deployment.mode == "isvc":
        if state:
            raise ValidationError(
                "A plain RHOAI InferenceService does not use LLMInferenceService presets"
            )
        return
    fields = {
        "base_refs",
        "presets",
        "containers",
        "images",
        "scheduler_config",
        "system_config",
    }
    if gpu_claim(plan):
        fields.add("gpu_claim_template")
    if not isinstance(state, dict) or set(state) != fields:
        raise ValidationError("Missing or invalid sealed RHOAI presets")
    if gpu_claim(plan):
        claim = state["gpu_claim_template"]
        if (
            not isinstance(claim, dict)
            or set(claim) != {"manifest", "sha256"}
            or fingerprint(claim["manifest"]) != claim["sha256"]
        ):
            raise ValidationError("Invalid sealed RHOAI GPU claim template digest")
        validate_claim_template(plan, claim["manifest"])
    if (
        not isinstance(state["base_refs"], list)
        or len(state["base_refs"]) not in {len(_ROLES), len(_ROLES) + 1}
        or not isinstance(state["presets"], list)
        or not isinstance(state["containers"], dict)
    ):
        raise ValidationError("Invalid sealed RHOAI preset inventory")
    for item in state["presets"]:
        if (
            not isinstance(item, dict)
            or set(item) != {"name", "namespace", "sha256"}
            or not SHA256.fullmatch(str(item["sha256"]))
            or item["namespace"]
            not in {plan.deployment.namespace, RHOAI_APPLICATIONS_NAMESPACE}
        ):
            raise ValidationError("Invalid sealed RHOAI preset identity")
    names = {item["name"] for item in state["presets"]}
    if any(not isinstance(ref, str) or ref not in names for ref in state["base_refs"]):
        raise ValidationError("A sealed RHOAI base reference is missing its template")
    for key, image in state["containers"].items():
        if (
            not re.fullmatch(
                r"(runtime|scheduler)/(containers|initContainers)/[a-z0-9][-a-z0-9]*",
                key,
            )
            or not isinstance(image, str)
            or not image
        ):
            raise ValidationError("Invalid sealed RHOAI container image")
    for field, namespace in [
        ("scheduler_config", plan.deployment.namespace),
        ("system_config", RHOAI_APPLICATIONS_NAMESPACE),
    ]:
        config = state[field]
        if not isinstance(config, dict) or (
            config
            and (
                set(config) != {"name", "namespace", "key", "sha256"}
                or config["namespace"] != namespace
                or not SHA256.fullmatch(str(config["sha256"]))
                or (
                    field == "system_config"
                    and (config["name"], config["key"]) != (_SYSTEM_CONFIG, "")
                )
            )
        ):
            raise ValidationError("Invalid sealed RHOAI ConfigMap identity")
    primary = {
        "runtime/containers/main",
        f"scheduler/containers/{_scheduler_name(state['containers'])}",
    }
    inherited = {
        image for key, image in state["containers"].items() if key not in primary
    }
    if (
        not isinstance(state["images"], list)
        or not inherited.issubset(state["images"])
        or any(image not in plan.replay.images for image in state["images"])
    ):
        raise ValidationError("An RHOAI preset image is missing from the replay lock")


def verify_rhoai(plan):
    state = plan.replay.platform
    if state:
        with target_plan(plan) as scoped:
            observed = _snapshot(scoped)
        if any(state[key] != value for key, value in observed.items()):
            raise ValidationError(
                "The installed RHOAI serving presets differ from this sealed RunPlan, including any GPU claim template. Restore the recorded templates on the target or seal a new plan."
            )


def apply_rhoai_defaults(plan, manifest):
    """Keep operator-provided args/probes while explicitly binding each image."""
    state = plan.replay.platform
    spec = manifest["spec"]
    spec["baseRefs"] = [{"name": name} for name in state["base_refs"]]
    scheduler = spec["router"].setdefault("scheduler", {}).setdefault("template", {})
    scheduler_name = _scheduler_name(state["containers"])
    for row in scheduler.get("containers", []):
        if row["name"] == "main":
            row["name"] = scheduler_name
    for key, reference in state["containers"].items():
        scope, kind, name = key.split("/")
        pod = spec["template"] if scope == "runtime" else scheduler
        group = pod.setdefault(kind, [])
        row = next((item for item in group if item["name"] == name), None)
        if row is None:
            row = {"name": name}
            group.append(row)
        if scope == "runtime" and kind == "containers" and name == "main":
            row["image"] = plan.deployment.runtime.image
        elif scope == "scheduler" and kind == "containers" and name == scheduler_name:
            row["image"] = plan.deployment.scheduler_image
        elif not row.get("image"):
            row["image"] = plan.replay.images[reference]
