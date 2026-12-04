"""Durable deployment and platform operations on the control and target clusters."""

from __future__ import annotations

import hashlib
import json
import time
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import yaml

from . import kueue
from .cluster import CommandError, require_any_command, run_command
from .contracts import ExecutionContext, ResolvedRunPlan, ValidationError
from .contracts.deployment import DeploymentRef
from .kube import target_plan
from .loaders import load_run_plan_data
from .contracts.models import sanitize_name
from .node_exclusive import (
    NODE_EXCLUSIVE_NODE_LABEL,
    NODE_EXCLUSIVE_RELEASE_LABEL,
    _affinity_plan,
    lease_owner,
    release_nodes,
    reserve_nodes,
)
from .plans import scope_execution_release
from .platform_state import platform_prepare_lock, setup_key_for_plan
from .platforms import platform_for
from .toolbox.platform import cleanup_lmcache, setup_platform, teardown_platform

OWNER = "benchflow.io/deployment-owner"
OPERATION = "benchflow.io/platform-operation"
ROLE = "benchflow.io/owner-kind"
ACTION = "benchflow.io/action"
OBJECT = "benchflow.io/owner-uid"
OWNER_FINALIZER = "benchflow.io/cleanup-deployment"


def _dump(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(data) -> str:
    return hashlib.sha256(_dump(data).encode()).hexdigest()


def _api(*args, document=None, check=True):
    return run_command(
        [require_any_command("oc", "kubectl"), *args],
        input_text=_dump(document) if document is not None else None,
        capture_output=True,
        check=check,
    )


def _get(kind, name, namespace=""):
    result = _api(
        "get",
        kind,
        name,
        *(["-n", namespace] if namespace else []),
        "--ignore-not-found",
        "-o",
        "json",
    )
    return json.loads(result.stdout) if result.stdout.strip() else None


def _create_or_get(doc):
    result = _api("create", "-f", "-", "-o", "json", document=doc, check=False)
    if result.returncode == 0:
        return json.loads(result.stdout)
    if (
        "alreadyexists" not in result.stderr.lower()
        and "already exists" not in result.stderr.lower()
    ):
        raise CommandError(result.stderr or result.stdout)
    metadata = doc["metadata"]
    existing = _get(doc["kind"], metadata["name"], metadata.get("namespace", ""))
    if existing is None:
        raise CommandError(
            f"{doc['kind']} {metadata['name']} disappeared during creation. Retry the operation."
        )
    return existing


def _owner_name(release):
    # A ConfigMap supports DNS subdomain names up to 253 characters.
    return f"bflow-deploy-{release}"


def _ref(owner):
    ref = DeploymentRef(**json.loads(owner["data"]["deployment-ref.json"]))
    if _digest(json.loads(owner["data"]["run-plan.json"])) != ref.plan_digest:
        raise ValidationError(f"Deployment {ref.release} owner RunPlan digest mismatch")
    return ref


def _write_ref(path, ref, *, new=False):
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        json.dump(ref.to_dict(), handle, indent=2)
        handle.write("\n")
    temporary = Path(handle.name)
    try:
        if new:
            path.hardlink_to(
                temporary
            )  # Atomic create without replacing another operator's scope.
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _save(owner, ref, path=None):
    owner["data"]["deployment-ref.json"] = _dump(ref.to_dict())
    # resourceVersion from get/create protects simultaneous apply, delete and handoff.
    updated = json.loads(
        _api("replace", "-f", "-", "-o", "json", document=owner).stdout
    )
    owner.update(updated)
    _write_ref(path, ref)


def _registered(plan):
    if plan.target_cluster.kubeconfig and not (
        plan.target_cluster.kubeconfig_secret or plan.target_cluster.name
    ):
        # A direct target has no registration on this management cluster.
        return False
    name = kueue.cluster_name_from_plan(plan)
    result = _api(
        "get", "clusterqueue", name, "--ignore-not-found", "-o", "name", check=False
    )
    if result.returncode:
        if (
            "doesn't have a resource type" in result.stderr
            or "no matches for kind" in result.stderr
        ):
            return False
        raise CommandError(result.stderr or result.stdout)
    if result.stdout.strip():
        kueue.ensure_queue_registration(plan.execution.namespace, name)
        return True
    return False


def _standalone_workload(plan, owner, name, action):
    ns = plan.execution.namespace
    count = (
        kueue.requested_gpus(replace(plan, stages=replace(plan.stages, deploy=True)))
        if action == "deploy"
        else 0
    )
    labels = {
        "benchflow.io/coordination-namespace": plan.target_cluster.coordination_namespace,
        ACTION: action,
        OWNER if action == "deploy" else OPERATION: owner["metadata"]["name"],
    }
    if plan.target_cluster.kubeconfig_secret:
        labels[kueue.TARGET_KUBECONFIG_SECRET_LABEL] = (
            plan.target_cluster.kubeconfig_secret
        )
    if (
        action == "deploy"
        and plan.deployment.runtime.placement.mode == "node-exclusive"
    ):
        labels[NODE_EXCLUSIVE_RELEASE_LABEL] = lease_owner(plan)
    doc = kueue._workload_json(
        namespace=ns,
        cluster_name=kueue.cluster_name_from_plan(plan),
        execution_prefix=name,
        execution_name="",
        submission_configmap_name="",
        requested_gpu_count=count,
        priority=plan.execution.priority,
        execution_labels=labels,
        execution_annotations={kueue.SETUP_KEY_ANNOTATION: setup_key_for_plan(plan)},
    )
    doc["metadata"].update(name=name, ownerReferences=[_owner_reference(owner)])
    doc["metadata"].setdefault("finalizers", []).append(kueue.OWNER_WORKLOAD_FINALIZER)
    obj = _create_or_get(doc)
    if _owner_reference(owner) not in obj["metadata"].get("ownerReferences", []):
        raise ValidationError(f"Reservation {name} has a different owner")


def _owner_reference(owner):
    meta = owner["metadata"]
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "name": meta["name"],
        "uid": meta["uid"],
    }


def _enroll_workload(owner, ref, *, transfer=False):
    if not ref.reservation:
        return
    workload = _get("workload", ref.reservation, ref.namespace)
    if not workload:
        raise ValidationError(
            f"Reservation {ref.reservation} disappeared before ownership was recorded"
        )
    labels = workload["metadata"].get("labels", {})
    if labels.get(OWNER, owner["metadata"]["name"]) != owner["metadata"]["name"]:
        raise ValidationError(
            f"Reservation {ref.reservation} already belongs to a different deployment"
        )
    finalizers = list(workload["metadata"].get("finalizers", []))
    if kueue.OWNER_WORKLOAD_FINALIZER not in finalizers:
        finalizers.append(kueue.OWNER_WORKLOAD_FINALIZER)
    metadata = {
        "labels": {OWNER: owner["metadata"]["name"]},
        "finalizers": finalizers,
        "resourceVersion": workload["metadata"]["resourceVersion"],
    }
    if transfer:
        metadata["ownerReferences"] = [_owner_reference(owner)]
    _api(
        "patch",
        "workload",
        ref.reservation,
        "-n",
        ref.namespace,
        "--type=merge",
        "-p",
        _dump({"metadata": metadata}),
    )


def _lookup(reference, namespace):
    path = Path(reference)
    if path.is_file():
        snapshot = DeploymentRef(**json.loads(path.read_text()))
        namespace, release = snapshot.namespace, snapshot.release
    else:
        snapshot = None
        release = str(reference)
    if namespace is None:
        matches = [
            item for item in list_deployments(None) if item["release"] == release
        ]
        if len(matches) != 1:
            raise ValidationError(
                f"Expected one deployment named {release!r}, found {len(matches)}. Specify its execution namespace."
            )
        namespace = matches[0]["namespace"]
    owner = _get("configmap", _owner_name(release), namespace)
    if not owner:
        raise ValidationError(f"Deployment {release!r} has no owner in {namespace!r}")
    actual = _ref(owner)
    if snapshot and (
        actual.scope != snapshot.scope or actual.plan_digest != snapshot.plan_digest
    ):
        raise ValidationError(
            f"Deployment {release} reference and owner RunPlan digest disagree"
        )
    return owner, actual


def plan_for_reference(ref: Path | str, *, namespace="benchflow") -> ResolvedRunPlan:
    owner, state = _lookup(ref, namespace)
    plan = load_run_plan_data(json.loads(owner["data"]["run-plan.json"]))
    return _placement_plan(plan, state)


def confirm_ready(reference, namespace=None):
    owner, ref = _lookup(reference, namespace)
    if ref.phase == "Applied":
        ref.phase = "Serving"
        _save(owner, ref, Path(reference) if Path(reference).is_file() else None)


def _placement_plan(plan, ref):
    nodes = [lease["node"] for lease in ref.node_leases]
    return _affinity_plan(plan, nodes) if nodes else plan


def _leases(plan):
    if plan.deployment.runtime.placement.mode != "node-exclusive":
        return []
    ns = plan.target_cluster.coordination_namespace
    result = _api(
        "get",
        "lease",
        "-n",
        ns,
        "-l",
        f"{NODE_EXCLUSIVE_RELEASE_LABEL}={lease_owner(plan)}",
        "-o",
        "json",
    )
    return [
        {
            "name": obj["metadata"]["name"],
            "namespace": ns,
            "node": obj["metadata"]["labels"][NODE_EXCLUSIVE_NODE_LABEL],
        }
        for obj in json.loads(result.stdout)["items"]
    ]


def reserve_owner_nodes(namespace, workload):
    labels = workload["metadata"]["labels"]
    if OPERATION in labels:
        return None
    owner = _get("configmap", labels[OWNER], namespace)
    if not owner:
        raise CommandError("Deployment reservation owner disappeared")
    ref = _ref(owner)
    plan = load_run_plan_data(json.loads(owner["data"]["run-plan.json"]))
    if plan.deployment.runtime.placement.mode != "node-exclusive":
        return None
    with target_plan(plan, as_runner=True) as scoped:
        if reserve_nodes(scoped) is None:
            return False
        ref.node_leases = _leases(scoped)
    _save(owner, ref)
    return True


def _scoped_request(plan, record: Path, execution_name="", preview=None):
    original_digest = _digest(plan.to_dict())
    if not record.exists():
        if preview is not None and preview.is_file():
            ref = DeploymentRef(**json.loads(preview.read_text()))
            ref.manifest_digest = (
                ""  # A preview can contain placement awaiting admission.
            )
        else:
            scope = execution_name or uuid4().hex
            scoped = (
                plan
                if execution_name
                else scope_execution_release(plan, execution_name=scope)
            )
            ref = DeploymentRef(
                scoped.deployment.release_name,
                scoped.execution.namespace,
                scoped.target_cluster.coordination_namespace,
                scoped.deployment.namespace,
                scoped.deployment.platform,
                kueue.cluster_name_from_plan(scoped),
                setup_key_for_plan(scoped),
                _digest(scoped.to_dict()),
                original_digest,
                scope,
                execution=execution_name,
            )
        try:
            _write_ref(record, ref, new=True)
        except FileExistsError:
            pass
    ref = DeploymentRef(**json.loads(record.read_text()))
    if ref.input_digest != original_digest or ref.execution != execution_name:
        raise ValidationError(
            f"The deployment reference at {record} belongs to another request"
        )
    scoped = (
        plan
        if execution_name
        else scope_execution_release(plan, execution_name=ref.scope)
    )
    if (
        ref.plan_digest != _digest(scoped.to_dict())
        or ref.release != scoped.deployment.release_name
    ):
        raise ValidationError(
            f"The deployment reference at {record} does not match the resolved RunPlan"
        )
    return scoped, ref


_PLACEMENT_PLACEHOLDER = "benchflow-awaiting-node-reservation"


def _bind_placement(value, nodes):
    if isinstance(value, list):
        return sum(_bind_placement(child, nodes) for child in value)
    if isinstance(value, dict):
        if (
            value.get("key") == "kubernetes.io/hostname"
            and value.get("operator") == "In"
            and value.get("values") == [_PLACEMENT_PLACEHOLDER]
        ):
            value["values"] = list(nodes)
            return 1
        return sum(_bind_placement(child, nodes) for child in value.values())
    return 0


def _read_manifests(path, digest):
    docs = list(yaml.safe_load_all(path.read_text()))
    if _digest(docs) != digest:
        raise ValidationError(f"Rendered manifest digest mismatch at {path}")
    return docs


def render_deployment(plan, bundle: Path) -> Path:
    """Save scoped, reviewable manifests without reserving or changing the target."""
    if (bundle / "deployment-ref.json").exists():
        raise ValidationError(
            "This bundle already has a deployment reference. Render a new preview in a fresh bundle."
        )
    output = bundle / "rendered-manifests"
    preview = output / "preview.json"
    manifest = output / "preview.yaml"
    scoped, ref = _scoped_request(plan, preview)
    if ref.manifest_digest:
        _read_manifests(manifest, ref.manifest_digest)
        return manifest
    if scoped.deployment.runtime.placement.mode == "node-exclusive":
        scoped = _affinity_plan(scoped, [_PLACEMENT_PLACEHOLDER])
    platform = platform_for(scoped)
    if platform.render_needs_target(scoped):
        with target_plan(scoped) as target:
            docs = platform.render(target, output)
    else:
        docs = platform.render(scoped, output)
    (output / "deployment.yaml").replace(manifest)
    ref.manifest_digest = _digest(docs)
    _write_ref(preview, ref)
    return manifest


def _deployment_lock(plan, owner):
    return platform_prepare_lock(
        require_any_command("oc", "kubectl"),
        plan.target_cluster.coordination_namespace,
        holder_identity=owner["metadata"]["name"],
        lease_name=f"bflow-owner-{owner['metadata']['uid']}",
    )


def apply_deployment(plan, *, reference: Path, execution_name=""):
    output = reference.parent / "rendered-manifests"
    preview = output / "preview.json"
    plan, ref = _scoped_request(plan, reference, execution_name, preview)
    if ref.phase in {"Deleted", "Deleting"}:
        raise ValidationError(
            f"Deployment {ref.release} was deleted or is being deleted"
        )
    reviewed = None
    if preview.is_file():
        record = DeploymentRef(**json.loads(preview.read_text()))
        if (
            ref.scope != record.scope
            or ref.plan_digest != record.plan_digest
            or not record.manifest_digest
        ):
            raise ValidationError(
                "The preview is unfinished or belongs to a different deployment"
            )
        reviewed = _read_manifests(output / "preview.yaml", record.manifest_digest)
    doc = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": _owner_name(ref.release),
            "namespace": ref.namespace,
            "finalizers": [OWNER_FINALIZER],
            "labels": {ROLE: "deployment", "benchflow.io/release": ref.release},
        },
        "data": {
            "run-plan.json": _dump(plan.to_dict()),
            "deployment-ref.json": _dump(ref.to_dict()),
        },
    }
    owner = _create_or_get(doc)
    state = _ref(owner)
    if state.scope != ref.scope or state.plan_digest != ref.plan_digest:
        raise ValidationError(
            f"Deployment release {ref.release} already has another owner"
        )
    ref = state
    if ref.phase in {"Applied", "Serving", "Retained"}:
        _write_ref(reference, ref)
        return ref
    if ref.phase in {"Deleting", "Deleted"}:
        raise ValidationError(f"Deployment {ref.release} is being deleted")
    if _registered(plan):
        if execution_name:
            workload = kueue.reservation_workload_by_execution_name(
                ref.namespace, execution_name
            )
            if workload is None or not kueue._workload_is_admitted(workload):
                raise ValidationError(
                    f"Execution {execution_name} has no admitted reservation"
                )
            ref.reservation = workload["metadata"]["name"]
        else:
            ref.reservation = sanitize_name(ref.release + "-hold", max_length=63)
        _save(owner, ref, reference)
        if execution_name:
            _enroll_workload(owner, ref)
        else:
            _standalone_workload(plan, owner, ref.reservation, "deploy")
            kueue.wait_for_reservation(
                namespace=ref.namespace, workload_name=ref.reservation
            )
            owner, ref = _lookup(reference, ref.namespace)
    control = copy_context()
    with target_plan(plan) as scoped, _deployment_lock(scoped, owner):
        if scoped.deployment.runtime.placement.mode == "node-exclusive":
            if not ref.reservation and reserve_nodes(scoped) is None:
                raise CommandError(
                    f"No free whole nodes for deployment {ref.release}. Retry this deployment."
                )
            ref.node_leases = _leases(scoped)
            if not ref.node_leases:
                raise CommandError(
                    f"The reservation for {ref.release} has no confirmed node leases"
                )
        ref.phase = "Applying"
        control.run(_save, owner, ref, reference)
        from .platform_state import load_cluster_platform_state

        installed = load_cluster_platform_state(
            require_any_command("oc", "kubectl"), ref.coordination_namespace
        )
        if installed.get("installed_key") != ref.setup_key:
            setup_platform(scoped, context=ExecutionContext(execution_name=ref.scope))
        platform = platform_for(scoped)
        platform.prepare_apply(scoped)
        manifest_path = output / "deployment.yaml"
        if ref.manifest_digest and manifest_path.is_file():
            docs = _read_manifests(manifest_path, ref.manifest_digest)
        elif reviewed is not None:
            docs = reviewed
            if ref.node_leases and not _bind_placement(
                docs, [lease["node"] for lease in ref.node_leases]
            ):
                raise ValidationError(
                    "The reviewed manifests contain no affinity for the reserved nodes"
                )
            manifest_path.write_text(yaml.safe_dump_all(docs, sort_keys=False))
        else:
            docs = platform.render(_placement_plan(scoped, ref), output)
        digest = _digest(docs)
        if ref.manifest_digest and ref.manifest_digest != digest:
            raise ValidationError(
                "Rendered manifest digest differs from the deployment owner"
            )
        ref.manifest_digest = digest
        intents = [
            {
                "kind": doc["kind"],
                "name": doc["metadata"]["name"],
                "namespace": doc["metadata"].get("namespace", ""),
                "apiVersion": doc["apiVersion"],
            }
            for doc in docs
        ]
        if (
            ref.resources
            and [
                {k: v for k, v in entry.items() if k != "uid"}
                for entry in ref.resources
            ]
            != intents
        ):
            raise ValidationError(
                "The rendered resources differ from the deployment reference. Delete this deployment before retrying."
            )
        if not ref.resources:
            ref.resources = intents
        control.run(_save, owner, ref, reference)
        for doc, entry in zip(docs, ref.resources, strict=True):
            token = owner["metadata"]["uid"]
            doc["metadata"].setdefault("labels", {})[OBJECT] = token
            # create, then adopt only our own exact object after a lost response.
            resource = _create_or_get(doc)
            meta = resource["metadata"]
            if (
                meta.get("labels", {}).get(OBJECT) != token
                or entry.get("uid", meta["uid"]) != meta["uid"]
            ):
                raise ValidationError(
                    f"{doc['kind']} {meta['name']} belongs to another deployment"
                )
            entry["uid"] = meta["uid"]
            control.run(_save, owner, ref, reference)
    ref.phase = "Applied"
    _save(owner, ref, reference)
    return ref


def _delete_owned(owner, ref, path=None, *, as_runner=False):
    plan = load_run_plan_data(json.loads(owner["data"]["run-plan.json"]))
    ref.phase = "Deleting"
    _save(owner, ref, path)
    with (
        target_plan(plan, as_runner=as_runner) as scoped,
        _deployment_lock(scoped, owner),
    ):
        owned = []
        for entry in ref.resources:
            obj = _get(entry["kind"], entry["name"], entry["namespace"])
            if not obj:
                continue
            meta = obj["metadata"]
            if (
                meta.get("labels", {}).get(OBJECT) == owner["metadata"]["uid"]
                and entry.get("uid", meta["uid"]) == meta["uid"]
            ):
                owned.append(entry)
        if any(
            e["kind"]
            in {"InferenceService", "LLMInferenceService", "StatefulSet", "Deployment"}
            for e in owned
        ):
            platform_for(scoped).prepare_delete(scoped)
        for entry in reversed(owned):
            ns = entry["namespace"]
            # The UID label excludes existing claims and objects recreated by another operator.
            _api(
                "delete",
                entry["kind"],
                *(["-n", ns] if ns else []),
                "-l",
                f"{OBJECT}={owner['metadata']['uid']}",
                "--field-selector",
                f"metadata.name={entry['name']}",
                "--ignore-not-found",
                "--wait=true",
                "--timeout=10m",
            )
        # LMCache is keyed by this release. A failed cleanup holds its quota until retry.
        cleanup_lmcache(scoped)
        release_nodes(scoped)
    # This lease name contains the immutable owner UID. Any overlapping
    # retry after the owner is deleted fails its resourceVersion check.
    with target_plan(plan, as_runner=as_runner) as scoped:
        _api(
            "delete",
            "lease",
            f"bflow-owner-{owner['metadata']['uid']}",
            "-n",
            scoped.target_cluster.coordination_namespace,
            "--ignore-not-found",
        )
    if ref.reservation:
        _api(
            "delete",
            "workload",
            ref.reservation,
            "-n",
            ref.namespace,
            "--ignore-not-found",
            "--wait=false",
        )
    ref.phase = "Deleted"
    owner["metadata"]["finalizers"] = [
        f for f in owner["metadata"].get("finalizers", []) if f != OWNER_FINALIZER
    ]
    _save(owner, ref, path)
    _api(
        "delete",
        "configmap",
        owner["metadata"]["name"],
        "-n",
        ref.namespace,
        "--ignore-not-found",
    )


def delete_deployment(ref, *, namespace="benchflow"):
    path = Path(ref)
    if path.is_file() and json.loads(path.read_text()).get("phase") == "Deleted":
        return
    owner, state = _lookup(ref, namespace)
    _delete_owned(owner, state, path if path.is_file() else None)


def finalize_deployment(plan, *, reference: Path, execution_name: str):
    if not plan.stages.deploy:
        return
    if not reference.is_file():
        owner = _get(
            "configmap",
            _owner_name(plan.deployment.release_name),
            plan.execution.namespace,
        )
        if not owner:
            return  # Apply never created an owner and therefore never changed the target.
        _write_ref(reference, _ref(owner))
    if json.loads(reference.read_text()).get("phase") == "Deleted":
        return
    owner, ref = _lookup(reference, plan.execution.namespace)
    if ref.execution != execution_name:
        raise ValidationError(f"Deployment {ref.release} belongs to another execution")
    if plan.stages.cleanup or not ref.resources:
        _delete_owned(owner, ref, reference)
    else:
        _enroll_workload(owner, ref, transfer=True)
        ref.phase = "Retained"
        _save(owner, ref, reference)


def list_deployments(namespace):
    if namespace is None:
        from .kube.namespaces import (
            config_data,
            current_namespace,
            CONFIG_NAME,
            NAMESPACES_NAME,
        )

        current = current_namespace()
        config = config_data(current, CONFIG_NAME) or {}
        control = config.get("control-namespace", current)
        registered = config_data(control, NAMESPACES_NAME) or {}
        return [
            item
            for ns in sorted(set(registered) | {current})
            for item in list_deployments(ns)
        ]
    payload = _api(
        "get", "configmaps", "-n", namespace, "-l", f"{ROLE}=deployment", "-o", "json"
    )
    return [_ref(owner).to_dict() for owner in json.loads(payload.stdout)["items"]]


def platform_status(plan):
    from .platform_state import load_cluster_platform_state

    with target_plan(plan) as scoped:
        return load_cluster_platform_state(
            require_any_command("oc", "kubectl"),
            scoped.target_cluster.coordination_namespace,
        )


def _act_on_platform(action, plan, holder, *, as_runner=False):
    with target_plan(plan, as_runner=as_runner) as scoped:
        context = ExecutionContext(execution_name=holder)
        if action == "setup":
            return setup_platform(scoped, context=context)
        teardown_platform(scoped, {}, context=context)
        return {}


def _set_operation_phase(owner, phase, message=""):
    data = owner["data"]
    data.update(phase=phase, message=message)
    owner.update(
        json.loads(_api("replace", "-f", "-", "-o", "json", document=owner).stdout)
    )


def _finish_platform_operation(owner):
    ns = owner["metadata"]["namespace"]
    name = owner["metadata"]["name"]
    plan = load_run_plan_data(json.loads(owner["data"]["run-plan.json"]))
    _set_operation_phase(owner, "Running")
    try:
        _act_on_platform(
            owner["data"]["action"],
            plan,
            f"{name}-{uuid4().hex[:8]}",
            as_runner=bool(owner["data"]["reservation"]),
        )
    except Exception as exc:
        _set_operation_phase(owner, "Retrying", str(exc))
        raise
    _set_operation_phase(owner, "Completed")
    if owner["data"]["reservation"]:
        _api(
            "delete",
            "workload",
            owner["data"]["reservation"],
            "-n",
            ns,
            "--ignore-not-found",
            "--wait=false",
        )


def platform_operation(plan, action, *, execution_name="", timeout=86400):
    if action not in {"setup", "teardown"}:
        raise ValidationError(f"Unknown platform operation {action!r}")
    if execution_name:
        if action == "teardown":
            raise ValidationError(
                "Exclusive platform teardown must be submitted separately"
            )
        if _registered(plan):
            reservation = kueue.reservation_workload_by_execution_name(
                plan.execution.namespace, execution_name
            )
            if not reservation or not kueue._workload_is_admitted(reservation):
                raise ValidationError(
                    f"Execution {execution_name} has no admitted reservation"
                )
        return _act_on_platform(action, plan, execution_name)
    ns = plan.execution.namespace
    target = kueue.cluster_name_from_plan(plan)
    identity = _digest(
        [
            target,
            plan.target_cluster.coordination_namespace,
            action,
            setup_key_for_plan(plan),
        ]
    )[:24]
    name = f"bflow-platform-{identity}"
    managed = _registered(plan)
    owner = _create_or_get(
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {
                "name": name,
                "namespace": ns,
                "labels": {ROLE: "platform-operation", ACTION: action},
            },
            "data": {
                "run-plan.json": _dump(plan.to_dict()),
                "action": action,
                "phase": "Requested",
                "reservation": f"{name}-hold" if managed else "",
            },
        }
    )
    reservation = owner["data"]["reservation"]
    if owner["data"]["phase"] != "Completed":
        if reservation:
            _standalone_workload(plan, owner, reservation, action)
        else:
            _finish_platform_operation(owner)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = _get("configmap", name, ns)
        if not status:
            # Another watcher can acknowledge the completed operation.
            return {"operation": name, "phase": "Completed"}
        phase = status["data"]["phase"]
        if phase == "Completed":
            if reservation:
                _api(
                    "delete",
                    "workload",
                    reservation,
                    "-n",
                    ns,
                    "--ignore-not-found",
                    "--wait=false",
                )
            _api("delete", "configmap", name, "-n", ns, "--ignore-not-found")
            return {"operation": name, "phase": phase}
        if phase == "Retrying":
            raise CommandError(
                f"Platform {action} {name} is retrying: {status['data'].get('message')}"
            )
        time.sleep(2)
    raise CommandError(
        f"Platform {action} {name} is still in progress. Repeat the command to follow it."
    )


def recover_platform_operations(namespace, submit):
    """Resume an operation even if the CLI disconnected before creating its Workload."""
    result = _api(
        "get",
        "configmaps",
        "-n",
        namespace,
        "-l",
        f"{ROLE}=platform-operation",
        "-o",
        "json",
    )
    for owner in json.loads(result.stdout)["items"]:
        name = owner["metadata"]["name"]
        data = owner["data"]
        reservation = data["reservation"]
        if not reservation:
            continue
        if data["phase"] == "Completed":
            _api(
                "delete",
                "workload",
                reservation,
                "-n",
                namespace,
                "--ignore-not-found",
                "--wait=false",
            )
            continue
        workload = _get("workload", reservation, namespace)
        if workload is None:
            _standalone_workload(
                load_run_plan_data(json.loads(data["run-plan.json"])),
                owner,
                reservation,
                data["action"],
            )
        elif kueue._workload_is_admitted(workload):
            submit((namespace, name), _finish_platform_operation, owner)


def reconcile_owner_workload(namespace, workload):
    """Return whether the reservation still consumes capacity, or None for ordinary pipelines."""
    labels = workload["metadata"].get("labels", {})
    name = labels.get(OWNER) or labels.get(OPERATION)
    if not name:
        return None
    owner = _get("configmap", name, namespace)
    if not owner:
        kueue._release_and_unfinalize_workload(namespace, workload)
        kueue.delete_reservation_workload(namespace, workload["metadata"]["name"])
        return False
    if OPERATION in labels:
        return owner["data"]["phase"] != "Completed"
    ref = _ref(owner)
    if (
        ref.phase in {"Deleted", "Deleting"}
        or owner["metadata"].get("deletionTimestamp")
        or workload["metadata"].get("deletionTimestamp")
    ):
        _delete_owned(owner, ref, as_runner=True)
        return False
    if ref.execution and ref.phase != "Retained":
        run = _get("pipelinerun", ref.execution, namespace)
        if run is None or kueue._pipeline_run_finished(run):
            plan = load_run_plan_data(json.loads(owner["data"]["run-plan.json"]))
            if plan.stages.cleanup or not ref.resources:
                _delete_owned(owner, ref, as_runner=True)
                return False
            _enroll_workload(owner, ref, transfer=True)
            ref.phase = "Retained"
            _save(owner, ref)
    return True
