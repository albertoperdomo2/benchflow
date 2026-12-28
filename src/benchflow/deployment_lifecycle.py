"""Durable deployment and platform operations on the control and target clusters."""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import nullcontext
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import yaml

from . import kueue
from .cluster import CommandError, require_any_command, run_command, use_kubeconfig
from .contracts import ExecutionContext, ValidationError
from .contracts.deployment import DeploymentRef, DeploymentSource
from .contracts.platform import PlatformTarget
from .kube import target_plan
from .kube.namespaces import TARGET_REGISTRATION_NAME, TARGET_REGISTRATION_NAMESPACE
from .config.targets import default_namespace
from .kube.registration import AUTHORITY_ANNOTATION, authorities
from .loaders import load_deployment_source, load_run_plan_data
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
from .platform_state import (
    base_setup_key_for_plan,
    platform_prepare_lock,
    setup_key_for_plan,
    teardown_state_digest,
)
from .platforms import platform_for
from .toolbox.platform import cleanup_lmcache, setup_platform, teardown_platform
from .ui import warning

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
    name = owner["metadata"]["name"]
    try:
        ref = DeploymentRef(**json.loads(owner["data"]["deployment-ref.json"]))
        digest = _digest(json.loads(owner["data"]["run-plan.json"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError(
            f"Deployment record {name} is unreadable by this BenchFlow version: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if digest != ref.plan_digest:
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


def _direct_credentials(plan):
    target = plan.target_cluster
    if target.kubeconfig and not target.kubeconfig_secret:
        return str(Path(target.kubeconfig).expanduser().resolve())
    return ""


def _reference_context(reference):
    path = Path(reference)
    if path.is_file():
        hint = _reference_file(path, None).owner_kubeconfig
        if hint and Path(hint).is_file():
            return use_kubeconfig(hint)
    # A relocated reference uses the operator's current target context.
    return nullcontext()


def _verify_unmanaged(plan):
    # Read a known resource on the physical target. Changing the kubeconfig
    # filename, current context or workload namespace cannot bypass admission.
    with target_plan(plan):
        try:
            marker = _get(
                "configmap", TARGET_REGISTRATION_NAME, TARGET_REGISTRATION_NAMESPACE
            )
        except CommandError as exc:
            raise CommandError(
                f"Cannot verify target registration. Direct mutations need get on "
                f"ConfigMap {TARGET_REGISTRATION_NAMESPACE}/{TARGET_REGISTRATION_NAME}: {exc}"
            ) from exc
    if marker is not None:
        members = (
            authorities(marker).values()
            if AUTHORITY_ANNOTATION
            in (marker.get("metadata", {}).get("annotations") or {})
            else [marker.get("data") or {}]
        )
        choices = ", or ".join(
            f"--cluster {member.get('target', '?')} on control namespace {member.get('control', '?')!r}"
            for member in members
        )
        raise ValidationError(
            f"This target is registered with Kueue. Select {choices} from an onboarded execution "
            "namespace, set spec.target_cluster.kubeconfig_secret in the Experiment or pass its resolved RunPlan."
        )
    return False


def _registered(plan):
    if _direct_credentials(plan):
        return _verify_unmanaged(plan)
    name = kueue.cluster_name_from_plan(plan)
    result = _api(
        "get", "clusterqueue", name, "--ignore-not-found", "-o", "name", check=False
    )
    if result.returncode:
        if (
            "doesn't have a resource type" in result.stderr
            or "no matches for kind" in result.stderr
        ):
            return _verify_unmanaged(plan)
        raise CommandError(result.stderr or result.stdout)
    if result.stdout.strip():
        kueue.ensure_queue_registration(plan.execution.namespace, name)
        return True
    return _verify_unmanaged(plan)


def _execution_reservation(plan, execution_name: str) -> str:
    """Bind the stage to the target and setup its PipelineRun was admitted for."""
    workload = kueue.reservation_workload_by_execution_name(
        plan.execution.namespace, execution_name
    )
    if not workload or not kueue.workload_can_start(workload):
        raise ValidationError(f"Execution {execution_name} has no admitted reservation")

    metadata = workload["metadata"]
    labels = metadata.get("labels", {})
    queue = kueue.cluster_name_from_plan(plan)
    if (
        workload.get("spec", {}).get("queueName") != queue
        or kueue.queue_name_from_labels(labels) != queue
        or labels.get(kueue.TARGET_KUBECONFIG_SECRET_LABEL, "")
        != plan.target_cluster.kubeconfig_secret
    ):
        raise ValidationError(
            f"Execution {execution_name} was admitted for a different target than {queue!r}"
        )
    setup_key = metadata.get("annotations", {}).get(kueue.SETUP_KEY_ANNOTATION)
    if setup_key != setup_key_for_plan(plan):
        raise ValidationError(
            f"Execution {execution_name} was admitted for a different platform setup"
        )
    return metadata["name"]


def _standalone_workload(plan, owner, name, action):
    ns = plan.execution.namespace
    count = kueue.deployment_gpus(plan.deployment) if action == "deploy" else 0
    labels = {
        "benchflow.io/coordination-namespace": plan.target_cluster.coordination_namespace,
        ACTION: action,
        OWNER if action == "deploy" else OPERATION: owner["metadata"]["name"],
    }
    if action == "deploy":
        labels[kueue.POD_RELEASE] = plan.deployment.release_name
        labels[kueue.RELEASE_NAMESPACE] = plan.deployment.namespace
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
        execution_annotations={
            kueue.SETUP_KEY_ANNOTATION: _operation_key(plan, action)
        },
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


def _reference_file(path, namespace):
    try:
        ref = DeploymentRef(**json.loads(path.read_text()))
    except (OSError, ValueError, TypeError) as exc:
        raise ValidationError(
            f"Cannot read deployment reference {path}: {exc}"
        ) from exc
    if namespace is not None and namespace != ref.namespace:
        raise ValidationError(
            f"Deployment reference belongs to execution namespace {ref.namespace!r}, "
            f"but --namespace selects {namespace!r}"
        )
    return ref


def _lookup(reference, namespace):
    path = Path(reference)
    if path.is_file():
        snapshot = _reference_file(path, namespace)
        namespace, release = snapshot.namespace, snapshot.release
    else:
        snapshot = None
        release = str(reference)
        namespace = namespace or default_namespace()
    if namespace is None:
        matches = [
            item for item in list_deployments(None) if item["release"] == release
        ]
        if len(matches) != 1:
            raise ValidationError(
                f"Expected one deployment named {release!r}, found {len(matches)}. Specify its execution namespace.",
                code="conflict" if matches else "not_found",
                next_command="bflow deploy list",
            )
        namespace = matches[0]["namespace"]
    owner = _get("configmap", _owner_name(release), namespace)
    if not owner:
        raise ValidationError(
            f"Deployment {release!r} has no owner in {namespace!r}",
            code="not_found",
            next_command=f"bflow deploy list --namespace {namespace}",
        )
    actual = _ref(owner)
    if snapshot and (
        actual.scope != snapshot.scope or actual.plan_digest != snapshot.plan_digest
    ):
        raise ValidationError(
            f"Deployment {release} reference and owner RunPlan digest disagree"
        )
    return owner, actual


def plan_for_reference(ref: Path | str, *, namespace=None) -> DeploymentSource:
    with _reference_context(ref):
        owner, state = _lookup(ref, namespace)
    plan = _owner_plan(owner, state)
    return _placement_plan(plan, state)


def _owner_plan(owner, ref):
    plan = load_deployment_source(json.loads(owner["data"]["run-plan.json"]))
    if ref.owner_kubeconfig:
        # A relocated snapshot can use the operator's current target context.
        # The immutable owner digest still has to match the snapshot.
        target_path = (
            ref.owner_kubeconfig if Path(ref.owner_kubeconfig).is_file() else ""
        )
        plan = replace(
            plan, target_cluster=replace(plan.target_cluster, kubeconfig=target_path)
        )
    return plan


def confirm_ready(reference, namespace=None):
    with _reference_context(reference):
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
    plan = load_deployment_source(json.loads(owner["data"]["run-plan.json"]))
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
                owner_kubeconfig=_direct_credentials(scoped),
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
    with use_kubeconfig(_direct_credentials(plan)):
        return _apply_deployment(
            plan, reference=reference, execution_name=execution_name
        )


def _apply_deployment(plan, *, reference: Path, execution_name: str):
    output = reference.parent / "rendered-manifests"
    preview = output / "preview.json"
    record = None
    reviewed = None
    if preview.is_file():
        record = DeploymentRef(**json.loads(preview.read_text()))
        if not record.manifest_digest:
            raise ValidationError("The deployment preview is unfinished")
        reviewed = _read_manifests(output / "preview.yaml", record.manifest_digest)
    managed = _registered(plan)
    reservation = (
        _execution_reservation(plan, execution_name)
        if managed and execution_name
        else ""
    )
    plan, ref = _scoped_request(plan, reference, execution_name, preview)
    if ref.phase in {"Deleted", "Deleting"}:
        raise ValidationError(
            f"Deployment {ref.release} was deleted or is being deleted"
        )
    if record and (ref.scope != record.scope or ref.plan_digest != record.plan_digest):
        raise ValidationError("The preview belongs to a different deployment")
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
    if managed:
        ref.reservation = reservation or sanitize_name(
            ref.release + "-hold", max_length=63
        )
        _save(owner, ref, reference)
        if execution_name:
            _enroll_workload(owner, ref)
        else:
            _standalone_workload(plan, owner, ref.reservation, "deploy")
            kueue.wait_for_reservation(
                namespace=ref.namespace, workload_name=ref.reservation
            )
            owner, ref = _lookup(reference, ref.namespace)
    if getattr(plan, "replay", None) is not None and not execution_name:
        from .toolbox.model import download_cached_model

        download_cached_model(plan, context=ExecutionContext(), bundle=reference.parent)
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
        from .platforms.rhoai_dra import bind_gpu_nodes, gpu_claim, wait_for_gpu_nodes

        if gpu_claim(scoped) and not ref.dra_nodes:
            ref.dra_nodes = wait_for_gpu_nodes(scoped)
            control.run(_save, owner, ref, reference)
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
        if ref.dra_nodes:
            bind_gpu_nodes(docs, scoped, ref.dra_nodes)
            manifest_path.write_text(yaml.safe_dump_all(docs, sort_keys=False))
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
            platform.after_create(scoped, doc)
    ref.phase = "Applied"
    _save(owner, ref, reference)
    return ref


def _delete_owned(owner, ref, path=None, *, as_runner=False):
    plan = _owner_plan(owner, ref)
    ref.phase = "Deleting"
    _save(owner, ref, path)
    control = copy_context()
    with (
        target_plan(plan, as_runner=as_runner) as scoped,
        _deployment_lock(scoped, owner),
    ):
        owned = []
        token = owner["metadata"]["uid"]
        replacement_model = False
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
            elif entry["kind"] == "LLMInferenceService":
                replacement_model = True
        jobs = []
        if ref.dra_nodes and (
            ref.dra_cleanup_pending
            or any(entry["kind"] == "LLMInferenceService" for entry in owned)
        ):
            from .cleanup.rhoai import dra_scratch_jobs

            if replacement_model:
                raise ValidationError(
                    f"A different model now owns {ref.release}. Inspect its scratch directories before retrying cleanup."
                )
            jobs = dra_scratch_jobs(scoped, ref.dra_nodes, token)
            if jobs and not ref.dra_cleanup_pending:
                # Persist cleanup before deleting the service. A retry no longer needs a running pod.
                ref.dra_cleanup_pending = True
                control.run(_save, owner, ref, path)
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
                "--cascade=foreground",
            )
        for job in jobs:
            meta = _create_or_get(job)["metadata"]
            if meta.get("labels", {}).get(OBJECT) != token:
                raise ValidationError(
                    f"Scratch cleanup job {meta['name']} belongs to another deployment"
                )
            _api(
                "wait",
                f"job/{meta['name']}",
                "-n",
                meta["namespace"],
                "--for=condition=complete",
                "--timeout=11m",
            )
            _api(
                "delete",
                "job",
                "-n",
                meta["namespace"],
                "-l",
                f"{OBJECT}={token}",
                "--field-selector",
                f"metadata.name={meta['name']}",
                "--ignore-not-found",
                "--wait=true",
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
    ref.dra_cleanup_pending = False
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


def delete_deployment(ref, *, namespace=None):
    path = Path(ref)
    if path.is_file() and _reference_file(path, namespace).phase == "Deleted":
        return
    with _reference_context(ref):
        owner, state = _lookup(ref, namespace)
        _delete_owned(owner, state, path if path.is_file() else None)


def finalize_deployment(plan, *, reference: Path, execution_name: str):
    with use_kubeconfig(_direct_credentials(plan)):
        return _finalize_deployment(plan, reference, execution_name)


def _finalize_deployment(plan, reference, execution_name):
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
    _finish_deployment(plan, owner, ref, reference)


def _finish_deployment(plan, owner, ref, path=None, *, as_runner=False):
    """Transfer only a complete serving deployment. Hold quota on API errors."""
    if ref.phase == "Retained":
        return True
    retain = not plan.stages.cleanup and ref.phase in {"Serving", "Applied", "Applying"}
    if retain:
        with target_plan(plan, as_runner=as_runner) as scoped:
            # Intents are journaled before creation. Recover lost responses by UID
            # and label rather than treating an intent list as a deployed model.
            for entry in ref.resources:
                obj = _get(entry["kind"], entry["name"], entry["namespace"]) or {}
                meta = obj.get("metadata", {})
                if (
                    meta.get("labels", {}).get(OBJECT) != owner["metadata"]["uid"]
                    or (entry.get("uid") and entry["uid"] != meta.get("uid"))
                    or meta.get("deletionTimestamp")
                ):
                    retain = False
                    break
            if retain:
                retain = bool(ref.resources) and platform_for(scoped).is_serving(scoped)
    if not retain:
        _delete_owned(owner, ref, path, as_runner=as_runner)
        return False
    _enroll_workload(owner, ref, transfer=True)
    ref.phase = "Retained"
    _save(owner, ref, path)
    return True


def list_deployments(namespace):
    namespace = namespace or default_namespace()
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
    return [
        _list_entry(namespace, owner) for owner in json.loads(payload.stdout)["items"]
    ]


def _list_entry(namespace, owner):
    try:
        return _ref(owner).to_dict()
    except ValidationError as exc:
        # Keep the damaged release visible, since it can still hold capacity.
        return {
            "release": owner["metadata"]["name"].removeprefix(_owner_name("")),
            "namespace": namespace,
            "phase": "Unreadable",
            "error": str(exc),
        }


def platform_status(plan, *, include_uid=False):
    from .platform_state import load_cluster_platform_state

    with target_plan(plan) as scoped:
        return load_cluster_platform_state(
            require_any_command("oc", "kubectl"),
            scoped.target_cluster.coordination_namespace,
            **({"include_uid": True} if include_uid else {}),
        )


def _act_on_platform(action, scoped, holder):
    context = ExecutionContext(execution_name=holder)
    if action == "setup":
        return setup_platform(scoped, context=context)
    return teardown_platform(scoped, {}, context=context)


def _operation_key(plan, action):
    # Teardown drains every workload and removes the installed shared services.
    # It does not configure a new model-specific cache or tracing setup.
    if isinstance(plan, PlatformTarget):
        return ""
    return (
        base_setup_key_for_plan(plan)
        if action == "teardown"
        else setup_key_for_plan(plan)
    )


def _operation_plan(data):
    document = json.loads(data["run-plan.json"])
    if document.get("kind") == "PlatformTarget":
        return PlatformTarget.from_dict(document)
    if document.get("kind") == "PlatformRequest":
        from .platforms.request import PlatformRequest

        return PlatformRequest.from_dict(document)
    return load_run_plan_data(document)


def _set_operation_phase(owner, phase, message=""):
    data = owner["data"]
    data.update(phase=phase, message=message)
    owner.update(
        json.loads(_api("replace", "-f", "-", "-o", "json", document=owner).stdout)
    )


def _finish_platform_operation(owner, *, direct_kubeconfig=None):
    ns = owner["metadata"]["namespace"]
    name = owner["metadata"]["name"]
    data = owner["data"]
    plan = _operation_plan(data)
    if (
        not data["reservation"]
        and direct_kubeconfig is not None
        and _direct_credentials(plan)
    ):
        plan = replace(
            plan,
            target_cluster=replace(plan.target_cluster, kubeconfig=direct_kubeconfig),
        )
    control = copy_context()
    with (
        target_plan(plan, as_runner=bool(data["reservation"])) as scoped,
        platform_prepare_lock(
            require_any_command("oc", "kubectl"),
            scoped.target_cluster.coordination_namespace,
            holder_identity=name,
            lease_name=f"{name}-worker",
        ),
    ):
        # A previous controller or a second local client may have finished while
        # this worker waited. Recheck under the target lease before making changes.
        latest = control.run(_get, "configmap", name, ns)
        if (
            not latest
            or latest["data"].get("generation") != data.get("generation")
            or latest["data"]["phase"] == "Completed"
        ):
            return
        control.run(_set_operation_phase, latest, "Running")
        try:
            result = _act_on_platform(data["action"], scoped, name)
        except Exception as exc:
            control.run(_set_operation_phase, latest, "Retrying", str(exc))
            raise
        # A replaced installation is a terminal result: do not leave the
        # exclusive Workload in Retrying or remove the replacement on retry.
        message = (
            result if data["action"] == "teardown" and isinstance(result, str) else ""
        )
        control.run(_set_operation_phase, latest, "Completed", message)
    if data["reservation"]:
        _api(
            "delete",
            "workload",
            data["reservation"],
            "-n",
            ns,
            "--ignore-not-found",
            "--wait=false",
        )


def platform_operation(plan, action, *, execution_name="", timeout=86400):
    with use_kubeconfig(_direct_credentials(plan)):
        return _platform_operation(
            plan, action, execution_name=execution_name, timeout=timeout
        )


def _platform_operation(plan, action, *, execution_name, timeout):
    if action not in {"setup", "teardown"}:
        raise ValidationError(f"Unknown platform operation {action!r}")
    if isinstance(plan, PlatformTarget) and action != "teardown":
        raise ValidationError("Platform setup requires a deployment profile or RunPlan")
    if execution_name:
        if action == "teardown":
            raise ValidationError(
                "Exclusive platform teardown must be submitted separately"
            )
        if _registered(plan):
            _execution_reservation(plan, execution_name)
        with target_plan(plan) as scoped:
            return _act_on_platform(action, scoped, execution_name)
    ns = plan.execution.namespace
    target = kueue.cluster_name_from_plan(plan)
    managed = _registered(plan)
    if isinstance(plan, PlatformTarget):
        installed = platform_status(plan, include_uid=True)
        if not installed.get("setup_state") and not installed.get("installed_key"):
            return {"phase": "Completed", "message": "No shared platform is installed."}
        plan = replace(plan, expected_setup_digest=teardown_state_digest(installed))
    identity = _digest(
        [
            target,
            plan.target_cluster.coordination_namespace,
            action,
            _operation_key(plan, action),
        ]
    )[:24]
    name = f"bflow-platform-{identity}"
    # The slot is stable while work is active. Each later invocation starts a
    # fresh generation, so a disconnected caller cannot leave behind a stale teardown result.
    generation = uuid4().hex[:16]
    request = {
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
            "generation": generation,
            "reservation": f"{name}-{generation}" if managed else "",
        },
    }
    while True:
        owner = _create_or_get(request)
        if owner["data"]["phase"] != "Completed":
            break
        # The controller may have recorded completion before deleting the hold.
        previous_reservation = owner["data"].get("reservation")
        if previous_reservation:
            _api(
                "delete",
                "workload",
                previous_reservation,
                "-n",
                ns,
                "--ignore-not-found",
                "--wait=false",
            )
        owner["data"] = dict(request["data"])
        result = _api("replace", "-f", "-", "-o", "json", document=owner, check=False)
        if not result.returncode:
            owner = json.loads(result.stdout)
            break
        if (
            "conflict" not in result.stderr.lower()
            and "has been modified" not in result.stderr.lower()
        ):
            raise CommandError(result.stderr or result.stdout)
    generation = owner["data"].get("generation", "")
    reservation = owner["data"]["reservation"]
    if owner["data"]["phase"] != "Completed":
        if reservation:
            _standalone_workload(plan, owner, reservation, action)
        else:
            _finish_platform_operation(
                owner, direct_kubeconfig=plan.target_cluster.kubeconfig
            )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = _get("configmap", name, ns)
        if not status:
            raise CommandError(
                f"Platform operation {name} disappeared before completion could be confirmed"
            )
        phase = status["data"]["phase"]
        # A new generation can replace ours only after completion on the target.
        if (
            status["data"].get("generation", "") == generation
            and phase == "Completed"
            and status["data"].get("message")
        ):
            raise ValidationError(status["data"]["message"])
        if status["data"].get("generation", "") != generation or phase == "Completed":
            return {"operation": name, "phase": "Completed"}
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
        try:
            _recover_platform_operation(namespace, name, owner, submit)
        except Exception as exc:
            # One unreadable or failing record must not stop admission elsewhere.
            warning(
                f"Platform operation {namespace}/{name} will retry: "
                f"{type(exc).__name__}: {exc}"
            )


def _recover_platform_operation(namespace, name, owner, submit):
    data = owner["data"]
    reservation = data["reservation"]
    if not reservation:
        return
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
        return
    workload = _get("workload", reservation, namespace)
    if workload is None:
        _standalone_workload(_operation_plan(data), owner, reservation, data["action"])
    elif kueue.workload_can_start(workload):
        submit((namespace, name), _finish_platform_operation, owner)


def reservation_owner_uses_target(reservation, *, granted: bool) -> bool:
    """Confirm physical use when a Workload has vanished or lost Kueue quota."""
    namespace = reservation.namespace
    if reservation.execution:
        run = kueue._pipeline_run_payload(namespace, reservation.execution)
        if run and not kueue._pipeline_run_finished(run):
            return True
    if reservation.owner:
        owner = _get("configmap", reservation.owner, namespace)
        if owner:
            ref = _ref(owner)
            # A standalone client can already be preparing the model after
            # observing Ready, before its first Applying write reaches the API.
            return (
                ref.reservation == reservation.name
                and ref.phase != "Deleted"
                and (granted or ref.phase != "Requested")
            )
    if reservation.operation:
        owner = _get("configmap", reservation.operation, namespace)
        if owner:
            data = owner["data"]
            return (
                data.get("reservation") == reservation.name
                and data.get("phase") != "Completed"
                and (granted or data.get("phase") != "Requested")
            )
    return False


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
        # A prior generation can still have a Workload awaiting finalization.
        # It must never block or release the replacement generation.
        active = (
            owner["data"]["reservation"] == workload["metadata"]["name"]
            and owner["data"]["phase"] != "Completed"
        )
        if workload["metadata"].get("deletionTimestamp") and (
            not active
            or (
                owner["data"]["phase"] == "Requested"
                and not kueue.workload_can_start(workload)
            )
        ):
            kueue._release_and_unfinalize_workload(namespace, workload)
            return False
        return active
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
            plan = load_deployment_source(json.loads(owner["data"]["run-plan.json"]))
            return _finish_deployment(plan, owner, ref, as_runner=True)
    return True
