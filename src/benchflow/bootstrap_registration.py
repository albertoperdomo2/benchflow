"""Enroll or detach one controller on a physical target using Kubernetes compare-and-swap."""

import json

from .cluster import CommandError
from .contracts import ValidationError
from .kube.namespaces import TARGET_REGISTRATION_NAME, TARGET_REGISTRATION_NAMESPACE
from .kube.registration import ADMISSION_NAME, AUTHORITY_ANNOTATION, authorities


def _configmap(name, namespace, **fields):
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": name, "namespace": namespace},
        **fields,
    }


def target_marker(target):
    return target._oc_json(
        "get",
        "configmap",
        TARGET_REGISTRATION_NAME,
        "-n",
        TARGET_REGISTRATION_NAMESPACE,
        "--ignore-not-found",
    )


def _conflict(result):
    message = (result.stderr or result.stdout).lower()
    return any(
        reason in message
        for reason in (
            "alreadyexists",
            "already exists",
            "conflict",
            "object has been modified",
        )
    )


def _update_authorities(target, marker, members):
    metadata = marker["metadata"]
    # A legacy CLI deletes by these labels. Keep it from deleting a shared anchor.
    owner = next(iter(members.values())) if len(members) == 1 else {}
    labels = {
        "benchflow.io/registration-owner": owner.get("control_uid"),
        "benchflow.io/registered-target": owner.get("target"),
    }
    patch = {
        "metadata": {
            "resourceVersion": metadata["resourceVersion"],
            "annotations": {AUTHORITY_ANNOTATION: json.dumps(members, sort_keys=True)},
            "labels": labels,
        }
    }
    return target._oc(
        "patch",
        "configmap",
        TARGET_REGISTRATION_NAME,
        "-n",
        TARGET_REGISTRATION_NAMESPACE,
        "--type=merge",
        "-p",
        json.dumps(patch),
        "-o",
        "json",
        check=False,
    )


def admission_ledger(target, coordination, *, create=False):
    if create:
        return target.create_if_missing(_configmap(ADMISSION_NAME, coordination))
    return target._oc_json(
        "get", "configmap", ADMISSION_NAME, "-n", coordination, "--ignore-not-found"
    )


def _require_shared_admission(target, coordination, members):
    data = admission_ledger(target, coordination).get("data") or {}
    for member in members.values():
        uid = member["control_uid"]
        if data.get(f"ready.{uid}") != "v1" or f"draining.{uid}" in data:
            raise ValidationError(
                f"Target {member['target']!r} in control namespace {member['control']!r} has not "
                "synchronized its physical reservations. Upgrade its BenchFlow controller, re-register "
                "that target there, and wait for its first admission sync before adding another controller."
            )


def set_authority_draining(target, coordination, uid, *, draining):
    for _ in range(8):
        ledger = admission_ledger(target, coordination, create=draining)
        if not ledger:
            raise ValidationError(f"Missing admission ledger in {coordination!r}")
        data = ledger.get("data") or {}
        for key, raw in data.items():
            if not key.startswith(("held.", "waiting.")):
                continue
            try:
                holder = json.loads(raw)["authority"]
                if not isinstance(holder, str) or not holder:
                    raise ValueError("missing authority UID")
            except (TypeError, ValueError, KeyError) as exc:
                raise ValidationError(
                    f"Invalid target admission reservation {key!r} in {coordination!r}"
                ) from exc
            if holder == uid:
                raise ValidationError(
                    f"This target still has active physical reservations in {coordination!r}"
                )
        changes = {f"draining.{uid}": "v1" if draining else None, f"ready.{uid}": None}
        if all(data.get(key) == value for key, value in changes.items()):
            return
        patch = {
            "metadata": {"resourceVersion": ledger["metadata"]["resourceVersion"]},
            "data": changes,
        }
        result = target._oc(
            "patch",
            "configmap",
            ADMISSION_NAME,
            "-n",
            coordination,
            "--type=merge",
            "-p",
            json.dumps(patch),
            check=False,
        )
        if not result.returncode:
            return
        if not _conflict(result):
            raise CommandError(result.stderr or result.stdout)
    raise CommandError("Target reservations changed repeatedly; retry the operation")


def claim_target(control, target, name, coordination):
    ns = TARGET_REGISTRATION_NAMESPACE
    marker_name = TARGET_REGISTRATION_NAME
    control_namespace = control.options.namespace
    uid = control._oc_json("get", "namespace", control_namespace)["metadata"]["uid"]
    member = {"target": name, "control": control_namespace, "control_uid": uid}
    role = "local" if name == "local" else "remote"
    for _ in range(8):
        marker = target_marker(target)
        if marker:
            if marker["metadata"].get("deletionTimestamp"):
                raise ValidationError(
                    "Target registration removal is in progress; retry after it completes"
                )
            members = authorities(marker)
            occupied = members.get(role)
            if occupied and occupied != member:
                raise ValidationError(
                    f"This cluster is already registered as {occupied['target']!r} with control namespace "
                    f"{occupied['control']!r}. Remove that registration before changing it."
                )
            if any(
                other["control_uid"] == uid
                for key, other in members.items()
                if key != role
            ):
                raise ValidationError(
                    "This controller has already registered the physical target"
                )
            actual = marker.get("data", {}).get("coordination")
            if not actual or (coordination is not None and actual != coordination):
                raise ValidationError(
                    f"The physical target already coordinates in {actual!r}; use that namespace"
                )
            if not occupied:
                _require_shared_admission(target, actual, members)
            if occupied == member and marker["metadata"].get("annotations", {}).get(
                AUTHORITY_ANNOTATION
            ):
                break
            result = _update_authorities(target, marker, {**members, role: member})
        else:
            actual = coordination or control_namespace
            doc = _configmap(
                marker_name, ns, data={**member, "coordination": actual}, immutable=True
            )
            doc["metadata"]["labels"] = {
                "benchflow.io/registration-owner": uid,
                "benchflow.io/registered-target": name,
            }
            doc["metadata"]["annotations"] = {
                AUTHORITY_ANNOTATION: json.dumps({role: member}, sort_keys=True)
            }
            result = target._oc(
                "create",
                "-f",
                "-",
                "-o",
                "json",
                input_text=json.dumps(doc),
                check=False,
            )
        if not result.returncode:
            marker = json.loads(result.stdout)
            break
        if not _conflict(result):
            raise CommandError(result.stderr or result.stdout)
    else:
        raise CommandError("Target registration changed repeatedly; retry registration")
    return marker, actual, uid


def release_target(control, target, registration, *, drain_only=False):
    uid = control._oc_json("get", "namespace", control.options.namespace)["metadata"][
        "uid"
    ]
    if registration.get("authority_uid") and registration["authority_uid"] != uid:
        raise ValidationError(
            "The target registration belongs to another control namespace UID"
        )
    if (
        registration.get("cluster_uid")
        and target._oc_json("get", "namespace", "kube-system")["metadata"]["uid"]
        != registration["cluster_uid"]
    ):
        raise ValidationError(
            "The target credential points to a different physical cluster"
        )
    for _ in range(8):
        marker = target_marker(target)
        if not marker:
            return
        members = authorities(marker)
        role = "local" if registration["name"] == "local" else "remote"
        member = members.get(role)
        if not member or (
            member["control_uid"],
            member["control"],
            member["target"],
        ) != (uid, control.options.namespace, registration["name"]):
            return
        if drain_only:
            set_authority_draining(
                target, marker["data"]["coordination"], uid, draining=True
            )
            return
        del members[role]
        if members:
            result = _update_authorities(target, marker, members)
        else:
            meta = marker["metadata"]
            options = {
                "kind": "DeleteOptions",
                "apiVersion": "v1",
                "propagationPolicy": "Foreground",
                "preconditions": {key: meta[key] for key in ("uid", "resourceVersion")},
            }
            uri = f"/api/v1/namespaces/{TARGET_REGISTRATION_NAMESPACE}/configmaps/{TARGET_REGISTRATION_NAME}"
            result = target._oc(
                "delete",
                "--raw",
                uri,
                "-f",
                "-",
                input_text=json.dumps(options),
                check=False,
            )
        if not result.returncode or "notfound" in result.stderr.lower():
            return
        if not _conflict(result):
            raise CommandError(result.stderr or result.stdout)
    raise CommandError("Target registration changed repeatedly; retry removal")
