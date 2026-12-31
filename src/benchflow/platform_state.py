from __future__ import annotations

import hashlib
import json
import re
import socket
from contextvars import copy_context
from threading import Event, Thread
from uuid import uuid4
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from .cluster import CommandError, run_command
from .contracts import ResolvedRunPlan, ValidationError

SETUP_KEY_ANNOTATION = "benchflow.io/setup-key"
PLATFORM_STATE_CONFIGMAP_NAME = "benchflow-platform-state"
PLATFORM_STATE_DATA_KEY = "state.json"
PLATFORM_PREPARE_LEASE_NAME = "benchflow-platform-prepare"
DEFAULT_LOCK_TIMEOUT_SECONDS = 1800
DEFAULT_LOCK_STALE_SECONDS = 1800


def _now_rfc3339() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _parse_rfc3339(value: str) -> datetime | None:
    cleaned = str(value).strip()
    if not cleaned:
        return None
    try:
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        return datetime.fromisoformat(cleaned)
    except ValueError:
        return None


def base_setup_key_for_plan(plan: ResolvedRunPlan) -> str:
    from .platforms import platform_for

    return platform_for(plan).setup_key(plan)


def setup_key_for_plan(plan: ResolvedRunPlan) -> str:
    from .features.services import active_services

    return "|".join(
        [
            base_setup_key_for_plan(plan),
            *(
                f"{service.name}:{service.identity(plan)}"
                for service in active_services(plan)
            ),
        ]
    )


def setup_key_from_annotations(annotations: dict[str, str] | None) -> str:
    if not annotations:
        return ""
    return str(annotations.get(SETUP_KEY_ANNOTATION) or "").strip()


def _empty_cluster_platform_state() -> dict[str, Any]:
    return {
        "apiVersion": "benchflow.io/v1alpha1",
        "kind": "ClusterPlatformState",
        "installed_key": "",
        "setup_state": {},
    }


def validate_teardown_ownership(state: dict) -> None:
    """Check fields the teardown handlers use to select resources or issue mutations."""

    def invalid(field):
        raise ValidationError(
            f"Invalid platform ownership field {field!r}. Inspect the recorded platform state before teardown."
        )

    flags = (
        "gateway_managed",
        "gatewayclass_managed",
        "datasciencecluster_managed",
        "operator_subscription_managed",
        "operatorgroup_managed",
        "operator_namespace_created",
        "istio_releases_managed",
        "gateway_dependencies_managed",
    )
    for field in flags:
        if field in state and not isinstance(state[field], bool):
            invalid(field)

    csv = state.get("operator_csv_name", "")
    if not isinstance(csv, str) or (
        csv and not re.fullmatch(r"[a-z0-9](?:[-.a-z0-9]*[a-z0-9])?", csv)
    ):
        invalid("operator_csv_name")
    if "shared_services" in state:
        from .features.services import SERVICES

        known = {service.name for service in SERVICES}
        services = state["shared_services"]
        if not isinstance(services, list) or not all(
            isinstance(item, str) and item in known for item in services
        ):
            invalid("shared_services")
    if "lmcache" in state:
        cache = state["lmcache"]
        if not isinstance(cache, dict) or (
            cache and cache.get("name") != "benchflow-lmcache"
        ):
            invalid("lmcache")
    for field in ("gateway_crds_before", "gateway_crds_created"):
        if field in state:
            crds = state[field]
            if not isinstance(crds, dict) or not all(
                isinstance(name, str) and name and isinstance(uid, str) and uid
                for name, uid in crds.items()
            ):
                invalid(field)
    for field in ("patched_istio_crds", "restorable_manifests"):
        entries = state.get(field, [])
        if not isinstance(entries, list):
            invalid(field)
        for entry in entries:
            if not isinstance(entry, dict):
                invalid(field)
            if field == "patched_istio_crds":
                if (
                    not isinstance(entry.get("name"), str)
                    or not entry["name"]
                    or not all(
                        isinstance(entry.get(key, {}), dict)
                        for key in ("labels", "annotations")
                    )
                ):
                    invalid(field)
            elif not all(
                isinstance(entry.get(key), str) and entry[key]
                for key in ("apiVersion", "kind")
            ) or not (
                isinstance(entry.get("metadata"), dict)
                and isinstance(entry["metadata"].get("name"), str)
                and entry["metadata"]["name"]
            ):
                invalid(field)


def records_ownership(state: dict[str, Any]) -> bool:
    """Whether a setup created anything that a resume or a teardown must handle."""
    return any(
        value
        for field, value in state.items()
        if field.endswith("_managed")
        or field
        in {
            "operator_namespace_created",
            "gateway_crds_created",
            "patched_istio_crds",
            "restorable_manifests",
            "shared_services",
            "lmcache",
        }
    )


def teardown_state_digest(record: dict) -> str:
    """Pin the recorded ownership that a target-only teardown may remove."""
    state = record.get("setup_state") or {}
    if state or record.get("installed_key"):
        if state.get("platform") not in {"llm-d", "rhoai"}:
            raise ValidationError(
                "Platform teardown needs an ownership record identifying llm-d or RHOAI. Inspect platform status."
            )
        if state["platform"] == "llm-d" and state.get("gateway") not in {
            "istio",
            "standalone",
        }:
            raise ValidationError(
                "The llm-d ownership record has no supported gateway. Inspect platform status and use the owning deployment profile for this historical setup."
            )
        validate_teardown_ownership(state)
    uid = record.get("configmap_uid")
    if not isinstance(uid, str) or not uid:
        raise ValidationError(
            "The installed platform ownership record has no ConfigMap UID. Inspect platform status."
        )
    # Reset checkpoints clear the setup key while retaining this ConfigMap and
    # its owned resources. Deleting and recreating it starts a new installation.
    return hashlib.sha256(
        json.dumps([uid, state], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def load_cluster_platform_state(
    kubectl_cmd: str, namespace: str, *, include_uid: bool = False
) -> dict[str, Any]:
    result = run_command(
        [
            kubectl_cmd,
            "get",
            "configmap",
            PLATFORM_STATE_CONFIGMAP_NAME,
            "-n",
            namespace,
            "--ignore-not-found",
            "-o",
            "json",
        ],
        capture_output=True,
    )
    if not result.stdout.strip():
        return _empty_cluster_platform_state()
    try:
        payload = json.loads(result.stdout)
        state = json.loads(payload["data"][PLATFORM_STATE_DATA_KEY])
        if not isinstance(state, dict) or not isinstance(
            state.get("setup_state", {}), dict
        ):
            raise ValueError("expected a platform state mapping")
    except (ValueError, KeyError, TypeError) as exc:
        raise CommandError(
            f"Invalid platform state in {namespace}/{PLATFORM_STATE_CONFIGMAP_NAME}: {exc}"
        ) from exc
    return {
        **_empty_cluster_platform_state(),
        **state,
        "setup_state": dict(state.get("setup_state") or {}),
        **(
            {"configmap_uid": (payload.get("metadata") or {}).get("uid")}
            if include_uid
            else {}
        ),
    }


def persist_cluster_platform_state(
    kubectl_cmd: str,
    namespace: str,
    state: dict[str, Any],
) -> None:
    payload = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": PLATFORM_STATE_CONFIGMAP_NAME,
            "namespace": namespace,
            "labels": {
                "app.kubernetes.io/name": "benchflow",
                "benchflow.io/managed-by": "benchflow",
            },
        },
        "data": {
            PLATFORM_STATE_DATA_KEY: json.dumps(
                {
                    **_empty_cluster_platform_state(),
                    **state,
                    "setup_state": dict(state.get("setup_state") or {}),
                },
                indent=2,
                sort_keys=True,
            )
        },
    }
    run_command(
        [kubectl_cmd, "apply", "-f", "-"],
        input_text=json.dumps(payload, separators=(",", ":"), sort_keys=True),
    )


def clear_cluster_platform_state(kubectl_cmd: str, namespace: str) -> None:
    run_command(
        [
            kubectl_cmd,
            "delete",
            "configmap",
            PLATFORM_STATE_CONFIGMAP_NAME,
            "-n",
            namespace,
            "--ignore-not-found=true",
        ],
    )


def _lease_document(
    *,
    namespace: str,
    holder_identity: str,
    lease_duration_seconds: int,
    resource_version: str = "",
    lease_name: str = PLATFORM_PREPARE_LEASE_NAME,
) -> dict[str, Any]:
    now = _now_rfc3339()
    metadata: dict[str, Any] = {
        "name": lease_name,
        "namespace": namespace,
        "labels": {
            "app.kubernetes.io/name": "benchflow",
            "benchflow.io/managed-by": "benchflow",
        },
    }
    if resource_version:
        metadata["resourceVersion"] = resource_version
    return {
        "apiVersion": "coordination.k8s.io/v1",
        "kind": "Lease",
        "metadata": metadata,
        "spec": {
            "holderIdentity": holder_identity,
            "leaseDurationSeconds": int(lease_duration_seconds),
            "acquireTime": now,
            "renewTime": now,
        },
    }


def _lease_expired(payload: dict[str, Any], default_stale_seconds: int) -> bool:
    spec = payload.get("spec", {}) or {}
    renew_time = _parse_rfc3339(
        str(spec.get("renewTime") or spec.get("acquireTime") or "")
    )
    if renew_time is None:
        return True
    try:
        lease_duration = int(spec.get("leaseDurationSeconds") or default_stale_seconds)
    except (TypeError, ValueError):
        lease_duration = default_stale_seconds
    elapsed = (
        datetime.now(timezone.utc) - renew_time.astimezone(timezone.utc)
    ).total_seconds()
    return elapsed >= max(1, lease_duration)


def _command_failure_details(result: Any) -> str:
    stderr = str(getattr(result, "stderr", "") or "").strip()
    stdout = str(getattr(result, "stdout", "") or "").strip()
    return stderr or stdout or "command failed"


@contextmanager
def platform_prepare_lock(
    kubectl_cmd: str,
    namespace: str,
    *,
    holder_identity: str = "",
    timeout_seconds: int = DEFAULT_LOCK_TIMEOUT_SECONDS,
    stale_seconds: int = DEFAULT_LOCK_STALE_SECONDS,
    lease_name: str = PLATFORM_PREPARE_LEASE_NAME,
):
    # Even simultaneous retries of the same execution must take separate turns.
    holder = f"{(holder_identity or socket.gethostname())[:100]}-{uuid4().hex[:12]}"
    binary = kubectl_cmd
    deadline = time.monotonic() + timeout_seconds

    def current():
        result = run_command(
            [
                binary,
                "get",
                "lease",
                lease_name,
                "-n",
                namespace,
                "--ignore-not-found",
                "-o",
                "json",
            ],
            capture_output=True,
        )
        return json.loads(result.stdout) if result.stdout.strip() else None

    def update(verb, holder_name, resource_version=""):
        doc = _lease_document(
            namespace=namespace,
            holder_identity=holder_name,
            lease_duration_seconds=stale_seconds,
            resource_version=resource_version,
            lease_name=lease_name,
        )
        return run_command(
            [binary, verb, "-f", "-"],
            input_text=json.dumps(doc),
            capture_output=True,
            check=False,
        )

    while True:
        lease = current()
        if (
            lease is None
            or not lease["spec"].get("holderIdentity")
            or _lease_expired(lease, stale_seconds)
        ):
            result = update(
                "replace" if lease else "create",
                holder,
                lease["metadata"]["resourceVersion"] if lease else "",
            )
            if result.returncode == 0:
                break
            details = _command_failure_details(result)
            if not any(
                marker in details
                for marker in (
                    "AlreadyExists",
                    "Conflict",
                    "NotFound",
                    "the object has been modified",
                )
            ):
                raise CommandError(
                    f"Cannot acquire Lease {namespace}/{lease_name}: {details}"
                )
        if time.monotonic() >= deadline:
            raise CommandError(f"Timed out waiting for Lease {namespace}/{lease_name}")
        time.sleep(2)

    stopped = Event()

    def renew():
        while not stopped.wait(max(0.1, stale_seconds / 3)):
            try:
                lease = current()
                if not lease or lease["spec"].get("holderIdentity") != holder:
                    return
                update("replace", holder, lease["metadata"]["resourceVersion"])
            except CommandError:
                # The next renewal retries transient API failures. Other holders
                # only take over after the full lease duration has elapsed.
                continue

    context = copy_context()
    thread = Thread(target=context.run, args=(renew,), daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()
        # Clear by resource version. A restarting process must never clear a
        # successor's lock or swallow the exception that interrupted the action.
        lease = current()
        if lease and lease["spec"].get("holderIdentity") == holder:
            update("replace", "", lease["metadata"]["resourceVersion"])
