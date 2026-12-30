from __future__ import annotations

import time

import yaml

from ..cluster import CommandError, require_any_command, run_command, run_json_command
from ..contracts.models import ResolvedRunPlan
from ..ui import detail, step, success

_PUBLIC_ROUTE_AUTH_TIMEOUT_SECONDS = 900
_RHOAI_INFERENCE_POOL_CRD = "inferencepools.inference.networking.k8s.io"
_RHOAI_INFERENCE_POOL_API_VERSION = "v1"


def _deployment_kind(plan: ResolvedRunPlan) -> str:
    return str(plan.deployment.target.resource_kind or "LLMInferenceService").strip()


def _deployment_resource(plan: ResolvedRunPlan) -> str:
    return _deployment_kind(plan).lower()


def _require_rhoai_inference_pool_api(kubectl_cmd: str) -> None:
    """Ensure the API required by the RHOAI 3.5 EndpointPicker is available."""
    result = run_command(
        [kubectl_cmd, "get", "crd", _RHOAI_INFERENCE_POOL_CRD, "-o", "json"],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise CommandError(
            "RHOAI LLMInferenceService deployments require "
            f"{_RHOAI_INFERENCE_POOL_CRD}/{_RHOAI_INFERENCE_POOL_API_VERSION}. "
            "The cluster only has a legacy or missing Gateway API Inference "
            "Extension installation. Install the promoted InferencePool CRD "
            "before deploying."
        )

    try:
        payload = yaml.safe_load(result.stdout or "{}") or {}
    except yaml.YAMLError as exc:
        raise CommandError(
            f"could not parse {_RHOAI_INFERENCE_POOL_CRD} returned by the cluster"
        ) from exc

    conditions = (payload.get("status") or {}).get("conditions") or []
    established = any(
        condition.get("type") == "Established" and condition.get("status") == "True"
        for condition in conditions
        if isinstance(condition, dict)
    )
    versions = (payload.get("spec") or {}).get("versions") or []
    v1_served = any(
        version.get("name") == _RHOAI_INFERENCE_POOL_API_VERSION
        and version.get("served") is True
        for version in versions
        if isinstance(version, dict)
    )
    if not established or not v1_served:
        raise CommandError(
            "RHOAI LLMInferenceService deployments require an established "
            f"{_RHOAI_INFERENCE_POOL_CRD}/{_RHOAI_INFERENCE_POOL_API_VERSION} "
            "CRD. Install or upgrade the Gateway API Inference Extension "
            "before deploying."
        )


def _profiling_enabled(plan: ResolvedRunPlan) -> bool:
    return (
        plan.execution.profiling.enabled and plan.execution.profiling.backend == "torch"
    )


def _status_snapshot(payload: dict[str, object]) -> tuple[bool, str, str]:
    status = payload.get("status", {})
    if not isinstance(status, dict):
        return False, "", ""
    url = str(status.get("url") or "").strip()
    conditions = status.get("conditions") or []
    ready = False
    reason = ""
    if isinstance(conditions, list):
        for condition in conditions:
            if not isinstance(condition, dict):
                continue
            if condition.get("type") != "Ready":
                continue
            ready = str(condition.get("status", "")).lower() == "true"
            reason = ": ".join(
                str(condition[field])
                for field in ("reason", "message")
                if condition.get(field)
            )
            break
    return ready, url, reason


def _auth_disabled(plan: ResolvedRunPlan) -> bool:
    return not bool(plan.deployment.options.get("enable_auth", False))


def _route_authpolicy_name(release_name: str) -> str:
    return f"{release_name}-kserve-route-authn"


def _route_authpolicy_snapshot(
    payload: dict[str, object],
) -> tuple[bool, bool | None, bool | None]:
    spec = payload.get("spec", {})
    status = payload.get("status", {})
    anonymous = False
    accepted: bool | None = None
    enforced: bool | None = None

    if isinstance(spec, dict):
        rules = spec.get("rules", {})
        if isinstance(rules, dict):
            authentication = rules.get("authentication", {})
            if isinstance(authentication, dict):
                for rule in authentication.values():
                    if not isinstance(rule, dict):
                        continue
                    if "anonymous" in rule:
                        anonymous = True
                        break

    if isinstance(status, dict):
        conditions = status.get("conditions") or []
        if isinstance(conditions, list):
            for condition in conditions:
                if not isinstance(condition, dict):
                    continue
                condition_type = str(condition.get("type") or "")
                condition_status = str(condition.get("status") or "").lower() == "true"
                if condition_type == "Accepted":
                    accepted = condition_status
                elif condition_type == "Enforced":
                    enforced = condition_status

    return anonymous, accepted, enforced


def _authpolicy_resource_unavailable(result_stderr: str) -> bool:
    return (
        "the server doesn't have a resource type" in result_stderr
        or "the server does not have a resource type" in result_stderr
        or "no matches for kind" in result_stderr
    )


def _status_label(value: bool | None) -> str:
    if value is None:
        return "n/a"
    return "yes" if value else "no"


def _verify_public_route_auth(plan: ResolvedRunPlan, timeout_seconds: int) -> None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    namespace = plan.deployment.namespace
    authpolicy_name = _route_authpolicy_name(plan.deployment.release_name)
    deadline = time.time() + timeout_seconds
    last_snapshot: tuple[bool, bool | None, bool | None] | None = None

    step(
        f"Waiting for RHOAI route AuthPolicy {authpolicy_name} "
        f"in namespace {namespace} to allow anonymous access"
    )
    detail(f"Timeout: {timeout_seconds}s")

    while time.time() < deadline:
        result = run_command(
            [
                kubectl_cmd,
                "get",
                "authpolicy",
                authpolicy_name,
                "-n",
                namespace,
                "-o",
                "json",
            ],
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            stderr = result.stderr or ""
            if _authpolicy_resource_unavailable(stderr):
                detail(
                    "AuthPolicy resource type is unavailable; skipping anonymous "
                    "route policy status check"
                )
                return
            detail(f"AuthPolicy {authpolicy_name} not published yet")
            time.sleep(5)
            continue

        payload = run_json_command(
            [
                kubectl_cmd,
                "get",
                "authpolicy",
                authpolicy_name,
                "-n",
                namespace,
                "-o",
                "json",
            ]
        )
        snapshot = _route_authpolicy_snapshot(payload)
        if snapshot != last_snapshot:
            anonymous, accepted, enforced = snapshot
            detail(
                "Anonymous auth: "
                f"{'yes' if anonymous else 'no'}, "
                f"accepted: {_status_label(accepted)}, "
                f"enforced: {_status_label(enforced)}"
            )
            last_snapshot = snapshot

        anonymous, _, _ = snapshot
        if anonymous:
            success(
                f"RHOAI route AuthPolicy {authpolicy_name} declares anonymous access"
            )
            return
        time.sleep(5)

    raise CommandError(
        "timed out waiting for the RHOAI route AuthPolicy to allow anonymous access: "
        f"{authpolicy_name}"
    )


def _verify_deployment(plan: ResolvedRunPlan, timeout_seconds: int) -> None:
    kubectl_cmd = require_any_command("oc", "kubectl")
    namespace = plan.deployment.namespace
    release_name = plan.deployment.release_name
    resource = _deployment_resource(plan)
    resource_kind = _deployment_kind(plan)
    deadline = time.time() + timeout_seconds
    last_snapshot: tuple[bool, str, str] | None = None

    step(
        f"Waiting for RHOAI deployment {release_name} in namespace {namespace} to become ready"
    )

    while time.time() < deadline:
        payload = run_json_command(
            [
                kubectl_cmd,
                "get",
                resource,
                release_name,
                "-n",
                namespace,
                "-o",
                "json",
            ]
        )
        snapshot = _status_snapshot(payload)
        if snapshot != last_snapshot:
            ready, url, reason = snapshot
            detail(
                f"Ready: {'yes' if ready else 'no'}, "
                f"status.url: {url or 'not published yet'}, "
                f"status: {reason or 'waiting'}"
            )
            last_snapshot = snapshot

        ready, url, _ = snapshot
        if ready and url:
            success(f"RHOAI deployment {release_name} is ready and published at {url}")
            if _auth_disabled(plan) and _deployment_kind(plan) == "LLMInferenceService":
                _verify_public_route_auth(
                    plan,
                    timeout_seconds=min(
                        timeout_seconds, _PUBLIC_ROUTE_AUTH_TIMEOUT_SECONDS
                    ),
                )
            return
        time.sleep(10)

    raise CommandError(
        f"timed out waiting for {resource_kind} deployment {release_name} to become ready"
    )
