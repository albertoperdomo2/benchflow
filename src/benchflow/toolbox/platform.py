from __future__ import annotations

from pathlib import Path
from typing import Any
import json

from ..cluster import require_any_command, resolve_target_base_url, use_kubeconfig
from ..contracts import ExecutionContext, ResolvedRunPlan, ValidationError
from ..contracts.platform import PlatformTarget
from ..features.services import SERVICES, LMCACHE, active_services
from ..platforms import named_platform, platform_for
from ..platform_state import (
    base_setup_key_for_plan,
    clear_cluster_platform_state,
    load_cluster_platform_state,
    persist_cluster_platform_state,
    platform_prepare_lock,
    records_ownership,
    setup_key_for_plan,
    teardown_state_digest,
    validate_teardown_ownership,
)
from ..setup import (
    load_setup_state,
    resolve_llmd_repo_head,
    validate_shared_llmd_prerequisites,
)
from ..ui import detail, step


def _write_state_path(state_path: Path | None, state: dict[str, Any]) -> None:
    if state_path is None:
        return
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def _prepare_shared_services(
    plan: ResolvedRunPlan,
    kubectl_cmd: str,
    state: dict[str, Any],
    *,
    requested_key: str,
    state_path: Path | None,
    replace_cache: bool,
) -> dict[str, Any]:
    state = {**state, "base_setup_key": base_setup_key_for_plan(plan)}
    state.pop("installing", None)
    namespace = plan.target_cluster.coordination_namespace
    active = {service.name: service for service in active_services(plan)}
    previous = set(state.get("shared_services", []))
    if state.get("lmcache"):
        previous.add("lmcache")
    # Keep both the previous and intended services recoverable through a failure.
    state["shared_services"] = sorted(previous | active.keys())
    if LMCACHE.name in active:
        state["lmcache"] = {"name": "benchflow-lmcache", "setup_key": requested_key}
    persist_cluster_platform_state(
        kubectl_cmd, namespace, {"installed_key": "", "setup_state": dict(state)}
    )
    _write_state_path(state_path, state)
    for service in SERVICES:
        if service.name in previous - active.keys() or (
            replace_cache and service is LMCACHE and service.name in active
        ):
            service.remove(kubectl_cmd, namespace)
        if service.name in active:
            service.ensure(plan, kubectl_cmd)
    if LMCACHE.name not in active:
        state.pop("lmcache", None)
    state["shared_services"] = sorted(active)
    persist_cluster_platform_state(
        kubectl_cmd, namespace, {"installed_key": requested_key, "setup_state": state}
    )
    _write_state_path(state_path, state)
    return state


def _reset_platform_for_state(
    plan: ResolvedRunPlan,
    setup_state: dict[str, Any],
    *,
    workspace_dir: Path | None = None,
) -> None:
    platform = str(setup_state.get("platform") or "").strip()
    if platform in {"", "unknown"}:
        return
    validate_teardown_ownership(setup_state)
    kubectl = require_any_command("oc", "kubectl")
    persist_cluster_platform_state(
        kubectl,
        plan.target_cluster.coordination_namespace,
        {"installed_key": "", "setup_state": setup_state},
    )
    owned_services = set(setup_state.get("shared_services", []))
    if setup_state.get("lmcache"):
        owned_services.add(LMCACHE.name)
    for service in SERVICES:
        if service.name in owned_services:
            service.remove(kubectl, plan.target_cluster.coordination_namespace)
    for name in ("llm-d", "rhoai") if platform == "mixed" else (platform,):
        named_platform(name).reset(
            None if isinstance(plan, PlatformTarget) else plan,
            setup_state,
            workspace_dir=workspace_dir,
        )


def _ensure_llmd_main_repo_head(
    plan: ResolvedRunPlan,
    kubectl_cmd: str,
    installed_key: str,
    setup_state: dict[str, Any],
    *,
    workspace_dir: Path | None = None,
) -> dict[str, Any]:
    if plan.deployment.platform != "llm-d":
        return setup_state
    if str(plan.deployment.repo_ref or "").strip() != "main":
        return setup_state
    if str(setup_state.get("repo_head") or "").strip():
        return setup_state

    repo_head = resolve_llmd_repo_head(
        repo_url=plan.deployment.repo_url,
        repo_ref=plan.deployment.repo_ref,
        workspace_dir=workspace_dir,
    )
    setup_state = {
        **setup_state,
        "platform": "llm-d",
        "repo_url": plan.deployment.repo_url,
        "repo_ref": plan.deployment.repo_ref,
        "repo_head": repo_head,
        "gateway": plan.deployment.gateway,
    }
    persist_cluster_platform_state(
        kubectl_cmd,
        plan.target_cluster.coordination_namespace,
        {
            "installed_key": installed_key,
            "setup_state": setup_state,
        },
    )
    return setup_state


def resolve_target_url(
    plan: ResolvedRunPlan,
    *,
    target_url: str | None = None,
    endpoint_path: str | None = None,
) -> tuple[str, str]:
    resolved_path = endpoint_path or plan.deployment.target.path
    if target_url:
        return target_url, resolved_path
    if plan.deployment.target.discovery == "static":
        return resolve_target_base_url(
            plan.deployment.target, plan.deployment.namespace
        ), resolved_path
    with use_kubeconfig(plan.target_cluster.kubeconfig):
        base_url = resolve_target_base_url(
            plan.deployment.target, plan.deployment.namespace
        )
    return base_url, resolved_path


def setup_platform(
    plan: ResolvedRunPlan,
    *,
    context: ExecutionContext | None = None,
) -> dict[str, Any]:
    workspace_dir = context.workspace_dir if context is not None else None
    state_path = context.state_path if context is not None else None

    with use_kubeconfig(plan.target_cluster.kubeconfig):
        if platform_for(plan).manages_prerequisites:
            kubectl_cmd = require_any_command("oc", "kubectl")
            requested_key = setup_key_for_plan(plan)
            holder_identity = (
                context.execution_name if context is not None else ""
            ) or plan.metadata.name
            with platform_prepare_lock(
                kubectl_cmd,
                plan.target_cluster.coordination_namespace,
                holder_identity=holder_identity,
            ):
                cluster_state = load_cluster_platform_state(
                    kubectl_cmd, plan.target_cluster.coordination_namespace
                )
                installed_key = str(cluster_state.get("installed_key") or "").strip()
                installed_setup_state = dict(cluster_state.get("setup_state") or {})
                if installed_setup_state.get("installing") and not records_ownership(
                    installed_setup_state
                ):
                    # The setup failed before it changed the cluster. It must not
                    # block the runs of other teams.
                    installed_setup_state = {}

                if (
                    plan.deployment.platform == "llm-d"
                    and installed_key
                    and installed_setup_state.get("platform") == "rhoai"
                    and not LMCACHE.identity(plan)
                ):
                    # Reuse existing Gateway API and Istio without uninstalling
                    # RHOAI or replacing its shared platform ownership record.
                    step("Validating shared llm-d prerequisites alongside RHOAI")
                    state = validate_shared_llmd_prerequisites(plan)
                    services = active_services(plan)
                    previous = set(installed_setup_state.get("shared_services", []))
                    if installed_setup_state.get("lmcache"):
                        previous.add(LMCACHE.name)
                    owned = previous | {service.name for service in services}
                    if owned != previous:
                        persist_cluster_platform_state(
                            kubectl_cmd,
                            plan.target_cluster.coordination_namespace,
                            {
                                "installed_key": installed_key,
                                "setup_state": {
                                    **installed_setup_state,
                                    "shared_services": sorted(owned),
                                },
                            },
                        )
                    for service in services:
                        service.ensure(plan, kubectl_cmd)
                    _write_state_path(state_path, state)
                    return state

                if plan.deployment.platform == "llm-d" and getattr(
                    plan, "replay", None
                ):
                    # Changing a recipe commit can leave an existing gateway fully
                    # usable. Preserve the installer ownership for eventual teardown.
                    if (installed_key and not installed_setup_state) or (
                        installed_setup_state
                        and (
                            installed_setup_state.get("installing")
                            or installed_setup_state.get("platform") != "llm-d"
                        )
                    ):
                        raise ValidationError(
                            "Reconcile the existing platform with bflow platform before this sealed llm-d run"
                        )
                    state = platform_for(plan).setup(
                        plan, previous=installed_setup_state
                    )
                    return _prepare_shared_services(
                        plan,
                        kubectl_cmd,
                        state,
                        requested_key=requested_key,
                        state_path=state_path,
                        replace_cache=installed_key != requested_key
                        and bool(LMCACHE.identity(plan)),
                    )

                if installed_key == requested_key and installed_setup_state:
                    installed_setup_state = _ensure_llmd_main_repo_head(
                        plan,
                        kubectl_cmd,
                        installed_key,
                        installed_setup_state,
                        workspace_dir=workspace_dir,
                    )
                    detail(
                        f"Platform prerequisites already match setup key {requested_key}"
                    )
                    for service in active_services(plan):
                        service.ensure(plan, kubectl_cmd)
                    _write_state_path(state_path, installed_setup_state)
                    return installed_setup_state

                # A cache change should not reinstall RHOAI operators or the
                # llm-d gateway. Kueue drains the previous setup-key wave first.
                installed_base_key = (
                    installed_setup_state.get("base_setup_key")
                    or installed_key.partition("|")[0]
                )
                if (
                    installed_setup_state
                    and not installed_setup_state.get("installing")
                    and installed_base_key == base_setup_key_for_plan(plan)
                ):
                    return _prepare_shared_services(
                        plan,
                        kubectl_cmd,
                        installed_setup_state,
                        requested_key=requested_key,
                        state_path=state_path,
                        replace_cache=True,
                    )

                resuming = installed_setup_state.get(
                    "installing"
                ) == base_setup_key_for_plan(plan)
                if installed_setup_state and not resuming:
                    current_platform = str(
                        installed_setup_state.get("platform") or "unknown"
                    )
                    step(
                        f"Resetting current platform prerequisites ({current_platform}) before switching to {requested_key}"
                    )
                    _reset_platform_for_state(
                        plan,
                        installed_setup_state,
                        workspace_dir=workspace_dir,
                    )
                    clear_cluster_platform_state(
                        kubectl_cmd, plan.target_cluster.coordination_namespace
                    )

                def checkpoint(progress):
                    progress = {**progress, "installing": base_setup_key_for_plan(plan)}
                    persist_cluster_platform_state(
                        kubectl_cmd,
                        plan.target_cluster.coordination_namespace,
                        {"installed_key": "", "setup_state": progress},
                    )

                state = platform_for(plan).setup(
                    plan,
                    workspace_dir=workspace_dir,
                    state_path=state_path,
                    previous=installed_setup_state if resuming else None,
                    checkpoint=checkpoint,
                )

                return _prepare_shared_services(
                    plan,
                    kubectl_cmd,
                    state,
                    requested_key=requested_key,
                    state_path=state_path,
                    replace_cache=bool(LMCACHE.identity(plan)),
                )
        detail(
            f"No platform setup implemented for {plan.deployment.platform}; continuing without changes"
        )
        return {}


def cleanup_lmcache(
    plan: ResolvedRunPlan,
    *,
    context: ExecutionContext | None = None,
) -> None:
    """Remove this execution's cache tier while preserving the base platform."""
    if not LMCACHE.identity(plan):
        return
    with use_kubeconfig(plan.target_cluster.kubeconfig):
        kubectl_cmd = require_any_command("oc", "kubectl")
        holder = (context.execution_name if context is not None else "") or (
            f"{plan.metadata.name}-{plan.deployment.release_name}"
        )
        with platform_prepare_lock(
            kubectl_cmd,
            plan.target_cluster.coordination_namespace,
            holder_identity=holder,
        ):
            cluster_state = load_cluster_platform_state(
                kubectl_cmd, plan.target_cluster.coordination_namespace
            )
            state = dict(cluster_state.get("setup_state") or {})
            owner = state.get("lmcache") or {}
            if owner.get("setup_key") != setup_key_for_plan(plan):
                detail(
                    "No LMCache service owned by this execution; skipping cache cleanup"
                )
                return
            # Failed deletion or GPU reconciliation must leave recoverable state,
            # rather than advertise a ready platform with lingering cache pods.
            persist_cluster_platform_state(
                kubectl_cmd,
                plan.target_cluster.coordination_namespace,
                {"installed_key": "", "setup_state": state},
            )
            LMCACHE.remove(kubectl_cmd, plan.target_cluster.coordination_namespace)
            state.pop("lmcache")
            state["shared_services"] = [
                s for s in state.get("shared_services", []) if s != LMCACHE.name
            ]
            persist_cluster_platform_state(
                kubectl_cmd,
                plan.target_cluster.coordination_namespace,
                {
                    "installed_key": "|".join(
                        part
                        for part in setup_key_for_plan(plan).split("|")
                        if not part.startswith("lmcache:")
                    ),
                    "setup_state": state,
                },
            )


def teardown_platform(
    plan: ResolvedRunPlan | PlatformTarget,
    state: dict[str, Any],
    *,
    context: ExecutionContext | None = None,
) -> str | None:
    workspace_dir = context.workspace_dir if context is not None else None
    if not state and context is not None and context.state_path is not None:
        state = load_setup_state(context.state_path)

    target_only = isinstance(plan, PlatformTarget)
    with use_kubeconfig(plan.target_cluster.kubeconfig):
        if target_only or platform_for(plan).manages_prerequisites:
            kubectl_cmd = require_any_command("oc", "kubectl")
            holder_identity = (
                context.execution_name if context is not None else ""
            ) or ("" if target_only else plan.metadata.name)
            with platform_prepare_lock(
                kubectl_cmd,
                plan.target_cluster.coordination_namespace,
                holder_identity=holder_identity,
            ):
                cluster_state = load_cluster_platform_state(
                    kubectl_cmd,
                    plan.target_cluster.coordination_namespace,
                    **({"include_uid": True} if target_only else {}),
                )
                current_state = dict(cluster_state.get("setup_state") or {}) or dict(
                    state or {}
                )
                platform = str(current_state.get("platform") or "").strip()
                if target_only:
                    if not current_state and not cluster_state.get("installed_key"):
                        return None
                    try:
                        current_digest = teardown_state_digest(cluster_state)
                    except ValidationError as exc:
                        return str(exc)
                    if current_digest != plan.expected_setup_digest:
                        return "The installed platform changed while teardown was waiting. Its replacement was preserved. Inspect platform status before requesting teardown again."
                if (
                    not target_only
                    and platform in {"llm-d", "rhoai"}
                    and platform != plan.deployment.platform
                ):
                    detail(
                        f"Preserving the installed {platform} platform during teardown"
                    )
                    return
                if platform in {"llm-d", "rhoai", "mixed"}:
                    _reset_platform_for_state(
                        plan,
                        current_state,
                        workspace_dir=workspace_dir,
                    )
                    clear_cluster_platform_state(
                        kubectl_cmd, plan.target_cluster.coordination_namespace
                    )
                    return
                detail("No shared platform state found; skipping platform teardown")
                return
        detail(
            f"No platform teardown implemented for {plan.deployment.platform}; cleanup removed only scenario resources"
        )
