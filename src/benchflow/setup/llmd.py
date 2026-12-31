from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import yaml

from ..cluster import (
    CommandError,
    require_any_command,
    require_command,
    run_command,
    run_json_command,
)
from ..contracts.models import ResolvedRunPlan
from ..repository import clone_repo
from ..ui import detail, step, success

RECIPE_LAYOUT_ISTIO_VERSION = "1.29.2"
ISTIO_SYSTEM_NAMESPACE = "istio-system"
ISTIO_INGRESSGATEWAY_SERVICE_ACCOUNT = "istio-ingressgateway-service-account"


def _empty_state(plan: ResolvedRunPlan) -> dict[str, Any]:
    return {
        "apiVersion": "benchflow.io/v1alpha1",
        "kind": "SetupState",
        "platform": "llm-d",
        "gateway": plan.deployment.gateway,
        "repo_url": plan.deployment.repo_url,
        "repo_ref": plan.deployment.repo_ref,
        "repo_head": "",
        "namespace": plan.deployment.namespace,
        "gateway_dependencies_managed": False,
        "istio_releases_managed": False,
        "patched_istio_crds": [],
        "restorable_manifests": [],
    }


def _persist_state(state: dict[str, Any], state_path: Path | None) -> None:
    if state_path is None:
        return
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def load_setup_state(state_path: Path | None) -> dict[str, Any]:
    if state_path is None or not state_path.exists():
        return {}
    return json.loads(state_path.read_text(encoding="utf-8"))


def _gateway_provider_dir(checkout_root: Path) -> Path:
    return checkout_root / "guides" / "recipes" / "gateway"


def _clone_llmd_repo_source(
    *,
    repo_url: str,
    repo_ref: str,
    workspace_dir: Path | None,
) -> tuple[Path, bool, str]:
    created_tempdir = workspace_dir is None
    checkout_root = (
        workspace_dir
        if workspace_dir is not None
        else Path(tempfile.mkdtemp(prefix="benchflow-llmd-setup-"))
    )
    checkout_dir = checkout_root / "llm-d-repo"
    step(f"Cloning llm-d platform setup sources from {repo_url} at {repo_ref}")
    clone_repo(
        url=repo_url,
        revision=repo_ref,
        output_dir=checkout_dir,
        delete_existing=True,
    )
    head = run_command(
        ["git", "rev-parse", "HEAD"], cwd=checkout_dir, capture_output=True
    ).stdout.strip()
    return checkout_dir, created_tempdir, head


def _clone_llmd_repo(
    plan: ResolvedRunPlan, workspace_dir: Path | None
) -> tuple[Path, bool, str]:
    return _clone_llmd_repo_source(
        repo_url=plan.deployment.repo_url,
        repo_ref=plan.deployment.repo_ref,
        workspace_dir=workspace_dir,
    )


def resolve_llmd_repo_head(
    *,
    repo_url: str,
    repo_ref: str,
    workspace_dir: Path | None = None,
) -> str:
    checkout_dir, created_tempdir, repo_head = _clone_llmd_repo_source(
        repo_url=repo_url,
        repo_ref=repo_ref,
        workspace_dir=workspace_dir,
    )
    try:
        return repo_head
    finally:
        if created_tempdir:
            shutil.rmtree(checkout_dir.parent, ignore_errors=True)


def _namespace_exists(kubectl_cmd: str, namespace: str) -> bool:
    result = run_command(
        [kubectl_cmd, "get", "namespace", namespace, "-o", "name"],
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


def _ensure_namespace(kubectl_cmd: str, namespace: str) -> None:
    if _namespace_exists(kubectl_cmd, namespace):
        return
    run_command([kubectl_cmd, "create", "namespace", namespace])


def _ensure_istio_ingressgateway_anyuid_scc(kubectl_cmd: str) -> None:
    result = run_command(
        [
            kubectl_cmd,
            "get",
            "clusterrole",
            "system:openshift:scc:anyuid",
            "-o",
            "name",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        return

    # Upstream Istio's ingress gateway runs as UID 1337. OpenShift's restricted
    # SCC rejects that fixed UID unless the gateway service account can use anyuid.
    role_binding = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "RoleBinding",
        "metadata": {
            "name": "benchflow-istio-ingressgateway-anyuid",
            "namespace": ISTIO_SYSTEM_NAMESPACE,
            "labels": {
                "app.kubernetes.io/name": "benchflow",
                "app.kubernetes.io/component": "llm-d-setup",
            },
        },
        "roleRef": {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "ClusterRole",
            "name": "system:openshift:scc:anyuid",
        },
        "subjects": [
            {
                "kind": "ServiceAccount",
                "name": ISTIO_INGRESSGATEWAY_SERVICE_ACCOUNT,
                "namespace": ISTIO_SYSTEM_NAMESPACE,
            }
        ],
    }
    run_command(
        [kubectl_cmd, "apply", "-f", "-"],
        input_text=yaml.safe_dump(role_binding, sort_keys=False),
    )


def _gateway_crds(kubectl_cmd: str) -> dict[str, str]:
    inventory = run_json_command(
        [kubectl_cmd, "get", "customresourcedefinitions", "-o", "json"]
    )
    groups = {"gateway.networking.k8s.io", "inference.networking.k8s.io"}
    return {
        item["metadata"]["name"]: item["metadata"]["uid"]
        for item in inventory.get("items", [])
        if item.get("spec", {}).get("group") in groups
    }


def _owned_gateway_crds(state, current):
    if "gateway_crds_before" not in state:
        return {}
    # Re-created API objects and CRDs already installed by the administrator
    # are outside the setup operation's recorded resource identities.
    confirmed = state.get("gateway_crds_created")
    if confirmed is not None:
        return {
            name: uid for name, uid in confirmed.items() if current.get(name) == uid
        }
    return {
        name: uid
        for name, uid in current.items()
        if name not in state["gateway_crds_before"]
    }


def _gateway_dependencies_present(kubectl_cmd: str, repo_ref: str) -> bool:
    required_crds = (
        "gateways.gateway.networking.k8s.io",
        "inferencepools.inference.networking.k8s.io",
    )
    for crd_name in required_crds:
        result = run_command(
            [kubectl_cmd, "get", "crd", crd_name, "-o", "json"],
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            return False
        try:
            payload = json.loads(result.stdout or "{}")
        except json.JSONDecodeError:
            return False
        conditions = payload.get("status", {}).get("conditions", [])
        if not any(
            condition.get("type") == "Established" and condition.get("status") == "True"
            for condition in conditions
            if isinstance(condition, dict)
        ):
            return False
    return True


def _wait_for_gateway_dependencies(
    kubectl_cmd: str, repo_ref: str, *, timeout_seconds: int = 120
) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if _gateway_dependencies_present(kubectl_cmd, repo_ref):
            return
        time.sleep(2)
    raise CommandError(
        "timed out waiting for Gateway API and InferencePool CRDs to become Established"
    )


def _restore_istio_crd_metadata(
    kubectl_cmd: str, snapshots: list[dict[str, Any]]
) -> None:
    for snapshot in snapshots:
        labels = snapshot.get("labels") or {}
        annotations = snapshot.get("annotations") or {}
        patch = {
            "metadata": {
                "labels": {
                    "app.kubernetes.io/managed-by": labels.get(
                        "app.kubernetes.io/managed-by"
                    )
                },
                "annotations": {
                    "meta.helm.sh/release-name": annotations.get(
                        "meta.helm.sh/release-name"
                    ),
                    "meta.helm.sh/release-namespace": annotations.get(
                        "meta.helm.sh/release-namespace"
                    ),
                },
            }
        }
        run_command(
            [
                kubectl_cmd,
                "patch",
                "crd",
                str(snapshot["name"]),
                "--type=merge",
                "-p",
                json.dumps(patch, separators=(",", ":")),
            ],
            check=False,
        )


def _restore_manifest(kubectl_cmd: str, manifest: dict[str, Any]) -> None:
    run_command(
        [kubectl_cmd, "apply", "-f", "-"],
        input_text=yaml.safe_dump(manifest, sort_keys=False),
    )


def _run_gateway_provider_script(gateway_provider_dir: Path, mode: str) -> None:
    run_command(
        ["bash", "./install-gateway-crds.sh", mode],
        cwd=gateway_provider_dir,
    )


def _istio_gateway_api_extension_enabled(kubectl_cmd: str) -> bool:
    result = run_command(
        [
            kubectl_cmd,
            "get",
            "deployment",
            "istiod",
            "-n",
            "istio-system",
            "-o",
            "json",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        return False
    payload = json.loads(result.stdout or "{}")
    containers = (
        payload.get("spec", {})
        .get("template", {})
        .get("spec", {})
        .get("containers", [])
    )
    for container in containers:
        if not isinstance(container, dict):
            continue
        for env_var in container.get("env", []) or []:
            if not isinstance(env_var, dict):
                continue
            if str(env_var.get("name") or "").strip() != (
                "ENABLE_GATEWAY_API_INFERENCE_EXTENSION"
            ):
                continue
            return str(env_var.get("value") or "").strip().lower() in {
                "1",
                "true",
                "yes",
            }
    return False


def _ensure_preinstalled_istio_for_recipe_layout(kubectl_cmd: str) -> None:
    if not _istio_gateway_api_extension_enabled(kubectl_cmd):
        raise CommandError(
            "current llm-d refs require Istio to be preinstalled outside BenchFlow "
            "with ENABLE_GATEWAY_API_INFERENCE_EXTENSION=true; install it with "
            "istioctl before using gateway=istio"
        )
    _wait_for_istiod(kubectl_cmd, timeout_seconds=120)


def validate_shared_llmd_prerequisites(plan: ResolvedRunPlan) -> dict[str, Any]:
    """Validate existing prerequisites without replacing the installed platform."""
    kubectl_cmd = require_any_command("oc", "kubectl")
    if not _gateway_dependencies_present(kubectl_cmd, plan.deployment.repo_ref):
        raise CommandError(
            "llm-d requires preinstalled, established Gateway API and InferencePool "
            "CRDs for sealed and shared-platform runs"
        )
    if plan.deployment.gateway == "istio":
        _ensure_preinstalled_istio_for_recipe_layout(kubectl_cmd)
    elif plan.deployment.gateway != "standalone":
        raise CommandError(f"unsupported llm-d gateway: {plan.deployment.gateway}")
    return _empty_state(plan)


def _wait_for_istiod(kubectl_cmd: str, timeout_seconds: int) -> None:
    run_command(
        [
            kubectl_cmd,
            "wait",
            "--for=condition=available",
            "deployment/istiod",
            "-n",
            "istio-system",
            f"--timeout={timeout_seconds}s",
        ]
    )


def _istiod_present(kubectl_cmd: str) -> bool:
    result = run_command(
        [
            kubectl_cmd,
            "get",
            "deployment",
            "istiod",
            "-n",
            "istio-system",
            "-o",
            "name",
        ],
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


def _download_istio_install_script(target_path: Path) -> None:
    try:
        with urlopen("https://istio.io/downloadIstio", timeout=60) as response:
            target_path.write_bytes(response.read())
    except URLError as exc:
        raise CommandError(
            "failed to download the official Istio installer from https://istio.io/downloadIstio"
        ) from exc


def _with_env(base: dict[str, str], extra: dict[str, str]) -> dict[str, str]:
    env = dict(base)
    env.update(extra)
    return env


def _download_istioctl(workspace_dir: Path) -> Path:
    install_script = workspace_dir / "downloadIstio"
    _download_istio_install_script(install_script)
    run_command(
        ["bash", str(install_script)],
        cwd=workspace_dir,
        env=_with_env(os.environ, {"ISTIO_VERSION": RECIPE_LAYOUT_ISTIO_VERSION}),
    )
    istioctl_path = (
        workspace_dir / f"istio-{RECIPE_LAYOUT_ISTIO_VERSION}" / "bin" / "istioctl"
    )
    if not istioctl_path.exists():
        raise CommandError(
            f"expected istioctl not found after download: {istioctl_path}"
        )
    return istioctl_path


def _install_recipe_layout_istio(kubectl_cmd: str) -> None:
    tempdir = Path(tempfile.mkdtemp(prefix="benchflow-istioctl-"))
    try:
        istioctl_path = _download_istioctl(tempdir)
        run_command(
            [
                str(istioctl_path),
                "install",
                "-y",
                "--set",
                "values.pilot.env.ENABLE_GATEWAY_API_INFERENCE_EXTENSION=true",
            ]
        )
        _wait_for_istiod(kubectl_cmd, timeout_seconds=120)
        if not _istio_gateway_api_extension_enabled(kubectl_cmd):
            raise CommandError(
                "Istio installed but ENABLE_GATEWAY_API_INFERENCE_EXTENSION was not enabled"
            )
    finally:
        shutil.rmtree(tempdir, ignore_errors=True)


def _uninstall_recipe_layout_istio() -> None:
    tempdir = Path(tempfile.mkdtemp(prefix="benchflow-istioctl-"))
    try:
        istioctl_path = _download_istioctl(tempdir)
        run_command([str(istioctl_path), "uninstall", "--purge", "-y"])
    finally:
        shutil.rmtree(tempdir, ignore_errors=True)


def setup_llmd(
    plan: ResolvedRunPlan,
    *,
    workspace_dir: Path | None = None,
    state_path: Path | None = None,
    previous=None,
    checkpoint=None,
) -> dict[str, Any]:
    gateway = str(plan.deployment.gateway or "").strip()
    if gateway not in {"istio", "standalone"}:
        raise CommandError(
            "llm-d setup currently supports gateway=istio or "
            f"gateway=standalone, got {plan.deployment.gateway}"
        )

    if replay := getattr(plan, "replay", None):
        # The provider scripts can install additional remote manifests and Istio.
        # A sealed run uses the cluster's preinstalled Gateway/Inference APIs.
        state = {**validate_shared_llmd_prerequisites(plan), **(previous or {})}
        state["repo_head"] = replay.git["commit"]
        _persist_state(state, state_path)
        if checkpoint:
            checkpoint(dict(state))
        return state

    require_command("bash")
    require_command("git")
    kubectl_cmd = require_any_command("oc", "kubectl")

    state = {**_empty_state(plan), **(previous or {})}

    def save():
        _persist_state(state, state_path)
        if checkpoint:
            checkpoint(dict(state))

    save()
    checkout_dir, created_tempdir, repo_head = _clone_llmd_repo(plan, workspace_dir)
    try:
        gateway_provider_dir = _gateway_provider_dir(checkout_dir)
        if not gateway_provider_dir.exists():
            raise CommandError(
                f"expected llm-d gateway setup directory not found: {gateway_provider_dir}"
            )
        detail(f"Gateway setup directory: {gateway_provider_dir}")
        state["repo_head"] = repo_head
        save()
        if not _gateway_dependencies_present(kubectl_cmd, plan.deployment.repo_ref):
            step("Installing Gateway API and GAIE CRDs")
            state["gateway_dependencies_managed"] = True
            if "gateway_crds_before" not in state:
                state["gateway_crds_before"] = _gateway_crds(kubectl_cmd)
            save()
            _run_gateway_provider_script(gateway_provider_dir, "apply")
            _wait_for_gateway_dependencies(kubectl_cmd, plan.deployment.repo_ref)
        if state["gateway_dependencies_managed"]:
            state["gateway_crds_created"] = _owned_gateway_crds(
                state, _gateway_crds(kubectl_cmd)
            )
            save()
        if gateway == "standalone":
            success("llm-d standalone platform prerequisites are ready")
            return state

        _ensure_namespace(kubectl_cmd, ISTIO_SYSTEM_NAMESPACE)
        _ensure_istio_ingressgateway_anyuid_scc(kubectl_cmd)
        if _istiod_present(kubectl_cmd):
            _ensure_preinstalled_istio_for_recipe_layout(kubectl_cmd)
        else:
            state["istio_releases_managed"] = True
            save()
            _install_recipe_layout_istio(kubectl_cmd)
        success("llm-d platform prerequisites are ready")
        return state
    finally:
        if created_tempdir:
            shutil.rmtree(checkout_dir.parent, ignore_errors=True)


def teardown_llmd(
    plan: ResolvedRunPlan | None,
    state: dict[str, Any],
    *,
    workspace_dir: Path | None = None,
) -> None:
    if not state or state.get("platform") != "llm-d":
        detail("No llm-d setup state found; skipping teardown")
        return
    gateway = str(
        state.get("gateway")
        or (plan.deployment.gateway if plan is not None else "")
        or "istio"
    ).strip()
    if gateway not in {"istio", "standalone"}:
        detail(f"Skipping llm-d teardown because gateway={gateway} is not managed here")
        return

    kubectl_cmd = require_any_command("oc", "kubectl")
    if gateway == "istio" and state.get("istio_releases_managed"):
        step("Removing upstream Istio installed during llm-d setup")
        _uninstall_recipe_layout_istio()
    patched_crds = list(state.get("patched_istio_crds") or [])
    if patched_crds:
        step("Restoring original Istio CRD metadata")
        _restore_istio_crd_metadata(kubectl_cmd, patched_crds)

    if state.get("gateway_dependencies_managed"):
        for name in sorted(_owned_gateway_crds(state, _gateway_crds(kubectl_cmd))):
            run_command(
                [
                    kubectl_cmd,
                    "delete",
                    "customresourcedefinition",
                    name,
                    "--ignore-not-found",
                    "--wait=true",
                ]
            )

    restorable_manifests = list(state.get("restorable_manifests") or [])
    if restorable_manifests:
        step("Restoring previously removed Service Mesh resources")
        for manifest in restorable_manifests:
            _restore_manifest(kubectl_cmd, manifest)

    success("llm-d platform setup has been torn down")
