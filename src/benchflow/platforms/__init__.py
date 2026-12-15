"""Platform-specific rendering and readiness for an owned deployment."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING
from pathlib import Path
import json

import yaml

from ..cluster import require_any_command, run_command
from ..features.collection import (
    ArtifactCollector,
    CollectionContext,
    LMCacheMetrics,
    RuntimeDirectories,
    StorageDiagnostics,
    TorchProfiles,
    Traces,
)
from ..contracts import ValidationError
from ..contracts.deployment import DeploymentSource
from ..renderers.deployment import render_runtime_pvc_manifests


if TYPE_CHECKING:
    from .request import PlatformRequest


def _workload_status(plan, kind, name):
    result = run_command(
        [
            require_any_command("oc", "kubectl"),
            "get",
            kind,
            name,
            "-n",
            plan.deployment.namespace,
            "--ignore-not-found",
            "-o",
            "json",
        ],
        capture_output=True,
    )
    return json.loads(result.stdout) if result.stdout.strip() else {}


class Platform(ABC):
    manages_prerequisites = True
    manifest_resources: tuple[str, ...] = ()
    snapshot_resources: tuple[str, ...] = ()
    collectors: tuple[ArtifactCollector, ...] = (
        RuntimeDirectories(),
        LMCacheMetrics(),
        StorageDiagnostics(),
        Traces(),
    )

    def setup_key(self, plan: DeploymentSource | PlatformRequest) -> str:
        return f"{plan.deployment.platform}:{plan.deployment.mode}"

    def setup(
        self,
        plan,
        *,
        workspace_dir=None,
        state_path=None,
        previous=None,
        checkpoint=None,
    ) -> dict:
        return {}

    def reset(self, plan, state, *, workspace_dir=None) -> None:
        """Remove the shared prerequisites installed by this platform."""

    def render_needs_target(self, plan: DeploymentSource) -> bool:
        return False

    def extra_manifest_scopes(self, plan):
        return ()

    def release_aliases(self, plan, kubectl) -> tuple[str, ...]:
        return ()

    def collect(self, context: CollectionContext):
        evidence = {"profiling_pods": [], "profiling_files": 0, "runtime_artifacts": []}
        for collector in self.collectors:
            evidence.update(collector.collect(context))
        return evidence

    @abstractmethod
    def documents(self, plan: DeploymentSource, output: Path) -> list[dict]: ...

    @abstractmethod
    def wait_ready(self, plan: DeploymentSource, timeout: int) -> None: ...

    @abstractmethod
    def is_serving(self, plan: DeploymentSource) -> bool:
        """Read current serving readiness once. API failures must propagate."""

    def after_create(self, plan: DeploymentSource, resource: dict) -> None:
        """Wait for a prerequisite before creating further resources."""

    def prepare_apply(self, plan: DeploymentSource) -> None:
        from ..lmcache import require_lmcache

        require_lmcache(plan, require_any_command("oc", "kubectl"))

    def prepare_delete(self, plan: DeploymentSource) -> None:
        """Clean configured node-local storage while the workload is still available."""

    def render(self, plan: DeploymentSource, output: Path) -> list[dict]:
        output.mkdir(parents=True, exist_ok=True)
        docs = self.documents(plan, output)
        if lock := getattr(plan, "replay", None):
            from ..replay.images import apply_image_pins

            apply_image_pins(docs, lock.images)
        for doc in docs:
            if doc["kind"] not in {"ClusterRole", "ClusterRoleBinding"}:
                doc["metadata"].setdefault("namespace", plan.deployment.namespace)
        (output / "deployment.yaml").write_text(
            yaml.safe_dump_all(docs, sort_keys=False)
        )
        return docs


class LlmdPlatform(Platform):
    manifest_resources = ("gateways", "httproutes", "inferencepool", "envoyfilters")
    snapshot_resources = ("gateways", "httproutes")

    def setup_key(self, plan):
        return f"llm-d:{plan.deployment.repo_ref}:{plan.deployment.gateway}"

    def setup(
        self,
        plan,
        *,
        workspace_dir=None,
        state_path=None,
        previous=None,
        checkpoint=None,
    ):
        from ..setup import setup_llmd

        return setup_llmd(
            plan,
            workspace_dir=workspace_dir,
            state_path=state_path,
            previous=previous,
            checkpoint=checkpoint,
        )

    def reset(self, plan, state, *, workspace_dir=None):
        from ..setup import teardown_llmd

        teardown_llmd(plan, state, workspace_dir=workspace_dir)

    def render_needs_target(self, plan):
        # OpenShift assigns hostPath pods SCC ranges on the selected target.
        return bool(plan.deployment.runtime.host_paths)

    def extra_manifest_scopes(self, plan):
        from ..serving_diagnostics import (
            diagnostics_enabled,
            gateway_access_log_manifest,
        )

        if diagnostics_enabled(plan):
            doc = gateway_access_log_manifest(plan)
            return (
                (
                    doc["metadata"].get("namespace", plan.deployment.namespace),
                    "envoyfilters",
                ),
            )
        return ()

    def release_aliases(self, plan, kubectl):
        from ..llmd_epp import resolve_llmd_epp_identity

        return resolve_llmd_epp_identity(
            plan.deployment.namespace,
            plan.deployment.release_name,
            plan.deployment.gateway,
            kubectl,
        ).release_aliases

    def prepare_apply(self, plan):
        from ..deploy.llmd import _validate_managed_hostpath_runtime

        super().prepare_apply(plan)
        _validate_managed_hostpath_runtime(plan, require_any_command("oc", "kubectl"))

    def documents(self, plan, output):
        from ..deploy.llmd import render_llmd

        return render_llmd(plan, output)

    def wait_ready(self, plan, timeout):
        from ..deploy.llmd import _verify_deployment

        _verify_deployment(plan, timeout)

    def is_serving(self, plan):
        from ..deploy.llmd import readiness

        return readiness(plan, require_any_command("oc", "kubectl")).ready

    def prepare_delete(self, plan):
        from ..cleanup.llmd import (
            _delete_runtime_host_path_contents,
            _delete_storage_offloading_host_path_contents,
        )

        binary = require_any_command("oc", "kubectl")
        selector = f"benchflow.io/release={plan.deployment.release_name}"
        _delete_runtime_host_path_contents(plan, binary, selector)
        _delete_storage_offloading_host_path_contents(plan, binary, selector)


class RhoaiPlatform(Platform):
    manifest_resources = (
        "servingruntimes",
        "inferenceservices",
        "llminferenceservices",
        "gateways",
        "httproutes",
        "inferencepool",
    )
    snapshot_resources = (
        "gateways",
        "httproutes",
        "inferenceservices",
        "llminferenceservices",
    )
    collectors = (*Platform.collectors, TorchProfiles())

    def extra_manifest_scopes(self, plan):
        from ..rhoai_gateway import RHOAI_GATEWAY_NAMESPACE

        return (
            ((RHOAI_GATEWAY_NAMESPACE, "gateways"),)
            if self.render_needs_target(plan)
            else ()
        )

    def setup_key(self, plan):
        return f"rhoai:{plan.deployment.platform_version.strip() or 'unknown'}"

    def setup(
        self,
        plan,
        *,
        workspace_dir=None,
        state_path=None,
        previous=None,
        checkpoint=None,
    ):
        from ..setup import setup_rhoai

        return setup_rhoai(
            plan, state_path=state_path, previous=previous, checkpoint=checkpoint
        )

    def reset(self, plan, state, *, workspace_dir=None):
        from ..setup import teardown_rhoai

        teardown_rhoai(plan, state)

    def render_needs_target(self, plan):
        return plan.deployment.target.resource_kind == "LLMInferenceService"

    def prepare_apply(self, plan):
        from ..deploy.rhoai import _require_rhoai_inference_pool_api

        if getattr(plan, "replay", None):
            from ..replay.rhoai import verify_rhoai

            verify_rhoai(plan)
        super().prepare_apply(plan)
        if plan.deployment.target.resource_kind == "LLMInferenceService":
            _require_rhoai_inference_pool_api(require_any_command("oc", "kubectl"))

    def documents(self, plan, output):
        from ..deploy.rhoai import _profiling_enabled
        from ..renderers.deployment import (
            render_rhoai_manifest,
            render_rhoai_profiler_configmap,
        )
        from ..rhoai_gateway import (
            load_rhoai_gateway_configuration,
            render_rhoai_release_gateway,
        )
        from ..rhoai_mooncake import render_rhoai_mooncake_manifests

        docs = list(render_runtime_pvc_manifests(plan))
        if plan.deployment.target.resource_kind == "LLMInferenceService":
            config = load_rhoai_gateway_configuration(
                require_any_command("oc", "kubectl")
            )
            docs.append(render_rhoai_release_gateway(plan, config))
        docs.extend(render_rhoai_mooncake_manifests(plan))
        if _profiling_enabled(plan):
            docs.append(render_rhoai_profiler_configmap(plan))
        return docs + [render_rhoai_manifest(plan)]

    def wait_ready(self, plan, timeout):
        from ..deploy.rhoai import _verify_deployment

        _verify_deployment(plan, timeout)

    def after_create(self, plan, resource):
        from ..rhoai_gateway import wait_for_rhoai_gateway_ready
        from ..rhoai_mooncake import mooncake_master_name

        kind, meta = resource["kind"], resource["metadata"]
        if kind == "Gateway":
            wait_for_rhoai_gateway_ready(
                require_any_command("oc", "kubectl"),
                namespace=meta["namespace"],
                name=meta["name"],
                timeout_seconds=900,
            )
        elif kind == "Deployment" and meta["name"] == mooncake_master_name(plan):
            run_command(
                [
                    require_any_command("oc", "kubectl"),
                    "rollout",
                    "status",
                    f"deployment/{meta['name']}",
                    "-n",
                    meta["namespace"],
                    "--timeout=900s",
                ]
            )

    def is_serving(self, plan):
        from ..deploy.rhoai import _deployment_kind, _status_snapshot

        ready, url, _ = _status_snapshot(
            _workload_status(plan, _deployment_kind(plan), plan.deployment.release_name)
        )
        return ready and bool(url)

    def prepare_delete(self, plan):
        from ..cleanup.rhoai import (
            _clean_mooncake_store,
            _clean_runtime_host_path_contents,
        )
        from .rhoai_dra import gpu_claim

        if gpu_claim(plan):
            # The owner cleans its recorded nodes after all model pods have stopped.
            return

        binary = require_any_command("oc", "kubectl")
        _clean_runtime_host_path_contents(
            plan, kubectl_cmd=binary, namespace=plan.deployment.namespace
        )
        _clean_mooncake_store(
            plan, kubectl_cmd=binary, namespace=plan.deployment.namespace
        )


class VllmPlatform(Platform):
    manages_prerequisites = False

    def prepare_apply(self, plan):
        from ..profiling.py_spy import SERVICE_ACCOUNT, enabled

        super().prepare_apply(plan)
        if enabled(plan):
            namespace = plan.deployment.namespace
            account = run_command(
                [
                    require_any_command("oc", "kubectl"),
                    "get",
                    "serviceaccount",
                    SERVICE_ACCOUNT,
                    "-n",
                    namespace,
                    "--ignore-not-found",
                    "-o",
                    "name",
                ],
                capture_output=True,
            )
            if not account.stdout.strip():
                raise ValidationError(
                    f"py-spy needs service account {SERVICE_ACCOUNT} in target namespace {namespace}. "
                    "Run bflow bootstrap namespace for this workload namespace."
                )

    def documents(self, plan, output):
        from ..renderers.deployment import render_vllm_manifests

        return [*render_runtime_pvc_manifests(plan), *render_vllm_manifests(plan)]

    def is_serving(self, plan):
        from ..renderers.deployment import vllm_deployment_name, vllm_workload_kind

        obj = _workload_status(
            plan, vllm_workload_kind(plan), vllm_deployment_name(plan)
        )
        if not obj or obj["metadata"].get("deletionTimestamp"):
            return False
        replicas = obj.get("spec", {}).get("replicas", 1)
        return (
            replicas > 0 and obj.get("status", {}).get("readyReplicas", 0) >= replicas
        )

    def wait_ready(self, plan, timeout):
        from ..deploy.vllm import _verify_workload
        from ..renderers.deployment import vllm_deployment_name, vllm_workload_kind

        _verify_workload(
            plan.deployment.namespace,
            vllm_workload_kind(plan),
            vllm_deployment_name(plan),
            require_any_command("oc", "kubectl"),
            timeout,
        )


_PLATFORMS = {"llm-d": LlmdPlatform(), "rhoai": RhoaiPlatform(), "vllm": VllmPlatform()}


def platform_for(plan: DeploymentSource | PlatformRequest) -> Platform:
    return named_platform(plan.deployment.platform)


def named_platform(name: str) -> Platform:
    try:
        return _PLATFORMS[name]
    except KeyError as exc:
        raise ValidationError(f"Unsupported deployment platform {name!r}") from exc
