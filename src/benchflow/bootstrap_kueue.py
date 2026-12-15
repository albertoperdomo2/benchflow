from __future__ import annotations

import time

from .install import BootstrapContext
from .cluster import CommandError
from .kueue import REMOTE_CAPACITY_CONTROLLER_DEPLOYMENT
from .ui import step, success


def kueue_crds_present(ctx: BootstrapContext) -> bool:
    return all(
        ctx._resource_exists("get", "crd", name)
        for name in (
            "admissionchecks.kueue.x-k8s.io",
            "clusterqueues.kueue.x-k8s.io",
            "localqueues.kueue.x-k8s.io",
            "resourceflavors.kueue.x-k8s.io",
            "workloads.kueue.x-k8s.io",
        )
    )


def kueue_ready(ctx: BootstrapContext) -> bool:
    if not kueue_crds_present(ctx):
        return False
    if not ctx._resource_exists(
        "get",
        "deployment",
        "kueue-controller-manager",
        "-n",
        ctx.kueue_namespace,
    ):
        return False
    deployment = ctx._oc_json(
        "get",
        "deployment",
        "kueue-controller-manager",
        "-n",
        ctx.kueue_namespace,
        retry=True,
        description="reading deployment/kueue-controller-manager",
    )
    status = deployment.get("status", {}) or {}
    ready = int(status.get("readyReplicas", 0) or 0)
    desired = int(status.get("replicas", 0) or 0)
    return desired > 0 and ready >= desired


def install_kueue_if_needed(ctx: BootstrapContext) -> None:
    if kueue_ready(ctx):
        success("Kueue CRDs and controller are already present")
        return

    ctx.ensure_namespace(ctx.kueue_namespace)
    if not kueue_crds_present(ctx):
        step(f"Installing Kueue in {ctx.kueue_namespace}")
        ctx._oc(
            "apply",
            "--server-side",
            "-f",
            "https://github.com/kubernetes-sigs/kueue/releases/download/v0.16.4/manifests.yaml",
            retry=True,
            description="installing Kueue",
            echo_output=True,
        )

    step("Waiting for Kueue CRDs")
    for crd_name in (
        "crd/admissionchecks.kueue.x-k8s.io",
        "crd/clusterqueues.kueue.x-k8s.io",
        "crd/localqueues.kueue.x-k8s.io",
        "crd/resourceflavors.kueue.x-k8s.io",
        "crd/workloads.kueue.x-k8s.io",
    ):
        ctx._wait_for_resource(
            resource=crd_name,
            namespace=None,
            timeout_seconds=600,
            label=crd_name,
        )

    step("Waiting for the Kueue controller manager")
    ctx._wait_for_resource(
        resource="deployment/kueue-controller-manager",
        namespace=ctx.kueue_namespace,
        timeout_seconds=600,
        label=f"deployment/kueue-controller-manager in namespace {ctx.kueue_namespace}",
    )
    ctx._oc(
        "wait",
        "--for=condition=available",
        "--timeout=10m",
        "deployment/kueue-controller-manager",
        "-n",
        ctx.kueue_namespace,
        retry=True,
        description="waiting for deployment/kueue-controller-manager",
    )


def apply_kueue_support_resources(ctx: BootstrapContext) -> None:
    step("Applying BenchFlow Kueue support resources")
    ctx._apply_asset_documents(
        "operators/kueue/controller.yaml",
        namespace=None,
        description="applying BenchFlow Kueue support resources",
        variables={
            **ctx._base_asset_variables(),
            "BENCHFLOW_CONTROLLER_HOST_ALIASES": ctx._controller_host_aliases(),
        },
    )
    wait_for_kueue_support_ready(ctx, timeout_seconds=600)


def wait_for_kueue_support_ready(ctx: BootstrapContext, timeout_seconds: int) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if not ctx._resource_exists(
            "get",
            "deployment",
            REMOTE_CAPACITY_CONTROLLER_DEPLOYMENT,
            "-n",
            ctx.options.namespace,
        ):
            time.sleep(5)
            continue
        deployment = ctx._oc_json(
            "get",
            "deployment",
            REMOTE_CAPACITY_CONTROLLER_DEPLOYMENT,
            "-n",
            ctx.options.namespace,
            retry=True,
            description=f"reading deployment/{REMOTE_CAPACITY_CONTROLLER_DEPLOYMENT}",
        )
        status = deployment.get("status", {}) or {}
        ready = int(status.get("readyReplicas", 0) or 0)
        desired = int(status.get("replicas", 0) or 0)
        if desired > 0 and ready >= desired:
            return
        time.sleep(5)
    raise CommandError(
        "timed out waiting for the BenchFlow remote-capacity controller deployment"
    )
