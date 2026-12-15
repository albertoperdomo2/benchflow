from __future__ import annotations

import secrets
import time

from .install import BootstrapContext
from .cluster import CommandError
from .ui import step


def discover_grafana_route_host(ctx: BootstrapContext) -> str | None:
    if not ctx._resource_exists("get", "route", "-n", ctx.grafana_namespace):
        return None
    routes = ctx._oc_json(
        "get",
        "route",
        "-n",
        ctx.grafana_namespace,
        retry=True,
        description="reading routes",
    )
    for item in routes.get("items", []):
        name = item.get("metadata", {}).get("name", "")
        host = item.get("spec", {}).get("host", "")
        if "grafana" in name and host:
            return str(host)
    return None


def wait_for_grafana_route(ctx: BootstrapContext, timeout_seconds: int) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        host = discover_grafana_route_host(ctx)
        if host:
            return
        time.sleep(5)
    raise CommandError("timed out waiting for the Grafana route")


def wait_for_grafana_ready(ctx: BootstrapContext, timeout_seconds: int) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if not ctx._resource_exists(
            "get", "deployment", "grafana", "-n", ctx.grafana_namespace
        ):
            time.sleep(5)
            continue
        deployment = ctx._oc_json(
            "get",
            "deployment",
            "grafana",
            "-n",
            ctx.grafana_namespace,
            retry=True,
            description="reading deployment/grafana",
        )
        status = deployment.get("status", {}) or {}
        ready = int(status.get("readyReplicas", 0) or 0)
        desired = int(status.get("replicas", 0) or 0)
        if desired > 0 and ready >= desired:
            return
        time.sleep(5)
    raise CommandError("timed out waiting for deployment/grafana to become ready")


def apply_grafana_stack(ctx: BootstrapContext) -> None:
    step("Applying Grafana monitoring RBAC")
    ctx._apply_asset_documents(
        "operators/grafana/rbac.yaml",
        namespace=None,
        description="applying Grafana service account resources",
        variables=ctx._base_asset_variables(),
    )
    ctx._wait_for_secret_key(
        name=ctx.grafana_datasource_token_secret,
        key="token",
        namespace=ctx.grafana_namespace,
        timeout_seconds=300,
    )
    if not ctx._resource_exists(
        "get",
        "secret",
        ctx.grafana_admin_secret_name,
        "-n",
        ctx.grafana_namespace,
    ):
        ctx._apply_asset_documents(
            "operators/grafana/admin-secret.yaml",
            namespace=ctx.grafana_namespace,
            description="applying Grafana admin credentials",
            variables={
                **ctx._base_asset_variables(),
                "GRAFANA_ADMIN_USER": "admin",
                "GRAFANA_ADMIN_PASSWORD": secrets.token_urlsafe(24),
            },
        )

    step("Applying Grafana deployment, route, datasource, and dashboards")
    grafana_stack_variables = {
        **ctx._base_asset_variables(),
        "GRAFANA_DATASOURCES_YAML": ctx._asset_text(
            "operators/grafana/datasources.yaml"
        ),
        "GRAFANA_DASHBOARDS_YAML": ctx._asset_text(
            "operators/grafana/dashboard-providers.yaml"
        ),
        "GRAFANA_LIVE_DASHBOARD_JSON": ctx._asset_text(
            "operators/grafana/benchflow-live-dashboard.json"
        ),
    }
    ctx._apply_documents(
        [
            *ctx._render_asset_documents(
                "operators/grafana/provisioning-configmap.yaml",
                grafana_stack_variables,
            ),
            *ctx._render_asset_documents(
                "operators/grafana/dashboards-configmap.yaml",
                grafana_stack_variables,
            ),
            *ctx._render_asset_documents(
                "operators/grafana/deployment.yaml",
                grafana_stack_variables,
            ),
            *ctx._render_asset_documents(
                "operators/grafana/service.yaml",
                grafana_stack_variables,
            ),
            *ctx._render_asset_documents(
                "operators/grafana/route.yaml",
                grafana_stack_variables,
            ),
        ],
        namespace=ctx.grafana_namespace,
        description="applying Grafana stack",
    )
    step("Waiting for Grafana route")
    wait_for_grafana_route(ctx, timeout_seconds=600)
    step("Waiting for Grafana to become ready")
    wait_for_grafana_ready(ctx, timeout_seconds=600)
