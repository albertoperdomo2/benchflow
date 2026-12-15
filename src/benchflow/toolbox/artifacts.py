from __future__ import annotations

import base64
import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.parse import urlsplit

import requests

from ..artifacts import collect_artifacts, collect_execution_logs, collect_pod_artifacts
from ..cluster import (
    CommandError,
    remaining_command_time,
    require_any_command,
    resolve_target_base_url,
    run_command,
    use_kubeconfig,
)
from ..contracts import ResolvedRunPlan, ValidationError
from ..contracts.deployment import DeploymentSource
from ..contracts.endpoint import (
    TARGET_SOURCE_TAG,
    endpoint_base_url,
    has_serving_scope,
    plan_targets_external,
)
from ..json_io import write_object
from ..contracts.models import resource_name
from ..kube import target_plan
from ..platforms import platform_for
from ..remote_jobs import remote_run_plan_json
from .run_bundle import prepare_bundle, record_step


def _cluster_fingerprint(kubectl: str, *, allow_in_cluster: bool) -> str:
    """Identify the target without requiring cluster-scoped reads or saving credentials."""
    cluster = ".clusters[0].cluster"
    # Select only the server and public CA, including CAs referenced by file.
    config = run_command(
        [
            kubectl,
            "config",
            "view",
            "--minify",
            "--flatten",
            "--raw",
            "-o",
            f'jsonpath={{{cluster}.server}}{{"\\n"}}{{{cluster}.certificate-authority-data}}',
        ],
        capture_output=True,
        check=False,
    )
    server, _, authority = config.stdout.strip().partition("\n")
    if not config.returncode and server:
        try:
            address = urlsplit(server)
            host, port = address.hostname, address.port
            if address.scheme not in {"https", "http"} or not host:
                raise ValueError
        except ValueError:
            raise CommandError(
                "The selected kubeconfig has an invalid Kubernetes API server"
            ) from None
        # A proxy path can distinguish clusters behind one API hostname.
        identity = json.dumps(
            [address.scheme, host, port, address.path.rstrip("/"), authority]
        ).encode()
    else:
        host = os.environ.get("KUBERNETES_SERVICE_HOST")
        ca = Path("/var/run/secrets/kubernetes.io/serviceaccount/ca.crt")
        if not (allow_in_cluster and host and ca.is_file()):
            raise CommandError(
                "Cannot identify the Kubernetes API server in the selected kubeconfig"
            )
        identity = json.dumps(
            [
                "https",
                host.strip("[]"),
                int(os.environ.get("KUBERNETES_SERVICE_PORT_HTTPS", "443")),
                "",
                base64.b64encode(ca.read_bytes()).decode(),
            ]
        ).encode()
    return hashlib.sha256(identity).hexdigest()


def _collect_pod_bundle(
    bundle: Path,
    namespace: str,
    *,
    selector: str = "",
    release: DeploymentSource | None = None,
    kubeconfig: str | Path | None,
) -> Path:
    from ..bundle.collection import collect_into_bundle

    binary = require_any_command("oc", "kubectl")
    inputs = {
        "namespace": namespace,
        "cluster_fingerprint": _cluster_fingerprint(
            binary, allow_in_cluster=not (kubeconfig or os.environ.get("KUBECONFIG"))
        ),
    }
    if release is not None:
        inputs["release"] = release.deployment.release_name
    else:
        inputs["selector"] = selector

    def capture(directory: Path, _window: dict[str, str]) -> None:
        aliases = (
            platform_for(release).release_aliases(release, binary)
            if release is not None
            else ()
        )
        collect_pod_artifacts(
            binary,
            namespace,
            directory,
            selector=selector,
            release=inputs.get("release", ""),
            release_aliases=aliases,
        )

    return collect_into_bundle(
        bundle,
        "collect-artifacts",
        inputs=inputs,
        evidence=("logs", "manifests"),
        collect=capture,
    )


def collect_workload_artifacts(
    *,
    namespace: str,
    selector: str,
    bundle: Path,
    target_kubeconfig: Path | str | None = None,
) -> Path:
    """Collect a workload identified by its namespace and Kubernetes label selector."""
    namespace = resource_name(namespace, "workload namespace")
    selector = (selector or "").strip()
    if not selector:
        raise ValidationError(
            "A Kubernetes label selector is required to collect workload artifacts"
        )
    with use_kubeconfig(target_kubeconfig):
        return _collect_pod_bundle(
            bundle, namespace, selector=selector, kubeconfig=target_kubeconfig
        )


def collect_release_artifacts(request: DeploymentSource, *, bundle: Path) -> Path:
    """Collect the serving pods of a release on its recorded target."""
    with target_plan(request) as scoped:
        return _collect_pod_bundle(
            bundle,
            scoped.deployment.namespace,
            release=scoped,
            kubeconfig=scoped.target_cluster.kubeconfig,
        )


def _grafana_base_url(namespace: str) -> str:
    kubectl = require_any_command("oc", "kubectl")
    for candidate in dict.fromkeys(
        (
            f"{namespace}-grafana",
            namespace,
            "benchflow",
            "grafana",
            "openshift-monitoring",
        )
    ):
        result = run_command(
            [kubectl, "get", "route", "-n", candidate, "-o", "json"],
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            for route in json.loads(result.stdout or "{}").get("items", []):
                if "grafana" in route.get("metadata", {}).get("name", ""):
                    host = route.get("spec", {}).get("host")
                    if host:
                        return f"https://{host}"
    return ""


def _capture_versions(
    plan: ResolvedRunPlan, *, measured_target: str | None = None
) -> dict[str, str]:
    versions = {}
    if measured_target is None and plan.benchmark.tool == "guidellm":
        try:
            versions["guidellm_version"] = version("guidellm")
        except PackageNotFoundError:
            if value := os.environ.get("GUIDELLM_VERSION"):
                versions["guidellm_version"] = value
    try:
        base_url = (
            resolve_target_base_url(plan.deployment.target, plan.deployment.namespace)
            if measured_target is None
            else measured_target
        )
        if not base_url:
            return versions
        base_url = endpoint_base_url(base_url)
        response = requests.get(
            f"{base_url}/version",
            timeout=remaining_command_time(3),
            verify=False,
        )
        response.raise_for_status()
        value = response.json().get("version")
        if isinstance(value, str) and value:
            versions["vllm_version"] = value
            versions["vllm_version_endpoint"] = base_url
    except (CommandError, requests.RequestException, ValueError, AttributeError):
        pass
    return versions


def collect_plan_artifacts(
    plan: ResolvedRunPlan,
    *,
    bundle: Path,
    execution_name: str = "",
    benchmark_start_time: str = "",
    benchmark_end_time: str = "",
) -> Path:
    from ..kube.executors import LocalExecutor, select_executor, TargetJobExecutor

    root = Path(bundle)
    manifest = prepare_bundle(plan, root)
    start = benchmark_start_time or manifest.measurement_window.get("start", "")
    end = benchmark_end_time or manifest.measurement_window.get("end", "")
    serving_scope = has_serving_scope(plan, manifest)
    executor = (
        select_executor(plan, target_api=True)
        if serving_scope
        else LocalExecutor(requires_context=False)
    )

    def local(scoped):
        if not serving_scope:
            # Only the measured URL and the execution's own logs describe this run.
            metadata = {
                "model_name": scoped.model.resolved_name(),
                "profile": scoped.profiles.benchmark,
                **_capture_versions(
                    scoped, measured_target=manifest.params.get("target", "")
                ),
            }
            if execution_name:
                metadata.update(
                    execution_name=execution_name,
                    execution_pods=collect_execution_logs(
                        scoped, artifacts_dir=root, execution_name=execution_name
                    ),
                )
            write_object(root / "metadata.json", metadata)
            return
        external = manifest.tags.get(
            TARGET_SOURCE_TAG
        ) == "external" or plan_targets_external(scoped)
        collect_artifacts(
            scoped,
            artifacts_dir=root,
            execution_name=execution_name,
            include_workload=not external,
            include_manifests=not external,
            benchmark_start_time=start,
            benchmark_end_time=end,
        )
        path = root / "metadata.json"
        if path.is_file():
            metadata = json.loads(path.read_text())
            metadata.update(_capture_versions(scoped))
            try:
                url = scoped.target_cluster.grafana_url or _grafana_base_url(
                    scoped.deployment.namespace
                )
            except (CommandError, ValueError):
                url = ""
            if url:
                metadata["grafana"] = {
                    "base_url": url,
                    "namespace": scoped.deployment.namespace,
                    "release": scoped.deployment.target.scoped_release_name(
                        scoped.deployment.release_name
                    ),
                }
            path.write_text(json.dumps(metadata, indent=2))

    try:
        executor.run_bundle(
            plan,
            job_kind="artifacts",
            bundle=root,
            local=local,
            args=lambda remote: [
                "collect",
                "artifacts",
                "--run-plan-json",
                remote_run_plan_json(plan),
                "--bundle",
                str(remote),
                *(["--start", start] if start else []),
                *(["--end", end] if end else []),
            ],
            evidence=(
                "metadata.json",
                "logs",
                "manifests",
                "platform-state",
                "profiling",
                "runtime-artifacts",
                "metrics",
                "traces",
            ),
        )
        if execution_name and isinstance(executor, TargetJobExecutor):
            count = collect_execution_logs(
                plan, artifacts_dir=root, execution_name=execution_name
            )
            path = root / "metadata.json"
            metadata = json.loads(path.read_text())
            metadata.update(execution_name=execution_name, execution_pods=count)
            path.write_text(json.dumps(metadata, indent=2))
    except Exception as exc:
        record_step(
            plan, root, "collect-artifacts", "failed", outcome="failed", error=str(exc)
        )
        raise
    record_step(plan, root, "collect-artifacts", "succeeded")
    return root
