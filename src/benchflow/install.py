from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .assets import asset_text, render_yaml_documents
from .cluster import (
    CommandError,
    TARGET_KUBECONFIG_HOST_ALIASES_ANNOTATION,
    is_transient_kubernetes_error,
)
from .kueue import DEFAULT_CONTROLLER_IMAGE, KUEUE_NAMESPACE
from .ui import detail, emit, warning


# In addition to the API failures that every BenchFlow command retries.
CONNECTIVITY_MARKERS = (
    "Unable to connect to the server",
    "no such host",
    "dial tcp",
    "http2: client connection lost",
    "Client.Timeout exceeded while awaiting headers",
    "server closed idle connection",
    "the server is currently unable to handle the request",
    "EOF",
)


@dataclass
class BootstrapOptions:
    namespace: str = "benchflow"
    install_models_storage: bool = True
    install_results_storage: bool = True
    tekton_channel: str = "latest"
    target_kubeconfig: str | None = None
    benchflow_image: str = DEFAULT_CONTROLLER_IMAGE
    models_storage_access_mode: str = "ReadWriteOnce"
    models_storage_size: str = "500Gi"
    models_storage_class: str | None = None
    results_storage_size: str = "20Gi"
    results_storage_class: str | None = None
    results_storage_access_mode: str = "ReadWriteOnce"
    models_pvc: str = "models-storage"
    results_pvc: str = "benchmark-results"
    runner: str = "benchflow-runner"


class BootstrapContext:
    """Kubernetes connection, configured names and packaged assets for one role."""

    kueue_namespace = KUEUE_NAMESPACE
    pipelines_operator_namespace = "openshift-operators"
    pipelines_runtime_namespace = "openshift-pipelines"
    nfd_namespace = "openshift-nfd"
    gpu_operator_namespace = "nvidia-gpu-operator"
    nfd_package_name = "nfd"
    gpu_operator_package_name = "gpu-operator-certified"
    grafana_admin_secret_name = "grafana-admin-credentials"
    grafana_datasource_service_account = "benchflow-grafana"
    grafana_datasource_token_secret = "benchflow-grafana-datasource-token"

    def __init__(self, repo_root: Path, options: BootstrapOptions) -> None:
        self.repo_root = repo_root.resolve()
        self.options = options
        self._default_storage_class_name: str | None = None

    @property
    def grafana_namespace(self) -> str:
        return f"{self.options.namespace}-grafana"

    def _is_connectivity_error(self, output: str) -> bool:
        return is_transient_kubernetes_error(output) or any(
            marker in output for marker in CONNECTIVITY_MARKERS
        )

    def _run(
        self,
        argv: list[str],
        *,
        input_text: str | None = None,
        retry: bool = False,
        description: str | None = None,
        echo_output: bool = False,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        attempts = int((5 if retry else 1))
        delay_seconds = 2
        last_output = ""

        for attempt in range(1, attempts + 1):
            result = subprocess.run(
                argv,
                cwd=str(self.repo_root),
                env={
                    **os.environ,
                    **(
                        {"KUBECONFIG": self.options.target_kubeconfig}
                        if self.options.target_kubeconfig
                        else {}
                    ),
                },
                input=input_text,
                text=True,
                capture_output=True,
                check=False,
            )
            if result.returncode == 0:
                if echo_output and result.stdout:
                    emit(result.stdout, end="", stderr=True)
                return result

            output = (result.stderr or result.stdout or "").strip()
            last_output = output

            # Concurrent onboardings can create the same shared object between the
            # read and the write of an apply. Applying again updates it.
            transient = self._is_connectivity_error(output) or (
                "apply" in argv and "(AlreadyExists)" in output
            )
            if retry and transient and attempt < attempts:
                current = description or "running command"
                warning(
                    f"Transient cluster API error while {current}; retrying ({attempt}/{attempts})..."
                )
                if output:
                    detail(output)
                time.sleep(delay_seconds)
                delay_seconds *= 2
                continue

            if check:
                if retry and self._is_connectivity_error(output):
                    current = description or "running command"
                    raise CommandError(
                        f"{current} failed after {attempts} attempts due to cluster API connectivity issues: {output}"
                    )
                raise CommandError(f"{' '.join(argv)}: {output or 'command failed'}")
            return result

        raise CommandError(last_output or f"{' '.join(argv)}: command failed")

    def _oc(
        self,
        *args: str,
        input_text: str | None = None,
        retry: bool = False,
        description: str | None = None,
        echo_output: bool = False,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        return self._run(
            ["oc", *args],
            input_text=input_text,
            retry=retry,
            description=description,
            echo_output=echo_output,
            check=check,
        )

    def _oc_json(self, *args: str, description: str | None = None) -> Any:
        result = self._oc(
            *args,
            "-o",
            "json",
            retry=True,
            description=description or "reading the cluster",
        )
        return json.loads(result.stdout or "{}")

    def _resource_exists(self, *args: str) -> bool:
        result = self._oc(
            *args, check=False, retry=True, description="reading the cluster"
        )
        output = (result.stderr or result.stdout or "").strip()
        if result.returncode != 0 and self._is_connectivity_error(output):
            raise CommandError(
                f"cluster API is unreachable while running: oc {' '.join(args)}\n{output}"
            )
        return result.returncode == 0

    def _apply_documents(
        self,
        documents: list[dict[str, Any]],
        *,
        namespace: str | None,
        description: str,
    ) -> None:
        manifest = yaml.safe_dump_all(documents, sort_keys=False)
        args = ["apply"]
        if namespace is not None:
            args.extend(["-n", namespace])
        args.extend(["-f", "-"])
        self._oc(
            *args,
            input_text=manifest,
            retry=True,
            description=description,
            echo_output=True,
        )

    def _asset_path(self, relative_path: str | Path) -> Path:
        return Path("bootstrap") / Path(relative_path)

    def _asset_text(self, relative_path: str | Path) -> str:
        return asset_text(self._asset_path(relative_path))

    def _render_asset_documents(
        self, relative_path: str | Path, variables: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return render_yaml_documents(
            self._asset_path(relative_path),
            variables or {},
        )

    def _apply_asset_documents(
        self,
        relative_path: str | Path,
        *,
        namespace: str | None,
        description: str,
        variables: dict[str, Any] | None = None,
    ) -> None:
        self._apply_documents(
            self._render_asset_documents(relative_path, variables),
            namespace=namespace,
            description=description,
        )

    def _base_asset_variables(self) -> dict[str, Any]:
        return {
            "BENCHFLOW_NAMESPACE": self.options.namespace,
            "BENCHFLOW_RUNNER": self.options.runner,
            "BENCHFLOW_IMAGE": self.options.benchflow_image,
            "GRAFANA_NAMESPACE": self.grafana_namespace,
            "GRAFANA_SERVICE_ACCOUNT": self.grafana_datasource_service_account,
            "GRAFANA_DATASOURCE_TOKEN_SECRET": self.grafana_datasource_token_secret,
            "GRAFANA_ADMIN_SECRET_NAME": self.grafana_admin_secret_name,
            "NFD_NAMESPACE": self.nfd_namespace,
            "GPU_OPERATOR_NAMESPACE": self.gpu_operator_namespace,
        }

    def _controller_host_aliases(self) -> list[dict[str, Any]]:
        if not self._resource_exists("get", "namespace", self.options.namespace):
            return []
        try:
            payload = self._oc_json(
                "get",
                "secrets",
                "-n",
                self.options.namespace,
                "-l",
                "benchflow.io/secret-kind=target-kubeconfig",
                description="reading target kubeconfig Secrets",
            )
        except CommandError:
            return []

        by_ip: dict[str, set[str]] = {}
        for item in payload.get("items", []) or []:
            annotations = item.get("metadata", {}).get("annotations", {}) or {}
            raw = str(
                annotations.get(TARGET_KUBECONFIG_HOST_ALIASES_ANNOTATION, "") or ""
            ).strip()
            if not raw:
                continue
            try:
                host_aliases = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(host_aliases, dict):
                continue
            for hostname, ip_address in host_aliases.items():
                cleaned_hostname = str(hostname).strip()
                cleaned_ip = str(ip_address).strip()
                if not cleaned_hostname or not cleaned_ip:
                    continue
                by_ip.setdefault(cleaned_ip, set()).add(cleaned_hostname)

        return [
            {"ip": ip_address, "hostnames": sorted(hostnames)}
            for ip_address, hostnames in sorted(by_ip.items())
        ]

    def _wait_for_resource(
        self, *, resource: str, namespace: str | None, timeout_seconds: int, label: str
    ) -> None:
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            args = ["get", resource]
            if namespace is not None:
                args.extend(["-n", namespace])
            if self._resource_exists(*args):
                return
            time.sleep(5)
        raise CommandError(f"timed out waiting for {label}")

    def _wait_for_secret_key(
        self, *, name: str, key: str, namespace: str, timeout_seconds: int
    ) -> None:
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            try:
                secret = self._oc_json(
                    "get",
                    "secret",
                    name,
                    "-n",
                    namespace,
                    description=f"reading secret/{name}",
                )
            except CommandError:
                time.sleep(5)
                continue
            value = secret.get("data", {}).get(key)
            if value:
                return
            time.sleep(5)
        raise CommandError(f"timed out waiting for secret/{name} key {key}")

    def create_if_missing(self, document: dict, *, before_create=None) -> dict:
        """Create a missing object and leave even a concurrently created one intact."""
        kind, meta = document["kind"], document["metadata"]
        namespace = ["-n", meta["namespace"]] if meta.get("namespace") else []
        query = ["get", kind, meta["name"], *namespace, "--ignore-not-found"]
        existing = self._oc_json(*query)
        if existing:
            return existing
        if before_create:
            before_create()
        result = self._oc(
            "create",
            "-f",
            "-",
            "-o",
            "json",
            input_text=json.dumps(document),
            check=False,
            retry=True,
            description=f"creating {kind}/{meta['name']}",
        )
        if not result.returncode:
            return json.loads(result.stdout)
        error = result.stderr or result.stdout or ""
        if "alreadyexists" in error.lower() or "already exists" in error.lower():
            raced = self._oc_json(*query)
            if raced:
                return raced
        raise CommandError(f"Could not create {kind}/{meta['name']}: {error.strip()}")

    def ensure_namespace(self, namespace_name: str) -> None:
        namespace = self.create_if_missing(
            {
                "apiVersion": "v1",
                "kind": "Namespace",
                "metadata": {"name": namespace_name},
            }
        )
        if namespace["metadata"].get("deletionTimestamp"):
            raise CommandError(
                f"Namespace {namespace_name} is terminating. Retry onboarding after deletion finishes."
            )

    def ensure_storage_class(self, storage_class: str | None, label: str) -> None:
        if storage_class is None:
            return
        if not self._resource_exists("get", "storageclass", storage_class):
            raise CommandError(f"{label} StorageClass not found: {storage_class}")

    def default_storage_class(self) -> str:
        if self._default_storage_class_name is not None:
            return self._default_storage_class_name

        storage_classes = self._oc_json(
            "get",
            "storageclass",
            description="discovering the default StorageClass",
        )
        for item in storage_classes.get("items", []):
            annotations = item.get("metadata", {}).get("annotations", {})
            if annotations.get("storageclass.kubernetes.io/is-default-class") == "true":
                self._default_storage_class_name = item["metadata"]["name"]
                return self._default_storage_class_name
        raise CommandError("no default StorageClass was found")

    def tekton_ready(self) -> bool:
        return all(
            self._resource_exists("get", "crd", name)
            for name in (
                "tasks.tekton.dev",
                "pipelines.tekton.dev",
                "pipelineruns.tekton.dev",
            )
        )
