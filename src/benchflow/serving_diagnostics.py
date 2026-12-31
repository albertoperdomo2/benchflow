"""Release-scoped diagnostics for the live llm-d tracing recovery."""

from __future__ import annotations

import json
import re
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import quote, urlencode

from .cluster import CommandError, require_any_command, run_json_command
from .llmd_epp import resolve_llmd_epp_identity
from .llmd_layout import recipe_gateway_name
from .contracts.models import ResolvedRunPlan


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _watch_command(
    kubectl: str, namespace: str, kind: str, resource_version: str
) -> list[str]:
    # oc/kubectl get does not expose a --resource-version CLI flag. Use the
    # native watch endpoint to resume exactly at the initial LIST version.
    root = "/api/v1" if kind == "pods" else "/apis/discovery.k8s.io/v1"
    resource = "pods" if kind == "pods" else "endpointslices"
    query = urlencode(
        {
            "watch": "true",
            "resourceVersion": resource_version,
            "allowWatchBookmarks": "true",
        }
    )
    path = f"{root}/namespaces/{quote(namespace, safe='')}/{resource}?{query}"
    return [kubectl, "get", f"--raw={path}", "--request-timeout=0"]


def diagnostics_enabled(plan: ResolvedRunPlan) -> bool:
    enabled = plan.deployment.options.get("request_diagnostics", False)
    if not isinstance(enabled, bool):
        raise CommandError("options.request_diagnostics must be a boolean")
    if enabled and (
        plan.deployment.platform != "llm-d" or plan.deployment.gateway != "istio"
    ):
        raise CommandError("request_diagnostics supports llm-d with gateway=istio only")
    return enabled


def epp_node_name(plan: ResolvedRunPlan) -> str:
    value = plan.deployment.options.get("epp_node_name", "")
    if not isinstance(value, str) or (
        value
        and (
            len(value) > 253
            or not re.fullmatch(r"[a-z0-9](?:[-a-z0-9.]*[a-z0-9])?", value)
        )
    ):
        raise CommandError("options.epp_node_name must be a Kubernetes node name")
    return value


def gateway_access_log_manifest(plan: ResolvedRunPlan) -> dict[str, Any]:
    """Configure only this release's Gateway, without changing mesh defaults."""
    gateway = recipe_gateway_name(plan.deployment.release_name)
    fields = {
        "benchflow_release": plan.deployment.release_name,
        "start_time": "%START_TIME%",
        "request_id": "%REQ(X-REQUEST-ID)%",
        "method": "%REQ(:METHOD)%",
        "path": "%REQ(:PATH)%",
        "protocol": "%PROTOCOL%",
        "response_code": "%RESPONSE_CODE%",
        "response_flags": "%RESPONSE_FLAGS%",
        "response_code_details": "%RESPONSE_CODE_DETAILS%",
        "connection_termination_details": "%CONNECTION_TERMINATION_DETAILS%",
        "upstream_transport_failure_reason": "%UPSTREAM_TRANSPORT_FAILURE_REASON%",
        "upstream_host": "%UPSTREAM_HOST%",
        "upstream_cluster": "%UPSTREAM_CLUSTER%",
        "duration_ms": "%DURATION%",
    }
    return {
        "apiVersion": "networking.istio.io/v1alpha3",
        "kind": "EnvoyFilter",
        "metadata": {
            "name": f"{gateway}-logs",
            "namespace": plan.deployment.namespace,
            "labels": {
                "app.kubernetes.io/name": "benchflow",
                "benchflow.io/release": plan.deployment.release_name,
            },
        },
        "spec": {
            "workloadSelector": {
                "labels": {"gateway.networking.k8s.io/gateway-name": gateway}
            },
            "configPatches": [
                {
                    "applyTo": "NETWORK_FILTER",
                    "match": {
                        "context": "GATEWAY",
                        "listener": {
                            "filterChain": {
                                "filter": {
                                    "name": "envoy.filters.network.http_connection_manager"
                                }
                            }
                        },
                    },
                    "patch": {
                        "operation": "MERGE",
                        "value": {
                            "typed_config": {
                                "@type": "type.googleapis.com/envoy.extensions.filters.network.http_connection_manager.v3.HttpConnectionManager",
                                "access_log": [
                                    {
                                        "name": "envoy.access_loggers.file",
                                        "typed_config": {
                                            "@type": "type.googleapis.com/envoy.extensions.access_loggers.file.v3.FileAccessLog",
                                            "path": "/dev/stdout",
                                            "log_format": {"json_format": fields},
                                        },
                                    }
                                ],
                            }
                        },
                    },
                }
            ],
        },
    }


def _pod_state(pod: dict[str, Any]) -> dict[str, Any]:
    metadata, spec, status = (pod.get(k) or {} for k in ("metadata", "spec", "status"))
    # Do not persist pod environment variables or other credentials from watch events.
    return {
        "name": metadata.get("name"),
        "uid": metadata.get("uid"),
        "resourceVersion": metadata.get("resourceVersion"),
        "node": spec.get("nodeName"),
        "deletionTimestamp": metadata.get("deletionTimestamp"),
        "phase": status.get("phase"),
        "conditions": status.get("conditions", []),
        "containers": status.get("containerStatuses", []),
    }


class ServingDiagnosticsSession:
    """Follow logs and native Kubernetes readiness events for one benchmark window.

    Interrupted streams or a changing pod cohort are recorded as incomplete;
    such a run cannot silently pass the diagnostics requirement.
    """

    def __init__(self, plan: ResolvedRunPlan, output_dir: Path) -> None:
        self.plan = plan
        self.output_dir = output_dir / "diagnostics" / "serving"
        self._processes: list[tuple[str, subprocess.Popen, list[TextIO]]] = []
        self._threads: list[threading.Thread] = []
        self._errors: list[str] = []
        self._stopping = threading.Event()
        self._started_at = ""
        self._pods: dict[str, dict[str, Any]] = {}
        self._aliases: tuple[str, ...] = ()
        self._gateway_logs: list[Path] = []

    def _matches(self, metadata: dict[str, Any]) -> bool:
        from .artifacts import _matches_release

        return _matches_release(
            metadata, self.plan.deployment.release_name, self._aliases
        )

    def _watch(self, kind: str, process: subprocess.Popen, destination: Path) -> None:
        decoder = json.JSONDecoder()
        pending = ""
        try:
            with destination.open("w", encoding="utf-8") as output:
                assert process.stdout is not None
                for line in process.stdout:
                    pending += line
                    while pending.strip():
                        pending = pending.lstrip()
                        try:
                            event, end = decoder.raw_decode(pending)
                        except json.JSONDecodeError:
                            break
                        pending = pending[end:]
                        obj = event.get("object") or {}
                        if event.get("type") == "ERROR":
                            self._errors.append(
                                f"{kind} watch error: {obj.get('message', obj.get('reason'))}"
                            )
                            continue
                        if not self._matches(obj.get("metadata") or {}):
                            continue
                        if kind == "pods":
                            state = _pod_state(obj)
                            original = self._pods.get(str(state["uid"]))
                            if (
                                original is None
                                or any(
                                    (c.get("restartCount") or 0) > 0
                                    for c in state["containers"]
                                )
                                or event.get("type") == "DELETED"
                            ):
                                self._errors.append(
                                    f"pod cohort changed: {state['name']}"
                                )
                        else:
                            state = {
                                "metadata": obj.get("metadata"),
                                "endpoints": obj.get("endpoints"),
                                "ports": obj.get("ports"),
                            }
                        output.write(
                            json.dumps(
                                {
                                    "observed_at": _now(),
                                    "event": event.get("type"),
                                    "object": state,
                                }
                            )
                            + "\n"
                        )
                        output.flush()
        except Exception as exc:  # noqa: BLE001
            self._errors.append(f"{kind} watch reader failed: {exc}")

    def _spawn(
        self, name: str, command: list[str], *, watch: bool = False
    ) -> subprocess.Popen:
        stdout_path = self.output_dir / f"{name}.log"
        stderr = (self.output_dir / f"{name}.stderr.log").open("w", encoding="utf-8")
        handles = [stderr]
        stdout = subprocess.PIPE
        if not watch:
            stdout = stdout_path.open("w", encoding="utf-8")
            handles.append(stdout)
        try:
            process = subprocess.Popen(
                command, stdout=stdout, stderr=stderr, text=True, bufsize=1
            )
        except BaseException:
            for handle in handles:
                handle.close()
            raise
        self._processes.append((name, process, handles))
        if watch:
            thread = threading.Thread(
                target=self._watch, args=(name, process, stdout_path), daemon=True
            )
            self._threads.append(thread)
            thread.start()
        return process

    def _verify_gateway_logging(self, kubectl: str, pod_name: str) -> None:
        payload = run_json_command(
            [
                kubectl,
                "exec",
                "-n",
                self.plan.deployment.namespace,
                pod_name,
                "--request-timeout=30s",
                "-c",
                "istio-proxy",
                "--",
                "pilot-agent",
                "request",
                "GET",
                "config_dump?resource=dynamic_listeners",
            ]
        )

        def find(value: Any) -> dict | None:
            if isinstance(value, dict):
                if (
                    value.get("benchflow_release") == self.plan.deployment.release_name
                    and {"response_flags", "response_code_details", "upstream_host"}
                    <= value.keys()
                ):
                    return value
                for child in value.values():
                    found = find(child)
                    if found:
                        return found
            elif isinstance(value, list):
                for child in value:
                    found = find(child)
                    if found:
                        return found
            return None

        config = find(payload)
        if not config:
            raise CommandError(
                "Gateway does not have the required release-scoped access log configuration"
            )
        (self.output_dir / "gateway-access-log-config.json").write_text(
            json.dumps(config, indent=2) + "\n"
        )

    def start(self) -> None:
        if self._started_at:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._started_at = _now()
        kubectl = require_any_command("oc", "kubectl")
        namespace = self.plan.deployment.namespace
        identity = resolve_llmd_epp_identity(
            namespace, self.plan.deployment.release_name, "istio", kubectl
        )
        self._aliases = (
            *identity.release_aliases,
            recipe_gateway_name(self.plan.deployment.release_name),
        )
        try:
            pods = run_json_command(
                [
                    kubectl,
                    "get",
                    "pods",
                    "-n",
                    namespace,
                    "-o",
                    "json",
                    "--request-timeout=30s",
                ]
            )
            selected = [
                p
                for p in pods.get("items", [])
                if self._matches(p.get("metadata") or {})
            ]
            model_count = 0
            epp_count = 0
            gateway_count = 0
            for pod in selected:
                state = _pod_state(pod)
                names = {c["name"] for c in pod.get("spec", {}).get("containers", [])}
                if not names.intersection({"modelserver", "epp", "istio-proxy"}):
                    continue
                if not any(
                    c.get("type") == "Ready" and c.get("status") == "True"
                    for c in state["conditions"]
                ):
                    raise CommandError(
                        f"Diagnostics requires Ready serving pod {state['name']}"
                    )
                if "epp" in names:
                    epp_count += 1
                    if not epp_node_name(self.plan) or state["node"] != epp_node_name(
                        self.plan
                    ):
                        raise CommandError(
                            f"EPP {state['name']} is not on the required node"
                        )
                if "istio-proxy" in names:
                    gateway_count += 1
                    self._verify_gateway_logging(kubectl, str(state["name"]))
                model_count += int("modelserver" in names)
                self._pods[str(state["uid"])] = state
                for container in sorted(names):
                    if container == "istio-proxy":
                        self._gateway_logs.append(
                            self.output_dir / f"{state['name']}.{container}.log"
                        )
                    self._spawn(
                        f"{state['name']}.{container}",
                        [
                            kubectl,
                            "logs",
                            "-n",
                            namespace,
                            str(state["name"]),
                            "-c",
                            container,
                            "--follow",
                            "--timestamps",
                            "--tail=-1",
                            f"--since-time={self._started_at}",
                        ],
                    )
            if (model_count, epp_count, gateway_count) != (
                self.plan.deployment.runtime.replicas,
                1,
                1,
            ):
                raise CommandError(
                    f"Diagnostics expected {self.plan.deployment.runtime.replicas} models, one EPP and one Gateway; found {model_count}/{epp_count}/{gateway_count}"
                )
            (self.output_dir / "pods-start.json").write_text(
                json.dumps(list(self._pods.values()), indent=2) + "\n"
            )
            for kind in ("pods", "endpointslices.discovery.k8s.io"):
                initial = (
                    pods
                    if kind == "pods"
                    else run_json_command(
                        [
                            kubectl,
                            "get",
                            kind,
                            "-n",
                            namespace,
                            "-o",
                            "json",
                            "--request-timeout=30s",
                        ]
                    )
                )
                if kind != "pods":
                    (self.output_dir / "endpoints-start.json").write_text(
                        json.dumps(
                            [
                                p
                                for p in initial.get("items", [])
                                if self._matches(p.get("metadata") or {})
                            ],
                            indent=2,
                        )
                        + "\n"
                    )
                self._spawn(
                    kind,
                    _watch_command(
                        kubectl, namespace, kind, initial["metadata"]["resourceVersion"]
                    ),
                    watch=True,
                )
            # Catch immediate CLI/authentication failures before spending the
            # benchmark window on a capture that is already incomplete.
            self._stopping.wait(0.25)
            for name, process, _ in self._processes:
                if process.poll() is not None:
                    error = (self.output_dir / f"{name}.stderr.log").read_text().strip()
                    raise CommandError(
                        f"Diagnostics stream {name} failed at startup: {error or process.returncode}"
                    )
        except BaseException as exc:
            self._errors.append(str(exc))
            self.finish()
            raise

    def finish(self) -> None:
        if self._stopping.is_set():
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if not self._started_at:
            self._errors.append("load generator was never launched")
        self._stopping.set()
        for name, process, _ in self._processes:
            if process.poll() is not None:
                self._errors.append(
                    f"stream ended before benchmark finish: {name} (exit={process.returncode})"
                )
            else:
                process.terminate()
        for _, process, handles in self._processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            for handle in handles:
                handle.close()
        for thread in self._threads:
            thread.join(timeout=10)
            if thread.is_alive():
                self._errors.append("watch reader did not stop")
        gateway_records = 0
        gateway_errors = 0
        with (self.output_dir / "gateway-http-errors.jsonl").open(
            "w", encoding="utf-8"
        ) as errors_file:
            for path in self._gateway_logs:
                with path.open(encoding="utf-8") as logs:
                    for line in logs:
                        # kubectl --timestamps prefixes the Envoy JSON record.
                        payload = line.partition(" ")[2]
                        try:
                            record = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        if (
                            not isinstance(record, dict)
                            or record.get("benchflow_release")
                            != self.plan.deployment.release_name
                        ):
                            continue
                        gateway_records += 1
                        try:
                            code = int(record.get("response_code", 0))
                        except (TypeError, ValueError):
                            self._errors.append(
                                "Gateway access log has an invalid response code"
                            )
                            continue
                        if code >= 500:
                            gateway_errors += 1
                            errors_file.write(json.dumps(record) + "\n")
        if self._started_at and not gateway_records:
            self._errors.append(
                "no release-scoped Gateway access records were captured"
            )
        summary = {
            "status": "incomplete" if self._errors else "complete",
            "started_at": self._started_at,
            "finished_at": _now(),
            "epp_node": epp_node_name(self.plan),
            "pods": list(self._pods.values()),
            "errors": self._errors,
            "gateway_access_records": gateway_records,
            "gateway_http_5xx": gateway_errors,
        }
        (self.output_dir / "status.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        if self._errors:
            raise CommandError(
                "Serving diagnostics incomplete: " + "; ".join(self._errors[:5])
            )
