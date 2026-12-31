from __future__ import annotations

import os
import json
import shutil
import subprocess
import time
from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Callable
from urllib.parse import urlsplit, urlunsplit
from pathlib import Path
from typing import Any

from .contracts.models import BenchFlowError
from .ui import detail


TARGET_KUBECONFIG_HOST_ALIASES_ANNOTATION = "benchflow.io/host-aliases"

_TRANSIENT_KUBERNETES_ERROR_MARKERS = (
    "connection refused",
    "connection to the server",
    "connection reset",
    "code = unavailable",
    "context deadline exceeded",
    "end of file",
    "error from server (internalerror)",
    "error from server (serviceunavailable)",
    "error from server (timeout)",
    "failed calling webhook",
    "i/o timeout",
    "internal error occurred",
    "keepalive ping failed",
    "no endpoints available for service",
    "server was unable to return a response in the time allotted",
    "service unavailable",
    "temporarily unavailable",
    "too many requests",
    "tls handshake timeout",
    "unexpected eof",
)


class CommandError(BenchFlowError, RuntimeError):
    """Raised when a required external command fails."""

    code = "command_failed"


_command_deadline: ContextVar[float | None] = ContextVar(
    "command_deadline", default=None
)
_transient_retry_limit: ContextVar[float | None] = ContextVar(
    "transient_retry_limit", default=None
)
# A person or script at a terminal needs an answer, not a ten-minute outage budget.
INTERACTIVE_RETRY_SECONDS = 15
STDERR_FD = 2


@contextmanager
def command_deadline(deadline: float, *, cleanup: bool = False):
    """Bound subprocesses and retry waits to a shared monotonic deadline."""
    current = _command_deadline.get()
    token = _command_deadline.set(
        min(current, deadline) if current is not None and not cleanup else deadline
    )
    try:
        yield
    finally:
        _command_deadline.reset(token)


def remaining_command_time(default: float | None = None) -> float | None:
    deadline = _command_deadline.get()
    if deadline is None:
        return default
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise CommandError("Evidence collection time budget exhausted")
    return remaining if default is None else min(remaining, default)


@contextmanager
def transient_retry_limit(seconds: float):
    """Report an unreachable API server promptly instead of riding out an outage."""
    token = _transient_retry_limit.set(seconds)
    try:
        yield
    finally:
        _transient_retry_limit.reset(token)


def is_transient_kubernetes_error(error: BaseException | str) -> bool:
    message = str(error).strip().lower()
    return any(marker in message for marker in _TRANSIENT_KUBERNETES_ERROR_MARKERS)


def retry_transient_kubernetes_operation(
    operation: Callable[[], Any],
    *,
    description: str,
    timeout_seconds: float = 600,
    max_delay_seconds: float = 30,
) -> Any:
    """Retry a read-like Kubernetes operation across transient API failures."""
    limit = _transient_retry_limit.get()
    if limit is not None:
        timeout_seconds = min(timeout_seconds, limit)
    deadline = time.monotonic() + remaining_command_time(max(0.0, timeout_seconds))
    attempt = 0
    while True:
        attempt += 1
        try:
            return operation()
        except CommandError as exc:
            if not is_transient_kubernetes_error(exc):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CommandError(
                    f"{description} did not recover within {timeout_seconds:.0f}s: {exc}"
                ) from exc
            delay = min(
                max_delay_seconds,
                2 ** min(attempt - 1, 5),
                remaining,
            )
            detail(
                f"Transient Kubernetes API error while {description}; "
                f"retrying in {delay:.0f}s: {exc}"
            )
            time.sleep(delay)


def require_command(name: str) -> None:
    if shutil.which(name) is None:
        raise CommandError(f"required command not found: {name}", code="missing_tool")


def require_any_command(*names: str) -> str:
    for name in names:
        path = shutil.which(name)
        if path is not None:
            return name
    joined = ", ".join(names)
    raise CommandError(
        f"none of the required commands are available: {joined}", code="missing_tool"
    )


_selected_kubeconfig: ContextVar[str | None] = ContextVar(
    "benchflow_kubeconfig", default=None
)


@contextmanager
def use_kubeconfig(kubeconfig: str | Path | None, *, inherit: bool = True):
    """Select Kubernetes credentials for child processes in this call context."""
    if not kubeconfig and inherit:
        yield
        return
    selected = None
    if kubeconfig:
        path = Path(kubeconfig).expanduser().resolve()
        if not path.is_file():
            raise CommandError(f"target kubeconfig not found: {path}")
        selected = str(path)
    state = _selected_kubeconfig.set(selected)
    try:
        yield
    finally:
        _selected_kubeconfig.reset(state)


def run_command(
    argv: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    input_text: str | None = None,
    capture_output: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    kubeconfig = _selected_kubeconfig.get()
    if kubeconfig is not None:
        env = {**(os.environ if env is None else env), "KUBECONFIG": kubeconfig}
    try:
        return subprocess.run(
            argv,
            cwd=str(cwd) if cwd else None,
            env=env,
            input=input_text,
            text=True,
            # Tool chatter such as "configmap/x created" is progress, not a result.
            **({"capture_output": True} if capture_output else {"stdout": STDERR_FD}),
            check=check,
            timeout=remaining_command_time(),
        )
    except subprocess.TimeoutExpired as exc:
        raise CommandError(
            f"Evidence collection time budget exhausted while running {argv[0]}"
        ) from exc
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.strip() if exc.stderr else ""
        stdout = exc.stdout.strip() if exc.stdout else ""
        details = stderr or stdout or "command failed"
        raise CommandError(f"{' '.join(argv)}: {details}") from exc


def run_json_command(
    argv: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    input_text: str | None = None,
) -> dict[str, Any]:
    result = run_command(
        argv,
        cwd=cwd,
        env=env,
        input_text=input_text,
        capture_output=True,
    )
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise CommandError(
            f"{' '.join(argv)}: command did not return valid JSON"
        ) from exc


def _with_default_port(url: str, default_port: int) -> str:
    parsed = urlsplit(url)
    if parsed.port is not None or not parsed.netloc:
        return url
    netloc = f"{parsed.hostname}:{default_port}"
    if parsed.username:
        auth = parsed.username
        if parsed.password:
            auth += f":{parsed.password}"
        netloc = f"{auth}@{netloc}"
    return urlunsplit(
        (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
    )


def _target_scope(target: Any) -> str:
    scope = str(getattr(target, "endpoint_scope", "") or "external").strip()
    if scope not in {"external", "internal"}:
        raise CommandError(f"unsupported target endpoint scope: {scope}")
    return scope


def _service_payload(
    kubectl_cmd: str, namespace: str, name: str
) -> dict[str, Any] | None:
    result = run_command(
        [kubectl_cmd, "get", "service", name, "-n", namespace, "-o", "json"],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise CommandError(
            f"{kubectl_cmd} get service {name} -n {namespace}: "
            "command did not return valid JSON"
        ) from exc
    return payload if isinstance(payload, dict) else None


def _service_port(payload: dict[str, Any]) -> int:
    ports = payload.get("spec", {}).get("ports") or []
    if not isinstance(ports, list) or not ports:
        return 80
    preferred_names = {"default", "http", "http2", "http-80", "web"}
    for port in ports:
        if not isinstance(port, dict):
            continue
        name = str(port.get("name") or "").lower()
        app_protocol = str(port.get("appProtocol") or "").lower()
        if name in preferred_names or app_protocol in {"http", "http2"}:
            return int(port.get("port") or 80)
    skipped_names = {"admin", "metrics", "status", "status-port"}
    for port in ports:
        if not isinstance(port, dict):
            continue
        if str(port.get("name") or "").lower() not in skipped_names:
            return int(port.get("port") or 80)
    first = ports[0] if isinstance(ports[0], dict) else {}
    return int(first.get("port") or 80)


def _gateway_internal_service_url(
    kubectl_cmd: str, namespace: str, gateway_name: str
) -> str:
    candidates = [
        gateway_name,
        f"{gateway_name}-istio",
    ]
    for service_name in candidates:
        payload = _service_payload(kubectl_cmd, namespace, service_name)
        if payload:
            port = _service_port(payload)
            suffix = "" if port == 80 else f":{port}"
            return f"http://{service_name}.{namespace}.svc.cluster.local{suffix}"
    raise CommandError(
        f"Gateway {gateway_name} in namespace {namespace} does not have a "
        "known internal Service"
    )


def _llminferenceservice_internal_url(resource_name: str, namespace: str) -> str:
    return (
        f"https://{resource_name}-kserve-workload-svc."
        f"{namespace}.svc.cluster.local:8000"
    )


def _inferenceservice_internal_url(resource_name: str, namespace: str) -> str:
    return f"http://{resource_name}-predictor.{namespace}.svc.cluster.local:8080"


def resolve_target_base_url(target: Any, namespace: str) -> str:
    endpoint_scope = _target_scope(target)
    if target.discovery == "static":
        if not target.base_url:
            raise CommandError(
                "target discovery is static but target.base_url is empty"
            )
        return str(target.base_url).rstrip("/")

    if target.discovery == "gateway-status-url":
        kubectl_cmd = require_any_command("oc", "kubectl")
        resource_name = str(target.resource_name or "").strip()
        if not resource_name:
            raise CommandError(
                "target discovery is gateway-status-url but target.resource_name is empty"
            )
        if endpoint_scope == "internal":
            return _gateway_internal_service_url(kubectl_cmd, namespace, resource_name)
        payload = run_json_command(
            [
                kubectl_cmd,
                "get",
                "gateway",
                resource_name,
                "-n",
                namespace,
                "-o",
                "json",
            ]
        )
        addresses = payload.get("status", {}).get("addresses") or []
        if not isinstance(addresses, list) or not addresses:
            raise CommandError(
                f"Gateway {resource_name} in namespace {namespace} does not have status.addresses yet"
            )
        address = addresses[0] if isinstance(addresses[0], dict) else {}
        value = str(address.get("value") or address.get("hostname") or "").strip()
        if not value:
            raise CommandError(
                f"Gateway {resource_name} in namespace {namespace} does not have a usable status address yet"
            )
        if value.startswith(("http://", "https://")):
            return value.rstrip("/")
        return f"http://{value}".rstrip("/")

    if target.discovery == "llminferenceservice-status-url":
        kubectl_cmd = require_any_command("oc", "kubectl")
        resource_name = str(target.resource_name or "").strip()
        if not resource_name:
            raise CommandError(
                "target discovery is llminferenceservice-status-url but "
                "target.resource_name is empty"
            )
        if endpoint_scope == "internal":
            return _llminferenceservice_internal_url(resource_name, namespace)
        payload = run_json_command(
            [
                kubectl_cmd,
                "get",
                "llminferenceservice",
                resource_name,
                "-n",
                namespace,
                "-o",
                "json",
            ]
        )
        url = str(payload.get("status", {}).get("url") or "").strip()
        if not url:
            raise CommandError(
                f"LLMInferenceService {resource_name} in namespace {namespace} "
                "does not have status.url yet"
            )
        return url.rstrip("/")

    if target.discovery == "inferenceservice-status-url":
        kubectl_cmd = require_any_command("oc", "kubectl")
        resource_name = str(target.resource_name or "").strip()
        if not resource_name:
            raise CommandError(
                "target discovery is inferenceservice-status-url but "
                "target.resource_name is empty"
            )
        if endpoint_scope == "internal":
            return _inferenceservice_internal_url(resource_name, namespace)
        payload = run_json_command(
            [
                kubectl_cmd,
                "get",
                "inferenceservice",
                resource_name,
                "-n",
                namespace,
                "-o",
                "json",
            ]
        )
        url = str(payload.get("status", {}).get("url") or "").strip()
        if not url:
            raise CommandError(
                f"InferenceService {resource_name} in namespace {namespace} "
                "does not have status.url yet"
            )
        return _with_default_port(url.rstrip("/"), 8080)

    raise CommandError(f"unsupported target discovery strategy: {target.discovery}")


def create_manifest(manifest_yaml: str, namespace: str) -> dict[str, Any]:
    require_command("oc")
    result = run_command(
        ["oc", "create", "-n", namespace, "-f", "-", "-o", "json"],
        input_text=manifest_yaml,
        capture_output=True,
    )
    return json.loads(result.stdout)


def get_current_namespace() -> str:
    from .config.targets import default_namespace
    from .kube.namespaces import current_namespace

    return default_namespace() or current_namespace()
