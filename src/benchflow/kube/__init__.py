"""Explicit control and target contexts for Kubernetes operations."""

from __future__ import annotations

import base64
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from ..contracts.model_cache import workload_namespace
from ..contracts.platform import PlatformTarget

from ..cluster import (
    CommandError,
    require_any_command,
    run_command,
    run_json_command,
    use_kubeconfig,
)


@dataclass(frozen=True, slots=True)
class KubeContext:
    namespace: str
    kubeconfig: str = ""

    def json(self, *args: str) -> dict:
        binary = require_any_command("oc", "kubectl")
        with use_kubeconfig(self.kubeconfig, inherit=False):
            return run_json_command([binary, *args, "-n", self.namespace, "-o", "json"])


_SERVICE_ACCOUNT = Path("/var/run/secrets/kubernetes.io/serviceaccount")
MOUNTED_TARGET_KUBECONFIG = "/workspace/target-kubeconfig/kubeconfig"
_resolved_credential = ContextVar("benchflow_resolved_credential", default=None)


def _registered_file(plan) -> bool:
    target = plan.target_cluster
    identity = (plan.execution.namespace, target.kubeconfig_secret, target.kubeconfig)
    if _resolved_credential.get() == identity:
        return True
    return (
        target.kubeconfig == MOUNTED_TARGET_KUBECONFIG
        and (_SERVICE_ACCOUNT / "namespace").is_file()
        and Path(target.kubeconfig).is_file()
    )


def _runner_credentials(plan) -> bytes:
    """Issue a short-lived target-runner token on the local control cluster."""
    if isinstance(plan, PlatformTarget):
        namespace, runner = plan.runner_namespace, plan.runner_service_account
    else:
        namespace, runner = (
            workload_namespace(plan),
            plan.resources.target_service_account,
        )
    binary = require_any_command("oc", "kubectl")
    token = run_command(
        [binary, "create", "token", runner, "-n", namespace, "--duration=4h"],
        capture_output=True,
    ).stdout.strip()
    if not token:
        raise CommandError(f"Empty token for ServiceAccount {namespace}/{runner}")
    host = os.environ.get("KUBERNETES_SERVICE_HOST")
    ca = _SERVICE_ACCOUNT / "ca.crt"
    if host and ca.is_file():
        port = os.environ.get("KUBERNETES_SERVICE_PORT_HTTPS", "443")
        authority = f"[{host}]" if ":" in host else host
        cluster = {
            "server": f"https://{authority}:{port}",
            "certificate-authority-data": base64.b64encode(ca.read_bytes()).decode(),
        }
    else:
        connection = run_json_command(
            [binary, "config", "view", "--minify", "--flatten", "--raw", "-o", "json"]
        )
        cluster = connection["clusters"][0]["cluster"]
    return json.dumps(
        {
            "apiVersion": "v1",
            "kind": "Config",
            "clusters": [{"name": "target", "cluster": cluster}],
            "users": [{"name": "runner", "user": {"token": token}}],
            "contexts": [
                {
                    "name": "target",
                    "context": {
                        "cluster": "target",
                        "user": "runner",
                        "namespace": namespace,
                    },
                }
            ],
            "current-context": "target",
        }
    ).encode()


@contextmanager
def target_plan(plan, *, as_runner: bool = False):
    """Limit the operation to the selected target and release temporary credentials."""
    target = plan.target_cluster
    if as_runner and not target.enabled():
        with use_kubeconfig(None, inherit=False):
            credentials = _runner_credentials(plan)
    elif not target.kubeconfig_secret or (not as_runner and _registered_file(plan)):
        # A registered queue pays for one specific target. Use its mounted or
        # already resolved Secret, never an arbitrary path bundled in a RunPlan.
        with use_kubeconfig(target.kubeconfig, inherit=False):
            yield plan
        return
    else:
        namespace = (
            os.environ.get("BENCHFLOW_CONTROL_NAMESPACE", plan.execution.namespace)
            if as_runner
            else plan.execution.namespace
        )
        secret = KubeContext(namespace).json("get", "secret", target.kubeconfig_secret)
        encoded = (secret.get("data") or {}).get("kubeconfig")
        if not encoded:
            raise CommandError(
                f"Missing kubeconfig key in Secret {target.kubeconfig_secret}"
            )
        credentials = base64.b64decode(encoded, validate=True)
    with TemporaryDirectory(prefix="bflow-target-") as directory:
        path = Path(directory) / "kubeconfig"
        path.write_bytes(credentials)
        path.chmod(0o600)
        scoped = replace(plan, target_cluster=replace(target, kubeconfig=str(path)))
        key = (plan.execution.namespace, target.kubeconfig_secret, str(path))
        token = _resolved_credential.set(key)
        try:
            with use_kubeconfig(path):
                yield scoped
        finally:
            _resolved_credential.reset(token)
