"""Delayed, nonblocking Python process-tree profiling for managed raw vLLM."""

from __future__ import annotations

import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..cluster import CommandError, require_any_command, run_json_command
from ..models import ResolvedRunPlan, ValidationError
from ..remote_jobs import _remote_image
from ..runtime_images import is_inference_sim_image
from ..ui import detail
from .py_spy_capture import now
from .py_spy_report import analyze_capture

VERSION = "0.4.4"
TOOLS = "/opt/benchflow/py-spy"
DATA = "/var/tmp/benchflow-py-spy"
SERVICE_ACCOUNT = "benchflow-py-spy-runtime"


def enabled(plan: ResolvedRunPlan) -> bool:
    return (
        plan.execution.profiling.enabled
        and plan.execution.profiling.backend == "py-spy"
    )


def validate(plan: ResolvedRunPlan) -> None:
    if not enabled(plan):
        return
    runtime = plan.deployment.runtime
    if plan.deployment.platform != "rhaiis" or plan.deployment.mode != "raw-vllm":
        raise ValidationError(
            "py-spy currently supports only rhaiis raw-vllm deployments"
        )
    if plan.benchmark.tool not in {"guidellm", "aiperf", "agentx"}:
        raise ValidationError("py-spy currently supports GuideLLM, AIPerf and AgentX")
    if not plan.stages.deploy:
        raise ValidationError(
            "py-spy requires a BenchFlow-managed deployment with profiling enabled"
        )
    if is_inference_sim_image(runtime.image):
        raise ValidationError("py-spy requires a real vLLM runtime, not inference-sim")
    if (plan.deployment.options.get("distributed") or {}).get(
        "enabled"
    ) or runtime.host_paths:
        raise ValidationError(
            "py-spy currently supports single-node replicas without hostPath volumes"
        )
    if runtime.service_account_name not in {"", SERVICE_ACCOUNT}:
        raise ValidationError(
            f"py-spy uses the managed service account {SERVICE_ACCOUNT}; remove runtime.service_account_name"
        )
    tokens = " ".join(runtime.vllm_args).replace("=", " ").split()
    for i, token in enumerate(tokens[:-1]):
        if token in {
            "--distributed-executor-backend",
            "--data-parallel-backend",
        } and tokens[i + 1] in {"ray", "external_launcher"}:
            raise ValidationError("py-spy does not support externally launched workers")
        if token == "--data-parallel-size" and tokens[i + 1] != "1":
            raise ValidationError(
                "py-spy currently requires DP1; tensor parallel workers are supported"
            )


def instrument(
    container: dict[str, Any], pod_spec: dict[str, Any], plan: ResolvedRunPlan
) -> None:
    if not enabled(plan):
        return
    validate(plan)
    env = container.setdefault("env", [])
    if any(v.get("name") == "BENCHFLOW_PY_SPY_RELEASE" for v in env):
        return
    for name in ("benchflow-py-spy-tools", "benchflow-py-spy-data"):
        if any(v.get("name") == name for v in pod_spec.get("volumes", [])):
            raise ValidationError(f"runtime volume name {name} is reserved for py-spy")
        pod_spec.setdefault("volumes", []).append(
            {
                "name": name,
                "emptyDir": {"sizeLimit": "64Mi" if name.endswith("tools") else "2Gi"},
            }
        )
    pod_spec["serviceAccountName"] = SERVICE_ACCOUNT
    context = container.setdefault("securityContext", {})
    context["allowPrivilegeEscalation"] = False
    context["seccompProfile"] = {"type": "RuntimeDefault"}
    context.setdefault("capabilities", {}).setdefault("add", []).append("SYS_PTRACE")
    context["capabilities"]["drop"] = ["ALL"]
    container.setdefault("volumeMounts", []).extend(
        [
            {"name": "benchflow-py-spy-tools", "mountPath": TOOLS, "readOnly": True},
            {"name": "benchflow-py-spy-data", "mountPath": DATA},
        ]
    )
    env.append(
        {"name": "BENCHFLOW_PY_SPY_RELEASE", "value": plan.deployment.release_name}
    )
    pod_spec.setdefault("initContainers", []).append(
        {
            "name": "benchflow-py-spy-install",
            "image": _remote_image(),
            "command": ["python3", "-c"],
            "args": [
                "import pathlib,shutil; import benchflow.profiling.py_spy_capture as helper; "
                "shutil.copyfile(shutil.which('py-spy'), '/tools/py-spy'); "
                "shutil.copyfile(helper.__file__, '/tools/capture.py'); "
                "pathlib.Path('/tools/py-spy').chmod(0o555); pathlib.Path('/tools/capture.py').chmod(0o444)"
            ],
            "volumeMounts": [{"name": "benchflow-py-spy-tools", "mountPath": "/tools"}],
            "resources": {
                "requests": {"cpu": "100m", "memory": "128Mi"},
                "limits": {"memory": "256Mi"},
            },
        }
    )


class PySpySession:
    """One delayed capture per serving replica, collected before deployment cleanup."""

    def __init__(self, plan: ResolvedRunPlan, output_dir: Path):
        validate(plan)
        self.plan = plan
        self.output = output_dir / "profiling" / "py-spy"
        self.kubectl = require_any_command("oc", "kubectl")
        self.targets: list[dict] = []
        self.records: list[dict] = []
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None
        self.error = ""
        self.launched_at = ""
        self.load_ended_at = ""

    def _discover(self) -> list[dict]:
        pods = run_json_command(
            [
                self.kubectl,
                "get",
                "pods",
                "-n",
                self.plan.deployment.namespace,
                "-o",
                "json",
            ]
        )
        targets = []
        for pod in pods.get("items", []):
            for container in pod.get("spec", {}).get("containers", []):
                marker = next(
                    (
                        e.get("value")
                        for e in container.get("env", [])
                        if e.get("name") == "BENCHFLOW_PY_SPY_RELEASE"
                    ),
                    None,
                )
                if marker != self.plan.deployment.release_name:
                    continue
                status = next(
                    (
                        c
                        for c in pod.get("status", {}).get("containerStatuses", [])
                        if c["name"] == container["name"]
                    ),
                    {},
                )
                targets.append(
                    {
                        "pod": pod["metadata"]["name"],
                        "uid": pod["metadata"]["uid"],
                        "container": container["name"],
                        "node": pod["spec"].get("nodeName"),
                        "image": container["image"],
                        "image_id": status.get("imageID"),
                        "restart_count": status.get("restartCount", 0),
                        "ready": status.get("ready", False)
                        and not pod["metadata"].get("deletionTimestamp"),
                    }
                )
        return sorted(targets, key=lambda x: x["pod"])

    def _exec(
        self, target: dict, args: list[str], *, timeout: int = 60
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                self.kubectl,
                "exec",
                target["pod"],
                "-n",
                self.plan.deployment.namespace,
                "-c",
                target["container"],
                "--",
                *args,
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def _helper_args(self, mode: str) -> list[str]:
        runtime = self.plan.deployment.runtime
        workers = runtime.tensor_parallelism * runtime.pipeline_parallelism
        return [
            "python3",
            f"{TOOLS}/capture.py",
            mode,
            "--directory",
            DATA,
            "--binary",
            f"{TOOLS}/py-spy",
            "--workers",
            str(workers if workers > 1 else 0),
        ]

    def prepare(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        self.targets = self._discover()
        if len(self.targets) != self.plan.deployment.runtime.replicas or not all(
            t["ready"] for t in self.targets
        ):
            raise CommandError(
                "py-spy requires every instrumented serving replica to be ready; redeploy with profiling enabled"
            )

        def preflight(target):
            directory = self.output / target["pod"]
            directory.mkdir(parents=True, exist_ok=True)
            version = self._exec(target, [f"{TOOLS}/py-spy", "--version"])
            if version.returncode or version.stdout.strip() != f"py-spy {VERSION}":
                raise CommandError(
                    f"py-spy {VERSION} binary is missing or incompatible in {target['pod']}"
                )
            result = self._exec(target, self._helper_args("inspect"))
            (directory / "preflight.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                raise CommandError(
                    f"py-spy process inspection failed for {target['pod']}; check SYS_PTRACE, seccomp and Python compatibility in preflight.log"
                )
            (directory / "preflight.json").write_text(
                json.dumps(json.loads(result.stdout), indent=2)
            )

        with ThreadPoolExecutor(max_workers=min(32, len(self.targets))) as pool:
            list(pool.map(preflight, self.targets))

    def start(self) -> None:
        if self.thread is not None:
            return
        self.launched_at = now()
        self.thread = threading.Thread(
            target=self._run, name="benchflow-py-spy", daemon=True
        )
        self.thread.start()
        detail(
            f"Scheduled py-spy capture {self.plan.execution.profiling.start_delay_seconds}s after load-generator launch"
        )

    def _capture(self, target: dict) -> dict:
        directory = self.output / target["pod"]
        record = {**target, "status": "failed"}
        try:
            if self.cancel.is_set():
                raise CommandError("benchmark ended before capture started")
            spec = self.plan.execution.profiling
            result = self._exec(
                target,
                [
                    *self._helper_args("record"),
                    "--rate",
                    str(spec.rate),
                    "--duration",
                    str(spec.duration_seconds),
                ],
                timeout=spec.duration_seconds + 90,
            )
            (directory / "exec.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                record["error"] = "py-spy record failed; see record.log and exec.log"
        except Exception as exc:
            record["error"] = str(exc)
        finally:
            try:
                copied = subprocess.run(
                    [
                        self.kubectl,
                        "cp",
                        "-n",
                        self.plan.deployment.namespace,
                        "-c",
                        target["container"],
                        f"{target['pod']}:{DATA}/.",
                        str(directory),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                (directory / "copy.log").write_text(copied.stdout + copied.stderr)
                if copied.returncode:
                    record.setdefault("error", "could not collect py-spy artifacts")
            except Exception as exc:
                record.setdefault("error", f"could not collect py-spy artifacts: {exc}")
        if "error" not in record:
            try:
                summary = analyze_capture(directory)
                record.update(
                    {
                        "status": "complete",
                        "process_count": len(summary["processes"]),
                        "started_at": summary["started_at"],
                        "stopped_at": summary["stopped_at"],
                    }
                )
            except Exception as exc:
                record["error"] = str(exc)
        return record

    def _run(self) -> None:
        try:
            if self.cancel.wait(self.plan.execution.profiling.start_delay_seconds):
                raise CommandError(
                    "benchmark ended before the scheduled py-spy capture"
                )
            with ThreadPoolExecutor(max_workers=min(32, len(self.targets))) as pool:
                self.records = list(pool.map(self._capture, self.targets))
            current = self._discover()

            def identity(targets):
                return {(t["uid"], t["container"], t["restart_count"]) for t in targets}

            if identity(current) != identity(self.targets) or not all(
                t["ready"] for t in current
            ):
                raise CommandError(
                    "serving containers changed, restarted or became unready during capture"
                )
        except Exception as exc:
            self.error = str(exc)

    def end(self) -> None:
        """Stop capture at process exit, before harness parsing or artifact uploads."""
        self.load_ended_at = self.load_ended_at or now()
        self._stop()

    def _stop(self) -> None:
        self.cancel.set()
        if self.thread is not None:
            if self.thread.is_alive():
                for target in self.targets:
                    try:
                        self._exec(target, self._helper_args("stop"), timeout=15)
                    except Exception as exc:
                        self.error = self.error or f"could not stop capture: {exc}"
            self.thread.join()

    def finish(self, ended_at: str) -> None:
        self._stop()
        if self.thread is None:
            self.error = self.error or "load generator was never launched"
        complete = (
            bool(self.records)
            and len(self.records) == len(self.targets)
            and all(t["status"] == "complete" for t in self.records)
            and not self.error
        )
        summary = {
            "backend": "py-spy",
            "version": VERSION,
            "diagnostic_run": True,
            "status": "complete" if complete else "failed",
            "error": self.error or None,
            "load_generator_launched_at": self.launched_at or None,
            "load_generator_ended_at": self.load_ended_at or None,
            "benchmark_ended_at": ended_at,
            "start_delay_seconds": self.plan.execution.profiling.start_delay_seconds,
            "duration_seconds": self.plan.execution.profiling.duration_seconds,
            "rate": self.plan.execution.profiling.rate,
            "captures": self.records,
        }
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "summary.json").write_text(json.dumps(summary, indent=2))
        if not complete:
            raise CommandError(
                "py-spy capture failed; see profiling/py-spy/summary.json"
            )
