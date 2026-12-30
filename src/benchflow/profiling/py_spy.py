"""Delayed, nonblocking Python process-tree profiling for managed raw vLLM."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from contextvars import copy_context
from dataclasses import replace
from datetime import datetime
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..cluster import (
    CommandError,
    command_deadline,
    require_any_command,
    run_command,
    run_json_command,
)
from ..contracts import ResolvedRunPlan, ValidationError
from ..contracts.deployment import DeploymentSource
from ..contracts.endpoint import TARGET_SOURCE_TAG, plan_targets_external
from ..json_io import read_object
from ..runtime_images import is_inference_sim_image
from ..ui import detail
from .py_spy_capture import DATA, now

VERSION = "0.4.4"
TOOLS = "/opt/benchflow/py-spy"
SERVICE_ACCOUNT = "benchflow-py-spy-runtime"


def enabled(plan: DeploymentSource) -> bool:
    return (
        plan.execution.profiling.enabled
        and plan.execution.profiling.backend == "py-spy"
    )


def validate(plan: DeploymentSource) -> None:
    if not enabled(plan):
        return
    runtime = plan.deployment.runtime
    if plan.deployment.platform != "vllm" or plan.deployment.mode != "raw-vllm":
        raise ValidationError(
            "py-spy currently supports only vllm raw-vllm deployments"
        )
    if isinstance(plan, ResolvedRunPlan):
        if plan.benchmark.tool not in {"guidellm", "aiperf", "agentx"}:
            raise ValidationError(
                "py-spy currently supports GuideLLM, AIPerf and AgentX"
            )
        if plan_targets_external(plan) or (
            not plan.stages.deploy
            and plan.mlflow.tags.get(TARGET_SOURCE_TAG) != "deployment-ref"
        ):
            raise ValidationError(
                "py-spy requires an owned deployment configured for profiling; use its deployment reference"
            )
        _validate_window(plan)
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
    if "BENCHFLOW_PY_SPY_RELEASE" in runtime.env:
        raise ValidationError(
            "runtime.env.BENCHFLOW_PY_SPY_RELEASE is reserved for py-spy"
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


def _validate_window(plan: ResolvedRunPlan) -> None:
    """Refuse a sampling window that ends after a load of known duration."""
    if plan.benchmark.tool != "guidellm" or plan.benchmark.guidellm.replay:
        return
    from ..benchmark.runtime import guidellm_constraints, guidellm_load_values

    args = plan.benchmark.guidellm.args
    limits = [
        item["seconds"]
        for item in guidellm_constraints(args)
        if isinstance(item, dict)
        and item.get("kind") == "max_duration"
        and isinstance(item.get("seconds"), (int, float))
    ]
    if not limits:
        return
    load_seconds = min(limits) * max(1, len(guidellm_load_values(args)))
    profiling = plan.execution.profiling
    window_end = profiling.start_delay_seconds + profiling.duration_seconds
    if window_end > load_seconds:
        raise ValidationError(
            f"The py-spy window ends {window_end}s after the load starts "
            f"(start_delay_seconds {profiling.start_delay_seconds} + duration_seconds "
            f"{profiling.duration_seconds}), but the load lasts {load_seconds:g}s. "
            "Shorten the window or raise max_seconds."
        )


def bind_runner_platform(plan: ResolvedRunPlan, platform: str) -> ResolvedRunPlan:
    """The sampler binary copied into the serving pod must match that node."""
    if not enabled(plan):
        return plan
    from ..replay.runner_image import runner_node_selector

    runtime = plan.deployment.runtime
    selector = dict(runtime.node_selector)
    for key, value in runner_node_selector(platform).items():
        if selector.get(key, value) != value:
            raise ValidationError(
                f"py-spy serving selector {key} conflicts with the runner platform {platform}"
            )
        selector[key] = value
    return replace(
        plan,
        deployment=replace(
            plan.deployment, runtime=replace(runtime, node_selector=selector)
        ),
    )


def instrument(
    container: dict[str, Any], pod_spec: dict[str, Any], plan: DeploymentSource
) -> None:
    if not enabled(plan):
        return
    from ..remote_jobs import _remote_image

    validate(plan)
    env = container.setdefault("env", [])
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
    context["capabilities"] = {"add": ["SYS_PTRACE"], "drop": ["ALL"]}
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
            "image": _remote_image(plan),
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
        self.kubectl = ""
        self.targets: list[dict] = []
        self.records: list[dict] = []
        self.attempt = uuid4().hex
        self.remote_directory = f"{DATA}/attempt-{self.attempt}"
        self.cancel = threading.Event()
        self.recording = threading.Event()
        self.thread: threading.Thread | None = None
        self.stop_thread: threading.Thread | None = None
        self.error = ""
        self.launched_at = ""
        self.load_ended_at = ""

    def _discover(self) -> list[dict]:
        pods = run_json_command(
            [
                self.kubectl,
                "get",
                "pods",
                "-l",
                f"benchflow.io/release={self.plan.deployment.release_name},app.kubernetes.io/component=raw-vllm",
                "-n",
                self.plan.deployment.namespace,
                "-o",
                "json",
            ]
        )
        targets = []
        for pod in pods.get("items", []):
            pod_ready = any(
                cond.get("type") == "Ready" and cond.get("status") == "True"
                for cond in pod.get("status", {}).get("conditions", [])
            )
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
                        "ready": pod_ready
                        and status.get("ready", False)
                        and not pod["metadata"].get("deletionTimestamp"),
                    }
                )
        return sorted(targets, key=lambda x: x["pod"])

    def _exec(
        self, target: dict, args: list[str], *, timeout: int = 60
    ) -> subprocess.CompletedProcess:
        with command_deadline(time.monotonic() + timeout):
            return run_command(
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
                check=False,
            )

    def _parallel(self, action):
        # Each worker inherits the selected target credentials and collection deadline.
        with ThreadPoolExecutor(max_workers=len(self.targets)) as pool:
            jobs = [
                pool.submit(copy_context().run, action, target)
                for target in self.targets
            ]
            return [job.result() for job in jobs]

    def _helper_args(self, mode: str) -> list[str]:
        runtime = self.plan.deployment.runtime
        workers = runtime.tensor_parallelism * runtime.pipeline_parallelism
        return [
            "python3",
            f"{TOOLS}/capture.py",
            mode,
            "--directory",
            self.remote_directory,
            "--binary",
            f"{TOOLS}/py-spy",
            "--workers",
            str(workers if workers > 1 else 0),
        ]

    def prepare(self) -> None:
        try:
            self._inspect_serving_processes()
        except Exception as exc:
            self.error = str(exc)
            raise

    def _inspect_serving_processes(self) -> None:
        self.kubectl = require_any_command("oc", "kubectl")
        self.output.mkdir(parents=True, exist_ok=True)
        self.targets = self._discover()
        if (
            not self.targets
            or len(self.targets) != self.plan.deployment.runtime.replicas
            or not all(t["ready"] for t in self.targets)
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
            workers = (
                self.plan.deployment.runtime.tensor_parallelism
                * self.plan.deployment.runtime.pipeline_parallelism
            )
            # The helper can spend 20 seconds dumping each required PID separately.
            result = self._exec(
                target, self._helper_args("inspect"), timeout=(workers + 2) * 20 + 15
            )
            (directory / "preflight.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                raise CommandError(
                    f"py-spy process inspection failed for {target['pod']}; check SYS_PTRACE, seccomp and Python compatibility in preflight.log"
                )
            (directory / "preflight.json").write_text(
                json.dumps(json.loads(result.stdout), indent=2)
            )

        self._parallel(preflight)

    def start(self) -> None:
        if self.thread is not None:
            return
        self.launched_at = now()
        self.thread = threading.Thread(
            target=copy_context().run,
            args=(self._run,),
            name="benchflow-py-spy",
            daemon=True,
        )
        self.thread.start()
        detail(
            f"Scheduled py-spy capture {self.plan.execution.profiling.start_delay_seconds}s after load-generator launch"
        )

    def _window_outlived_load(self, directory: Path) -> bool:
        """Exporting a finished window may outlive the load. Sampling may not."""
        if not self.cancel.is_set():
            return False
        capture = read_object(directory / "capture.json")
        window_ended_at = capture.get("interrupt_sent_at")
        if not window_ended_at or not self.load_ended_at:
            return True
        return datetime.fromisoformat(window_ended_at) > datetime.fromisoformat(
            self.load_ended_at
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
            if result.returncode:
                record["error"] = "py-spy record failed; see record.log and exec.log"
            (directory / "exec.log").write_text(result.stdout + result.stderr)
        except Exception as exc:
            record["error"] = str(exc)
        finally:
            try:
                with command_deadline(time.monotonic() + 120):
                    copied = run_command(
                        [
                            self.kubectl,
                            "cp",
                            "-n",
                            self.plan.deployment.namespace,
                            "-c",
                            target["container"],
                            f"{target['pod']}:{self.remote_directory}/.",
                            str(directory),
                        ],
                        capture_output=True,
                        check=False,
                    )
                (directory / "copy.log").write_text(copied.stdout + copied.stderr)
                record["copied"] = copied.returncode == 0
                if copied.returncode:
                    record.setdefault("error", "could not collect py-spy artifacts")
            except Exception as exc:
                record.setdefault("error", f"could not collect py-spy artifacts: {exc}")
        if "error" not in record:
            try:
                from .py_spy_report import analyze_capture

                if self._window_outlived_load(directory):
                    raise CommandError(
                        "load generator exited before the sampling window ended"
                    )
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
            self.recording.set()
            self.records = self._parallel(self._capture)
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
        if self.cancel.is_set():
            return
        self.cancel.set()
        if (
            self.thread is None
            or not self.thread.is_alive()
            or not self.recording.is_set()
        ):
            return

        def signal_recorders():
            def stop(target):
                result = self._exec(target, self._helper_args("stop"), timeout=15)
                if result.returncode:
                    raise CommandError(result.stderr.strip() or "py-spy stop failed")

            try:
                self._parallel(stop)
            except Exception as exc:
                self.error = self.error or f"could not stop capture: {exc}"

        # Measurement ends when the native process exits. Readback and an
        # interrupted sampler's shutdown can finish while the harness parses results.
        self.stop_thread = threading.Thread(
            target=copy_context().run,
            args=(signal_recorders,),
            name="benchflow-py-spy-stop",
            daemon=True,
        )
        self.stop_thread.start()

    def finish(self, ended_at: str) -> None:
        self._stop()
        for worker in (self.thread, self.stop_thread):
            if worker is not None and worker.ident is not None:
                worker.join()
        if self.thread is None:
            self.error = self.error or "load generator was never launched"
        complete = (
            bool(self.records)
            and len(self.records) == len(self.targets)
            and all(t["status"] == "complete" for t in self.records)
            and not self.error
        )
        # Free bounded emptyDir storage on a retained deployment only after its
        # exact attempt has been copied. Keep the remote path for failed copies.
        for record in self.records:
            if record.get("copied"):
                try:
                    result = self._exec(record, self._helper_args("clean"), timeout=15)
                    if result.returncode:
                        record["cleanup_error"] = (
                            result.stderr.strip() or "py-spy cleanup failed"
                        )
                except Exception as exc:
                    record["cleanup_error"] = str(exc)
        summary = {
            "remote_directory": self.remote_directory,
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
