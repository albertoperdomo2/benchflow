"""Nsight Systems launch instrumentation and bounded, all-replica capture."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..cluster import CommandError, require_any_command, run_json_command
from ..gpu_resources import gpu_count_per_pod
from ..contracts.models import ResolvedRunPlan, ValidationError
from ..runtime_images import is_inference_sim_image
from .nsys_report import analyze_capture, write_report

# Official NVIDIA 2026.2.1 CLI, multi-architecture index (amd64 and arm64).
NSYS_IMAGE = "nvcr.io/nvidia/devtools/nsight-systems-cli@sha256:e47b23c4d0c878664bdf3b05b32632af45813fea5a20b51542193460c7486908"
TOOLS = "/opt/benchflow/nsys"
DATA = "/var/tmp/benchflow-nsys"
BINARY = f"{TOOLS}/benchflow-nsys"
SESSION = "benchflow"
TRACE = "cuda,nvtx,osrt,nccl"


def enabled(plan: ResolvedRunPlan) -> bool:
    return (
        plan.execution.profiling.enabled and plan.execution.profiling.backend == "nsys"
    )


def validate(plan: ResolvedRunPlan) -> None:
    if not enabled(plan):
        return
    if plan.deployment.platform not in {"vllm", "llm-d", "rhoai"}:
        raise ValidationError("nsys profiling supports vllm, llm-d and rhoai")
    if plan.benchmark.tool != "guidellm":
        raise ValidationError(
            "nsys currently requires GuideLLM's explicit post-warmup measurement hook; "
            "AgentX, AIPerf and Inference Perf warmup synchronization is not implemented"
        )
    if is_inference_sim_image(plan.deployment.runtime.image):
        raise ValidationError(
            "nsys requires a real NVIDIA CUDA vLLM runtime, not inference-sim"
        )
    runtime = plan.deployment.runtime
    tokens = " ".join(runtime.vllm_args).replace("=", " ").split()
    for index, token in enumerate(tokens[:-1]):
        if token in {
            "--distributed-executor-backend",
            "--data-parallel-backend",
        } and tokens[index + 1] in {"ray", "external_launcher"}:
            raise ValidationError(
                "nsys does not support externally launched Ray/MPI workers"
            )
    if any(arg.startswith("--profiler-config") for arg in runtime.vllm_args) or any(
        key.startswith("VLLM_TORCH_PROFILER") for key in runtime.env
    ):
        raise ValidationError(
            "nsys cannot be combined with a second vLLM/CUPTI profiler"
        )
    if runtime.env.get("VLLM_WORKER_MULTIPROC_METHOD", "spawn") != "spawn":
        raise ValidationError("nsys requires VLLM_WORKER_MULTIPROC_METHOD=spawn")


def instrument(
    container: dict[str, Any], pod_spec: dict[str, Any], plan: ResolvedRunPlan
) -> None:
    """Wrap an explicit serving command; leave disabled deployments untouched."""
    if not enabled(plan):
        return
    validate(plan)
    env = container.setdefault("env", [])
    if any(item.get("name") == "BENCHFLOW_NSYS_RELEASE" for item in env):
        return
    command = container.get("command")
    if not command:
        raise ValidationError("nsys needs an explicit serving container command")
    for name in ("benchflow-nsys-tools", "benchflow-nsys-data"):
        if any(volume.get("name") == name for volume in pod_spec.get("volumes", [])):
            # A second instrumented container in the same pod shares the CLI.
            existing = next(
                volume for volume in pod_spec["volumes"] if volume.get("name") == name
            )
            if existing.get("emptyDir") != {
                "sizeLimit": "8Gi" if name.endswith("tools") else "20Gi"
            }:
                raise ValidationError(
                    f"runtime volume name {name} is reserved for Nsight"
                )
            continue
        pod_spec.setdefault("volumes", []).append(
            {
                "name": name,
                "emptyDir": {"sizeLimit": "8Gi" if name.endswith("tools") else "20Gi"},
            }
        )
    init = pod_spec.setdefault("initContainers", [])
    if not any(item.get("name") == "benchflow-nsys-install" for item in init):
        init.append(
            {
                "name": "benchflow-nsys-install",
                "image": NSYS_IMAGE,
                "command": ["/bin/sh", "-ec"],
                "args": [
                    'cp -R "${NSYS_INSTALL_DIR}/." /tools/\n'
                    "binary=$(find /tools -type f -name nsys)\n"
                    'test -n "$binary" && test "$(printf "%s\\n" "$binary" | wc -l)" -eq 1 && test -x "$binary"\n'
                    'ln -sf "${binary#/tools/}" /tools/benchflow-nsys\n'
                    # The volume root belongs to kubelet, not the OpenShift UID.
                    "find /tools -mindepth 1 -exec chmod a+rX {} +\n"
                ],
                "volumeMounts": [
                    {"name": "benchflow-nsys-tools", "mountPath": "/tools"}
                ],
                "resources": {
                    "requests": {
                        "cpu": "100m",
                        "memory": "128Mi",
                        "ephemeral-storage": "2Gi",
                    },
                    "limits": {"memory": "512Mi", "ephemeral-storage": "8Gi"},
                },
            }
        )
    name = container["name"]
    resources = container.setdefault("resources", {})
    resources.setdefault("requests", {}).setdefault("ephemeral-storage", "2Gi")
    resources.setdefault("limits", {}).setdefault("ephemeral-storage", "28Gi")
    env.extend(
        [
            {"name": "BENCHFLOW_NSYS_RELEASE", "value": plan.deployment.release_name},
            {"name": "BENCHFLOW_NSYS_DIR", "value": f"{DATA}/{name}"},
        ]
    )
    if not any(item.get("name") == "VLLM_WORKER_MULTIPROC_METHOD" for item in env):
        env.append({"name": "VLLM_WORKER_MULTIPROC_METHOD", "value": "spawn"})
    container.setdefault("volumeMounts", []).extend(
        [
            {"name": "benchflow-nsys-tools", "mountPath": TOOLS, "readOnly": True},
            {"name": "benchflow-nsys-data", "mountPath": DATA},
        ]
    )
    argv = [*command, *container.get("args", [])]
    container["command"] = ["/bin/sh", "-ec"]
    container["args"] = [
        'mkdir -p "$BENCHFLOW_NSYS_DIR/state/home" "$BENCHFLOW_NSYS_DIR/state/tmp" "$BENCHFLOW_NSYS_DIR/report"\n'
        "original_home=${HOME:-/tmp}; original_tmp=${TMPDIR:-/tmp}; original_cache=${XDG_CACHE_HOME:-/tmp}\n"
        f'exec env HOME="$BENCHFLOW_NSYS_DIR/state/home" TMPDIR="$BENCHFLOW_NSYS_DIR/state/tmp" '
        f"{BINARY} launch --session-new={SESSION} --trace={TRACE} "
        "--cuda-graph-trace=node --wait=all --show-output=true "
        'env HOME="$original_home" TMPDIR="$original_tmp" XDG_CACHE_HOME="$original_cache" "$@"',
        "benchflow-nsys",
        *argv,
    ]


def now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _expected_workers(plan: ResolvedRunPlan) -> int:
    runtime = plan.deployment.runtime
    gpu_count_per_pod(plan.deployment)
    tokens = " ".join(runtime.vllm_args).replace("=", " ").split()
    dp = 1
    for index, token in enumerate(tokens[:-1]):
        if token == "--data-parallel-size":
            dp = int(tokens[index + 1])
    world = runtime.tensor_parallelism * runtime.pipeline_parallelism * dp
    if plan.deployment.platform == "vllm" and (
        plan.deployment.options.get("distributed") or {}
    ).get("enabled"):
        world //= runtime.replicas
    return world


class NsysSession:
    """One measured window, all serving pods, with explicit capture validity."""

    def __init__(self, plan: ResolvedRunPlan, output_dir: Path):
        validate(plan)
        self.plan = plan
        self.output = output_dir / "profiling" / "nsys"
        self.targets: list[dict[str, Any]] = []
        self.records: list[dict[str, Any]] = []
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None
        self.error = ""
        self.measurement_started_at = ""
        self.kubectl = require_any_command("oc", "kubectl")

    def _discover(self) -> list[dict[str, Any]]:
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
        found = []
        for pod in pods.get("items", []):
            for container in pod.get("spec", {}).get("containers", []):
                env = {
                    item["name"]: item.get("value") for item in container.get("env", [])
                }
                if (
                    env.get("BENCHFLOW_NSYS_RELEASE")
                    != self.plan.deployment.release_name
                ):
                    continue
                status = next(
                    (
                        item
                        for item in pod.get("status", {}).get("containerStatuses", [])
                        if item["name"] == container["name"]
                    ),
                    {},
                )
                found.append(
                    {
                        "pod": pod["metadata"]["name"],
                        "uid": pod["metadata"]["uid"],
                        "node": pod["spec"].get("nodeName"),
                        "container": container["name"],
                        "pod_index": pod["metadata"]
                        .get("labels", {})
                        .get("apps.kubernetes.io/pod-index"),
                        "image": container.get("image"),
                        "image_id": status.get("imageID"),
                        "restart_count": status.get("restartCount", 0),
                        "ready": status.get("ready", False)
                        and not pod["metadata"].get("deletionTimestamp"),
                        "directory": env["BENCHFLOW_NSYS_DIR"],
                        "expected_gpus": _expected_workers(self.plan),
                    }
                )
        return sorted(found, key=lambda item: (item["pod"], item["container"]))

    def _exec(
        self, target: dict[str, Any], args: list[str], *, log: str, check: bool = True
    ) -> subprocess.CompletedProcess:
        state = target["directory"] + "/state"
        command = [
            self.kubectl,
            "exec",
            target["pod"],
            "-n",
            self.plan.deployment.namespace,
            "-c",
            target["container"],
            "--",
            "env",
            f"HOME={state}/home",
            f"TMPDIR={state}/tmp",
            BINARY,
            *args,
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=300, check=False
        )
        directory = self.output / target["pod"] / target["container"]
        directory.mkdir(parents=True, exist_ok=True)
        (directory / log).write_text((result.stdout or "") + (result.stderr or ""))
        if check and result.returncode:
            raise CommandError(
                f"nsys {args[0]} failed for {target['pod']}/{target['container']}; see {log}"
            )
        return result

    def prepare(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        self.targets = self._discover()
        if (
            len({item["pod"] for item in self.targets})
            != self.plan.deployment.runtime.replicas
        ):
            raise CommandError(
                "nsys did not discover every expected serving replica; redeploy with profiling enabled"
            )
        if not all(item["ready"] for item in self.targets):
            raise CommandError("nsys requires all serving containers to be ready")

        def preflight(target):
            self._exec(target, ["--version"], log="version.log")
            result = self._exec(
                target,
                ["sessions", "list", "--output-format=json"],
                log="preflight.log",
            )

            def contains_session(value):
                if isinstance(value, dict):
                    return any(contains_session(item) for item in value.values())
                if isinstance(value, list):
                    return any(contains_session(item) for item in value)
                return value == SESSION

            if not contains_session(json.loads(result.stdout)):
                raise CommandError(
                    f"Nsight launch session is missing for {target['pod']}/{target['container']}"
                )

        with ThreadPoolExecutor(max_workers=min(32, len(self.targets))) as pool:
            list(pool.map(preflight, self.targets))

    def start(self) -> None:
        if self.thread is not None:
            return
        self.measurement_started_at = now()
        self.thread = threading.Thread(
            target=self._run, name="benchflow-nsys", daemon=True
        )
        self.thread.start()

    def _copy(self, target: dict[str, Any], directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            [
                self.kubectl,
                "cp",
                "-n",
                self.plan.deployment.namespace,
                "-c",
                target["container"],
                f"{target['pod']}:{target['directory']}/report/.",
                str(directory),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        (directory / "copy.log").write_text(
            (result.stdout or "") + (result.stderr or "")
        )
        if result.returncode:
            raise CommandError("could not copy Nsight report files")

    def _capture(self, target: dict[str, Any]) -> dict[str, Any]:
        record = {**target, "status": "failed", "started_at": None, "stopped_at": None}
        directory = self.output / target["pod"] / target["container"]
        active = False
        attempted = False
        try:
            if self.cancel.is_set():
                raise CommandError("benchmark ended before Nsight capture started")
            # A timed-out start may already have activated collection.
            active = attempted = True
            self._exec(
                target,
                [
                    "start",
                    f"--session={SESSION}",
                    f"--output={target['directory']}/report/capture",
                    # The launch command rejects these two switches.
                    "--sample=none",
                    "--cpuctxsw=none",
                    "--export=sqlite",
                    "--force-overwrite=true",
                ],
                log="start.log",
            )
            record["started_at"] = now()
            started = time.monotonic()
            interrupted = self.cancel.wait(
                self.plan.execution.profiling.duration_seconds
            )
            record["window_seconds"] = time.monotonic() - started
            record["stop_requested_at"] = now()
            self._exec(target, ["stop", f"--session={SESSION}"], log="stop.log")
            active = False
            record["stopped_at"] = now()
            if interrupted:
                raise CommandError(
                    "benchmark ended before the full Nsight measurement window elapsed"
                )
        except Exception as exc:
            record["error"] = str(exc)
        finally:
            if active:
                try:
                    result = self._exec(
                        target,
                        ["stop", f"--session={SESSION}"],
                        log="stop-after-failure.log",
                        check=False,
                    )
                    if result.returncode:
                        record["stop_error"] = (
                            "Nsight stop failed; see stop-after-failure.log"
                        )
                except Exception as exc:
                    record["stop_error"] = str(exc)
            if attempted:
                try:
                    self._copy(target, directory)
                except Exception as exc:
                    record.setdefault("error", str(exc))
                    record["copy_error"] = str(exc)
        if "error" not in record:
            try:
                record.update(
                    analyze_capture(directory, expected_gpus=target["expected_gpus"])
                )
            except Exception as exc:
                record["error"] = str(exc)
        return record

    def _run(self) -> None:
        try:
            with ThreadPoolExecutor(max_workers=min(32, len(self.targets))) as pool:
                self.records = list(pool.map(self._capture, self.targets))
            current = self._discover()

            def fingerprint(items):
                return {(x["uid"], x["container"], x["restart_count"]) for x in items}

            if fingerprint(current) != fingerprint(self.targets) or not all(
                item["ready"] for item in current
            ):
                self.error = "serving containers changed, restarted or became unready during capture"
        except Exception as exc:
            self.error = str(exc)

    def finish(self, ended_at: str) -> None:
        self.cancel.set()
        if self.thread is not None:
            self.thread.join()
        else:
            self.error = self.error or "measured workload never started"
        complete = (
            bool(self.records)
            and len(self.records) == len(self.targets)
            and all(item["status"] == "complete" for item in self.records)
            and not self.error
        )
        summary = {
            "backend": "nsys",
            "status": "complete" if complete else "incomplete",
            "diagnostic_run": True,
            "error": self.error or None,
            "measurement_started_at": self.measurement_started_at,
            "benchmark_ended_at": ended_at,
            "duration_seconds": self.plan.execution.profiling.duration_seconds,
            "trace": TRACE,
            "cpu_sampling": False,
            "expected_containers": len(self.targets),
            "captures": self.records,
        }
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "summary.json").write_text(json.dumps(summary, indent=2))
        write_report(self.output, summary)
        if not complete:
            raise CommandError(
                "Nsight capture incomplete; see profiling/nsys/summary.json"
            )
