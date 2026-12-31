"""Collect model profiling traces and directories declared in the deployment profile."""

import shlex
from pathlib import Path

from ..cluster import run_command
from ..contracts.models import RuntimeArtifactDirectorySpec
from ..ui import detail

RHOAI_PROFILER_OUTPUT_DIR = "/tmp/benchflow-profiler"


def collect_profiling_artifacts(
    kubectl_cmd: str,
    namespace: str,
    pod_name: str,
    artifacts_dir: Path,
) -> int:
    probe = run_command(
        [
            kubectl_cmd,
            "exec",
            pod_name,
            "-c",
            "main",
            "-n",
            namespace,
            "--",
            "sh",
            "-lc",
            (
                f"test -d {RHOAI_PROFILER_OUTPUT_DIR} && "
                f"find {RHOAI_PROFILER_OUTPUT_DIR} -maxdepth 1 -type f | head -n 1"
            ),
        ],
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0 or not probe.stdout.strip():
        return 0

    target_dir = artifacts_dir / "profiling" / pod_name
    target_dir.mkdir(parents=True, exist_ok=True)
    copy_result = run_command(
        [
            kubectl_cmd,
            "cp",
            "-c",
            "main",
            "-n",
            namespace,
            f"{pod_name}:{RHOAI_PROFILER_OUTPUT_DIR}/.",
            str(target_dir),
        ],
        capture_output=True,
        check=False,
    )
    if copy_result.returncode != 0:
        detail(f"Failed to copy profiling artifacts from pod {pod_name}")
        return 0
    return sum(1 for path in target_dir.rglob("*") if path.is_file())


def collect_runtime_artifact_directory(
    kubectl_cmd: str,
    namespace: str,
    pod_name: str,
    container_name: str,
    artifacts_dir: Path,
    source: RuntimeArtifactDirectorySpec,
) -> int:
    """Copy one profile-declared directory from a model runtime pod."""
    source_path = shlex.quote(source.path)
    probe = run_command(
        [
            kubectl_cmd,
            "exec",
            pod_name,
            "-c",
            container_name,
            "-n",
            namespace,
            "--",
            "sh",
            "-lc",
            (f"test -d {source_path} && find {source_path} -type f -print -quit"),
        ],
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0 or not probe.stdout.strip():
        return 0

    target_dir = artifacts_dir / "runtime-artifacts" / source.name / pod_name
    target_dir.mkdir(parents=True, exist_ok=True)
    copy_result = run_command(
        [
            kubectl_cmd,
            "cp",
            "-c",
            container_name,
            "-n",
            namespace,
            f"{pod_name}:{source.path}/.",
            str(target_dir),
        ],
        capture_output=True,
        check=False,
    )
    if copy_result.returncode != 0:
        detail(
            f"Failed to copy runtime artifact directory {source.name!r} "
            f"from pod {pod_name}"
        )
        return 0
    return sum(1 for path in target_dir.rglob("*") if path.is_file())
