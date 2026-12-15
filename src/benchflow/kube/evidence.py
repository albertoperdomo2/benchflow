"""Capture command output and identify pod containers for evidence collectors."""

from pathlib import Path

from ..cluster import run_command


def pod_container_names(pod: dict, *, include_all: bool = False) -> list[str]:
    kinds = (
        ("containers", "initContainers", "ephemeralContainers")
        if include_all
        else ("containers",)
    )
    spec = pod.get("spec") or {}
    return [
        str(entry["name"])
        for kind in kinds
        if isinstance(spec.get(kind), list)
        for entry in spec[kind]
        if isinstance(entry, dict) and entry.get("name")
    ]


def write_command_snapshot(
    kubectl_cmd: str,
    output_dir: Path,
    name: str,
    command: list[str],
) -> bool:
    result = run_command([kubectl_cmd, *command], capture_output=True, check=False)
    output = result.stdout or result.stderr or ""
    if not output.strip():
        return False
    suffix = "txt" if result.returncode == 0 else "error.txt"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{name}.{suffix}").write_text(output, encoding="utf-8")
    return result.returncode == 0
