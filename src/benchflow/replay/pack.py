"""Build and verify a local replay pack before making it available to workers."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from ..contracts import ValidationError
from ..loaders import load_run_plan_data
from .git import export_git, verify_git
from .input_store import cache_root
from .inputs import export_inputs, verify_input_pack
from .oci import export_image, image_path, verify_layout


def read_pack(directory: Path) -> list:
    path = directory / "run-plan.json"
    if directory.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValidationError("A replay pack requires a regular run-plan.json")
    try:
        raw = json.loads(path.read_bytes())
    except (ValueError, UnicodeError) as exc:
        raise ValidationError("Invalid run-plan.json in replay pack") from exc
    entries = raw if isinstance(raw, list) else [raw]
    if not entries or not all(isinstance(item, dict) for item in entries):
        raise ValidationError("Expected one or more sealed RunPlans in replay pack")
    plans = [load_run_plan_data(item) for item in entries]
    checked = set()
    files = {}
    for plan in plans:
        lock = plan.replay
        if lock is None:
            raise ValidationError(
                "Historical RunPlans have no recorded inputs to pack or verify"
            )
        verify_input_pack(lock.inputs, directory, seen=files)
        if lock.git:
            from .llmd import verify_chart

            verify_git(lock.git, directory)
            verify_chart(lock.git, directory)
        for ref in lock.images.values():
            path = image_path(ref, directory)
            platform = lock.runner_platform if ref == lock.runner_image else ""
            if (path, platform) not in checked:
                verify_layout(ref, path, runner_platform=platform)
                checked.add((path, platform))
    return plans


def write_pack(plans: list, output: Path, *, cache_dir: Path | None = None) -> None:
    if not plans or any(plan.replay is None for plan in plans):
        raise ValidationError(
            "Packing requires a sealed RunPlan. Resolve the original Experiment to create one."
        )
    if output.exists() or output.is_symlink():
        raise ValidationError(f"Replay pack destination already exists: {output}")
    root = cache_root(cache_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".bflow-pack-") as stage:
        pack = Path(stage) / "pack"
        pack.mkdir()
        entries = [plan.to_dict() for plan in plans]
        (pack / "run-plan.json").write_text(
            json.dumps(
                entries[0] if len(entries) == 1 else entries, indent=2, sort_keys=True
            )
            + "\n"
        )
        copied = set()
        files = {}
        for plan in plans:
            lock = plan.replay
            export_inputs(lock.inputs, pack, cache_dir=root, seen=files)
            if lock.git:
                from .llmd import export_chart

                export_git(lock.git, pack, cache_dir=root)
                export_chart(lock.git, pack, root)
            for ref in lock.images.values():
                digest = ref.split("@")[1]
                if digest not in copied:
                    export_image(ref, pack, root)
                    copied.add(digest)
        read_pack(pack)
        if output.exists() or output.is_symlink():
            raise ValidationError(f"Replay pack destination already exists: {output}")
        try:
            pack.rename(output)
        except OSError as exc:
            if output.exists():
                raise ValidationError(
                    f"Replay pack destination already exists: {output}"
                ) from exc
            raise
