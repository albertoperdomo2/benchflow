from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from ..contracts import BundleManifest, ValidationError
from ..benchmarks.readers import get_result_reader
from .manifest import write_manifest


def import_results(
    source: Path,
    output: Path,
    *,
    tool: str,
    model: str | None = None,
    version_label: str | None = None,
    accelerator: str | None = None,
    gpu_count: int | None = None,
    replicas: int | None = None,
    tp: int | None = None,
) -> Path:
    """Copy raw tool output into a new bundle, committing the directory as a unit."""
    source = source.resolve(strict=True)
    if output.is_symlink():
        raise ValidationError(f"Bundle destination is a symbolic link: {output}")
    output = output.resolve()
    if output == source or output.is_relative_to(source):
        raise ValidationError("The bundle destination must be outside the raw input")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValidationError(f"Bundle destination must be new or empty: {output}")
    if source.is_dir() and any(p.is_symlink() for p in source.rglob("*")):
        raise ValidationError(
            "Import requires a raw directory containing regular files and directories"
        )
    reader = get_result_reader(tool)
    if reader is None:
        raise ValidationError(f"Raw result import is unsupported for {tool!r}")
    paths = reader.files(source, allow_custom_name=True)
    if not paths:
        raise ValidationError(f"No {tool} benchmark JSON found in {source}")
    for path in paths:
        reader.read(path)
    canonical = reader.bundle_name(paths[0])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".bflow-import-") as tmp:
        staged = Path(tmp) / "bundle"
        benchmark = staged / "benchmark"
        if source.is_dir():
            shutil.copytree(source, benchmark)
            if canonical != paths[0].name:
                (benchmark / paths[0].relative_to(source)).rename(benchmark / canonical)
        else:
            benchmark.mkdir(parents=True)
            shutil.copy2(source, benchmark / canonical)
        write_manifest(
            staged,
            BundleManifest(
                producer="external",
                tool=tool,
                evidence={"benchmark": "benchmark"},
                model=model,
                version_label=version_label,
                accelerator=accelerator,
                gpu_count=gpu_count,
                replicas=replicas,
                tp=tp,
            ),
        )
        staged.replace(output)
    return output
