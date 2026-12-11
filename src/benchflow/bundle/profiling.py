"""Find diagnostic evidence and preserve its meaning on restored bundles."""

from pathlib import Path

from ..contracts import BundleManifest, ValidationError


def py_spy_directory(root: Path, evidence: dict[str, str]) -> Path | None:
    profiling = root / evidence.get("profiling", "profiling")
    benchmark = root / evidence.get("benchmark", "benchmark")
    if benchmark.is_file():
        benchmark = benchmark.parent
    locations = (
        profiling if profiling.name == "py-spy" else profiling / "py-spy",
        benchmark / "profiling/py-spy",
    )
    for location in locations:
        if location.is_dir():
            if not location.resolve().is_relative_to(root.resolve()):
                raise ValidationError("py-spy evidence points outside the bundle")
            if (location / "summary.json").is_file() or any(
                path.is_file()
                and path.name
                in {
                    "capture.json",
                    "capture.speedscope.json",
                    "summary.json",
                    "preflight.json",
                    "preflight.log",
                    "exec.log",
                    "copy.log",
                    "record.log",
                    "functions.csv",
                    "index.html",
                }
                for path in location.glob("*/*")
            ):
                return location
    return None


def profiling_tags(
    capture: Path | None, plan: dict, tags: dict[str, str]
) -> dict[str, str]:
    """Recover the diagnostic marker for older locally saved runs."""
    execution = plan.get("execution") or {}
    config = execution.get("profiling") if isinstance(execution, dict) else None
    config = config if isinstance(config, dict) else {}
    if capture is not None or (
        config.get("backend") == "py-spy" and config.get("enabled") is True
    ):
        return {**tags, "profiling_backend": "py-spy", "profiling_diagnostic": "true"}
    if (
        config.get("enabled") is False
        and tags.get("profiling_backend") == "py-spy"
        and "profiling_diagnostic" not in tags
    ):
        return {**tags, "profiling_diagnostic": "false"}
    return tags


def diagnostic_backend(manifest: BundleManifest) -> str | None:
    """A selected but disabled profiler has no effect on a performance run."""
    tags = manifest.tags
    diagnostic = tags.get("profiling_diagnostic", "").strip().lower()
    enabled = tags.get("profiling_enabled", "").strip().lower()
    backend = tags.get("profiling_backend")
    if diagnostic == "true" or (
        backend == "py-spy" and diagnostic != "false" and enabled != "false"
    ):
        return backend or "profiling"
    return None


def require_performance_run(root: Path, manifest: BundleManifest) -> None:
    if backend := diagnostic_backend(manifest):
        raise ValidationError(
            f"{root.name} is diagnostic only ({backend}) and cannot "
            "be used in performance comparisons. Use bflow report run for this bundle."
        )
