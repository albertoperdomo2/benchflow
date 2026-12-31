"""Compare headline measurements and state whether the comparison is sound."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from ..benchmarks.registry import TOOLS
from ..contracts import ValidationError
from .comparison import (
    _baseline_label,
    _comparison_runs,
    _workload_details,
    recorded_workload,
)
from .load_points import LoadPoint, load_points
from .sources import ComparisonRun

_COUNTS = {"requests_successful", "requests_failed"}
_HARDWARE = ("accelerator", "gpu_count")


def _name(load: dict) -> str:
    return ", ".join(f"{k}={v:g}" if k != "forge_test" else v for k, v in load.items())


def _at(load: dict) -> str:
    return f" at {_name(load)}" if load else ""


def _change(current: LoadPoint, reference: LoadPoint) -> dict[str, float]:
    return {
        name: round((value / reference.metrics[name] - 1) * 100, 2)
        for name, value in current.metrics.items()
        if name not in _COUNTS and reference.metrics.get(name)
    }


def _hardware_differences(runs: list[ComparisonRun]) -> list[str]:
    reasons = []
    for field in _HARDWARE:
        recorded = {run.label: getattr(run.manifest, field) for run in runs}
        if len({value for value in recorded.values() if value is not None}) > 1:
            values = ", ".join(f"{label} {value}" for label, value in recorded.items())
            reasons.append(f"{field} differs and rates are not normalized: {values}")
    return reasons


def _quality(run: ComparisonRun, points: list[LoadPoint]) -> list[str]:
    reasons = []
    if run.manifest.outcome is None:
        reasons.append(f"{run.label}: the run outcome was not recorded")
    for point in points:
        if failed := point.metrics.get("requests_failed"):
            total = failed + point.metrics.get("requests_successful", 0)
            reasons.append(
                f"{run.label}: {failed:g} of {total:g} requests failed{_at(point.load)}"
            )
    if any("load_step" in point.load for point in points):
        reasons.append(
            f"{run.label}: the offered load was not recorded, so points match by order"
        )
    return reasons


def _mismatch(run: ComparisonRun, baseline: ComparisonRun) -> str:
    """Say why a run measured something else than the baseline, or return nothing."""
    tool, expected = run.manifest.tool, baseline.manifest.tool
    if tool != expected:
        return f"it used {tool} instead of {expected}"
    try:
        _workload_details([baseline, run])
    except ValidationError as exc:
        return str(exc)
    return ""


def _excluded(run: ComparisonRun, baseline: ComparisonRun, points: list) -> str:
    if run.partial:
        return f"the run {run.manifest.outcome}"
    if not points:
        return "no headline measurement was recorded"
    return _mismatch(run, baseline)


def compare_bundles(
    bundles: tuple[Path, ...], *, baseline: str | None = None
) -> dict[str, object]:
    """Return every measured point, with changes only where a comparison is sound.

    Each run is judged against the baseline, so one that measured something else
    does not hide the others. The verdict is invalid when no change can be stated,
    conditional when a listed reason limits the conclusion, and valid otherwise.
    """
    runs = _comparison_runs(bundles)
    tools = {run.manifest.tool for run in runs}
    if len(runs) < 2:
        raise ValidationError("Choose at least two bundles to compare")
    if any(tool not in TOOLS or TOOLS[tool].report_kind == "forge" for tool in tools):
        raise ValidationError(
            f"JSON comparison does not support {', '.join(sorted(tools))}. "
            "Use --output for an HTML report."
        )
    selected = _baseline_label(runs, baseline)
    measured = {run.label: load_points(run) for run in runs}
    baseline_run = next(run for run in runs if run.label == selected)
    excluded = {
        run.label: f"{run.label} is not compared: {problem}"
        for run in runs
        if (problem := _excluded(run, baseline_run, measured[run.label]))
    }
    comparable = {run.label for run in runs} - set(excluded)
    limits = _hardware_differences([run for run in runs if run.label in comparable])
    for run in runs:
        limits.extend(_quality(run, measured[run.label]))

    repeated = Counter(point.key for point in measured[selected])
    reference = {
        point.key: point
        for point in measured[selected]
        if repeated[point.key] == 1 and point.metrics.get("requests_successful") != 0
    }
    rows, matched = [], set()
    for run in runs:
        for point in measured[run.label]:
            row = {"run": run.label, **point.to_dict()}
            if (
                run.label != selected
                and {run.label, selected} <= comparable
                and point.key in reference
                and point.metrics.get("requests_successful") != 0
            ):
                row["change_percent"] = _change(point, reference[point.key])
                matched.add(point.key)
            rows.append(row)
    reasons = [*excluded.values(), *limits]
    if matched:
        reasons += _unmatched(runs, measured, selected, comparable, repeated)
    elif selected in comparable and len(comparable) > 1:
        reasons.insert(
            0, "No load point was measured in both the baseline and another run"
        )
    return {
        "verdict": "invalid" if not matched else "conditional" if reasons else "valid",
        "reasons": reasons,
        "baseline": selected,
        "runs": [_identity(run) for run in runs],
        "points": rows,
    }


def _unmatched(runs, measured, selected, comparable, repeated) -> list[str]:
    reasons = [
        f"{selected}: measured {count} times{_at(dict(key))}, so no change is stated there"
        for key, count in repeated.items()
        if count > 1
    ]
    for run in runs:
        if run.label == selected or run.label not in comparable:
            continue
        keys = {point.key for point in measured[run.label]}
        for owner, missing in (
            (run.label, keys - set(repeated)),
            (selected, set(repeated) - keys),
        ):
            loads = "; ".join(_name(dict(key)) for key in sorted(missing, key=str))
            if missing:
                other = selected if owner == run.label else run.label
                reasons.append(f"Measured in {owner} but not in {other}: {loads}")
    return reasons


def _identity(run: ComparisonRun) -> dict[str, object]:
    manifest = run.manifest
    record = {
        "label": run.label,
        "path": str(run.root),
        "outcome": manifest.outcome,
        "model": manifest.model,
        "accelerator": manifest.accelerator,
        "gpu_count": manifest.gpu_count,
        "replicas": manifest.replicas,
        "tp": manifest.tp,
        "workload": recorded_workload(run) or None,
    }
    return {key: value for key, value in record.items() if value is not None}
