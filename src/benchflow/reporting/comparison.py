"""Compare recorded benchmark measurements from local run bundles."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from typing import Any

from .measurements import LoadMeasurement, metric_figure
from .sources import ComparisonRun
from ..benchmarks.registry import TOOLS
from ..benchmarks.readers.forge import forge_run_roots

from ..benchmarks.comparability import (
    _extract_data_profile_params,
    validate_runs_compatibility,
)
from ..benchmarks.metrics import (
    metric_history_path,
    read_metric_history,
)
from ..bundle.profiling import require_performance_run
from ..bundle import BundleManifest, load_bundle
from ..benchmarks.readers import AIPERF_READER, GUIDELLM_READER
from ..benchmarks.readers.guidellm import _get_nested
from ..json_io import read_object
from ..contracts import ValidationError
from ..plotting import REPORT_COLOR_PALETTE
from .output import check_html_output


def _read_profile_evidence(path: Path, manifest: BundleManifest) -> dict:
    try:
        return read_object(path)
    except ValidationError:
        if manifest.outcome in {"failed", "cancelled", "killed"}:
            return {}
        raise


def _guide_profile(data: Any) -> dict:
    if not data:
        return {}
    from ..benchmarks.readers.guidellm import parse_request_profile

    sources = data if isinstance(data, list) else [data]
    profiles = [
        parse_request_profile(source) or {"dataset": source} for source in sources
    ]
    if len(profiles) == 1:
        return profiles[0]
    return {"workload_sources": json.dumps(profiles, sort_keys=True)}


def _workload_params(root: Path, manifest: BundleManifest) -> list[dict[str, Any]]:
    """Recover the same model and data-profile fields present in tracked runs."""
    plan_path = root / manifest.evidence.get("metadata", "metadata") / "run-plan.json"
    plan = _read_profile_evidence(plan_path, manifest) if plan_path.is_file() else {}
    spec = _get_nested(plan, "benchmark", manifest.tool) or {}
    args = spec.get("args") or {}
    if manifest.tool == "guidellm":
        params = _guide_profile(args.get("data"))
    else:
        params = {
            **args,
            **{k: spec[k] for k in ("dataset_url", "dataset_cap") if spec.get(k)},
        }
    if model := _get_nested(plan, "model", "name"):
        params["model"] = model
    params.update(manifest.params)
    if manifest.model:
        params["model"] = manifest.model
    location = root / manifest.evidence.get("benchmark", "benchmark")
    if manifest.tool == "inference-perf":
        workload = _get_nested(plan, "benchmark", "inference_perf") or {}
        if workload:
            params["workload_sources"] = json.dumps(
                {
                    k: workload[k]
                    for k in ("data", "load", "data_config", "config")
                    if k in workload
                },
                sort_keys=True,
            )
        return [params]
    if TOOLS[manifest.tool].report_kind == "aiperf":
        from .aiperf import _comparison_dataset_label, _comparison_model_name

        summaries = AIPERF_READER.files(location)
        summary = _read_profile_evidence(summaries[0], manifest) if summaries else {}
        run = [
            {
                "model": _get_nested(summary, "input_config", "model"),
                **params,
                "summary": summary,
            }
        ]
        model = _comparison_model_name(run)
        if model != "unknown":
            params.setdefault("model", model)
        dataset = _comparison_dataset_label(run)
        if dataset != "unknown":
            params["dataset"] = dataset
        return [params]

    profiles = []
    for path in GUIDELLM_READER.files(location):
        payload = _read_profile_evidence(path, manifest)
        args = payload.get("args") or {}
        spec = _get_nested(payload, "config", "spec") or {}
        for item in payload.get("benchmarks") or []:
            model = (
                _get_nested(args, "backend_kwargs", "model")
                or _get_nested(spec, "backend", "model")
                or _get_nested(item, "config", "backend", "model")
            )
            data = (
                _get_nested(item, "request_loader", "data")
                or _get_nested(item, "config", "requests", "data")
                or _get_nested(args, "data")
                or _get_nested(spec, "data")
            )
            profiles.append({**_guide_profile(data), "model": model, **params})
    return profiles or [params]


def recorded_workload(run: ComparisonRun) -> dict[str, Any]:
    """Return the model and request shape that every measurement of a run shares."""
    tool = TOOLS.get(run.manifest.tool)
    if tool is None or tool.report_kind == "forge":
        return {}
    shapes = [
        {
            **{k: params[k] for k in ("model", "dataset") if params.get(k)},
            **_extract_data_profile_params(params),
        }
        for params in _workload_params(run.root, run.manifest)
    ]
    return {
        key: value
        for key, value in shapes[0].items()
        if all(shape.get(key) == value for shape in shapes)
    }


def _comparison_runs(bundles: tuple[Path, ...]) -> list[ComparisonRun]:
    if not bundles:
        raise ValidationError("Choose local benchmark bundles to compare")
    roots = []
    for path in bundles:
        root = path.resolve()
        children = []
        if not (root / "bundle.json").exists():
            children = forge_run_roots(root)
            if root not in children:
                for candidate in sorted(root.glob("*/bundle.json")):
                    child = candidate.parent
                    if child not in children and load_bundle(child).tool == "forge":
                        children.append(child)
        roots.extend(children or [root])
    if len(set(roots)) != len(roots):
        raise ValidationError("Choose distinct bundle directories to compare")
    manifests = [load_bundle(root) for root in roots]
    for root, manifest in zip(roots, manifests, strict=True):
        require_performance_run(root, manifest)
    names = [m.version_label or root.name for root, m in zip(roots, manifests)]
    counts = Counter(names)
    labels = set()
    runs = []
    for root, m, base in zip(roots, manifests, names, strict=True):
        if counts[base] > 1 and base != root.name:
            base = f"{base} ({root.name})"
        label = base
        suffix = 2
        while label in labels:
            label = f"{base} ({suffix})"
            suffix += 1
        labels.add(label)
        runs.append(ComparisonRun(root, m, label))
    return runs


def _baseline_label(runs, baseline, *, allow_csv_version=False):
    if not baseline:
        return runs[0].label
    exact = [run.label for run in runs if run.label == baseline]
    matches = exact or [run.label for run in runs if run.matches_baseline(baseline)]
    if allow_csv_version and not matches:
        return baseline
    if len(matches) != 1:
        raise ValidationError(
            f"Choose one baseline from: {', '.join(run.label for run in runs)}"
        )
    return matches[0]


def _workload_details(runs):
    profiles = [
        params for run in runs for params in _workload_params(run.root, run.manifest)
    ]
    try:
        model, description = validate_runs_compatibility(
            [{"params": p} for p in profiles]
        )
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    for key in (
        "dataset",
        "dataset_url",
        "dataset_type",
        "dataset_cap",
        "scenario",
        "kind",
        "workload_sources",
        "synthetic_input_tokens_mean",
        "synthetic_input_tokens_stddev",
        "output_tokens_mean",
        "output_tokens_stddev",
    ):
        values = {str(p[key]) for p in profiles if p.get(key) is not None}
        if len(values) > 1:
            raise ValidationError(
                f"Data profile mismatch for {key}: {', '.join(sorted(values))}"
            )
    details = [f"Model {escape(str(model))}" if model else "Model unavailable"]
    if datasets := sorted({str(p["dataset"]) for p in profiles if p.get("dataset")}):
        details.append(f"Dataset {escape(datasets[0])}")
    if description:
        details.append(f"Data profile {escape(description)}")
    return model, details


def _metric_details(runs, kind):
    series = defaultdict(list)
    key_runs = defaultdict(set)
    partial_requests = False
    for i, run in enumerate(runs):
        grouped = defaultdict(list)
        archived = metric_history_path(run.root, run.manifest).is_file()
        path = run.evidence("benchmark")
        if kind == "guidellm" and path and not archived:
            labels = {
                "concurrency": "Target concurrency (requests)",
                "request_rate": "Target request rate (requests/s)",
                "max_concurrency": "Maximum concurrency (requests)",
                "load_step": "Benchmark index",
            }
            for file in GUIDELLM_READER.files(path):
                try:
                    for axis, load, values in GUIDELLM_READER.measurements(
                        file, partial=run.partial
                    ):
                        for key, value in values.items():
                            grouped[key, labels[axis]].append(
                                LoadMeasurement(value, load)
                            )
                except ValidationError:
                    if not run.partial:
                        raise
        else:
            for sample in read_metric_history(run.root, run.manifest):
                grouped[sample.key, "Recorded metric step"].append(sample)
        if not grouped:
            if (
                kind == "aiperf"
                and run.partial
                and path
                and (path / "profile_export.jsonl").is_file()
            ):
                partial_requests = True
                continue
            raise ValidationError(f"No recorded benchmark measurements in {run.root}")
        color = REPORT_COLOR_PALETTE[i % len(REPORT_COLOR_PALETTE)]
        for (key, axis), samples in grouped.items():
            series[key, axis].append((run.label, color, archived, samples))
            key_runs[key].add(run.label)
    if (
        len(runs) > 1
        and series
        and not partial_requests
        and not any(len(identities) > 1 for identities in key_runs.values())
    ):
        raise ValidationError(
            "The bundles have no recorded benchmark metrics in common"
        )
    axes_per_metric = Counter(key for key, _ in series)
    figures = []
    for key, axis in sorted(series):
        figure = metric_figure(key, series[key, axis], axis_title=axis)
        if axes_per_metric[key] > 1:
            figure.update_layout(title=f"{escape(key)} · {axis}")
        figures.append(figure)
    return figures


def _metric_panels(runs, profile):
    from .html import render_metric_panel
    from .metric_profiles import build_metric_panels, parse_report_metrics_spec

    if profile is None:
        return []
    archives = [
        (run.label, run.evidence("metrics"), run.manifest.measurement_window)
        for run in runs
    ]
    panels = build_metric_panels(parse_report_metrics_spec(profile), archives)
    if not any(panel.traces for panel in panels):
        raise ValidationError(
            "The selected report profile has no matching series in the collected metrics"
        )
    return [render_metric_panel(panel, i) for i, panel in enumerate(panels, 1)]


def report_compare(
    bundles: tuple[Path, ...],
    output: Path,
    *,
    forge_workload: str | None = None,
    baseline: str | None = None,
    profile: dict | None = None,
    additional_csv: tuple[Path, ...] = (),
) -> Path:
    """Compare local native results with one explicit baseline and optional archived telemetry."""
    from .html import render_report_html

    runs = _comparison_runs(bundles)
    tools = {run.manifest.tool for run in runs}
    if len(tools) != 1:
        raise ValidationError(
            f"Comparison requires one benchmark tool, found {', '.join(sorted(tools))}"
        )
    name = tools.pop()
    tool = TOOLS.get(name)
    if tool is None:
        raise ValidationError(f"Local comparison reports do not support {name!r}")
    kind = tool.report_kind
    if forge_workload is not None and kind != "forge":
        raise ValidationError("--forge-workload applies only to Forge bundles")
    if additional_csv and kind not in {"guidellm", "forge"}:
        raise ValidationError(
            "--additional-csv applies only to GuideLLM and Forge comparisons"
        )
    if len(runs) < 2 and kind != "forge" and not additional_csv:
        raise ValidationError("Choose at least two bundles to compare")
    check_html_output(output)
    if kind == "forge":
        from .forge import forge_content

        figures, sections = forge_content(
            runs, forge_workload, baseline, additional_csv=additional_csv
        )
        details = [f"Workload {escape(forge_workload)}"] if forge_workload else []
    else:
        selected = _baseline_label(
            runs, baseline, allow_csv_version=bool(additional_csv)
        )
        model, details = _workload_details(runs)
        details.append(f"Baseline {escape(selected)}")
        metrics = _metric_details(runs, kind)
        figures, sections = [], []
        if kind == "guidellm":
            from .guide_comparison import comparison_content, native_inputs

            figures, sections = comparison_content(
                native_inputs(runs),
                selected,
                model=model,
                additional_csv=additional_csv,
                history_labels=[run.label for run in runs],
            )
        elif kind == "aiperf":
            from .aiperf_comparison import comparison_content

            figures, sections = comparison_content(runs, selected)
        figures.extend(metrics)
        if not figures and not sections:
            raise ValidationError(
                "No recorded benchmark measurements in the selected bundles"
            )
        details.extend(
            f"{escape(run.label)} outcome {escape(run.manifest.outcome)}"
            for run in runs
            if run.partial
        )
    sections.extend(_metric_panels(runs, profile))
    render_report_html(
        title=f"{tool.label} metric comparison",
        subtitle_lines=details,
        figures=figures,
        raw_sections=sections,
        output_path=output,
    )
    return output
