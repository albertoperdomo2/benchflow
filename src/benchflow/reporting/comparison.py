"""Compare recorded benchmark measurements from local run bundles."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from typing import Any

from .measurements import metric_figure

from ..benchmarks.comparability import validate_runs_compatibility
from ..benchmarks.metrics import (
    METRIC_HISTORY_PATH,
    read_metric_history,
)
from ..bundle import BundleManifest, load_bundle
from ..benchmarks.readers import AIPERF_READER, GUIDELLM_READER
from ..benchmarks.readers.guidellm import _get_nested
from ..json_io import read_object
from ..contracts import ValidationError
from ..plotting import REPORT_COLOR_PALETTE
from .output import check_html_output


_TOOLS = {
    "guidellm": "GuideLLM",
    "aiperf": "AIPerf",
    "agentx": "AgentX",
    "inference-perf": "Inference Perf",
}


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
    if manifest.tool != "guidellm":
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


def report_compare(
    bundles: tuple[Path, ...], output: Path, *, forge_workload: str | None = None
) -> Path:
    """Render a local HTML comparison from same-tool bundles.

    GuideLLM, AIPerf and AgentX plots show measured samples by their original
    metric key and step. Raw summaries supply the same series used for publication.
    Forge uses its workload-aware comparison renderer on local artifact trees.
    """
    if not bundles:
        raise ValidationError("Choose local benchmark bundles to compare")
    roots = [path.resolve() for path in bundles]
    if len(set(roots)) != len(roots):
        raise ValidationError("Choose distinct bundle directories to compare")
    manifests = [load_bundle(root) for root in roots]
    tools = {manifest.tool for manifest in manifests}
    if len(tools) != 1:
        raise ValidationError(
            f"Comparison requires one benchmark tool, found {', '.join(sorted(tools))}"
        )
    tool = tools.pop()
    if tool == "forge":
        from . import forge

        if len({root.name for root in roots}) != len(roots):
            raise ValidationError(
                "Forge uses directory names as version labels. Choose distinct names."
            )
        check_html_output(output)
        return forge.generate_report(
            local_runs_dirs=roots,
            forge_workload=forge_workload,
            output_file=output,
        )
    if tool not in _TOOLS:
        raise ValidationError(f"Local comparison reports do not support {tool!r}")
    if forge_workload is not None:
        raise ValidationError("--forge-workload applies only to Forge bundles")
    if len(roots) < 2:
        raise ValidationError("Choose at least two bundles to compare")

    profiles = []
    base_labels = [
        manifest.version_label or root.name for root, manifest in zip(roots, manifests)
    ]
    label_counts = Counter(base_labels)
    labels: set[str] = set()
    series = defaultdict(list)
    for index, (root, manifest) in enumerate(zip(roots, manifests)):
        grouped = defaultdict(list)
        for sample in read_metric_history(root, manifest):
            grouped[sample.key].append(sample)
        if not grouped:
            raise ValidationError(f"No recorded benchmark measurements in {root}")
        profiles.extend(_workload_params(root, manifest))
        base = base_labels[index]
        if label_counts[base] > 1 and base != root.name:
            base = f"{base} ({root.name})"
        label = base
        suffix = 2
        while label in labels:
            label = f"{base} ({suffix})"
            suffix += 1
        labels.add(label)
        color = REPORT_COLOR_PALETTE[index % len(REPORT_COLOR_PALETTE)]
        archived = (root / METRIC_HISTORY_PATH).is_file()
        for key, samples in grouped.items():
            series[key].append((label, color, archived, samples))

    if not any(len(traces) > 1 for traces in series.values()):
        raise ValidationError(
            "The bundles have no recorded benchmark metrics in common"
        )
    try:
        model, profile = validate_runs_compatibility([{"params": p} for p in profiles])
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

    from .html import render_report_html

    check_html_output(output)
    subtitle = ["Each point is a recorded measurement at its original metric step."]
    subtitle.append(f"Model {escape(str(model))}" if model else "Model unavailable")
    datasets = sorted({str(p["dataset"]) for p in profiles if p.get("dataset")})
    if datasets:
        subtitle.append(f"Dataset {escape(datasets[0])}")
    if profile:
        subtitle.append(f"Data profile {escape(profile)}")
    render_report_html(
        title=f"{_TOOLS[tool]} metric comparison",
        subtitle_lines=subtitle,
        figures=[metric_figure(key, series[key]) for key in sorted(series)],
        output_path=output,
    )
    return output
