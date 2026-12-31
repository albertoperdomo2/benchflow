"""Workload plots and comparison tables from native GuideLLM load points."""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ..benchmarks.load_axis import BENCHMARK_INDEX_KEY
from ..benchmarks.readers import GUIDELLM_READER
from ..benchmarks.readers.guidellm import parse_request_profile, _get_nested
from ..contracts import ValidationError
from .processor import BenchmarkProcessor
from .sources import ComparisonRun


def native_inputs(runs: list[ComparisonRun]) -> list[dict]:
    inputs = []
    for run in runs:
        benchmark = run.evidence("benchmark")
        if not benchmark:
            continue
        for path in GUIDELLM_READER.files(benchmark):
            m = run.manifest
            inputs.append(
                {
                    "artifact_path": path,
                    "partial": run.partial,
                    "composed_version": run.label,
                    "params": {
                        **m.params,
                        "model": m.model or m.params.get("model"),
                        "accelerator": m.accelerator,
                        "tp": m.tp,
                        "replicas": m.replicas,
                        "gpu_count": m.gpu_count,
                    },
                }
            )
    return inputs


_PROFILE_COLUMNS = {
    "prompt_tokens": "prompt toks",
    "output_tokens": "output toks",
    "turns": "turns",
    "prefix_tokens": "prefix toks",
}


def _historical_rows(
    paths: Sequence[Path], native: pd.DataFrame, workload: dict
) -> pd.DataFrame:
    """Read legacy dashboard CSVs and select the workload shown by the native runs."""
    tables = []
    models = set(native["model"].dropna()) - {"unknown"}
    versions = set(native["version"])
    for path in paths:
        try:
            rows = pd.read_csv(path, dtype={"version": str, "model": str})
        except (ValueError, OSError) as exc:
            raise ValidationError(f"Cannot read historical CSV {path}: {exc}") from exc
        required = {"model", "version", "intended concurrency"}
        profile_filters = {
            column: workload[key]
            for key, column in _PROFILE_COLUMNS.items()
            if workload.get(key) is not None
        }
        missing = (required | profile_filters.keys()) - set(rows.columns)
        if missing:
            raise ValidationError(
                f"Historical CSV {path} lacks columns: {', '.join(sorted(missing))}"
            )
        if models:
            rows = rows[rows["model"].isin(models)]
        for column, value in profile_filters.items():
            try:
                wanted = float(value)
            except (TypeError, ValueError):
                raise ValidationError(
                    f"Cannot compare historical CSV {path} against {column}={value!r}"
                ) from None
            rows = rows[pd.to_numeric(rows[column], errors="coerce") == wanted]
        if rows.empty:
            raise ValidationError(
                f"No historical CSV rows in {path} match the selected model and workload"
            )
        rows = rows.copy()
        if rows["version"].isna().any() or rows["version"].str.strip().eq("").any():
            raise ValidationError(f"Historical CSV {path} contains an empty version")
        collision = versions.intersection(rows["version"])
        if collision:
            raise ValidationError(
                f"Use distinct native and historical version labels: {', '.join(sorted(collision))}"
            )
        coordinates = pd.to_numeric(rows["intended concurrency"], errors="coerce")
        if not (
            coordinates.notna() & coordinates.ge(0) & coordinates.lt(float("inf"))
        ).all():
            raise ValidationError(
                f"Historical CSV {path} has an invalid intended concurrency"
            )
        rows["intended concurrency"] = coordinates
        rows["accelerator"] = (
            rows["accelerator"].fillna("unknown")
            if "accelerator" in rows
            else "unknown"
        )
        # Dashboard exports predate the load-axis column and used concurrency.
        if "load axis" not in rows:
            rows["load axis"] = "Concurrency"
        else:
            rows["load axis"] = (
                rows["load axis"]
                .fillna("Concurrency")
                .str.strip()
                .str.lower()
                .map(
                    {
                        "rps": "RPS",
                        "concurrency": "Concurrency",
                        "benchmark index": "Benchmark index",
                    }
                )
            )
            if rows["load axis"].isna().any():
                raise ValidationError(
                    f"Historical CSV {path} has an unrecognized load axis"
                )
        metrics = [
            col
            for col in rows.columns
            if col in native
            and (
                col
                in {
                    "output_tok/sec",
                    "total_tok/sec",
                    "successful_requests",
                    "incomplete_requests",
                    "errored_requests",
                }
                or col.startswith(("ttft_", "itl_", "tpot_", "request_latency_"))
            )
        ]
        numeric = rows[metrics].apply(pd.to_numeric, errors="coerce")
        if not metrics or not numeric.notna().any().any():
            raise ValidationError(
                f"No recorded benchmark measurements in historical CSV {path}"
            )
        if (numeric.isna() & rows[metrics].notna()).any().any():
            raise ValidationError(
                f"Historical CSV {path} contains a nonnumeric benchmark measurement"
            )
        rows[metrics] = numeric
        tables.append(rows)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def comparison_content(
    inputs: list[dict],
    baseline: str | None,
    *,
    model: str | None = None,
    additional_csv: Sequence[Path] = (),
    history_labels: Sequence[str] = (),
):
    """Combine file and Forge inputs without changing the native sweep coordinates."""
    frames, distributions = [], []
    workload = {}
    for item in inputs:
        try:
            payload = GUIDELLM_READER.read(
                Path(item["artifact_path"]), partial=bool(item.get("partial"))
            )
        except ValidationError:
            if item.get("partial"):
                continue
            raise
        payload["benchmarks"] = [
            {BENCHMARK_INDEX_KEY: i, **entry}
            for i, entry in enumerate(payload["benchmarks"])
            if isinstance(entry, dict)
        ]
        if not payload["benchmarks"]:
            continue
        params = item["params"]
        first = payload["benchmarks"][0]
        profile = item.get("workload_data_profile") or parse_request_profile(
            _get_nested(first, "request_loader", "data")
            or _get_nested(first, "config", "requests", "data")
            or _get_nested(first, "args", "data")
        )
        workload.update(
            {
                key: value
                for key, value in {**params, **profile}.items()
                if key in _PROFILE_COLUMNS
            }
        )
        processor = BenchmarkProcessor(
            json_path=str(item["artifact_path"]),
            accelerator=params.get("accelerator") or "unknown",
            model_name=params.get("model") or model or "unknown",
            version=item["composed_version"],
            tp_size=params.get("tp"),
            replicas=params.get("replicas"),
            gpu_count=params.get("gpu_count"),
            runtime_args=params.get("runtime_args") or "",
            data_profile=profile,
            baseline_version=baseline,
            include_total_throughput=True,
        )
        frame = processor.parse_guidellm_json(payload=payload)
        if not frame.empty:
            frames.append(frame)
        samples = processor.parse_ttft_distribution_json(payload=payload)
        if not samples.empty:
            distributions.append(samples)
    if not frames:
        if additional_csv:
            raise ValidationError(
                "Historical CSV comparisons require native GuideLLM measurements"
            )
        return [], []
    processor.new_data_df = pd.concat(frames, ignore_index=True)
    processor.consolidated_df = _historical_rows(
        additional_csv, processor.new_data_df, workload
    )
    data = processor.merge_data().copy()
    axes = set(data["load axis"].dropna())
    if len(axes) > 1:
        raise ValidationError(
            "GuideLLM comparison cannot combine request rate and concurrency or benchmark indices on one axis"
        )
    processor.combined_df = data.assign(_composed_version=data["version"])
    processor.compare_versions = list(data["version"].unique())
    if baseline not in processor.compare_versions:
        if additional_csv and baseline not in history_labels:
            raise ValidationError(
                f"Choose one baseline from: {', '.join([*processor.compare_versions, *history_labels])}"
            )
        # A mixed native/history report can have a history-only baseline.
        processor.baseline_version = None
    processor.ttft_distribution_df = (
        pd.concat(distributions, ignore_index=True) if distributions else None
    )
    processor.config = processor.load_config()
    # The caller already validated this explicit set of local runs. Report every
    # arm, including distinct accelerators and archives with unknown token counts.
    processor.config["filters"]["accelerators"] = []
    processor.config["filters"]["versions"] = []
    processor.config["models"][0] = {}
    figure, table = processor.comparison_content()
    return [figure], [table]
