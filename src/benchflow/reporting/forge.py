"""Render one workload from archived Forge test directories."""

from pathlib import Path
from tempfile import TemporaryDirectory
from ..benchmarks.comparability import _extract_data_profile_params
from ..benchmarks.readers.forge import _validate_forge_runs, fetch_local_runs
from ..contracts import ValidationError


def generate_report(
    *, local_runs_dirs: list[Path], forge_workload: str | None, output_file: Path
) -> Path:
    """Compare the archived workload tests found in local Forge artifact trees."""
    with TemporaryDirectory(prefix="bflow-forge-") as directory:
        runs = fetch_local_runs(
            local_runs_dirs, forge_workload=forge_workload, cache=Path(directory)
        )
        _validate_forge_runs(runs, forge_workload)
        profiles = {
            tuple(sorted((run["workload_data_profile"] or {}).items())) for run in runs
        }
        if len(profiles) != 1:
            raise ValidationError(
                "The selected Forge tests have different workload configurations"
            )
        return _render(runs, output_file)


def _render(runs: list[dict], output_file: Path) -> Path:
    import pandas as pd
    from .processor import BenchmarkProcessor

    frames = []
    distributions = []
    for run in runs:
        params = run["params"]
        processor = BenchmarkProcessor(
            json_path=run["artifact_path"],
            accelerator=params["accelerator"],
            model_name=params["model"],
            version=run["composed_version"],
            tp_size=int(params["tp"]),
            replicas=int(params["replicas"]),
            runtime_args="",
            data_profile=_extract_data_profile_params(params),
            output_html=str(output_file),
        )
        frames.append(processor.parse_guidellm_json())
        distribution = processor.parse_ttft_distribution_json()
        if not distribution.empty:
            distributions.append(distribution)

    processor.consolidated_df = pd.DataFrame()
    processor.new_data_df = pd.concat(frames, ignore_index=True)
    combined = processor.merge_data().copy()
    if combined.empty:
        raise ValidationError(
            "The Forge workload has no plottable benchmark measurements"
        )
    combined["_composed_version"] = combined["version"].fillna("unknown").astype(str)
    processor.combined_df = combined
    processor.compare_versions = sorted(combined["version"].unique().tolist())
    processor.ttft_distribution_df = (
        pd.concat(distributions, ignore_index=True) if distributions else pd.DataFrame()
    )
    processor.config = processor.load_config()
    processor.generate_report()
    if not output_file.is_file():
        raise ValidationError("The Forge report could not be generated")
    return output_file
