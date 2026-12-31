"""Workload-aware comparison from archived Forge test directories."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ..benchmarks.readers.forge import _validate_forge_runs, fetch_local_runs
from ..contracts import ValidationError
from .guide_comparison import comparison_content
from .sources import ComparisonRun


def forge_content(
    runs: list[ComparisonRun],
    workload: str | None,
    baseline: str | None,
    *,
    additional_csv: tuple[Path, ...] = (),
):
    with TemporaryDirectory(prefix="bflow-forge-") as directory:
        inputs = []
        for run in runs:
            tests = fetch_local_runs(
                [run.evidence("benchmark") or run.root],
                forge_workload=workload,
                cache=Path(directory),
                version_label=run.label,
                tags=run.manifest.tags,
            )
            for test in tests:
                manifest = run.manifest
                params = test["params"]
                params.update(
                    {
                        "gpu_count": manifest.gpu_count,
                        "accelerator": params.get("accelerator")
                        or manifest.accelerator,
                        "tp": params.get("tp") or manifest.tp,
                        "replicas": params.get("replicas") or manifest.replicas,
                    }
                )
                test["source"] = run
            inputs.extend(tests)
        _validate_forge_runs(inputs, workload)
        profiles = {
            json.dumps(test["workload_data_profile"], sort_keys=True) for test in inputs
        }
        if len(profiles) != 1:
            raise ValidationError(
                "The selected Forge tests have different workload configurations"
            )
        counts = Counter(item["composed_version"] for item in inputs)
        for item in inputs:
            name = item["composed_version"]
            if counts[name] > 1:
                item["composed_version"] = f"{name} ({item['tags']['forge_test_id']})"
        versions = [item["composed_version"] for item in inputs]
        selected = baseline or versions[0]
        if selected not in versions:
            matches = [
                item["composed_version"]
                for item in inputs
                if item["source"].matches_baseline(selected)
            ]
            if not matches and additional_csv:
                return comparison_content(
                    inputs, selected, additional_csv=additional_csv
                )
            if len(matches) != 1:
                raise ValidationError(
                    f"Choose one Forge baseline from: {', '.join(versions)}"
                )
            selected = matches[0]
        return comparison_content(inputs, selected, additional_csv=additional_csv)
