import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchflow.benchmarks.metrics import (
    METRIC_HISTORY_PATH,
    MetricSample,
    read_metric_history,
)
from benchflow.benchmarks.readers import (
    AIPERF_READER,
    GUIDELLM_READER,
    get_result_reader,
)
from benchflow.contracts import BundleManifest


def _write(path: Path, payload: dict | list) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def test_guidellm_prefers_native_combined_results_and_keeps_split_steps(
    tmp_path: Path,
) -> None:
    guide = get_result_reader("guidellm")
    assert guide is GUIDELLM_READER
    data = {"benchmarks": [{"metrics": {"request_totals": {"total": 10}}}]}
    split = _write(tmp_path / "benchmark_output_rate_8.json", data)
    assert guide.files(tmp_path) == (split,)
    assert MetricSample("requests/total_requests", 10.0, 8, 77) in list(
        guide.samples(split, 77)
    )

    combined = _write(tmp_path / "benchmarks.json", data)
    assert guide.files(tmp_path) == (combined,)
    assert guide.bundle_name(combined) == "benchmarks.json"
    assert guide.bundle_name(split) == split.name


@pytest.mark.parametrize("tool", ["aiperf", "agentx"])
def test_trace_readers_share_custom_and_native_file_support(
    tmp_path: Path, tool: str
) -> None:
    reader = get_result_reader(tool)
    assert reader is AIPERF_READER
    report = _write(tmp_path / "custom.json", {"request_count": 8})
    assert reader.files(report) == (report,)
    assert reader.files(tmp_path) == ()
    assert reader.files(tmp_path, allow_custom_name=True) == (report,)
    assert reader.bundle_name(report) == "profile_export_aiperf.json"
    assert list(reader.samples(report, 10)) == [
        MetricSample("request_count", 8.0, 0, 10)
    ]


def test_archived_history_is_authoritative_even_when_raw_has_other_metrics(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path / "raw.json", {"time_to_first_token": {"avg": 14}, "request_count": 12}
    )
    archived = [{"key": "request_count", "value": 4.0, "timestamp": 1234, "step": 7}]
    _write(tmp_path / METRIC_HISTORY_PATH, archived)
    manifest = BundleManifest(
        producer="external", tool="aiperf", evidence={"benchmark": "raw.json"}
    )

    assert list(read_metric_history(tmp_path, manifest)) == [
        MetricSample("request_count", 4.0, 7, 1234)
    ]


def test_reader_imports_stay_independent_of_runners_and_services() -> None:
    script = """
import sys
from benchflow.benchmarks.metrics import read_metric_history
from benchflow.benchmarks.readers import get_result_reader
assert get_result_reader('agentx')
for module in ('mlflow', 'kubernetes', 'benchflow.cluster', 'benchflow.benchmark.runtime', 'benchflow.cli'):
    assert module not in sys.modules, module
"""
    package = Path(__file__).resolve().parents[1] / "src"
    subprocess.run(
        [sys.executable, "-B", "-c", script],
        check=True,
        env={**os.environ, "PYTHONPATH": str(package)},
    )
