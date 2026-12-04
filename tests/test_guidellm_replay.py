"""Protect replay acceptance against changed work, incomplete drains and backlog."""

from __future__ import annotations

import copy
import gzip
import json
import random
from pathlib import Path

import pytest
from click.testing import CliRunner

from benchflow.benchmark.replay import (
    PreparedReplay,
    _audit_phase,
    audit_replay,
    audit_replay_warmup,
    body_hash,
    compare_replays,
    poisson_offsets,
)
from benchflow.models import GuidellmPreWarmupSpec
from benchflow.cli import cli


def test_poisson_trace_is_frozen_independent_of_process_rng_and_previous_calls():
    """A single seeded stream must not repeat each worker's copied RNG draw."""
    first = poisson_offsets(4, 40, 42)
    random.seed(999)
    for _ in range(50):
        random.random()
    poisson_offsets(5, 30, 456)
    assert poisson_offsets(4, 40, 42) == first
    assert poisson_offsets(4, 40, 456) != first
    assert 5 < first[0] < first[-1] < 40
    assert all(left < right for left, right in zip(first, first[1:]))
    gaps = [right - left for left, right in zip([5.0] + first, first)]
    assert len({round(gap, 8) for gap in gaps[:20]}) == 20


@pytest.mark.parametrize(
    "rate,duration",
    [
        (0, 40),
        (-1, 40),
        (float("nan"), 40),
        (float("inf"), 40),
        (4, 5),
        (4, float("inf")),
        (4, float("nan")),
    ],
)
def test_invalid_schedule_inputs_fail_before_dispatch(rate, duration):
    with pytest.raises(ValueError):
        poisson_offsets(rate, duration, 42)


def _archive(tmp_path: Path):
    origin = 1000.0
    rows = []
    successful = []
    for index, offset in enumerate((5.1, 9.9)):
        body = {"model": "test", "messages": [{"role": "user", "content": str(index)}]}
        rows.append(
            {
                "index": index,
                "offset_seconds": offset,
                "body_sha256": body_hash(body),
                "body": body,
                "output_tokens": 4,
            }
        )
        successful.append(
            {
                "request_args": json.dumps({"body": body}),
                "output_tokens": 4,
                "info": {
                    "timings": {
                        "targeted_start": origin + offset,
                        "request_start": origin + offset + 0.001,
                        "request_end": origin + offset + 0.3,
                    }
                },
            }
        )
    with gzip.open(tmp_path / "measurement-requests.jsonl.gz", "wt") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in rows)
    prepared = PreparedReplay(
        args={},
        pre_warmup=GuidellmPreWarmupSpec(),
        artifact_dir=tmp_path,
        metadata={
            "trace_sha256": "frozen",
            "duration_seconds": 10.0,
            "drain_seconds": 2.0,
            "max_start_lag_seconds": 0.1,
        },
    )
    document = {
        "benchmarks": [
            {
                "scheduler_state": {
                    "start_time": origin,
                    "created_requests": 2,
                    "end_queuing_constraints": {"max_requests": {}},
                    "end_processing_constraints": {"max_requests": {}},
                    "scheduler_constraints": {
                        "max_duration": {
                            "request_queuing": "continue",
                            "request_processing": "continue",
                            "metadata": {"duration_exceeded": False},
                        }
                    },
                },
                "requests": {"successful": successful, "errored": [], "incomplete": []},
            }
        ]
    }
    return prepared, document


def _audit_document(prepared, document):
    path = prepared.artifact_dir / "benchmark.json"
    path.write_text(json.dumps(document))
    return _audit_phase(prepared, path, "measurement")


def test_complete_trace_drains_after_offered_window_without_triggering_watchdog(
    tmp_path,
):
    """The tail remains in latency accounting while window throughput excludes it."""
    prepared, document = _archive(tmp_path)
    result = _audit_document(prepared, document)
    assert result["valid"], result["reasons"]
    assert result["drained_successful_requests"] == 2
    assert result["completed_within_offered_window"] == 1
    assert result["successful_after_cutoff"] == 1
    actual = [
        json.loads(line)
        for line in (tmp_path / "measurement-actual.jsonl").read_text().splitlines()
    ]
    assert {row["index"] for row in actual} == {0, 1}


@pytest.mark.parametrize(
    "failure,expected_reason",
    [
        ("body", "Missing or unexpected transmitted HTTP body"),
        ("offset", "Transmitted body has the wrong intended arrival offset"),
        ("drop", "Missing or extra requests in the drained trace"),
        ("duplicate", "Duplicate transmitted request body"),
        ("output", "Successful request has unexpected output-token count"),
        ("error", "Trace contains errored or incomplete requests"),
        ("incomplete", "Trace did not drain all expected successful requests"),
        ("late_start", "Maximum target-to-start lag exceeded the declared limit"),
        ("missing_start", "Missing request admission timestamps"),
        ("early_start", "Request dispatched before its intended arrival"),
        ("late_end", "Request did not terminate within the drain deadline"),
        ("watchdog", "Measurement reached its duration watchdog"),
        ("created_count", "Scheduler-created count differs from immutable trace"),
    ],
)
def test_changed_or_incomplete_work_cannot_pass_replay_acceptance(
    tmp_path, failure, expected_reason
):
    prepared, document = _archive(tmp_path)
    benchmark = document["benchmarks"][0]
    requests = benchmark["requests"]
    first = requests["successful"][0]
    timings = first["info"]["timings"]
    if failure == "body":
        first["request_args"] = json.dumps({"body": {"model": "different"}})
    elif failure == "offset":
        timings["targeted_start"] += 0.05
        timings["request_start"] += 0.05
    elif failure == "drop":
        requests["successful"].pop()
    elif failure == "duplicate":
        requests["successful"][1] = copy.deepcopy(first)
    elif failure == "output":
        first["output_tokens"] = 3
    elif failure in {"error", "incomplete"}:
        status = "errored" if failure == "error" else "incomplete"
        requests[status].append(requests["successful"].pop())
    elif failure == "late_start":
        timings["request_start"] += 0.5
        timings["request_end"] += 0.5
    elif failure == "missing_start":
        timings["request_start"] = None
    elif failure == "early_start":
        timings["request_start"] -= 0.05
    elif failure == "late_end":
        timings["request_end"] = 1012.1
    elif failure == "watchdog":
        benchmark["scheduler_state"]["end_processing_constraints"] = {
            "max_duration": {"metadata": {"duration_exceeded": True}}
        }
    elif failure == "created_count":
        benchmark["scheduler_state"]["created_requests"] = 3
    result = _audit_document(prepared, document)
    assert not result["valid"]
    assert expected_reason in result["reasons"]


def test_missing_archive_is_invalid_and_explains_missing_evidence(tmp_path):
    prepared, _ = _archive(tmp_path)
    result = _audit_phase(prepared, tmp_path / "missing.json", "measurement")
    assert not result["valid"]
    assert result["reasons"] == ["Missing measurement request archive"]


def test_missing_warmup_is_saved_as_invalid_evidence(tmp_path):
    prepared, _ = _archive(tmp_path)
    (tmp_path / "warmup-requests.jsonl.gz").write_bytes(
        (tmp_path / "measurement-requests.jsonl.gz").read_bytes()
    )
    result = audit_replay_warmup(prepared=prepared, warmup_json_path=None)
    assert not result["valid"]
    assert result["reasons"] == ["Missing warmup request archive"]
    assert json.loads((tmp_path / "warmup-audit.json").read_text()) == result


def test_malformed_results_are_reported_as_invalid_instead_of_losing_audit(tmp_path):
    prepared, _ = _archive(tmp_path)
    path = tmp_path / "broken.json"
    path.write_text('{"benchmarks":')
    result = audit_replay(
        prepared=prepared, benchmark_json_path=path, warmup_json_path=None
    )
    assert not result["valid"]
    assert any(
        "Missing or malformed measurement evidence" in reason
        for reason in result["reasons"]
    )
    assert "Warmup failed its frozen-input validation" in result["reasons"]
    assert json.loads((tmp_path / "audit.json").read_text()) == result


def _comparison_directory(path, *, trace="same-trace", valid=True):
    path.mkdir()
    (path / "manifest.json").write_text(json.dumps({"trace_sha256": trace}))
    (path / "audit.json").write_text(
        json.dumps({"valid": valid, "trace_sha256": trace})
    )
    (path / "gpu-preflight.json").write_text(
        json.dumps(
            {
                "passed": True,
                "expected_cuda_uuids": ["GPU-a", "GPU-b"],
                "expected_node": "same-node",
                "expected_image": "same-image@sha256:1234",
                "reserved_gpu_count": 8,
                "device_probe": {"cuda_uuids": ["GPU-a", "GPU-b"]},
                "image_id": "containerd://sha256:1234",
            }
        )
    )
    return path


def test_comparison_requires_identical_frozen_inputs_and_valid_individual_runs(
    tmp_path,
):
    first = _comparison_directory(tmp_path / "off")
    second = _comparison_directory(tmp_path / "on")
    assert compare_replays([first, second])["valid"]
    (second / "manifest.json").write_text(json.dumps({"trace_sha256": "other-seed"}))
    result = compare_replays([first, second])
    assert not result["valid"]
    assert (
        "Frozen request bodies or intended timestamps differ across arms"
        in result["reasons"]
    )
    (second / "manifest.json").write_text(json.dumps({"trace_sha256": "same-trace"}))
    (second / "audit.json").write_text(json.dumps({"valid": False}))
    assert not compare_replays([first, second])["valid"]
    assert not compare_replays([first])["valid"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("expected_cuda_uuids", ["GPU-c", "GPU-d"]),
        ("expected_node", "other-node"),
        ("expected_image", "different-image"),
        ("reserved_gpu_count", 4),
    ],
)
def test_comparison_rejects_different_hardware_or_runtime(tmp_path, field, value):
    first = _comparison_directory(tmp_path / "off")
    second = _comparison_directory(tmp_path / "on")
    path = second / "gpu-preflight.json"
    placement = json.loads(path.read_text())
    placement[field] = value
    path.write_text(json.dumps(placement))
    result = compare_replays([first, second])
    assert not result["valid"]
    assert (
        "Physical GPUs, node, reservation or runtime image differ across arms"
        in result["reasons"]
    )


def test_comparison_rejects_audit_from_another_frozen_manifest(tmp_path):
    first = _comparison_directory(tmp_path / "off")
    second = _comparison_directory(tmp_path / "on")
    (second / "audit.json").write_text(
        json.dumps({"valid": True, "trace_sha256": "stale"})
    )
    result = compare_replays([first, second])
    assert not result["valid"]
    assert any(
        "Audit belongs to another manifest" in reason for reason in result["reasons"]
    )


def test_compare_replays_cli_returns_failure_for_invalid_or_missing_evidence(tmp_path):
    first = _comparison_directory(tmp_path / "off")
    second = _comparison_directory(tmp_path / "on")
    args = ["benchmark", "compare-replays", str(first), str(second)]
    runner = CliRunner()
    accepted = runner.invoke(cli, args)
    assert accepted.exit_code == 0, accepted.output
    assert json.loads(accepted.output)["valid"]
    (second / "audit.json").write_text(
        json.dumps({"valid": False, "trace_sha256": "same-trace"})
    )
    rejected = runner.invoke(cli, args)
    assert rejected.exit_code == 1
    assert "not a valid controlled comparison" in rejected.output
    (second / "gpu-preflight.json").unlink()
    missing = runner.invoke(cli, args)
    assert missing.exit_code == 1
    assert "evidence is missing or malformed" in missing.output


def test_comparison_rejects_different_load_generator_dependencies(tmp_path):
    first = _comparison_directory(tmp_path / "off")
    second = _comparison_directory(tmp_path / "on")
    for path, version in [(first, "0.7.3"), (second, "0.8.0")]:
        manifest = json.loads((path / "manifest.json").read_text())
        manifest["packages"] = {"guidellm": version}
        (path / "manifest.json").write_text(json.dumps(manifest))
    result = compare_replays([first, second])
    assert not result["valid"]
    assert "Load-generator package versions differ across arms" in result["reasons"]


def test_comparison_cannot_treat_one_run_and_its_symlink_as_two_arms(tmp_path):
    first = _comparison_directory(tmp_path / "off")
    alias = tmp_path / "alias"
    alias.symlink_to(first, target_is_directory=True)
    result = compare_replays([first, alias])
    assert not result["valid"]
    assert "Replay artifact directories must be distinct" in result["reasons"]


@pytest.mark.parametrize(
    "field,off_value,on_value",
    [
        ("max_start_lag_seconds", 0.1, 10.0),
        ("drain_seconds", 120.0, 600.0),
    ],
)
def test_comparison_rejects_arms_validated_against_different_limits(
    tmp_path,
    field,
    off_value,
    on_value,
):
    first = _comparison_directory(tmp_path / "off")
    second = _comparison_directory(tmp_path / "on")
    for path, value in [(first, off_value), (second, on_value)]:
        manifest_path = path / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest[field] = value
        manifest_path.write_text(json.dumps(manifest))
    result = compare_replays([first, second])
    assert not result["valid"]
    assert (
        "Replay preparation or acceptance contract differs across arms"
        in result["reasons"]
    )
