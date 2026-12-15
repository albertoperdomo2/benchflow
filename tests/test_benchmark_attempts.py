"""Verify benchmark completion, partial evidence and fresh bundle ownership offline."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from benchflow.benchmark import (
    BenchmarkRunFailed,
    aiperf,
    guidellm,
    inference_perf,
    runtime,
)
from benchflow.benchmarks.metrics import read_metric_history
from benchflow.bundle import load_bundle
from benchflow.contracts import ValidationError
from benchflow.kube.executors import LocalExecutor
from benchflow.loaders import ProfileCatalog, load_benchmark_profile, load_experiment
from benchflow.matrix import resolve_experiment_matrix
from benchflow.toolbox import benchmark
from benchflow.toolbox.run_bundle import start_benchmark

ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / "src/benchflow/assets/profiles/benchmark"


@pytest.fixture
def plan(tmp_path, monkeypatch):
    (base,) = resolve_experiment_matrix(
        load_experiment(ROOT / "experiments/smoke/qwen3-06b-llm-d-smoke.yaml"),
        ProfileCatalog.load(ROOT / "profiles"),
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "benchflow.kube.executors.select_executor",
        lambda *args, **kwargs: LocalExecutor(requires_context=False),
    )
    return base


def test_multiturn_attempts_every_load_and_preserves_partial_measurements(
    plan, tmp_path, monkeypatch
):
    spec = load_benchmark_profile(PROFILE_DIR / "multi-turn.yaml").spec
    plan = replace(plan, benchmark=spec)
    attempted = []

    def native(*, output_path, **_):
        output = Path(output_path)
        load = int(output.stem.rsplit("_", 1)[1])
        attempted.append(load)
        console = output.with_suffix(".log")
        console.write_text(f"observations at {load}")
        if load == 256:
            raise RuntimeError("native process exited nonzero")
        if load == 64:
            output.write_text('{"benchmarks": [')
        else:
            output.write_text(
                json.dumps(
                    {
                        "benchmarks": [
                            {
                                "metrics": {"request_totals": {"total": load}},
                            }
                        ]
                    }
                )
            )
        return str(output), str(console)

    monkeypatch.setattr(guidellm, "_configure_benchmark_runtime", lambda: {})
    monkeypatch.setattr(runtime, "run_guidellm_cli", native)
    bundle = tmp_path / "load-sweep"
    with pytest.raises(BenchmarkRunFailed, match=r"64 .*256 .*native process"):
        benchmark.run_plan_benchmark(
            plan, bundle=bundle, target_url="http://localhost:9000"
        )
    assert attempted == [32, 64, 128, 256, 512]
    manifest = load_bundle(bundle)
    assert manifest.outcome == manifest.steps["benchmark"] == "failed"
    assert manifest.measurement_window["start"] <= manifest.measurement_window["end"]
    assert {row.step for row in read_metric_history(bundle, manifest)} == {32, 128, 512}
    assert (
        bundle / "benchmark/benchmark_output_rate_64.json"
    ).read_text() == '{"benchmarks": ['
    assert (bundle / "benchmark/benchmark_output_rate_256.log").is_file()


@pytest.mark.parametrize("tool", ["aiperf", "inference-perf"])
@pytest.mark.parametrize("native_output", [None, "{", "{}", '{"successes":{}}'])
def test_native_summary_validation_is_part_of_benchmark_completion(
    plan, tmp_path, monkeypatch, tool, native_output
):
    spec = load_benchmark_profile(PROFILE_DIR / f"{tool}-smoke.yaml").spec
    plan = replace(plan, benchmark=spec)
    bundle = tmp_path / "benchmark-run"
    summary = (
        bundle
        / "benchmark"
        / (
            "profile_export_aiperf.json"
            if tool == "aiperf"
            else "reports/summary_lifecycle_metrics.json"
        )
    )

    def native(*args, **kwargs):
        if native_output is not None:
            summary.parent.mkdir(parents=True, exist_ok=True)
            summary.write_text(native_output)

    monkeypatch.setattr(aiperf, "require_command", lambda *_: None)
    monkeypatch.setattr(aiperf, "_configure_aiperf_runtime", lambda: {})
    monkeypatch.setattr(aiperf, "_run_subprocess", native)
    monkeypatch.setattr(inference_perf, "require_command", lambda *_: None)
    monkeypatch.setattr(inference_perf, "_runtime_environment", lambda: {})
    monkeypatch.setattr(inference_perf, "_run_command", native)
    with pytest.raises(BenchmarkRunFailed):
        benchmark.run_plan_benchmark(
            plan, bundle=bundle, target_url="http://localhost:9000"
        )
    record = load_bundle(bundle)
    assert record.outcome == record.steps["benchmark"] == "failed"
    assert record.error_summary
    assert list(read_metric_history(bundle, record)) == []
    if native_output is not None:
        assert summary.read_text() == native_output


def test_rerun_cannot_claim_measured_or_published_bundle(plan, tmp_path, monkeypatch):
    bundle = tmp_path / "run"
    bundle.mkdir()
    (bundle / "deployment-ref.json").write_text('{"release":"example"}')
    attempts = []

    def native(**kwargs):
        attempts.append(kwargs["output_dir"])
        (kwargs["output_dir"] / "benchmarks.json").write_text(
            '{"benchmarks":[{"metrics":{"request_totals":{"total":23}}}]}'
        )

    monkeypatch.setattr(benchmark, "run_benchmark", native)
    benchmark.run_plan_benchmark(
        plan, bundle=bundle, target_url="http://localhost:9000"
    )
    original = (bundle / "bundle.json").read_bytes()
    (bundle / "publish.json").write_text("publication in progress")
    with pytest.raises(ValidationError, match="fresh bundle"):
        benchmark.run_plan_benchmark(
            plan, bundle=bundle, target_url="http://localhost:9000"
        )
    assert attempts == [bundle / "benchmark"]
    assert (bundle / "bundle.json").read_bytes() == original
    assert (bundle / "publish.json").read_text() == "publication in progress"
    assert (bundle / "deployment-ref.json").is_file()


def test_existing_legacy_results_and_concurrent_claims(plan, tmp_path):
    legacy = tmp_path / "old"
    (legacy / "benchmark").mkdir(parents=True)
    (legacy / "benchmark/benchmarks.json").write_text('{"benchmarks":[]}')
    with pytest.raises(ValidationError, match="fresh bundle"):
        start_benchmark(plan, legacy, "2026-01-01T00:00:00Z")
    assert not (legacy / "bundle.json").exists()
    assert not (legacy / "metadata").exists()

    fresh = tmp_path / "new"
    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = [
            pool.submit(start_benchmark, plan, fresh, "2026-01-01T00:00:00Z")
            for _ in range(2)
        ]
    results = [attempt.exception() for attempt in attempts]
    assert results.count(None) == 1
    assert sum(isinstance(exc, ValidationError) for exc in results) == 1
    assert load_bundle(fresh).steps["benchmark"] == "running"
