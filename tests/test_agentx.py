from __future__ import annotations

import os
import sys
import json
from copy import deepcopy
from pathlib import Path

import mlflow
import pytest
from click.testing import CliRunner

from benchflow.mlflow import download_bundle
from benchflow.bundle import load_bundle
from benchflow.reporting.comparison import report_compare
from benchflow.toolbox.benchmark import run_plan_benchmark
from benchflow.mlflow import publish_bundle
from benchflow.benchmark.common import BenchmarkRunFailed
from benchflow.cli import cli
from benchflow.loaders import ProfileCatalog, load_benchmark_profile, load_run_plan_data
from benchflow.matrix import resolve_experiment_matrix
from benchflow.models import (
    Experiment,
    ExperimentSpec,
    Metadata,
    ModelSpec,
    OverrideBenchmarkSpec,
    OverrideSpec,
    ValidationError,
)
from benchflow.orchestration.stages import resolve_run_plan_stages

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def plans():
    experiment = Experiment(
        api_version="benchflow.io/v1alpha1",
        kind="Experiment",
        metadata=Metadata(name="agentx-test"),
        spec=ExperimentSpec(
            model=ModelSpec(name="test/model"),
            deployment_profile=["rhoai-distributed-default"],
            benchmark_profile=["agentx"],
            overrides=OverrideSpec(
                benchmark=OverrideBenchmarkSpec(concurrency=[4, 16]),
            ),
        ),
    )
    return resolve_experiment_matrix(
        experiment, ProfileCatalog.load(REPO_ROOT / "profiles")
    )


def test_profile_matrix_and_run_plan_roundtrip(plans, tmp_path):
    assert {p.benchmark.agentx.args["concurrency"] for p in plans} == {4, 16}
    for original in plans:
        restored = load_run_plan_data(original.to_dict())
        assert restored.benchmark == original.benchmark
        assert restored.benchmark.tool == "agentx"
        assert restored.benchmark.requirements.min_max_model_len is None
        args = restored.benchmark.agentx.args
        assert args["benchmark_duration"] == 3600
        assert args["random_seed"] == 42
        assert args["trajectory_start_min_ratio"] == 0.25
        assert args["trajectory_start_max_ratio"] == 0.75
        assert not any(
            key in args
            for key in ("unsafe_override", "request_count", "fixed_schedule")
        )
        assert restored.benchmark.agentx.dataset_cap is None
        outputs = {
            name: tmp_path / name
            for name in (
                "stage_download_path",
                "stage_deploy_path",
                "stage_benchmark_path",
                "stage_wait_path",
                "stage_collect_path",
            )
        }
        resolve_run_plan_stages(restored, **outputs)
        assert (tmp_path / "stage_benchmark_path").read_text().strip() == "true"


@pytest.mark.parametrize(
    "change",
    [
        {"dataset_cap": 10},
        {"dataset_url": "https://example.test/traces.jsonl"},
        {"public_dataset": "weka_hf"},
        {"scenario": "inferencex-agentx-mvp"},
        {"max_seconds": 0},
    ],
)
def test_rejects_unsupported_agentx_configuration(change, tmp_path):
    import yaml

    profile = yaml.safe_load((REPO_ROOT / "src/benchflow/assets/profiles/benchmark/agentx.yaml").read_text())
    profile["spec"]["agentx"].update(change)
    path = tmp_path / "benchmark.yaml"
    path.write_text(yaml.safe_dump(profile))
    with pytest.raises(ValidationError):
        load_benchmark_profile(path)


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    """Exercise actual subprocess invocation and artifact paths without serving GPUs."""
    executable = tmp_path / "bin" / "agentx"
    executable.parent.mkdir()
    executable.write_text(
        f"#!{sys.executable}\n"
        + """
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
assert args[0] == "profile"
assert args[args.index("--scenario") + 1] == "agentx"
assert args[args.index("--endpoint") + 1] == "/v1/chat/completions"
assert args[args.index("--public-dataset") + 1] == "semianalysis_cc_traces_weka_062126"
assert args[args.index("--tokenizer") + 1] == "test/model"
output = Path(args[args.index("--output-artifact-dir") + 1])
summary = {
    "request_throughput": {"avg": 2.5},
    "request_count": {"avg": 150},
    "error_request_count": {"avg": 3},
}
valid = os.environ.get("TEST_AGENTX_VALID", "true")
if valid != "missing":
    summary["metadata"] = {"submission_valid": valid == "true"}
    if valid == "false":
        summary["metadata"]["submission_invalid_reasons"] = ["metric_coverage_below_minimum"]
(output / "profile_export_aiperf.json").write_text(json.dumps(summary))
(output / "profile_export_aiperf.csv").write_text("metric,value\\nrequest_count,150\\n")
(output / "profile_export.jsonl").write_text("{}\\n")
(output / "logs").mkdir()
(output / "logs" / "aiperf.log").write_text("harness diagnostics\\n")
time.sleep(float(os.environ.get("TEST_AGENTX_SLEEP", "0")))
sys.exit(int(os.environ.get("TEST_AGENTX_EXIT", "0")))
"""
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{executable.parent}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.parametrize(
    "valid,exit_code", [("true", 0), ("false", 0), ("missing", 0), ("false", 2)]
)
def test_execution_metrics_validation_and_failure_artifacts(
    plans,
    fake_cli,
    tmp_path,
    monkeypatch,
    valid,
    exit_code,
):
    monkeypatch.setenv("TEST_AGENTX_VALID", valid)
    monkeypatch.setenv("TEST_AGENTX_EXIT", str(exit_code))
    monkeypatch.delenv("MLFLOW_WORKSPACE", raising=False)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    try:
        experiment_id = mlflow.create_experiment(
            "agentx-test", artifact_location=(tmp_path / "artifacts").as_uri()
        )
        plan = deepcopy(plans[0])
        plan.mlflow.experiment = "agentx-test"
        output = tmp_path / "results"
        if valid == "true" and exit_code == 0:
            run_plan_benchmark(
                plan=plan, target_url="http://localhost:8000", bundle=output
            )
        else:
            with pytest.raises(BenchmarkRunFailed) as failure:
                run_plan_benchmark(
                    plan=plan, target_url="http://localhost:8000", bundle=output
                )
            assert failure.value.start_time and failure.value.end_time
        client = mlflow.MlflowClient(tracking_uri=uri)
        assert not client.search_runs([experiment_id])
        run_id = publish_bundle(
            output, tracking_uri=uri, experiment=plan.mlflow.experiment
        )
        client = mlflow.MlflowClient(tracking_uri=uri)
        run = client.get_run(run_id)
        assert run.info.experiment_id == experiment_id
        assert run.data.tags["benchmark_tool"] == "agentx"
        assert run.data.params["benchmark_tool"] == "agentx"
        assert run.info.status == (
            "FINISHED" if valid == "true" and not exit_code else "FAILED"
        )
        if exit_code == 0:
            assert run.data.metrics["throughput/request_throughput"] == 2.5
            assert run.data.metrics["request_count"] == 150
            assert run.data.metrics["error_request_count"] == 3
            assert run.data.tags["agentx.submission_valid"] == (
                "unknown" if valid == "missing" else valid
            )
        paths = {a.path for a in client.list_artifacts(run_id, "benchmark")}
        assert {
            "benchmark/agentx-command.txt",
            "benchmark/profile_export_aiperf.json",
            "benchmark/profile_export_aiperf.csv",
            "benchmark/profile_export.jsonl",
            "benchmark/logs",
        } <= paths
        assert (output / "benchmark/logs/aiperf.log").is_file()
        restored = download_bundle(
            run_id, tmp_path / "restored-agentx", tracking_uri=uri
        )
        assert load_bundle(restored).tool == "agentx"
        if valid == "true" and exit_code == 0:
            with mlflow.start_run(tags={"benchmark_tool": "aiperf"}) as other:
                other_id = other.info.run_id
                mlflow.log_artifact(
                    str(output / "benchmark/profile_export_aiperf.json")
                )
            second = download_bundle(
                other_id, tmp_path / "restored-aiperf", tracking_uri=uri
            )
            with pytest.raises(ValidationError, match="one benchmark tool"):
                report_compare((restored, second), tmp_path / "mixed.html")
    finally:
        mlflow.set_tracking_uri(previous_uri)


@pytest.mark.parametrize("valid", ["true", "false", "missing"])
def test_local_execution_checks_validity(plans, fake_cli, tmp_path, monkeypatch, valid):
    monkeypatch.setenv("TEST_AGENTX_VALID", valid)
    kwargs = dict(
        plan=plans[0],
        target_url="http://localhost:8000",
        bundle=tmp_path / "results",
    )
    if valid == "true":
        assert run_plan_benchmark(**kwargs).end_time
    else:
        with pytest.raises(
            BenchmarkRunFailed, match="workload validation did not pass"
        ):
            run_plan_benchmark(**kwargs)
    assert (tmp_path / "results/benchmark/profile_export_aiperf.json").exists()


def test_bflow_benchmark_cli_accepts_agentx_run_plan(plans, fake_cli, tmp_path):
    plan_file = tmp_path / "runplan.json"
    plan_file.write_text(json.dumps(plans[0].to_dict()))
    result = CliRunner().invoke(
        cli,
        [
            "benchmark",
            "run",
            str(plan_file),
            "--bundle",
            str(tmp_path / "results"),
            "--target-url",
            "http://localhost:8000",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "results/benchmark/agentx-command.txt").exists()


def test_wall_clock_limit_preserves_artifacts(plans, fake_cli, tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_AGENTX_SLEEP", "30")
    plan = deepcopy(plans[0])
    plan.benchmark.agentx.max_seconds = 1
    with pytest.raises(BenchmarkRunFailed, match="exceeded max_seconds=1"):
        run_plan_benchmark(
            plan=plan,
            target_url="http://localhost:8000",
            bundle=tmp_path / "results",
        )
    assert (tmp_path / "results/benchmark/logs/aiperf.log").exists()
