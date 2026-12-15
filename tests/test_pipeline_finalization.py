"""Offline recovery, graceful cancellation and publication through the shipped finalizer."""

import json
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest
from mlflow import MlflowClient

from benchflow.bundle import load_bundle
from benchflow.cluster import CommandError
from benchflow.loaders import ProfileCatalog, load_experiment
from benchflow.matrix import resolve_experiment_matrix
from benchflow.mlflow import publish_bundle
from benchflow.mlflow import exchange
from benchflow.orchestration import finalize as finalizer
from benchflow.orchestration import results
from benchflow.orchestration.tekton import TektonOrchestrator, _execution_timeouts
from benchflow.toolbox import benchmark


@pytest.fixture
def plan(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    (result,) = resolve_experiment_matrix(
        load_experiment(root / "experiments/smoke/qwen3-06b-llm-d-smoke.yaml"),
        ProfileCatalog.load(root / "profiles"),
    )
    result.mlflow.experiment = "offline"
    monkeypatch.chdir(tmp_path)
    for name in (
        "MLFLOW_TRACKING_URI",
        "MLFLOW_WORKSPACE",
        "MLFLOW_WORKSPACE_STORE_URI",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KUBECONFIG", "/dev/null")
    return result


def test_failed_benchmark_retains_its_window_and_publishes_partial_evidence(
    plan, tmp_path, monkeypatch
):
    bundle = tmp_path / "bundle"

    def fail(**args):
        (args["output_dir"] / "console.log").write_text("generator failed on load")
        raise RuntimeError("generator failed on load")

    monkeypatch.setattr(benchmark, "run_benchmark", fail)
    with pytest.raises(benchmark.BenchmarkRunFailed, match="generator failed on load"):
        benchmark.run_plan_benchmark(
            plan, bundle=bundle, target_url="http://localhost:9000"
        )
    manifest = load_bundle(bundle)
    assert manifest.steps["benchmark"] == manifest.outcome == "failed"
    assert manifest.measurement_window["start"] <= manifest.measurement_window["end"]
    assert manifest.error_summary == "generator failed on load"

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    client = MlflowClient(tracking_uri=uri)
    exp = client.create_experiment(
        "offline", artifact_location=(tmp_path / "objects").as_uri()
    )
    monkeypatch.setattr(TektonOrchestrator, "get", lambda *_: {"spec": {}})
    monkeypatch.setattr(finalizer, "finish_deployment", lambda *_, **__: None)
    with pytest.raises(CommandError, match="tasks failed"):
        finalizer.finalize(
            plan,
            bundle=bundle,
            execution_name="child",
            tasks_status="Failed",
            benchmark_status="Failed",
            artifacts_status="Succeeded",
            metrics_status="Succeeded",
            tracking_uri=uri,
        )
    (run,) = client.search_runs([exp])
    assert run.info.status == "FAILED"
    assert [a.path for a in client.list_artifacts(run.info.run_id, "logs")] == [
        "logs/console.log"
    ]
    assert (bundle / "reports/full_run_artifacts_report.html").is_file()
    assert (bundle / "benchmark/console.log").is_file()


def test_cancel_before_benchmark_cleans_before_outage_and_can_publish_later(
    plan, tmp_path, monkeypatch
):
    bundle = tmp_path / "cancelled"
    calls = []
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    client = MlflowClient(tracking_uri=uri)
    exp = client.create_experiment(
        "offline", artifact_location=(tmp_path / "objects").as_uri()
    )
    monkeypatch.setattr(
        TektonOrchestrator,
        "get",
        lambda *_: {"spec": {"status": "CancelledRunFinally"}},
    )

    def collect(*_, **__):
        calls.append("collect")
        raise CommandError("target unreachable")

    def close(*_, **kwargs):
        assert kwargs["execution_name"] == "cancelled-child"
        calls.append("cleanup")

    def unavailable(*_):
        assert json.loads((bundle / "publish.json").read_text())["publication_id"]
        calls.append("publish")
        raise ConnectionError("tracking unavailable")

    monkeypatch.setattr(finalizer, "collect_plan_artifacts", collect)
    monkeypatch.setattr(finalizer, "finish_deployment", close)
    monkeypatch.setattr(
        finalizer, "publish_matrix_result", lambda *_, **kw: calls.append("matrix")
    )
    with patch.object(exchange, "create_mlflow_client", side_effect=unavailable):
        with pytest.raises(CommandError, match="tracking unavailable"):
            finalizer.finalize(
                plan,
                bundle=bundle,
                execution_name="cancelled-child",
                tasks_status="Failed",
                benchmark_status="None",
                artifacts_status="None",
                metrics_status="None",
                tracking_uri=uri,
                matrix_configmap="matrix",
            )
    assert calls == ["collect", "cleanup", "publish", "matrix"]
    assert load_bundle(bundle).outcome == "cancelled"
    run_id = publish_bundle(bundle, tracking_uri=uri, experiment="offline")
    assert [r.info.run_id for r in client.search_runs([exp])] == [run_id]
    assert client.get_run(run_id).info.status == "KILLED"


def test_cleanup_failure_reaches_the_report_publisher_and_matrix(
    plan, tmp_path, monkeypatch
):
    root = tmp_path / "bundle"
    monkeypatch.setattr(TektonOrchestrator, "get", lambda *_: {"spec": {}})

    def failed_cleanup(*_, **__):
        raise CommandError("serving release is still owned")

    calls = []

    def observe(label):
        def action(*_, **__):
            manifest = load_bundle(root)
            assert manifest.outcome == "failed"
            assert manifest.error_summary.count("still owned") == 1
            calls.append(label)
            return "published"

        return action

    monkeypatch.setattr(finalizer, "finish_deployment", failed_cleanup)
    monkeypatch.setattr(finalizer, "report_run", observe("report"))
    monkeypatch.setattr(finalizer, "publish_bundle", observe("publish"))
    monkeypatch.setattr(finalizer, "publish_matrix_result", observe("matrix"))
    with pytest.raises(CommandError, match="still owned"):
        finalizer.finalize(
            plan,
            bundle=root,
            execution_name="child",
            tasks_status="Succeeded",
            benchmark_status="Succeeded",
            artifacts_status="Succeeded",
            metrics_status="Succeeded",
            tracking_uri="offline",
            matrix_configmap="matrix",
        )
    assert calls == ["report", "publish", "matrix"]


@pytest.mark.parametrize("unavailable", ["matrix", "tracking"])
def test_republish_finalized_child_after_delivery_failure(
    plan, tmp_path, monkeypatch, unavailable
):
    bundle = tmp_path / "workspace"
    recovered = tmp_path / "recovered"
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    client = MlflowClient(tracking_uri=uri)
    experiment = client.create_experiment(
        "offline", artifact_location=(tmp_path / "objects").as_uri()
    )
    finalizer.prepare_bundle(plan, bundle)
    (bundle / "metadata/mlflow-metrics.json").write_text(
        json.dumps([{"key": "throughput", "step": 2, "timestamp": 1234, "value": 7.5}])
    )
    finalizer.record_step(
        plan,
        bundle,
        "benchmark",
        "succeeded",
        window={"start": "2025-01-01T00:00:00Z", "end": "2025-01-01T00:00:01Z"},
    )
    run = {
        "metadata": {"name": "child", "labels": {"benchflow.io/experiment": "sweep"}},
        "spec": {
            "workspaces": [
                {"name": "results", "persistentVolumeClaim": {"claimName": "evidence"}}
            ]
        },
    }
    monkeypatch.setattr(TektonOrchestrator, "get", lambda *_: run)
    monkeypatch.setattr(finalizer, "finish_deployment", lambda *_, **__: None)
    with monkeypatch.context() as delivery:

        def fail(*_, **__):
            raise CommandError(f"{unavailable} unavailable")

        if unavailable == "matrix":
            delivery.setattr(finalizer, "publish_matrix_result", fail)
        else:
            delivery.setattr(exchange, "create_mlflow_client", fail)
        with pytest.raises(CommandError, match=f"{unavailable} unavailable"):
            finalizer.finalize(
                plan,
                bundle=bundle,
                execution_name="child",
                tasks_status="Succeeded",
                benchmark_status="Succeeded",
                artifacts_status="Succeeded",
                metrics_status="Succeeded",
                tracking_uri=uri,
                matrix_configmap="matrix" if unavailable == "matrix" else "",
            )
    receipt = json.loads((bundle / "publish.json").read_text())
    assert load_bundle(bundle).steps["finalize"] == "succeeded"
    run["status"] = {
        "conditions": [
            {
                "type": "Succeeded",
                "status": "False",
                "reason": "Failed",
                "message": f"{unavailable} unavailable",
            }
        ]
    }
    monkeypatch.setattr(
        results,
        "copy_results_volume",
        lambda _, *, remote_path, local_dir: shutil.copytree(
            bundle, local_dir, dirs_exist_ok=True
        ),
    )
    if unavailable == "matrix":
        run["metadata"]["labels"]["benchflow.io/matrix-index"] = "1"
        parent = {
            "metadata": {
                "name": "matrix",
                "labels": {
                    "benchflow.io/experiment": "sweep",
                    "benchflow.io/mode": "matrix",
                    "benchflow.io/platform": "matrix",
                    "benchflow.io/matrix-size": "1",
                },
            }
        }
        monkeypatch.setattr(results, "get_execution", lambda *_: parent)
        monkeypatch.setattr(results, "list_execution_payloads", lambda *_, **__: [run])
        results.fetch_execution_results("team", "matrix", recovered)
        index = json.loads((recovered / "matrix.json").read_text())
        assert index["complete"]
        (child,) = index["children"]
        assert (child["outcome"], child["tekton_status"]) == ("succeeded", "Failed")
        recovered = recovered / child["path"]
    else:
        monkeypatch.setattr(results, "get_execution", lambda *_: run)
        results.fetch_execution_results("team", "child", recovered)
    assert (recovered / "bundle.json").read_bytes() == (
        bundle / "bundle.json"
    ).read_bytes()
    observed = json.loads((recovered / "pipelinerun-status.json").read_text())
    assert (observed["status"], observed["message"]) == (
        "Failed",
        f"{unavailable} unavailable",
    )
    if unavailable == "matrix":
        assert client.get_run(receipt["run_id"]).info.status == "FINISHED"
        with patch.object(
            exchange,
            "create_mlflow_client",
            side_effect=AssertionError("unexpected MLflow call"),
        ):
            run_id = publish_bundle(recovered, tracking_uri=uri, experiment="offline")
        assert run_id == receipt["run_id"]
    else:
        assert not client.search_runs([experiment])
        run_id = publish_bundle(recovered, tracking_uri=uri, experiment="offline")
    (published,) = client.search_runs([experiment])
    assert (published.info.run_id, published.info.status) == (run_id, "FINISHED")
    assert published.data.tags[exchange.PUBLICATION_TAG] == receipt["publication_id"]
    history = client.get_metric_history(run_id, "throughput")
    assert [(row.step, row.timestamp, row.value) for row in history] == [(2, 1234, 7.5)]


@pytest.mark.parametrize("interrupted", ["finish_deployment", "report_run"])
def test_interrupted_finalizer_has_no_terminal_checkpoint(
    plan, tmp_path, monkeypatch, interrupted
):
    bundle = tmp_path / "child"
    monkeypatch.setattr(TektonOrchestrator, "get", lambda *_: {"spec": {}})
    monkeypatch.setattr(finalizer, "finish_deployment", lambda *_, **__: None)

    def interrupt(*_, **__):
        raise KeyboardInterrupt

    monkeypatch.setattr(finalizer, interrupted, interrupt)
    with pytest.raises(KeyboardInterrupt):
        finalizer.finalize(
            plan,
            bundle=bundle,
            execution_name="child",
            tasks_status="Succeeded",
            benchmark_status="Succeeded",
            artifacts_status="Succeeded",
            metrics_status="Succeeded",
            tracking_uri="unused",
        )
    assert load_bundle(bundle).steps["finalize"] == "running"
    results._snapshot_manifest(
        bundle,
        {
            "metadata": {"name": "child"},
            "status": {
                "conditions": [
                    {"type": "Succeeded", "status": "False", "reason": "Timeout"}
                ]
            },
        },
    )
    recovered = load_bundle(bundle)
    assert recovered.outcome == "failed"
    assert recovered.error_summary == "Timeout"


@pytest.mark.parametrize(
    "use_flag", [True, False], ids=["endpoint-override", "static-profile"]
)
def test_external_benchmark_command_needs_no_kube_context(
    tmp_path, monkeypatch, use_flag
):
    import yaml
    from click.testing import CliRunner
    from benchflow import cluster
    from benchflow.cli import cli
    from benchflow.kube import executors, namespaces

    endpoint = "http://localhost:9000"
    experiment = (
        Path(__file__).resolve().parents[1]
        / "experiments/smoke/qwen3-06b-llm-d-smoke.yaml"
    )
    raw = yaml.safe_load(experiment.read_text())
    raw["spec"]["target_cluster"] = {"kubeconfig_secret": "unknown"}
    if not use_flag:
        raw["spec"]["target"] = {"base_url": endpoint, "endpoint_scope": "external"}
        raw["spec"]["stages"] = {"deploy": False, "cleanup": False}
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(yaml.safe_dump(raw))
    bundle = tmp_path / "offline"

    def no_kube(*_, **__):
        pytest.fail("A static external benchmark attempted to access Kubernetes")

    def run(**kwargs):
        assert kwargs["target"] == endpoint
        kwargs["on_measurement_start"]()
        (kwargs["output_dir"] / "console.log").write_text("completed")

    monkeypatch.delenv("BENCHFLOW_TARGET_JOB", raising=False)
    monkeypatch.setattr(namespaces, "configure_plan", no_kube)
    monkeypatch.setattr(executors, "target_plan", no_kube)
    monkeypatch.setattr(cluster, "run_command", no_kube)
    monkeypatch.setattr(benchmark, "run_benchmark", run)
    args = ["benchmark", "run", str(experiment), "--bundle", str(bundle)]
    if use_flag:
        args += ["--target-url", endpoint]
    result = CliRunner().invoke(cli, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert load_bundle(bundle).steps == {"benchmark": "succeeded"}
    assert (bundle / "benchmark/console.log").read_text() == "completed"


def test_cancel_requests_finally_and_task_deadline_leaves_a_final_window(monkeypatch):
    import benchflow.orchestration.tekton as tekton

    calls = []
    monkeypatch.setattr(tekton, "require_any_command", lambda *_: "oc")
    monkeypatch.setattr(tekton, "run_command", calls.append)
    TektonOrchestrator().cancel("control", "run")
    assert json.loads(calls[0][-1])["spec"]["status"] == "CancelledRunFinally"
    assert _execution_timeouts("1h") == {
        "pipeline": "1h",
        "tasks": "45m",
        "finally": "15m",
    }


def test_interrupted_matrix_requests_cancellation_for_only_its_active_children(
    monkeypatch,
):
    from benchflow.orchestration import service
    from benchflow.kueue import EXECUTION_NAME_LABEL

    parent_label = service.MATRIX_PARENT_EXECUTION_LABEL

    def item(name, parent, *, finished=False):
        return {
            "metadata": {
                "name": name,
                "labels": {parent_label: parent, EXECUTION_NAME_LABEL: name},
            },
            "status": {
                "completionTime": "2025-01-02T03:04:05Z",
                "conditions": [
                    {"type": "Succeeded", "status": "True", "reason": "Succeeded"}
                ],
            }
            if finished
            else {},
        }

    def children(_, *, label_selector):
        assert label_selector == f"{parent_label}=matrix-a"
        return [item("running", "matrix-a"), item("done", "matrix-a", finished=True)]

    monkeypatch.setattr(service._TEKTON, "list", children)
    monkeypatch.setattr(
        service,
        "list_reservation_workloads",
        lambda _: [
            item("queued", "matrix-a"),
            item("running", "matrix-a"),
            item("done", "matrix-a"),
            item("elsewhere", "matrix-b"),
        ],
    )
    cancelled = []
    monkeypatch.setattr(
        service, "cancel_execution", lambda ns, name: cancelled.append((ns, name))
    )
    service.cancel_matrix_children("control", "matrix-a")
    assert sorted(cancelled) == [("control", "queued"), ("control", "running")]


def test_cancel_requests_survive_queue_to_pipelinerun_handoff(monkeypatch):
    from benchflow import kueue
    from benchflow.orchestration import matrix_payloads, service

    work = {
        "metadata": {
            "name": "quota",
            "labels": {
                kueue.EXECUTION_NAME_LABEL: "child",
                kueue.SUBMISSION_CONFIGMAP_LABEL: "inputs",
            },
        }
    }
    commands = []
    monkeypatch.setattr(service._TEKTON, "get", lambda *_: None)
    monkeypatch.setattr(
        service, "reservation_workload_by_execution_name", lambda *_: work
    )
    monkeypatch.setattr(kueue, "require_any_command", lambda *_: "oc")
    monkeypatch.setattr(kueue, "run_command", commands.append)
    service.cancel_execution("control", "child")
    assert commands == [
        [
            "oc",
            "annotate",
            "workload",
            "quota",
            "-n",
            "control",
            "benchflow.io/cancel-requested=true",
            "--overwrite",
        ]
    ]
    work["metadata"]["annotations"] = {"benchflow.io/cancel-requested": "true"}

    monkeypatch.setattr(kueue, "_pipeline_run_payload", lambda *_: {"spec": {}})
    commands.clear()
    monkeypatch.setattr(
        TektonOrchestrator, "cancel", lambda _, ns, name: commands.append((ns, name))
    )
    assert not kueue._cancel_started_execution("control", work)
    assert commands == [
        ("control", "child")
    ]  # Quota stays held until the child finalizes.

    monkeypatch.setattr(kueue, "_pipeline_run_payload", lambda *_: None)
    assert kueue._cancel_started_execution("control", work)
    commands.clear()
    monkeypatch.setattr(
        kueue,
        "delete_submission_configmap",
        lambda ns, name: commands.append(("inputs", name)),
    )
    monkeypatch.setattr(
        matrix_payloads, "delete_matrix_run_plans_configmap", lambda *_: None
    )
    monkeypatch.setattr(
        kueue,
        "_release_and_unfinalize_workload",
        lambda ns, w: commands.append(("release", w["metadata"]["name"])),
    )
    monkeypatch.setattr(
        kueue,
        "delete_reservation_workload",
        lambda ns, name: commands.append(("delete", name)),
    )
    kueue._remove_cancelled_submission("control", work)
    assert commands == [("inputs", "inputs"), ("release", "quota"), ("delete", "quota")]


def test_cancellation_during_creation_reaches_the_new_pipelinerun(monkeypatch):
    from benchflow import kueue

    work = {
        "metadata": {
            "name": "quota",
            "labels": {
                kueue.EXECUTION_NAME_LABEL: "child",
                kueue.SUBMISSION_CONFIGMAP_LABEL: "inputs",
            },
        }
    }
    calls = []

    def create(manifest, namespace):
        assert json.loads(manifest)["metadata"]["name"] == "child"
        work["metadata"]["annotations"] = {"benchflow.io/cancel-requested": "true"}
        calls.append("create")
        return {"metadata": {"name": "child"}}

    monkeypatch.setattr(kueue, "_pipeline_run_payload", lambda *_: None)
    monkeypatch.setattr(kueue, "_workload_status", lambda *_: work)
    monkeypatch.setattr(
        kueue,
        "_submission_configmap_payload",
        lambda *_: {"data": {kueue.SUBMISSION_MANIFEST_KEY: '{"kind":"PipelineRun"}'}},
    )
    monkeypatch.setattr(kueue, "create_manifest", create)
    monkeypatch.setattr(
        TektonOrchestrator,
        "cancel",
        lambda _, ns, name: calls.append(("cancel", ns, name)),
    )
    monkeypatch.setattr(
        kueue, "delete_submission_configmap", lambda *_: calls.append("consumed")
    )
    kueue._create_execution_from_workload("control", work)
    assert calls == ["create", ("cancel", "control", "child"), "consumed"]


def test_recovery_continues_after_one_unavailable_job_and_skips_foreign_records(
    plan, tmp_path, monkeypatch
):
    from benchflow.kube import executors

    jobs = {
        k: executors.generate_remote_job_name(plan, k)
        for k in ("benchmark", "model-download", "metrics")
    }
    records = {
        j: {
            "job_kind": k,
            "evidence": ["benchmark"] if k == "benchmark" else [],
            "remote_path": str(Path(executors.remote_job_results_dir(j)) / "bundle")
            if k == "benchmark"
            else None,
            "materialized": False,
        }
        for k, j in jobs.items()
    }
    records[jobs["metrics"]]["remote_path"] = "/wrong-path"
    executors._job_journal(tmp_path, update=records)
    seen = []

    def stop(_, *, job_kind, **kwargs):
        seen.append(job_kind)
        if job_kind == "benchmark":
            raise CommandError("target unreachable")

    monkeypatch.setattr(executors, "stop_target_job", stop)
    monkeypatch.setattr(
        executors,
        "copy_remote_results_directory",
        lambda *_, **kw: pytest.fail("No transferable evidence"),
    )
    with pytest.raises(CommandError, match="target unreachable") as caught:
        executors.recover_target_jobs(plan, tmp_path)
    assert "Invalid result directory" in str(caught.value)
    assert sorted(seen) == ["benchmark", "model-download"]
    ledger = executors._job_journal(tmp_path)
    assert ledger[jobs["model-download"]]["materialized"]
    assert not ledger[jobs["benchmark"]]["materialized"]


def test_fractional_task_and_final_deadlines_fit_inside_the_pipeline():
    from benchflow.orchestration.tekton import _duration_ns

    value = _execution_timeouts("3.5s")
    assert _duration_ns(value["tasks"]) + _duration_ns(
        value["finally"]
    ) == _duration_ns("3.5s")
    assert _execution_timeouts("0s") == {
        "pipeline": "0s",
        "tasks": "0s",
        "finally": "0s",
    }


def test_concurrent_producers_keep_all_step_updates_and_the_same_plan(plan, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from benchflow.toolbox.run_bundle import record_step

    root = tmp_path / "shared"
    steps = ("benchmark", "collect-artifacts", "collect-metrics")
    ready = Barrier(len(steps))

    def finish(step):
        ready.wait(timeout=10)
        record_step(plan, root, step, "succeeded", tags={step: "recorded"})

    with ThreadPoolExecutor(max_workers=len(steps)) as workers:
        list(workers.map(finish, steps))
    result = load_bundle(root)
    assert result.steps == dict.fromkeys(steps, "succeeded")
    assert all(result.tags[s] == "recorded" for s in steps)
    assert json.loads((root / "metadata/run-plan.json").read_text()) == plan.to_dict()


def test_local_and_target_jobs_materialize_equivalent_bundles(
    plan, tmp_path, monkeypatch
):
    """Run the actual worker commands, replacing the Kubernetes transport only."""
    import shutil
    from copy import deepcopy
    from click.testing import CliRunner
    from benchflow.cli import cli
    from benchflow.kube import executors
    from benchflow.toolbox import artifacts, metrics, platform

    plan.deployment.target.endpoint_scope = "internal"
    remote_plan = deepcopy(plan)
    credential = tmp_path / "fake-kubeconfig"
    credential.write_text("test-only")
    remote_plan.target_cluster.kubeconfig = str(credential)
    monkeypatch.setattr(
        platform,
        "resolve_target_url",
        lambda *_, **kw: ("http://serving.svc", "/v1/completions"),
    )
    monkeypatch.setattr(benchmark, "now", lambda: "2025-01-02T03:04:05Z")

    def native(**kwargs):
        (kwargs["output_dir"] / "benchmark_output.json").write_text('{"benchmarks":[]}')

    def logs(_plan, *, artifacts_dir, **kwargs):
        (artifacts_dir / "logs/model").mkdir(parents=True)
        (artifacts_dir / "logs/model/pod.log").write_text("serving")
        (artifacts_dir / "metadata.json").write_text('{"version":"example"}')

    def telemetry(_plan, *, artifacts_dir, **kwargs):
        (artifacts_dir / "metrics").mkdir()
        (artifacts_dir / "metrics/metrics_summary.json").write_text("{}")

    monkeypatch.setattr(benchmark, "run_benchmark", native)
    monkeypatch.setattr(artifacts, "collect_artifacts", logs)
    monkeypatch.setattr(
        artifacts, "_capture_versions", lambda _: {"vllm_version": "test"}
    )
    monkeypatch.setattr(
        artifacts, "_grafana_base_url", lambda _: "http://grafana.example"
    )
    monkeypatch.setattr(metrics, "collect_metrics", telemetry)

    sent = []

    def job(_plan, *, args, job_kind, **kwargs):
        sent.append(job_kind)
        args[args.index("--bundle") + 1] = str(tmp_path / job_kind)
        with monkeypatch.context() as child:
            child.setenv("BENCHFLOW_TARGET_JOB", "1")
            result = CliRunner().invoke(cli, args, catch_exceptions=False)
            assert result.exit_code == 0, result.output

    monkeypatch.setattr(executors, "run_remote_job", job)

    def copy(_, *, remote_path, local_dir, before_cleanup, allow_missing):
        shutil.copytree(tmp_path / sent[-1], local_dir, dirs_exist_ok=True)
        before_cleanup()

    monkeypatch.setattr(executors, "copy_remote_results_directory", copy)
    for which, source in [("local", plan), ("target", remote_plan)]:
        bundle = tmp_path / which
        with monkeypatch.context() as env:
            if which == "local":
                env.setenv("BENCHFLOW_TARGET_JOB", "1")
            benchmark.run_plan_benchmark(source, bundle=bundle)
            artifacts.collect_plan_artifacts(source, bundle=bundle)
            metrics.collect_plan_metrics(source, bundle=bundle)
    assert sent == ["benchmark", "artifacts", "metrics"]
    assert load_bundle(tmp_path / "local") == load_bundle(tmp_path / "target")
    for path in [
        "benchmark/benchmark_output.json",
        "metadata.json",
        "metrics/metrics_summary.json",
        "logs/model/pod.log",
    ]:
        assert (tmp_path / "local" / path).read_bytes() == (
            tmp_path / "target" / path
        ).read_bytes()


def test_interrupted_target_measurement_is_recovered_before_collection_and_cleanup(
    plan, tmp_path, monkeypatch
):
    from benchflow.kube import executors
    from benchflow.toolbox.run_bundle import record_step

    bundle = tmp_path / "partial"
    start = "2025-01-02T03:04:05Z"
    end = "2025-01-02T03:05:03Z"
    record_step(
        plan, bundle, "benchmark", "running", outcome="running", window={"start": start}
    )
    calls = []

    class PodTerminated(BaseException):
        pass

    def terminated(*args, **kwargs):
        raise PodTerminated()

    monkeypatch.setattr(executors, "run_remote_job", terminated)
    with pytest.raises(PodTerminated):
        executors.TargetJobExecutor().run_bundle(
            plan,
            job_kind="benchmark",
            bundle=bundle,
            local=lambda scoped: None,
            args=lambda remote: [],
            evidence=("benchmark", "bundle.json"),
        )
    (job,) = json.loads((bundle / "metadata/target-jobs.json").read_text())

    def stop(_, *, job_name, job_kind, cancel_running):
        assert cancel_running and job_name == job and job_kind == "benchmark"
        calls.append("stop")

    def copy(_, *, remote_path, local_dir, before_cleanup, allow_missing):
        assert allow_missing and job in remote_path
        (local_dir / "benchmark").mkdir()
        (local_dir / "benchmark/worker.log").write_text("interrupted during load")
        before_cleanup()
        calls.append("recover")

    monkeypatch.setattr(executors, "stop_target_job", stop)
    monkeypatch.setattr(executors, "copy_remote_results_directory", copy)

    def collect(_, *, bundle):
        assert load_bundle(bundle).measurement_window == {"start": start, "end": end}
        assert (
            bundle / "benchmark/worker.log"
        ).read_text() == "interrupted during load"
        calls.append("metrics")

    monkeypatch.setattr(
        TektonOrchestrator,
        "get",
        lambda *_: {"spec": {"status": "CancelledRunFinally"}},
    )
    monkeypatch.setattr(
        finalizer,
        "_taskruns_for_step",
        lambda *_: [{"status": {"completionTime": end}}],
    )
    monkeypatch.setattr(finalizer, "collect_plan_metrics", collect)
    monkeypatch.setattr(
        finalizer, "finish_deployment", lambda *_, **kw: calls.append("cleanup")
    )
    monkeypatch.setattr(
        finalizer, "publish_bundle", lambda *_, **kw: calls.append("publish") or "run"
    )
    with pytest.raises(CommandError, match="cancelled"):
        finalizer.finalize(
            plan,
            bundle=bundle,
            execution_name="child",
            tasks_status="Failed",
            benchmark_status="Failed",
            artifacts_status="Succeeded",
            metrics_status="None",
            tracking_uri="offline",
        )
    assert calls == ["stop", "recover", "metrics", "cleanup", "publish"]
    assert json.loads((bundle / "metadata/target-jobs.json").read_text())[job][
        "materialized"
    ]
    assert load_bundle(bundle).outcome == "cancelled"


def test_recovery_budget_expiry_still_allows_cleanup_and_publication(
    plan, tmp_path, monkeypatch
):
    from benchflow import cluster
    from benchflow.kube import executors

    plan.execution.timeout = "20m"
    clock = [0.0]
    monkeypatch.setattr(cluster.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(TektonOrchestrator, "get", lambda *_: {"spec": {}})

    def recover(*_, **__):
        remaining = cluster.remaining_command_time()
        assert 0 < remaining < 1200
        clock[0] += remaining + 1
        cluster.remaining_command_time()

    monkeypatch.setattr(executors, "recover_target_jobs", recover)
    observed = []

    def outside(label):
        def step(*_, **__):
            assert cluster.remaining_command_time() is None
            observed.append(label)
            return "published"

        return step

    monkeypatch.setattr(finalizer, "finish_deployment", outside("cleanup"))
    monkeypatch.setattr(finalizer, "report_run", outside("report"))
    monkeypatch.setattr(finalizer, "publish_bundle", outside("publication"))
    with pytest.raises(CommandError, match="time budget exhausted"):
        finalizer.finalize(
            plan,
            bundle=tmp_path / "bundle",
            execution_name="child",
            tasks_status="Failed",
            benchmark_status="Failed",
            artifacts_status="Succeeded",
            metrics_status="Succeeded",
            tracking_uri="offline",
        )
    assert observed == ["cleanup", "report", "publication"]
    assert load_bundle(tmp_path / "bundle").outcome == "failed"
