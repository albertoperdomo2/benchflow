"""Complete a pipeline from its durable bundle before releasing its workspace."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from ..cluster import CommandError, command_deadline
from ..contracts import ResolvedRunPlan
from ..contracts.bundle import FINALIZED_AT_TAG
from ..contracts.models import duration_ns
from ..mlflow import publish_bundle
from ..reporting import report_run
from ..reporting.tracing import generate_trace_distribution_report
from ..toolbox.artifacts import collect_plan_artifacts
from ..toolbox.metrics import collect_plan_metrics
from ..toolbox.run_bundle import now, prepare_bundle, record_step
from ..ui import detail, warning
from .matrix_results import publish_matrix_result
from .tekton import (
    TektonOrchestrator,
    _execution_timeouts,
    _taskruns_for_step,
    cancellation_requested,
)


def finish_deployment(plan, *, reference, execution_name):
    from ..deployment_lifecycle import finalize_deployment

    finalize_deployment(plan, reference=reference, execution_name=execution_name)


def finalize(
    plan: ResolvedRunPlan,
    *,
    bundle: Path,
    execution_name: str,
    tasks_status: str,
    benchmark_status: str,
    artifacts_status: str,
    metrics_status: str,
    tracking_uri: str,
    matrix_configmap: str = "",
) -> str:
    root = Path(bundle)
    errors: list[str] = []

    # All recovery and collection share a budget. Keep the remaining finalizer
    # time for releasing the reservation, recording the outcome and publication.
    final_ns = duration_ns(_execution_timeouts(plan.execution.timeout)["finally"])
    evidence_deadline = time.monotonic() + (final_ns / 2e9 if final_ns else 900)

    def attempt(label: str, action: Callable, *, evidence: bool = False):
        try:
            if evidence:
                with command_deadline(evidence_deadline):
                    return action()
            return action()
        except Exception as exc:
            errors.append(f"{label}: {exc}")
            warning(errors[-1])
            return None

    run = attempt(
        "read PipelineRun",
        lambda: TektonOrchestrator().get(plan.execution.namespace, execution_name),
        evidence=True,
    )
    cancelled = cancellation_requested(run)
    failed_tasks = tasks_status == "Failed" or (
        plan.stages.benchmark and benchmark_status != "Succeeded"
    )
    # Workspace evidence from a terminated caller pod can still be on the
    # target's results claim. Stop outstanding workers before serving cleanup.
    from ..kube.executors import recover_target_jobs

    attempt(
        "recover target jobs",
        lambda: recover_target_jobs(plan, root, cancel_running=True),
        evidence=True,
    )
    manifest = attempt("read recovered evidence", lambda: prepare_bundle(plan, root))
    if (
        manifest
        and manifest.measurement_window.get("start")
        and not manifest.measurement_window.get("end")
    ):
        # A terminated task cannot finish its local write. Use its recorded
        # Tekton completion time, or the finalizer's observation if unavailable.
        tasks = (
            attempt(
                "read benchmark TaskRun",
                lambda: _taskruns_for_step(
                    plan.execution.namespace, execution_name, "benchmark"
                ),
                evidence=True,
            )
            or []
        )
        end = (
            max(
                (task.get("status", {}).get("completionTime", "") for task in tasks),
                default="",
            )
            or now()
        )
        interrupted = "cancelled" if cancelled else "failed"
        manifest = attempt(
            "close measurement window",
            lambda: record_step(
                plan,
                root,
                "benchmark",
                interrupted,
                outcome=interrupted,
                window={**manifest.measurement_window, "end": end},
                error="Benchmark task ended before saving a terminal result",
            ),
        )
    if plan.stages.collect:
        if artifacts_status != "Succeeded" and (
            manifest is None or manifest.steps.get("collect-artifacts") != "succeeded"
        ):
            attempt(
                "collect artifacts",
                lambda: collect_plan_artifacts(
                    plan, bundle=root, execution_name=execution_name
                ),
                evidence=True,
            )
        if (
            plan.stages.benchmark
            and metrics_status != "Succeeded"
            and manifest
            and manifest.measurement_window.get("end")
        ):
            attempt(
                "collect metrics",
                lambda: collect_plan_metrics(plan, bundle=root),
                evidence=True,
            )
        failed_tasks |= artifacts_status == "Failed" or metrics_status == "Failed"

    original_error = manifest.error_summary if manifest else None

    def record(*, complete: bool = False):
        current = prepare_bundle(plan, root)
        if cancelled:
            outcome = "cancelled"
        elif failed_tasks or errors or current.steps.get("benchmark") == "failed":
            outcome = "failed"
        else:
            outcome = "succeeded"
        reasons = [original_error] if original_error else []
        if failed_tasks:
            reasons.append(
                f"Tekton tasks={tasks_status}, benchmark={benchmark_status}, artifacts={artifacts_status}, metrics={metrics_status}"
            )
        reasons.extend(errors)
        tags = {"execution_name": execution_name, "mlflow.runName": execution_name}
        if complete:
            tags[FINALIZED_AT_TAG] = now()
        return record_step(
            plan,
            root,
            "finalize",
            outcome if complete else "running",
            outcome=outcome,
            error="; ".join(dict.fromkeys(reasons)),
            tags=tags,
        )

    attempt("record run outcome", record)
    if plan.stages.cleanup or plan.stages.deploy:
        attempt(
            "close deployment",
            lambda: finish_deployment(
                plan,
                reference=root / "deployment-ref.json",
                execution_name=execution_name,
            ),
        )
    run_id = ""
    publish = plan.stages.collect or plan.stages.benchmark
    if publish:
        attempt(
            "generate tracing report",
            lambda: generate_trace_distribution_report(artifacts_dir=root),
        )
    manifest = attempt(
        "record deployment outcome", lambda: record(complete=not publish)
    )
    if publish:
        panel_options = {}
        if plan.benchmark.tool in {"aiperf", "agentx"}:
            if plan.report_metrics is not None:
                panel_options["profile"] = plan.report_metrics
            else:
                # Earlier plans used the bundled default. Keep replay independent
                # of the active checkout and user catalog on the execution host.
                from ..resources import builtin_profiles

                panel_options["metrics_yaml_path"] = (
                    builtin_profiles() / "report-metrics/cpu-kv-offload.yaml"
                )
        attempt(
            "generate report",
            lambda: report_run(
                root,
                root / "reports" / "full_run_artifacts_report.html",
                **panel_options,
            ),
        )
        # Hand off a terminal result only after cleanup and report generation.
        # Publication and matrix notification can fail independently of it.
        manifest = attempt("record final outcome", lambda: record(complete=True))
        if manifest is not None:
            run_id = (
                attempt(
                    "publish MLflow run",
                    lambda: publish_bundle(
                        root,
                        tracking_uri=tracking_uri,
                        experiment=plan.mlflow.experiment or "Default",
                    ),
                )
                or ""
            )
    if matrix_configmap:
        window = manifest.measurement_window if manifest else {}
        attempt(
            "publish matrix result",
            lambda: publish_matrix_result(
                plan,
                configmap_name=matrix_configmap,
                child_execution_name=execution_name,
                mlflow_run_id=run_id,
                benchmark_start_time=window.get("start", ""),
                benchmark_end_time=window.get("end", ""),
            ),
        )
    detail(
        f"Benchmark {benchmark_status}, artifacts {artifacts_status}, metrics {metrics_status}"
    )
    if errors or failed_tasks or cancelled:
        raise CommandError(
            "; ".join(errors)
            or (
                "PipelineRun was cancelled"
                if cancelled
                else "One or more pipeline tasks failed"
            )
        )
    return run_id
