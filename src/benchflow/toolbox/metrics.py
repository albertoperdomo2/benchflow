from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path

from ..contracts.bundle import measurement_times
from ..contracts import ResolvedRunPlan, ValidationError
from ..contracts.deployment import DeploymentSource
from ..contracts.endpoint import has_serving_scope
from ..contracts.models import MetricsProfile
from ..bundle.collection import collect_into_bundle
from ..metrics.archive import ArchivedQueries
from ..metrics.prometheus import collect_metrics, collect_prometheus, metrics_request
from ..metrics.request import (
    PrometheusRequest,
    cluster_service,
    variables,
)
from ..remote_jobs import remote_run_plan_json
from .run_bundle import prepare_bundle, record_step


def collect_worker_metrics(payload: str, *, bundle: Path, start: str, end: str) -> Path:
    """Run the exact profile and selectors submitted to a target monitoring Service."""
    return collect_prometheus(
        PrometheusRequest.from_json(payload),
        start=start,
        end=end,
        artifacts_dir=bundle,
        target_credentials=True,
    )


def collect_profile_metrics(
    profile: MetricsProfile,
    *,
    bundle: Path,
    prometheus_url: str | None = None,
    namespace: str | None = None,
    release: str | None = None,
    query_values: dict[str, str] | None = None,
    start: str = "",
    end: str = "",
    deployment: DeploymentSource | None = None,
) -> Path:
    """Query a reachable Prometheus server or the referenced release's monitoring Service."""
    from ..kube import target_plan
    from ..kube.executors import CollectionJournal, recover_target_jobs, select_executor

    request = metrics_request(
        profile.spec,
        profile.metadata.name,
        deployment=deployment,
        prometheus_url=prometheus_url,
        namespace=namespace,
        release=release,
        query_values=query_values,
    )
    inputs = asdict(request)
    if deployment is not None:
        inputs["deployment"] = {
            "target": deployment.target_cluster.name or None,
            "namespace": deployment.deployment.namespace,
            "release": deployment.deployment.release_name,
            "execution_namespace": deployment.execution.namespace,
            "platform": deployment.deployment.platform,
        }

    def collect(stage: Path, window: dict[str, str]):
        window_start, window_end = window["start"], window["end"]
        measurement_times(window_start, window_end)
        root = Path(bundle).resolve()
        target_service = deployment is not None and cluster_service(
            request.prometheus_url
        )
        prior = ArchivedQueries.read(root / "metrics", request.queries)
        if target_service:
            journal = CollectionJournal(
                root,
                "metrics",
                ("metrics",),
                lambda copy: prior.include_in(copy / "metrics"),
            )
            recover_target_jobs(deployment, stage, journal=journal)
            # Recovery may have committed successful queries from a terminated caller.
            prior = ArchivedQueries.read(root / "metrics", request.queries)
        pending = {
            key: value
            for key, value in request.queries.items()
            if key not in prior.completed
        }
        if request.queries and not pending:
            prior.include_in(stage / "metrics")
            return
        selected = replace(
            request,
            queries=pending,
            scheduler_gateway=request.scheduler_gateway
            if "scheduler_pod_regex" in variables(pending)
            else None,
        )
        try:
            if target_service:
                worker = json.dumps(
                    asdict(selected), separators=(",", ":"), sort_keys=True
                )
                executor = select_executor(
                    deployment, network=True, endpoint=request.prometheus_url
                )
                executor.run_bundle(
                    deployment,
                    job_kind="metrics",
                    bundle=stage,
                    journal=journal,
                    evidence=("metrics",),
                    local=lambda scoped: collect_worker_metrics(
                        worker, bundle=stage, start=window_start, end=window_end
                    ),
                    args=lambda remote: [
                        "collect",
                        "metrics",
                        "--metrics-request-json",
                        worker,
                        "--bundle",
                        str(remote),
                        "--start",
                        window_start,
                        "--end",
                        window_end,
                    ],
                )
            else:
                scope = (
                    target_plan(deployment)
                    if deployment is not None and selected.scheduler_gateway is not None
                    else nullcontext()
                )
                with scope:
                    collect_prometheus(
                        selected,
                        start=window_start,
                        end=window_end,
                        artifacts_dir=stage,
                    )
        finally:
            prior.include_in(stage / "metrics")

    return (
        collect_into_bundle(
            Path(bundle),
            "collect-metrics",
            inputs=inputs,
            evidence=("metrics",),
            collect=collect,
            start=start,
            end=end,
            require_window=True,
        )
        / "metrics"
    )


def collect_plan_metrics(
    plan: ResolvedRunPlan,
    *,
    bundle: Path,
    benchmark_start_time: str = "",
    benchmark_end_time: str = "",
) -> Path:
    from ..kube.executors import LocalExecutor, select_executor

    profile = plan.collection_profile()
    root = Path(bundle)
    manifest = prepare_bundle(plan, root)
    start = benchmark_start_time or manifest.measurement_window.get("start")
    end = benchmark_end_time or manifest.measurement_window.get("end")
    try:
        if not start or not end:
            raise ValidationError(
                "Metrics collection needs a measurement window in the bundle or --start and --end"
            )
        if has_serving_scope(plan, manifest):
            executor = select_executor(plan, target_api=True)
            worker_args = ["--run-plan-json", remote_run_plan_json(plan)]

            def local(scoped):
                return collect_metrics(
                    scoped,
                    benchmark_start_time=start,
                    benchmark_end_time=end,
                    artifacts_dir=root,
                )
        else:
            # The Prometheus server and fully specified queries still belong to the
            # Experiment. Its release, pod and scheduler selectors do not describe an override.
            try:
                request = metrics_request(profile.spec, profile.metadata.name)
            except ValidationError as exc:
                raise ValidationError(
                    f"The measured endpoint has no verified metrics release in this RunPlan. {exc} "
                    "Use collect metrics --metrics-profile with the endpoint's selectors."
                ) from exc
            target_service = cluster_service(request.prometheus_url)
            executor = (
                select_executor(plan, network=True, endpoint=request.prometheus_url)
                if target_service
                else LocalExecutor(requires_context=False)
            )
            worker_args = [
                "--metrics-request-json",
                json.dumps(asdict(request), separators=(",", ":"), sort_keys=True),
            ]

            def local(_scoped):
                return collect_prometheus(
                    request,
                    start=start,
                    end=end,
                    artifacts_dir=root,
                    target_credentials=target_service,
                )

        executor.run_bundle(
            plan,
            job_kind="metrics",
            bundle=root,
            evidence=("metrics",),
            local=local,
            args=lambda remote: [
                "collect",
                "metrics",
                *worker_args,
                "--bundle",
                str(remote),
                "--start",
                start,
                "--end",
                end,
            ],
        )
    except Exception as exc:
        record_step(
            plan, root, "collect-metrics", "failed", outcome="failed", error=str(exc)
        )
        raise
    record_step(
        plan, root, "collect-metrics", "succeeded", window={"start": start, "end": end}
    )
    return root / "metrics"
