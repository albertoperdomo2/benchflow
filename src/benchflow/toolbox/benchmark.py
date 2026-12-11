from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from ..benchmark import runtime as runtime_module
from ..benchmark import (
    BenchmarkRunFailed,
    benchmark_version_from_plan,
    generate_report,
    generate_run_report,
    run_benchmark,
)
from ..contracts import BenchmarkOutcome, ResolvedRunPlan
from ..cluster import CommandError, require_any_command
from ..lmcache import lmcache_spec, lmcache_readback_snapshot, verify_lmcache_readback
from ..profiling import EppPprofCaptureError, EppPprofSession
from ..profiling.nsys import NsysSession, enabled as nsys_enabled
from ..profiling.py_spy import PySpySession, enabled as py_spy_enabled
from ..serving_diagnostics import ServingDiagnosticsSession, diagnostics_enabled
from ..remote_jobs import (
    RemoteJobFailed,
    copy_remote_results_directory,
    remote_job_benchmark_dir,
    remote_run_plan_json,
    run_remote_job,
)
from ..ui import detail, step, success


def _read_optional_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def _format_optional_values(values: list[object] | None) -> str:
    if not values:
        return "not set"
    return ",".join(str(value) for value in values)


def _constraint_summary(benchmark_args: dict[str, object]) -> str:
    parts: list[str] = []
    for constraint in runtime_module.guidellm_constraints(benchmark_args):
        if not isinstance(constraint, dict):
            parts.append(str(constraint))
            continue
        kind = str(constraint.get("kind", "") or "")
        if kind == "max_duration":
            parts.append(f"max_duration={constraint.get('seconds')}s")
        elif kind == "max_requests":
            parts.append(f"max_requests={constraint.get('count')}")
        elif kind:
            parts.append(kind)
    return ", ".join(parts) if parts else "not set"


def _log_benchmark_details(plan: ResolvedRunPlan) -> None:
    if plan.benchmark.tool in {"aiperf", "agentx"}:
        label = "AgentX" if plan.benchmark.tool == "agentx" else "AIPerf"
        aiperf = getattr(plan.benchmark, plan.benchmark.tool)
        public_dataset = str(aiperf.args.get("public_dataset", "") or "").strip()
        if public_dataset:
            detail(f"{label} public dataset: {public_dataset}")
        else:
            detail(
                f"{label} dataset: {aiperf.dataset_name or aiperf.dataset_url} "
                f"({aiperf.args.get('dataset_type', '')})"
            )
        detail(
            f"{label} endpoint: "
            f"{aiperf.args.get('endpoint_type', '')} "
            f"{aiperf.args.get('endpoint_path') or plan.deployment.target.path}"
        )
        detail(
            f"{label} mode: "
            f"streaming={bool(aiperf.args.get('streaming'))}, "
            f"fixed_schedule={bool(aiperf.args.get('fixed_schedule'))}"
        )
        return

    if plan.benchmark.tool == "inference-perf":
        config = plan.benchmark.inference_perf.config
        data = config.get("data") or {}
        load = config.get("load") or {}
        detail(
            "Inference Perf workload: "
            f"data={data.get('type', 'not set')}, "
            f"load={load.get('type', 'not set')}, "
            f"stages={len(load.get('stages') or [])}"
        )
        return

    guidellm = plan.benchmark.guidellm
    profile = runtime_module.guidellm_profile_mapping(guidellm.args)
    backend = runtime_module.guidellm_backend_mapping(guidellm.args)
    data = runtime_module.guidellm_data_mapping(guidellm.args)
    load_values = runtime_module.guidellm_load_values(guidellm.args)
    load_field = runtime_module.guidellm_load_field(guidellm.args) or "load"
    detail(
        f"GuideLLM profile: {profile.get('kind', 'not set')}, "
        f"{load_field}: {_format_optional_values(load_values)}, "
        f"constraints: {_constraint_summary(guidellm.args)}, "
        f"backend: {backend.get('kind', 'openai_http')}"
    )
    detail(f"Benchmark data: {data}")
    if guidellm.pre_warmup.enabled:
        warmup_constraints = runtime_module.guidellm_constraints(
            guidellm.pre_warmup.args
        )
        detail(
            "Pre-warmup: "
            f"rate={guidellm.pre_warmup.args.get('rate')}, "
            f"constraints={warmup_constraints or 'not set'}"
        )


def run_plan_benchmark(
    plan: ResolvedRunPlan,
    *,
    target_url: str,
    output_dir: Path | None = None,
    mlflow_tracking_uri: str | None = None,
    enable_mlflow: bool = True,
    mlflow_run_id: str = "",
    extra_tags: dict[str, str] | None = None,
    execution_name: str = "",
) -> BenchmarkOutcome:
    if plan.target_cluster.enabled():
        step(
            f"Running {plan.benchmark.tool} benchmark against {target_url} "
            "via a remote target-cluster Job"
        )
        _log_benchmark_details(plan)
        detail(
            f"MLflow: {'enabled' if enable_mlflow else 'disabled'}, "
            f"output dir: {str(output_dir) if output_dir is not None else 'not requested'}"
        )

        staging_dir = (
            Path(output_dir).resolve()
            if output_dir is not None
            else Path(tempfile.mkdtemp(prefix="benchflow-remote-benchmark-"))
        )
        try:
            try:
                remote = run_remote_job(
                    plan,
                    job_kind="benchmark",
                    args_builder=lambda job_name: [
                        "benchmark",
                        "run",
                        "--run-plan-json",
                        remote_run_plan_json(plan),
                        "--output-dir",
                        remote_job_benchmark_dir(job_name),
                        "--mlflow-run-id-output",
                        f"{remote_job_benchmark_dir(job_name)}/.mlflow-run-id",
                        "--benchmark-start-time-output",
                        f"{remote_job_benchmark_dir(job_name)}/.benchmark-start-time",
                        "--benchmark-end-time-output",
                        f"{remote_job_benchmark_dir(job_name)}/.benchmark-end-time",
                        *(["--mlflow-run-id", mlflow_run_id] if mlflow_run_id else []),
                        *(["--target-url", target_url] if target_url else []),
                        *(
                            ["--mlflow-tracking-uri", mlflow_tracking_uri]
                            if mlflow_tracking_uri
                            else []
                        ),
                        *(["--no-mlflow"] if not enable_mlflow else []),
                        *(
                            ["--execution-name", execution_name]
                            if execution_name
                            else []
                        ),
                        *[
                            item
                            for key, value in sorted((extra_tags or {}).items())
                            for item in ("--tag", f"{key}={value}")
                        ],
                    ],
                    timeout_seconds=None,
                    mount_results_pvc=True,
                )
            except RemoteJobFailed as exc:
                try:
                    copy_remote_results_directory(
                        plan,
                        remote_path=remote_job_benchmark_dir(exc.job_name),
                        local_dir=staging_dir,
                    )
                except Exception as copy_exc:  # noqa: BLE001
                    detail(
                        "Failed to copy remote benchmark outputs after failure: "
                        f"{copy_exc}"
                    )
                raise BenchmarkRunFailed(
                    str(exc),
                    run_id=_read_optional_text(staging_dir / ".mlflow-run-id")
                    or mlflow_run_id,
                    start_time=_read_optional_text(
                        staging_dir / ".benchmark-start-time"
                    ),
                    end_time=_read_optional_text(staging_dir / ".benchmark-end-time"),
                ) from exc

            copy_remote_results_directory(
                plan,
                remote_path=remote_job_benchmark_dir(remote.job_name),
                local_dir=staging_dir,
            )
            outcome = BenchmarkOutcome(
                run_id=_read_optional_text(staging_dir / ".mlflow-run-id")
                or mlflow_run_id,
                start_time=_read_optional_text(staging_dir / ".benchmark-start-time"),
                end_time=_read_optional_text(staging_dir / ".benchmark-end-time"),
            )
            success(
                f"Benchmark finished. Start: {outcome.start_time}, end: {outcome.end_time}, "
                f"MLflow run: {outcome.run_id or 'not created'}"
            )
            return outcome
        finally:
            if output_dir is None:
                shutil.rmtree(staging_dir, ignore_errors=True)

    step(f"Running {plan.benchmark.tool} benchmark against {target_url}")
    _log_benchmark_details(plan)
    detail(
        f"MLflow: {'enabled' if enable_mlflow else 'disabled'}, "
        f"output dir: {str(output_dir) if output_dir is not None else 'not requested'}"
    )

    previous_execution_name = os.environ.get("EXECUTION_NAME")
    cache_spec = lmcache_spec(plan.deployment)
    cache_before = None
    cache_kubectl = ""
    if cache_spec is not None and cache_spec.verify_readback:
        cache_kubectl = require_any_command("oc", "kubectl")
        cache_before = lmcache_readback_snapshot(plan, cache_kubectl)
    pprof_session: EppPprofSession | None = None
    diagnostics_session: ServingDiagnosticsSession | None = None
    if diagnostics_enabled(plan):
        if output_dir is None:
            raise BenchmarkRunFailed(
                "Serving diagnostics requires a benchmark output directory"
            )
        diagnostics_session = ServingDiagnosticsSession(plan, Path(output_dir))
    effective_tags = dict(extra_tags or {})
    py_spy_session: PySpySession | None = None
    if py_spy_enabled(plan):
        if output_dir is None:
            raise BenchmarkRunFailed("py-spy requires a benchmark output directory")
        py_spy_session = PySpySession(plan, Path(output_dir))
        effective_tags.update(
            {
                "profiling_backend": "py-spy",
                "profiling_diagnostic": "true",
                "py_spy_start_delay_seconds": str(
                    plan.execution.profiling.start_delay_seconds
                ),
                "py_spy_duration_seconds": str(
                    plan.execution.profiling.duration_seconds
                ),
                "py_spy_rate": str(plan.execution.profiling.rate),
            }
        )
    nsys_session: NsysSession | None = None
    if nsys_enabled(plan):
        if output_dir is None:
            raise BenchmarkRunFailed(
                "Nsight capture requires a benchmark output directory"
            )
        nsys_session = NsysSession(plan, Path(output_dir))
        effective_tags.update(
            {
                "profiling_backend": "nsys",
                "profiling_diagnostic": "true",
                "nsys_duration_seconds": str(plan.execution.profiling.duration_seconds),
            }
        )
    if plan.metrics.epp_pprof is not None:
        if output_dir is None:
            raise BenchmarkRunFailed(
                "EPP pprof capture requires a benchmark output directory"
            )
        pprof_session = EppPprofSession(plan, Path(output_dir), plan.metrics.epp_pprof)
        effective_tags.update(
            {
                "epp_pprof": "true",
                "epp_pprof_start_delay_seconds": str(
                    plan.metrics.epp_pprof.start_delay_seconds
                ),
                "epp_pprof_cpu_duration_seconds": str(
                    plan.metrics.epp_pprof.cpu_duration_seconds
                ),
            }
        )

    def start_captures() -> None:
        if py_spy_session is not None:
            py_spy_session.start()
        if diagnostics_session is not None:
            diagnostics_session.start()
        if pprof_session is not None:
            pprof_session.start()

    def finish_captures(ended_at: str) -> list[str]:
        errors: list[str] = []
        if py_spy_session is not None:
            try:
                py_spy_session.finish(ended_at)
            except CommandError as exc:
                errors.append(str(exc))
        if nsys_session is not None:
            try:
                nsys_session.finish(ended_at)
            except CommandError as exc:
                errors.append(str(exc))
        if diagnostics_session is not None:
            try:
                diagnostics_session.finish()
            except CommandError as exc:
                errors.append(str(exc))
        if pprof_session is not None:
            try:
                pprof_session.finish(ended_at)
            except EppPprofCaptureError as exc:
                errors.append(str(exc))
        return errors

    try:
        if execution_name:
            os.environ["EXECUTION_NAME"] = execution_name
        if nsys_session is not None:
            nsys_session.prepare()
        if py_spy_session is not None:
            py_spy_session.prepare()
        run_id, start_time, end_time = run_benchmark(
            plan=plan,
            target=target_url,
            output_dir=output_dir,
            mlflow_tracking_uri=mlflow_tracking_uri,
            enable_mlflow=enable_mlflow,
            extra_tags=effective_tags,
            mlflow_run_id=mlflow_run_id,
            **(
                {"on_load_generator_exit": py_spy_session.end}
                if py_spy_session is not None
                else {}
            ),
            **(
                {"on_measurement_start": nsys_session.start}
                if nsys_session is not None
                else {}
            ),
            on_load_generator_launch=(
                start_captures
                if pprof_session is not None
                or diagnostics_session is not None
                or py_spy_session is not None
                else None
            ),
        )
    except BenchmarkRunFailed as exc:
        for error in finish_captures(exc.end_time):
            detail(f"Capture also failed while preserving benchmark failure: {error}")
        raise
    except BaseException:
        # Local interruption must stop the log followers as well as profiling.
        for error in finish_captures(""):
            detail(f"Capture stopped after benchmark interruption: {error}")
        raise
    finally:
        if execution_name:
            if previous_execution_name is None:
                os.environ.pop("EXECUTION_NAME", None)
            else:
                os.environ["EXECUTION_NAME"] = previous_execution_name

    capture_errors = finish_captures(end_time)
    if capture_errors:
        raise BenchmarkRunFailed(
            "Benchmark capture requirement failed: " + "; ".join(capture_errors),
            run_id=run_id,
            start_time=start_time,
            end_time=end_time,
        )

    if cache_before is not None:
        try:
            verify_lmcache_readback(plan, cache_kubectl, cache_before, output_dir)
        except CommandError as exc:
            raise BenchmarkRunFailed(
                str(exc), run_id=run_id, start_time=start_time, end_time=end_time
            ) from exc

    success(
        f"Benchmark finished. Start: {start_time}, end: {end_time}, "
        f"MLflow run: {run_id or 'not created'}"
    )
    return BenchmarkOutcome(run_id=run_id, start_time=start_time, end_time=end_time)


def generate_plan_report(
    *,
    plan: ResolvedRunPlan | None,
    json_path: Path | None,
    model_name: str | None,
    accelerator: str | None,
    version: str | None,
    tp: int | None,
    runtime_args: str | None,
    replicas: int | None,
    output_dir: Path | None,
    output_file: Path | None,
    mlflow_run_ids: list[str] | None,
    local_runs_dirs: list[Path] | None,
    mlflow_tracking_uri: str | None,
    forge_workload: str | None,
    versions: list[str] | None,
    version_overrides: dict[str, str],
    additional_csv_files: list[str] | tuple[str, ...] | None,
    notes: list[str] | tuple[str, ...] | None,
    repeat_section_legends: bool = False,
    include_total_throughput: bool = False,
    baseline_version: str | None = None,
    metrics_yaml_path: Path | None = None,
    force: bool = False,
) -> Path:
    model = model_name or (plan.model.name if plan is not None else None)
    resolved_version = version or (
        benchmark_version_from_plan(plan) if plan is not None else None
    )
    tp_size = (
        tp
        if tp is not None
        else (plan.deployment.runtime.tensor_parallelism if plan is not None else 1)
    )
    resolved_runtime_args = runtime_args or (
        " ".join(plan.deployment.runtime.vllm_args) if plan is not None else ""
    )
    resolved_replicas = (
        replicas
        if replicas is not None
        else (plan.deployment.runtime.replicas if plan is not None else 1)
    )

    return generate_report(
        plan=plan,
        json_path=json_path,
        model=model,
        accelerator=accelerator,
        version=resolved_version,
        tp_size=tp_size,
        runtime_args=resolved_runtime_args,
        output_dir=output_dir,
        output_file=output_file,
        replicas=resolved_replicas,
        mlflow_run_ids=mlflow_run_ids,
        local_runs_dirs=local_runs_dirs,
        mlflow_tracking_uri=mlflow_tracking_uri,
        forge_workload=forge_workload,
        versions=versions,
        version_overrides=version_overrides,
        additional_csv_files=additional_csv_files,
        notes=list(notes or []),
        repeat_section_legends=repeat_section_legends,
        include_total_throughput=include_total_throughput,
        baseline_version=baseline_version,
        metrics_yaml_path=metrics_yaml_path,
        force=force,
    )


def generate_artifacts_run_report(
    *,
    artifacts_dir: Path,
    output_dir: Path | None,
    output_file: Path | None,
    columns: int = 3,
    metrics_yaml_path: Path | None = None,
) -> Path:
    return generate_run_report(
        artifacts_dir=artifacts_dir,
        output_dir=output_dir,
        output_file=output_file,
        columns=columns,
        metrics_yaml_path=metrics_yaml_path,
    )
