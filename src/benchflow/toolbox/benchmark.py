from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ..benchmark import BenchmarkRunFailed, run_benchmark
from ..captures import Captures, Phase, enabled_captures
from ..contracts import BenchmarkOutcome, ResolvedRunPlan
from ..ui import detail, step
from .run_bundle import now, record_step


def _requires_target_capture(plan: ResolvedRunPlan) -> bool:
    guidellm = plan.benchmark.guidellm
    return bool(enabled_captures(plan) or (guidellm and guidellm.replay))


def requires_configuration(plan: ResolvedRunPlan, endpoint: str | None) -> bool:
    from ..kube.executors import endpoint_is_internal

    return (
        _requires_target_capture(plan)
        or endpoint_is_internal(plan, endpoint)
        or (not endpoint and plan.deployment.target.discovery != "static")
    )


def _execute_local(
    plan: ResolvedRunPlan,
    *,
    target_url: str,
    output_dir: Path,
    measurement_started: Callable[[str], None],
    tags: dict[str, str],
) -> BenchmarkOutcome:
    started = now()
    output_dir.mkdir(parents=True, exist_ok=True)
    step(f"Running {plan.benchmark.tool} benchmark against {target_url}")
    captures = Captures(plan, output_dir)
    tags.update(captures.tags)

    def start_measurement() -> None:
        nonlocal started
        started = now()
        measurement_started(started)
        captures.start(Phase.MEASUREMENT)

    try:
        captures.prepare()
        run_benchmark(
            plan=plan,
            target=target_url,
            output_dir=output_dir,
            on_measurement_start=start_measurement,
            on_load_generator_launch=lambda: captures.start(Phase.LOAD_LAUNCH),
        )
    except BaseException as exc:
        # Preserve the primary load-generator or interruption error and stop
        # every capture while the measurement end is still known.
        end = getattr(exc, "end_time", "") or now()
        for error in captures.finish(end, succeeded=False):
            detail(
                f"Capture also failed while preserving the benchmark failure: {error}"
            )
        if isinstance(exc, Exception):
            raise BenchmarkRunFailed(
                str(exc), start_time=started, end_time=end
            ) from exc
        raise
    end_time = now()
    capture_errors = captures.finish(end_time, succeeded=True)
    if capture_errors:
        raise BenchmarkRunFailed(
            "Benchmark capture requirement failed: " + "; ".join(capture_errors),
            start_time=started,
            end_time=end_time,
        )

    return BenchmarkOutcome(start_time=started, end_time=end_time)


def run_plan_benchmark(
    plan: ResolvedRunPlan,
    *,
    bundle: Path,
    target_url: str = "",
    execution_name: str = "",
) -> BenchmarkOutcome:
    from ..benchmarks.parameters import benchmark_parameters, benchmark_tags
    from ..bundle import load_bundle
    from ..kube.executors import select_executor
    from ..remote_jobs import remote_run_plan_json
    from .platform import resolve_target_url

    root = Path(bundle).resolve()
    started = now()
    endpoint = target_url or plan.deployment.target.base_url
    params = {}
    tags = (
        {"execution_name": execution_name, "mlflow.runName": execution_name}
        if execution_name
        else {}
    )
    window = {"start": started}
    record_step(plan, root, "benchmark", "running", outcome="running", window=window)
    try:
        executor = select_executor(
            plan,
            network=True,
            endpoint=target_url or None,
            target_api=_requires_target_capture(plan),
        )

        # Discovery needs the target API. Only resolve it inside the selected worker.
        def local(scoped):
            nonlocal endpoint, params
            endpoint, _ = resolve_target_url(scoped, target_url=target_url)
            params = benchmark_parameters(scoped, endpoint)
            return _execute_local(
                scoped,
                tags=tags,
                target_url=endpoint,
                output_dir=root / "benchmark",
                measurement_started=lambda measured: record_step(
                    plan,
                    root,
                    "benchmark",
                    "running",
                    outcome="running",
                    window={"start": measured},
                    params=params,
                    tags=tags,
                ),
            )

        result = executor.run_bundle(
            plan,
            job_kind="benchmark",
            bundle=root,
            local=local,
            evidence=("benchmark", "bundle.json"),
            args=lambda remote: [
                "benchmark",
                "run",
                "--run-plan-json",
                remote_run_plan_json(plan),
                "--bundle",
                str(remote),
                *(["--target-url", target_url] if target_url else []),
                *(["--execution-name", execution_name] if execution_name else []),
            ],
        )
        if result is not None:
            window = {"start": result.start_time, "end": result.end_time}
        else:
            remote = load_bundle(root)
            if remote.steps.get("benchmark") != "succeeded":
                raise BenchmarkRunFailed(
                    "Target Job finished without a successful benchmark result"
                )
            window, params = remote.measurement_window, remote.params
            tags.update(remote.tags)
    except BaseException as exc:
        remote = load_bundle(root)
        if remote.steps.get("benchmark") in {"failed", "cancelled"}:
            window.update(remote.measurement_window)
            params.update(remote.params)
            tags.update(remote.tags)
        window["end"] = window.get("end") or getattr(exc, "end_time", "") or now()
        window["start"] = getattr(exc, "start_time", "") or window["start"]
        status = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
        message = (
            remote.error_summary if remote.steps.get("benchmark") == "failed" else None
        )
        record_step(
            plan,
            root,
            "benchmark",
            status,
            outcome=status,
            error=message or str(exc),
            window=window,
            params=params,
            tags={**tags, **benchmark_tags(plan, root)},
        )
        if isinstance(exc, Exception):
            raise BenchmarkRunFailed(
                message or str(exc), start_time=window["start"], end_time=window["end"]
            ) from exc
        raise
    record_step(
        plan,
        root,
        "benchmark",
        "succeeded",
        outcome="succeeded",
        window=window,
        params=params,
        tags={**tags, **benchmark_tags(plan, root)},
        error="",
    )
    return BenchmarkOutcome(start_time=window["start"], end_time=window["end"])
