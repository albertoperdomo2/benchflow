from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ..benchmark import BenchmarkRunFailed, run_benchmark
from ..captures import Captures, Phase, enabled_captures
from ..contracts import BenchmarkOutcome, ResolvedRunPlan, ValidationError
from ..contracts.benchmark import BenchmarkSource, EndpointBenchmark
from ..contracts.endpoint import (
    TARGET_SOURCE_TAG,
    endpoint_base_url,
    plan_targets_external,
    same_endpoint,
)
from ..ui import detail, step
from .run_bundle import now, record_step, start_benchmark


def _requires_target_capture(plan: ResolvedRunPlan) -> bool:
    guidellm = plan.benchmark.guidellm
    return bool(enabled_captures(plan) or (guidellm and guidellm.replay))


def _verify_capture_endpoint(plan: ResolvedRunPlan, endpoint: str | None) -> bool:
    if endpoint:
        endpoint_base_url(endpoint)
    if plan.benchmark.guidellm.replay or not enabled_captures(plan):
        return False
    target = plan.deployment.target
    if plan_targets_external(plan) or (
        endpoint
        and target.discovery == "static"
        and not same_endpoint(target.base_url, endpoint)
    ):
        raise ValidationError(
            "Serving diagnostics, profiling and cache readback require a benchmark on the owned deployment's endpoint. "
            "Use its deployment reference without --target-url to discover it."
        )
    return bool(endpoint)


def requires_configuration(plan: ResolvedRunPlan, endpoint: str | None) -> bool:
    from ..kube.executors import endpoint_is_internal

    _verify_capture_endpoint(plan, endpoint)
    return (
        _requires_target_capture(plan)
        or (plan.replay is not None and plan.deployment.target.discovery != "static")
        or endpoint_is_internal(plan, endpoint)
        or (not endpoint and plan.deployment.target.discovery != "static")
    )


def _execute_local(
    plan: BenchmarkSource,
    *,
    target_url: str,
    output_dir: Path,
    measurement_started: Callable[[str], None],
    tags: dict[str, str],
) -> BenchmarkOutcome:
    started = now()
    output_dir.mkdir(parents=True, exist_ok=True)
    step(f"Running {plan.benchmark.tool} benchmark against {target_url}")
    captures = Captures(
        None if isinstance(plan, EndpointBenchmark) else plan, output_dir
    )
    tags.update(captures.tags)

    def start_measurement() -> None:
        nonlocal started
        started = now()
        measurement_started(started)
        captures.start(Phase.MEASUREMENT)

    try:
        captures.prepare()
        native_process = captures.native_process_window()
        run_benchmark(
            plan=plan,
            target=target_url,
            output_dir=output_dir,
            on_measurement_start=start_measurement,
            on_load_generator_launch=lambda: captures.start(Phase.LOAD_LAUNCH),
            **({"native_process": native_process} if native_process else {}),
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
    plan: BenchmarkSource,
    *,
    bundle: Path,
    target_url: str = "",
    execution_name: str = "",
) -> BenchmarkOutcome:
    from ..benchmarks.parameters import benchmark_parameters, benchmark_tags
    from ..bundle import load_bundle

    tags = (
        {"execution_name": execution_name, "mlflow.runName": execution_name}
        if execution_name
        else {}
    )
    sealed = isinstance(plan, ResolvedRunPlan) and plan.replay is not None
    claim = ""
    if sealed:
        from ..replay.runner import child_claim

        target = plan.deployment.target
        if (
            target.discovery == "static"
            and target_url
            and not same_endpoint(target_url, target.base_url)
        ):
            raise ValidationError(
                "The target URL differs from the static endpoint recorded in this sealed RunPlan"
            )
        claim = child_claim(plan)
    verify_capture = isinstance(plan, ResolvedRunPlan) and _verify_capture_endpoint(
        plan, target_url
    )
    if isinstance(plan, ResolvedRunPlan) and plan.benchmark.guidellm.replay:
        from ..plans import validate_replay_target

        validate_replay_target(plan)
    elif (
        isinstance(plan, ResolvedRunPlan)
        and not sealed
        and target_url
        and not verify_capture
        and not plan_targets_external(plan)
    ):
        target = plan.deployment.target
        if target.discovery != "static" or not same_endpoint(
            target_url, target.base_url
        ):
            # An override can direct the load generator to a different server.
            # The sealed release describes hardware only for its own endpoint.
            tags[TARGET_SOURCE_TAG] = "external"
    if (
        isinstance(plan, EndpointBenchmark)
        and target_url
        and endpoint_base_url(target_url) != plan.endpoint
    ):
        raise ValidationError(
            "The target URL differs from the saved endpoint benchmark input"
        )
    root = Path(bundle).resolve()
    started = now()
    params = {}
    image_attempt = False
    window = {"start": started}
    if claim:
        from ..replay.runner import acknowledge_claim

        acknowledge_claim(plan, root, claim, target_url)
    else:
        start_benchmark(plan, root, started, tags=tags, target_url=target_url)
    try:
        # Discovery needs the target API. Only resolve it inside the selected worker.
        def local(scoped):
            nonlocal params, image_attempt
            if isinstance(scoped, EndpointBenchmark):
                endpoint = scoped.endpoint
            else:
                from .platform import resolve_target_url

                if claim:
                    # The laptop resolved the bound target before handing off
                    # the claimed attempt. The container has no kubeconfig.
                    endpoint = target_url
                elif sealed:
                    endpoint, _ = resolve_target_url(scoped)
                    if target_url and not same_endpoint(target_url, endpoint):
                        raise ValidationError(
                            "The target URL differs from the serving endpoint resolved for this sealed RunPlan"
                        )
                elif scoped.benchmark.guidellm.replay or verify_capture:
                    endpoint, _ = resolve_target_url(scoped)
                    if target_url and not same_endpoint(target_url, endpoint):
                        tags[TARGET_SOURCE_TAG] = "external"
                        raise ValidationError(
                            "Fixed-GPU replay must measure the verified serving release's endpoint"
                            if scoped.benchmark.guidellm.replay
                            else "Serving captures require the discovered deployment endpoint. "
                            "Use its deployment reference without --target-url."
                        )
                else:
                    endpoint, _ = resolve_target_url(scoped, target_url=target_url)
            params = benchmark_parameters(scoped, endpoint)
            if sealed:
                from ..replay.runner import in_recorded_image, run_in_image

                if not in_recorded_image(plan):
                    image_attempt = True
                    child = run_in_image(
                        plan,
                        bundle=root,
                        endpoint=endpoint,
                        claim=started,
                        execution_name=execution_name,
                    )
                    params.update(child.params)
                    tags.update(child.tags)
                    return BenchmarkOutcome(
                        child.measurement_window["start"],
                        child.measurement_window["end"],
                    )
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

        if isinstance(plan, EndpointBenchmark):
            result = local(plan)
        else:
            from ..kube.executors import select_executor
            from ..remote_jobs import remote_run_plan_json

            executor = select_executor(
                plan,
                require_replay_cache=True,
                network=True,
                endpoint=(None if sealed and not claim else target_url or None),
                target_api=_requires_target_capture(plan),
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
        if image_attempt and remote.steps.get("benchmark") in {"failed", "cancelled"}:
            # The worker already committed the terminal outcome to this same
            # bundle. Preserve its cancellation, timestamps and evidence.
            if isinstance(exc, Exception):
                raise BenchmarkRunFailed(
                    remote.error_summary or str(exc),
                    start_time=remote.measurement_window.get("start", started),
                    end_time=remote.measurement_window.get("end", now()),
                ) from exc
            raise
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
        if status == "failed" and plan.benchmark.tool == "guidellm":
            params.setdefault("error", message or str(exc))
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
    if image_attempt:
        return BenchmarkOutcome(start_time=window["start"], end_time=window["end"])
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
