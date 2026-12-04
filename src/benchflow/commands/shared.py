from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Callable

import click
import yaml

from ..cluster import discover_repo_root, load_target_kubeconfig_host_aliases
from ..orchestration import load_run_plan_from_sources
from ..loaders import (
    ProfileCatalog,
    list_profile_entries,
    load_experiment,
    load_yaml_file,
)
from ..matrix import require_single_experiment_plan, resolve_experiment_matrix
from ..models import (
    ClusterTargetSpec,
    ExecutionSpec,
    Experiment,
    ExperimentSpec,
    ExperimentTargetSpec,
    Metadata,
    MlflowSpec,
    ModelSpec,
    OverrideBenchmarkSpec,
    OverrideImagesSpec,
    OverrideLlmdSpec,
    OverrideRhoaiSpec,
    OverrideRuntimeSpec,
    OverrideScaleSpec,
    OverrideSpec,
    ProfilingSpec,
    RuntimeResourcesSpec,
    StageSpec,
    ValidationError,
    normalize_model_names,
    sanitize_name,
)
from ..plans import resolve_run_plan


def dump_yaml(data) -> str:
    return yaml.safe_dump(data, sort_keys=False, width=1_000_000)


def dump(data, output_format: str) -> str:
    if output_format == "json":
        return json.dumps(data, indent=2, sort_keys=True)
    return dump_yaml(data)


def invoke_handler(
    handler: Callable[[argparse.Namespace], int], **kwargs: object
) -> int:
    return handler(argparse.Namespace(**kwargs))


def repo_root_from(args: argparse.Namespace) -> Path:
    if getattr(args, "repo_root", None):
        return Path(args.repo_root).resolve()
    return discover_repo_root(Path.cwd())


def profiles_dir_from(args: argparse.Namespace) -> Path:
    if getattr(args, "profiles_dir", None):
        return Path(args.profiles_dir).resolve()
    return repo_root_from(args) / "profiles"


def parse_mapping(
    values: list[str] | tuple[str, ...] | None, option_name: str
) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for value in values or []:
        if "=" not in value:
            raise ValidationError(
                f"{option_name} entries must be KEY=VALUE, got: {value!r}"
            )
        key, mapped_value = value.split("=", 1)
        key = key.strip()
        if not key:
            raise ValidationError(f"{option_name} entries must include a non-empty key")
        parsed[key] = mapped_value
    return parsed


def parse_version_overrides(
    values: list[str] | tuple[str, ...] | None,
) -> dict[str, str]:
    return parse_mapping(values, "--version-override")


def parse_axis_strings(
    values: tuple[str, ...] | list[str] | None, option_name: str
) -> str | list[str] | None:
    cleaned = [str(value).strip() for value in (values or []) if str(value).strip()]
    if not cleaned:
        return None
    if len(cleaned) == 1:
        return cleaned[0]
    return cleaned


def _first_model_name(value: str | list[str]) -> str:
    return normalize_model_names(value, "spec.model.name")[0]


def parse_axis_ints(
    values: tuple[int, ...] | list[int] | None, option_name: str
) -> int | list[int] | None:
    if not values:
        return None
    parsed = [int(value) for value in values]
    if len(parsed) == 1:
        return parsed[0]
    return parsed


def experiment_from_args(args: argparse.Namespace) -> Experiment:
    base_experiment: Experiment | None = None
    if getattr(args, "experiment", None):
        base_experiment = load_experiment(Path(args.experiment).resolve())

    if base_experiment is None:
        metadata = Metadata(name="", labels={})
        stages = StageSpec()
        mlflow = MlflowSpec()
        spec = ExperimentSpec(
            model=ModelSpec(name=""),
            deployment_profile=[],
            benchmark_profile=[],
            metrics_profile=["detailed"],
            namespace="benchflow",
            service_account="benchflow-runner",
            ttl_seconds_after_finished=3600,
            stages=stages,
            mlflow=mlflow,
            execution=ExecutionSpec(),
            target=ExperimentTargetSpec(),
            target_cluster=ClusterTargetSpec(),
            overrides=OverrideSpec(),
            model_overrides={},
        )
        base_experiment = Experiment(
            api_version="benchflow.io/v1alpha1",
            kind="Experiment",
            metadata=metadata,
            spec=spec,
        )

    labels = dict(base_experiment.metadata.labels)
    labels.update(parse_mapping(getattr(args, "label", None), "--label"))

    mlflow_tags = dict(base_experiment.spec.mlflow.tags)
    mlflow_tags.update(parse_mapping(getattr(args, "mlflow_tag", None), "--mlflow-tag"))

    cli_model = parse_axis_strings(getattr(args, "model", None), "--model")
    model_name = cli_model if cli_model is not None else base_experiment.spec.model.name
    if not model_name:
        raise ValidationError(
            "missing required input: provide an experiment file or --model"
        )

    deployment_profile = (
        [getattr(args, "deployment_profile", None)]
        if getattr(args, "deployment_profile", None)
        else list(base_experiment.spec.deployment_profile)
    )
    if not deployment_profile:
        raise ValidationError(
            "missing required input: provide an experiment file or --deployment-profile"
        )

    benchmark_profile = (
        [getattr(args, "benchmark_profile", None)]
        if getattr(args, "benchmark_profile", None)
        else list(base_experiment.spec.benchmark_profile)
    )
    if not benchmark_profile:
        raise ValidationError(
            "missing required input: provide an experiment file or --benchmark-profile"
        )

    metrics_profile = (
        [getattr(args, "metrics_profile", None)]
        if getattr(args, "metrics_profile", None)
        else list(base_experiment.spec.metrics_profile)
    )

    name = (
        getattr(args, "name", None)
        or base_experiment.metadata.name
        or sanitize_name(_first_model_name(model_name))
    )

    stages = StageSpec(
        download=base_experiment.spec.stages.download,
        deploy=base_experiment.spec.stages.deploy,
        benchmark=base_experiment.spec.stages.benchmark,
        collect=base_experiment.spec.stages.collect,
        cleanup=base_experiment.spec.stages.cleanup,
    )
    for stage_name in ("download", "deploy", "benchmark", "collect", "cleanup"):
        override = getattr(args, f"stage_{stage_name}", None)
        if override is not None:
            setattr(stages, stage_name, override)

    runtime_image = parse_axis_strings(
        getattr(args, "runtime_image", None), "--runtime-image"
    )
    scheduler_image = parse_axis_strings(
        getattr(args, "scheduler_image", None), "--scheduler-image"
    )
    replicas = parse_axis_ints(getattr(args, "replicas", None), "--replicas")
    tensor_parallelism = parse_axis_ints(getattr(args, "tp", None), "--tp")
    concurrency = parse_axis_ints(getattr(args, "concurrency", None), "--concurrency")
    if isinstance(concurrency, list) and len(concurrency) != len(set(concurrency)):
        raise ValidationError("--concurrency must not contain duplicate values")
    llmd_repo_ref = parse_axis_strings(
        getattr(args, "llmd_repo_ref", None), "--llmd-repo-ref"
    )
    cli_env = parse_mapping(getattr(args, "env", None), "--env")
    runtime_resources = base_experiment.spec.overrides.runtime.resources
    runtime_cpu_request = getattr(args, "runtime_cpu_request", None)
    runtime_cpu_limit = getattr(args, "runtime_cpu_limit", None)
    if runtime_cpu_request is not None or runtime_cpu_limit is not None:
        runtime_resources = RuntimeResourcesSpec(
            requests=(
                dict(runtime_resources.requests)
                if runtime_resources is not None
                else {}
            ),
            limits=(
                dict(runtime_resources.limits) if runtime_resources is not None else {}
            ),
            remove_requests=(
                list(runtime_resources.remove_requests)
                if runtime_resources is not None
                else []
            ),
            remove_limits=(
                list(runtime_resources.remove_limits)
                if runtime_resources is not None
                else []
            ),
        )
        if runtime_cpu_request is not None:
            cpu_request = str(runtime_cpu_request).strip()
            if not cpu_request:
                raise ValidationError("--runtime-cpu-request must not be empty")
            runtime_resources.requests["cpu"] = cpu_request
        if runtime_cpu_limit is not None:
            cpu_limit = str(runtime_cpu_limit).strip()
            if not cpu_limit:
                raise ValidationError("--runtime-cpu-limit must not be empty")
            runtime_resources.limits["cpu"] = cpu_limit
    target_kubeconfig = getattr(args, "target_kubeconfig", None)
    if target_kubeconfig:
        target_kubeconfig = str(Path(target_kubeconfig).resolve())
    target_kubeconfig_secret = getattr(args, "target_kubeconfig_secret", None)
    cluster_name = getattr(args, "cluster_name", None)
    if cluster_name:
        if target_kubeconfig is not None or target_kubeconfig_secret is not None:
            raise ValidationError(
                "--cluster-name cannot be combined with --target-kubeconfig or --target-kubeconfig-secret"
            )
        target_kubeconfig_secret = str(cluster_name).strip()
        if not target_kubeconfig_secret:
            raise ValidationError("cluster name must not be empty")

    namespace = getattr(args, "namespace", None) or base_experiment.spec.namespace
    resolved_target_kubeconfig = (
        target_kubeconfig
        if target_kubeconfig is not None
        else base_experiment.spec.target_cluster.kubeconfig
    )
    resolved_target_kubeconfig_secret = (
        str(target_kubeconfig_secret)
        if target_kubeconfig_secret is not None
        else base_experiment.spec.target_cluster.kubeconfig_secret
    )
    target_url = getattr(args, "target_url", None)
    target_path = getattr(args, "target_path", None)
    target_endpoint_scope = getattr(args, "target_endpoint_scope", None)
    if target_endpoint_scope is not None and target_endpoint_scope not in {
        "external",
        "internal",
    }:
        raise ValidationError("--target-endpoint-scope must be external or internal")
    resolved_target = ExperimentTargetSpec(
        base_url=(
            str(target_url).strip()
            if target_url is not None
            else base_experiment.spec.target.base_url
        ),
        path=(
            str(target_path).strip() or "/v1/models"
            if target_path is not None
            else base_experiment.spec.target.path
        ),
        metrics_release_name=(
            str(getattr(args, "target_metrics_release_name", "") or "").strip()
            if getattr(args, "target_metrics_release_name", None) is not None
            else base_experiment.spec.target.metrics_release_name
        ),
        endpoint_scope=(
            str(target_endpoint_scope).strip()
            if target_endpoint_scope is not None
            else base_experiment.spec.target.endpoint_scope
        ),
    )
    target_host_aliases = dict(base_experiment.spec.target_cluster.host_aliases)
    if resolved_target_kubeconfig_secret:
        target_host_aliases = load_target_kubeconfig_host_aliases(
            namespace, resolved_target_kubeconfig_secret
        )

    overrides = OverrideSpec(
        images=OverrideImagesSpec(
            runtime=(
                runtime_image
                if runtime_image is not None
                else base_experiment.spec.overrides.images.runtime
            ),
            scheduler=(
                scheduler_image
                if scheduler_image is not None
                else base_experiment.spec.overrides.images.scheduler
            ),
        ),
        scale=OverrideScaleSpec(
            replicas=(
                replicas
                if replicas is not None
                else base_experiment.spec.overrides.scale.replicas
            ),
            tensor_parallelism=(
                tensor_parallelism
                if tensor_parallelism is not None
                else base_experiment.spec.overrides.scale.tensor_parallelism
            ),
        ),
        runtime=OverrideRuntimeSpec(
            env={
                **base_experiment.spec.overrides.runtime.env,
                **cli_env,
            },
            vllm_args=(
                list(base_experiment.spec.overrides.runtime.vllm_args)
                if base_experiment.spec.overrides.runtime.vllm_args is not None
                else None
            ),
            vllm_extra_args=list(
                base_experiment.spec.overrides.runtime.vllm_extra_args
            ),
            host_paths=(
                deepcopy(base_experiment.spec.overrides.runtime.host_paths)
                if base_experiment.spec.overrides.runtime.host_paths is not None
                else None
            ),
            service_account_name=(
                base_experiment.spec.overrides.runtime.service_account_name
            ),
            node_selector=(
                dict(base_experiment.spec.overrides.runtime.node_selector)
                if base_experiment.spec.overrides.runtime.node_selector is not None
                else None
            ),
            affinity=(
                dict(base_experiment.spec.overrides.runtime.affinity)
                if base_experiment.spec.overrides.runtime.affinity is not None
                else None
            ),
            placement=(
                base_experiment.spec.overrides.runtime.placement
                if base_experiment.spec.overrides.runtime.placement is not None
                else None
            ),
            tolerations=(
                list(base_experiment.spec.overrides.runtime.tolerations)
                if base_experiment.spec.overrides.runtime.tolerations is not None
                else None
            ),
            resources=runtime_resources,
        ),
        benchmark=OverrideBenchmarkSpec(
            rates=(
                list(base_experiment.spec.overrides.benchmark.rates)
                if base_experiment.spec.overrides.benchmark.rates is not None
                else None
            ),
            concurrency=(
                concurrency
                if concurrency is not None
                else base_experiment.spec.overrides.benchmark.concurrency
            ),
            max_seconds=base_experiment.spec.overrides.benchmark.max_seconds,
            max_requests=base_experiment.spec.overrides.benchmark.max_requests,
            request_type=base_experiment.spec.overrides.benchmark.request_type,
            env=(
                dict(base_experiment.spec.overrides.benchmark.env)
                if base_experiment.spec.overrides.benchmark.env is not None
                else None
            ),
        ),
        llm_d=OverrideLlmdSpec(
            repo_ref=(
                llmd_repo_ref
                if llmd_repo_ref is not None
                else base_experiment.spec.overrides.llm_d.repo_ref
            )
        ),
        rhoai=OverrideRhoaiSpec(
            enable_auth=(
                getattr(args, "rhoai_auth", None)
                if getattr(args, "rhoai_auth", None) is not None
                else base_experiment.spec.overrides.rhoai.enable_auth
            )
        ),
    )

    return Experiment(
        api_version=base_experiment.api_version,
        kind="Experiment",
        metadata=Metadata(name=name, labels=labels),
        spec=ExperimentSpec(
            model=ModelSpec(name=model_name),
            deployment_profile=deployment_profile,
            benchmark_profile=benchmark_profile,
            metrics_profile=metrics_profile,
            namespace=namespace,
            service_account=getattr(args, "service_account", None)
            or base_experiment.spec.service_account,
            ttl_seconds_after_finished=(
                args.ttl_seconds_after_finished
                if getattr(args, "ttl_seconds_after_finished", None) is not None
                else base_experiment.spec.ttl_seconds_after_finished
            ),
            stages=stages,
            mlflow=MlflowSpec(
                experiment=getattr(args, "mlflow_experiment", None)
                or base_experiment.spec.mlflow.experiment,
                version=base_experiment.spec.mlflow.version,
                tags=mlflow_tags,
            ),
            execution=ExecutionSpec(
                mode=base_experiment.spec.execution.mode,
                timeout=(
                    str(getattr(args, "timeout", None))
                    if getattr(args, "timeout", None) is not None
                    else base_experiment.spec.execution.timeout
                ),
                priority=(
                    int(getattr(args, "priority"))
                    if getattr(args, "priority", None) is not None
                    else base_experiment.spec.execution.priority
                ),
                verify_completions=(
                    bool(getattr(args, "verify_completions"))
                    if getattr(args, "verify_completions", None) is not None
                    else base_experiment.spec.execution.verify_completions
                ),
                profiling=ProfilingSpec(
                    enabled=base_experiment.spec.execution.profiling.enabled,
                    call_ranges=base_experiment.spec.execution.profiling.call_ranges,
                    idle_seconds=base_experiment.spec.execution.profiling.idle_seconds,
                    backend=base_experiment.spec.execution.profiling.backend,
                    duration_seconds=base_experiment.spec.execution.profiling.duration_seconds,
                ),
            ),
            target=resolved_target,
            target_cluster=ClusterTargetSpec(
                kubeconfig=resolved_target_kubeconfig,
                kubeconfig_secret=resolved_target_kubeconfig_secret,
                host_aliases=target_host_aliases,
            ),
            overrides=overrides,
            model_overrides=dict(base_experiment.spec.model_overrides),
        ),
    )


def load_plan(args: argparse.Namespace):
    experiment = require_single_experiment_plan(experiment_from_args(args))
    catalog = ProfileCatalog.load(profiles_dir_from(args))
    return resolve_run_plan(experiment, catalog)


def load_plans(args: argparse.Namespace):
    experiment = experiment_from_args(args)
    catalog = ProfileCatalog.load(profiles_dir_from(args))
    return resolve_experiment_matrix(experiment, catalog)


def load_runtime_plan(args: argparse.Namespace):
    run_plan_file = getattr(args, "run_plan_file", None)
    run_plan_json = getattr(args, "run_plan_json", None)
    if run_plan_file or run_plan_json:
        return load_run_plan_from_sources(
            run_plan_file=run_plan_file, run_plan_json=run_plan_json
        )
    return load_plan(args)


def apply_click_options(
    decorators: list[Callable[[Callable[..., object]], Callable[..., object]]],
) -> Callable[[Callable[..., object]], Callable[..., object]]:
    def _decorate(func: Callable[..., object]) -> Callable[..., object]:
        for decorator in reversed(decorators):
            func = decorator(func)
        return func

    return _decorate


def profile_source_options(func: Callable[..., object]) -> Callable[..., object]:
    return apply_click_options(
        [
            click.option(
                "--repo-root",
                type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
                help="BenchFlow repository root. Defaults to the current checkout.",
            ),
            click.option(
                "--profiles-dir",
                type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
                help="Profiles directory. Defaults to <repo-root>/profiles.",
            ),
        ]
    )(func)


def experiment_input_options(func: Callable[..., object]) -> Callable[..., object]:
    decorators: list[Callable[[Callable[..., object]], Callable[..., object]]] = [
        click.argument(
            "experiment",
            required=False,
            type=click.Path(dir_okay=False, path_type=Path),
        ),
        click.option(
            "--repo-root",
            type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
            help="BenchFlow repository root. Defaults to the current checkout.",
        ),
        click.option(
            "--profiles-dir",
            type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
            help="Profiles directory. Defaults to <repo-root>/profiles.",
        ),
        click.option("--namespace", help="Target namespace for the run."),
        click.option("--name", help="Experiment name override."),
        click.option(
            "--label",
            multiple=True,
            metavar="KEY=VALUE",
            help="Experiment label override. Repeat to set multiple labels.",
        ),
        click.option(
            "--model",
            multiple=True,
            help="Model identifier. Repeat to build a matrix axis.",
        ),
        click.option(
            "--deployment-profile",
            help="Deployment profile name.",
        ),
        click.option(
            "--benchmark-profile",
            help="Benchmark profile name.",
        ),
        click.option(
            "--metrics-profile",
            help="Metrics profile name.",
        ),
        click.option(
            "--service-account",
            help="Service account used by the execution.",
        ),
        click.option(
            "--target-kubeconfig",
            type=click.Path(dir_okay=False, path_type=Path),
            help="Path to a kubeconfig used for target-cluster operations.",
        ),
        click.option(
            "--target-kubeconfig-secret",
            help="Secret that contains a kubeconfig for in-cluster target-cluster operations.",
        ),
        click.option(
            "--target-url",
            help=(
                "Use an existing endpoint base URL instead of resolving a deployed "
                "target. For experiment submissions, BenchFlow automatically "
                "disables download, deploy, and cleanup for this path."
            ),
        ),
        click.option(
            "--target-path",
            help="Readiness path for an existing target URL. Defaults to /v1/models.",
        ),
        click.option(
            "--target-metrics-release-name",
            help=(
                "Workload release identity used for Prometheus metrics collection "
                "when benchmarking an already deployed endpoint. If set, "
                "BenchFlow automatically enables metrics collection for the "
                "existing-endpoint path."
            ),
        ),
        click.option(
            "--target-endpoint-scope",
            type=click.Choice(["external", "internal"]),
            help=(
                "Endpoint scope to use when resolving a deployed target. Defaults "
                "to external. For RHOAI, internal calls the workload Service and "
                "bypasses Gateway/EPP routing."
            ),
        ),
        click.option(
            "--cluster-name",
            help=(
                "Remote cluster name. BenchFlow resolves this to a management-cluster "
                "kubeconfig Secret with the same name."
            ),
        ),
        click.option(
            "--ttl-seconds-after-finished",
            type=int,
            help="TTL for finished executions.",
        ),
        click.option(
            "--timeout",
            help="Execution timeout for the main PipelineRun, for example 3h or 30m.",
        ),
        click.option(
            "--priority",
            type=click.IntRange(min=0, max=2_147_483_647),
            help=(
                "Kueue priority for this execution. Higher values run before lower "
                "priority work waiting in the same cluster queue."
            ),
        ),
        click.option(
            "--verify-completions/--no-verify-completions",
            default=None,
            help="Enable or disable the post-deploy completions sanity probe before benchmarking.",
        ),
        click.option(
            "--mlflow-experiment",
            help="MLflow experiment name override.",
        ),
        click.option(
            "--mlflow-tag",
            multiple=True,
            metavar="KEY=VALUE",
            help="MLflow tag override. Repeat to set multiple tags.",
        ),
        click.option(
            "--runtime-image",
            "runtime_image",
            multiple=True,
            help="Override the runtime image. Repeat to build a matrix axis.",
        ),
        click.option(
            "--scheduler-image",
            "scheduler_image",
            multiple=True,
            help="Override the scheduler image. Repeat to build a matrix axis.",
        ),
        click.option(
            "--replicas",
            type=int,
            multiple=True,
            help="Override the replica count. Repeat to build a matrix axis.",
        ),
        click.option(
            "--tp",
            type=int,
            multiple=True,
            help="Override tensor parallelism. Repeat to build a matrix axis.",
        ),
        click.option(
            "--concurrency",
            type=click.IntRange(min=1),
            multiple=True,
            help="Override AIPerf concurrency. Repeat to build a matrix axis.",
        ),
        click.option(
            "--env",
            multiple=True,
            metavar="KEY=VALUE",
            help="Runtime environment override. Repeat to set multiple variables.",
        ),
        click.option(
            "--runtime-cpu-request",
            help="Override runtime pod CPU request, for example 16 or 16000m.",
        ),
        click.option(
            "--runtime-cpu-limit",
            help="Override runtime pod CPU limit, for example 32 or 32000m.",
        ),
        click.option(
            "--llmd-repo-ref",
            multiple=True,
            help="Override the llm-d repository ref. Repeat to build a matrix axis.",
        ),
        click.option(
            "--rhoai-auth/--no-rhoai-auth",
            "rhoai_auth",
            default=None,
            show_default=False,
            help="Override RHOAI auth handling.",
        ),
    ]
    for stage_name in ("download", "deploy", "benchmark", "collect", "cleanup"):
        decorators.append(
            click.option(
                f"--{stage_name}/--no-{stage_name}",
                f"stage_{stage_name}",
                default=None,
                show_default=False,
                help=f"Enable or disable the {stage_name} stage.",
            )
        )
    return apply_click_options(decorators)(func)


def runtime_plan_source_options(func: Callable[..., object]) -> Callable[..., object]:
    return apply_click_options(
        [
            click.option(
                "--run-plan-file",
                type=click.Path(dir_okay=False, path_type=Path),
                help="Path to a pre-resolved RunPlan file.",
            ),
            click.option(
                "--run-plan-json",
                help="Inline RunPlan JSON payload.",
            ),
        ]
    )(experiment_input_options(func))


def run_plan_source_options(func: Callable[..., object]) -> Callable[..., object]:
    return apply_click_options(
        [
            click.option(
                "--run-plan-file",
                type=click.Path(dir_okay=False, path_type=Path),
                help="Path to a resolved RunPlan file.",
            ),
            click.option(
                "--run-plan-json",
                help="Inline RunPlan JSON payload.",
            ),
        ]
    )(func)


def format_profile_list(entries: list[dict[str, object]]) -> str:
    if not entries:
        return ""

    kind_width = max(len("KIND"), max(len(str(entry["kind"])) for entry in entries))
    name_width = max(len("NAME"), max(len(str(entry["name"])) for entry in entries))
    path_width = max(len("PATH"), max(len(str(entry["path"])) for entry in entries))

    lines = [
        f"{'KIND':<{kind_width}}  {'NAME':<{name_width}}  {'PATH':<{path_width}}  DETAILS",
    ]
    for entry in entries:
        details = ", ".join(f"{key}={value}" for key, value in entry["details"].items())
        lines.append(
            f"{entry['kind']:<{kind_width}}  {entry['name']:<{name_width}}  "
            f"{entry['path']:<{path_width}}  {details}"
        )
    return "\n".join(lines)


def format_experiment_list(entries: list[dict[str, object]]) -> str:
    if not entries:
        return ""

    tree_entries = _experiment_tree_entries(entries)
    status_width = max(
        len("STATUS"), max(len(str(entry["status"])) for entry in entries)
    )
    name_width = max(
        len("RUN"), max(len(display_name) for _, display_name in tree_entries)
    )
    experiment_width = max(
        len("EXPERIMENT"), max(len(str(entry["experiment"])) for entry in entries)
    )
    platform_width = max(
        len("PLATFORM"), max(len(str(entry["platform"])) for entry in entries)
    )
    mode_width = max(len("MODE"), max(len(str(entry["mode"])) for entry in entries))
    started_width = max(
        len("STARTED"), max(len(str(entry["start_time"])) for entry in entries)
    )

    lines = [
        f"{'STATUS':<{status_width}}  {'RUN':<{name_width}}  "
        f"{'EXPERIMENT':<{experiment_width}}  {'PLATFORM':<{platform_width}}  "
        f"{'MODE':<{mode_width}}  {'STARTED':<{started_width}}",
    ]
    for entry, display_name in tree_entries:
        lines.append(
            f"{entry['status']:<{status_width}}  {display_name:<{name_width}}  "
            f"{entry['experiment']:<{experiment_width}}  {entry['platform']:<{platform_width}}  "
            f"{entry['mode']:<{mode_width}}  "
            f"{entry['start_time']:<{started_width}}"
        )
    return "\n".join(lines)


def _experiment_tree_entries(
    entries: list[dict[str, object]],
) -> list[tuple[dict[str, object], str]]:
    names = {str(entry.get("name") or "") for entry in entries}
    children: dict[str, list[tuple[int, dict[str, object]]]] = {}
    roots: list[dict[str, object]] = []

    for position, entry in enumerate(entries):
        parent = str(entry.get("parent_execution") or "")
        if parent and parent in names:
            children.setdefault(parent, []).append((position, entry))
        else:
            roots.append(entry)

    rendered: list[tuple[dict[str, object], str]] = []
    for entry in roots:
        name = str(entry.get("name") or "")
        rendered.append((entry, name))
        child_entries = children.get(name, [])
        child_entries.sort(key=lambda item: _matrix_child_sort_key(item[1], item[0]))
        for index, (_, child) in enumerate(child_entries):
            branch = "└──" if index == len(child_entries) - 1 else "├──"
            matrix_index = str(child.get("matrix_index") or "?").strip()
            matrix_size = str(
                child.get("matrix_size") or entry.get("matrix_size") or "n"
            ).strip()
            rendered.append(
                (
                    child,
                    f"{branch} ({matrix_index}/{matrix_size}) "
                    f"{child.get('name') or ''}",
                )
            )
    return rendered


def _matrix_child_sort_key(entry: dict[str, object], position: int) -> tuple[int, int]:
    raw_index = str(entry.get("matrix_index") or "").strip()
    try:
        return (int(raw_index), position)
    except ValueError:
        return (2_147_483_647, position)


def load_profile_document(profiles_dir: Path, name: str, kind: str | None) -> dict:
    entries = list_profile_entries(profiles_dir)
    matches = [
        entry
        for entry in entries
        if entry.name == name and (kind is None or entry.kind == kind)
    ]
    if not matches:
        kind_label = kind or "any"
        raise ValidationError(f"no {kind_label} profile named {name!r}")
    if len(matches) > 1:
        kinds = ", ".join(sorted(entry.kind for entry in matches))
        raise ValidationError(
            f"profile name {name!r} is ambiguous; specify --kind (matches: {kinds})"
        )
    return load_yaml_file(profiles_dir / matches[0].path)
