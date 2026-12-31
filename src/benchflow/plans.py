from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, is_dataclass, replace
import hashlib
from typing import Any

from .contracts.deployment import DeploymentSource, ServingInstrumentation
from .contracts.endpoint import TARGET_SOURCE_TAG, plan_targets_external
from .loaders import ProfileCatalog
from .llmd_layout import (
    recipe_gateway_name as _llmd_recipe_gateway_name,
    router_release_name,
    validate_repo_ref,
)
from .contracts.models import (
    BenchmarkProfile,
    DeploymentProfile,
    DeploymentProfileSpec,
    Experiment,
    ExperimentTargetSpec,
    MetricsProfileSpec,
    MlflowSpec,
    OverrideBenchmarkSpec,
    OverrideImagesSpec,
    OverrideLlmdSpec,
    OverrideRhoaiSpec,
    OverrideRuntimeSpec,
    OverrideScaleSpec,
    OverrideSpec,
    ProfileRefs,
    ProfilingSpec,
    ResolvedDeployment,
    ResolvedRunPlan,
    RuntimeResourcesSpec,
    RuntimeSpec,
    StageSpec,
    TargetSpec,
    ValidationError,
    normalize_model_names,
    normalize_profile_refs,
    sanitize_name,
)
from .runtime_images import is_inference_sim_image

_MATRIX_CHILD_INDEX_LABEL = "benchflow.io/matrix-child-index"
_MATRIX_RELEASE_SCOPE_LABEL = "benchflow.io/matrix-release-scope"
_MATRIX_RELEASE_BASE_LABEL = "benchflow.io/matrix-release-base"
_EXECUTION_RELEASE_BASE_LABEL = "benchflow.io/execution-release-base"
_EXECUTION_RELEASE_SCOPE_LABEL = "benchflow.io/execution-release-scope"
_MATRIX_RELEASE_MAX_LENGTH = 42
_PVC_CLAIM_MAX_LENGTH = 253
_MAX_MODEL_LEN_FLAG = "--max-model-len"
_UNSUPPORTED_BENCHMARK_ENV = {
    "GUIDELLM_OUTPUT_PATH": (
        "GUIDELLM_OUTPUT_PATH is not supported in benchmark env overrides; "
        "BenchFlow manages exact benchmark output file paths. "
        "Use the BenchFlow-managed output directory or GUIDELLM_OUTPUT_DIR instead."
    )
}


def _guidellm_mapping(args: dict[str, object], key: str) -> dict[str, object]:
    value = args.get(key)
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str) and value.strip():
        return {"kind": value.strip()}
    return {}


def _guidellm_load_field(profile: dict[str, object]) -> str:
    for field in ("streams", "rate", "max_concurrency", "sweep_size"):
        if field in profile:
            return field
    kind = str(profile.get("kind", "") or "").strip()
    if kind == "poisson":
        return "rate"
    if kind == "throughput":
        return "max_concurrency"
    return "streams"


def _set_guidellm_load_values(args: dict[str, object], values: list[int]) -> None:
    profile = _guidellm_mapping(args, "profile")
    profile.setdefault("kind", "concurrent")
    args["profile"] = profile
    args.pop("override", None)
    args.pop("overrides", None)
    args["override"] = {f"profile.{_guidellm_load_field(profile)}": list(values)}


def _set_guidellm_backend_field(
    args: dict[str, object],
    key: str,
    value: object,
) -> None:
    backend = _guidellm_mapping(args, "backend")
    backend.setdefault("kind", "openai_http")
    backend[key] = value
    args["backend"] = backend


def _set_aiperf_request_type(args: dict[str, object], request_type: str) -> None:
    cleaned = request_type.strip()
    normalized = cleaned.lower().replace("_", "-")
    if normalized in {
        "/v1/completions",
        "v1/completions",
        "completions",
        "completion",
        "text-completions",
        "text-completion",
    }:
        args["endpoint_type"] = "completions"
        args["endpoint_path"] = "/v1/completions"
        return
    if normalized in {
        "/v1/chat/completions",
        "v1/chat/completions",
        "chat",
        "chat-completions",
        "chat-completion",
    }:
        args["endpoint_type"] = "chat"
        args["endpoint_path"] = "/v1/chat/completions"
        return
    raise ValidationError(
        "unsupported AIPerf benchmark.request_type override: "
        f"{request_type!r}; supported values are /v1/completions and "
        "/v1/chat/completions"
    )


def _set_inference_perf_request_type(
    config: dict[str, object], request_type: str
) -> None:
    api = config.get("api")
    if api is None:
        api = {}
    if not isinstance(api, dict):
        raise ValidationError("inference_perf.config.api must be a mapping")
    api["type"] = request_type.strip()
    config["api"] = api


def _set_guidellm_constraint(
    args: dict[str, object],
    *,
    kind: str,
    field: str,
    value: object,
) -> None:
    existing = args.pop("constraint", args.pop("constraints", []))
    constraints = existing if isinstance(existing, list) else [existing]
    updated = [
        item
        for item in constraints
        if not (isinstance(item, dict) and item.get("kind") == kind)
    ]
    updated.append({"kind": kind, field: value})
    args["constraint"] = updated


def _image_tag(image: str) -> str:
    cleaned = str(image).strip()
    if not cleaned:
        return ""
    without_digest = cleaned.split("@", 1)[0]
    last_slash = without_digest.rfind("/")
    last_colon = without_digest.rfind(":")
    if last_colon <= last_slash:
        return ""
    return without_digest[last_colon + 1 :].strip()


def _vllm_platform_version(image: str) -> str:
    tag = _image_tag(image)
    if not tag:
        return ""
    return f"vLLM-{tag}"


def _validate_profiling_support(
    *, platform: str, profiling_enabled: bool, backend: str = "torch"
) -> None:
    if not profiling_enabled:
        return
    if backend == "py-spy":
        if platform != "vllm":
            raise ValidationError("py-spy supports only vllm raw-vllm deployments")
        return
    if backend == "nsys" and platform in {"vllm", "llm-d", "rhoai"}:
        return
    if platform != "rhoai":
        raise ValidationError(
            "execution.profiling is currently supported only for the rhoai platform"
        )


def _resolved_stage_spec(
    experiment: Experiment, metrics: MetricsProfileSpec, *, inference_sim: bool = False
) -> StageSpec:
    if not experiment.spec.target.enabled():
        if inference_sim:
            return replace(experiment.spec.stages, download=False)
        return experiment.spec.stages
    from .metrics.request import DEFAULT_QUERY_VALUES, variables

    has_release = bool(str(experiment.spec.target.metrics_release_name or "").strip())
    independent_queries = (
        bool(metrics.queries)
        and variables(metrics.queries) <= DEFAULT_QUERY_VALUES.keys()
    )
    return StageSpec(
        download=False,
        deploy=False,
        benchmark=experiment.spec.stages.benchmark,
        collect=experiment.spec.stages.collect and (has_release or independent_queries),
        cleanup=False,
    )


def _argument_names(arguments: list[str]) -> set[str]:
    return {str(argument).split("=", 1)[0].strip() for argument in arguments}


def _validate_inference_sim_runtime(
    *,
    runtime: RuntimeSpec,
    platform: str,
    mode: str,
    options: dict[str, object],
) -> None:
    if platform != "llm-d" or mode != "inference-scheduling":
        raise ValidationError(
            "llm-d-inference-sim is currently supported only by llm-d "
            "inference-scheduling deployment profiles"
        )
    if runtime.tensor_parallelism != 1 or runtime.pipeline_parallelism != 1:
        raise ValidationError(
            "llm-d-inference-sim requires tensor_parallelism=1 and "
            "pipeline_parallelism=1"
        )
    if runtime.placement.mode == "node-exclusive":
        raise ValidationError(
            "llm-d-inference-sim does not support node-exclusive placement because "
            "it does not reserve GPUs"
        )
    if runtime.host_paths or runtime.pvc_mounts or runtime.shared_memory_size:
        raise ValidationError(
            "llm-d-inference-sim profiles must not configure host paths, PVC "
            "mounts, or shared memory"
        )
    storage_offloading = options.get("storage_offloading")
    if storage_offloading not in (None, "", False):
        if not (
            isinstance(storage_offloading, dict)
            and storage_offloading.get("enabled") is False
        ):
            raise ValidationError(
                "llm-d-inference-sim does not support storage offloading"
            )

    managed_flags = {
        "--model",
        "--served-model-name",
        "--port",
        "--render-url",
    }
    conflicts = sorted(_argument_names(runtime.vllm_args) & managed_flags)
    if conflicts:
        raise ValidationError(
            "BenchFlow manages these llm-d-inference-sim arguments: "
            + ", ".join(conflicts)
        )


def _validate_benchmark_env(env: dict[str, str]) -> None:
    for name, message in _UNSUPPORTED_BENCHMARK_ENV.items():
        if str(env.get(name, "")).strip():
            raise ValidationError(message)


def _validate_runtime_volume_mounts(runtime: RuntimeSpec) -> None:
    names: dict[str, str] = {}
    mount_paths: dict[str, str] = {}
    entries = [
        *(
            (host_path.name, host_path.mount_path, "runtime.host_paths")
            for host_path in runtime.host_paths
        ),
        *(
            (pvc_mount.name, pvc_mount.mount_path, "runtime.pvc_mounts")
            for pvc_mount in runtime.pvc_mounts
        ),
    ]
    for name, mount_path, source in entries:
        if name in names:
            raise ValidationError(
                f"{source} volume name {name!r} conflicts with {names[name]}"
            )
        if mount_path in mount_paths:
            raise ValidationError(
                f"{source} mount_path {mount_path!r} conflicts with "
                f"{mount_paths[mount_path]}"
            )
        names[name] = source
        mount_paths[mount_path] = source


def _release_max_length(plan: DeploymentSource) -> int:
    """Longest scoped release name that the platform can serve in this namespace."""
    limit = _MATRIX_RELEASE_MAX_LENGTH
    if plan.deployment.target.resource_kind == "InferenceService":
        # KServe publishes the DNS label RELEASE-predictor-NAMESPACE.
        namespace = plan.deployment.namespace
        limit = min(limit, 63 - len(f"-predictor-{namespace}"))
        if limit < 16:
            raise ValidationError(
                f"Workload namespace {namespace!r} is too long for an RHOAI "
                "InferenceService; use at most 36 characters"
            )
    return limit


def _release_name_for(experiment: Experiment) -> str:
    child_index = str(
        (experiment.metadata.labels or {}).get(_MATRIX_CHILD_INDEX_LABEL) or ""
    ).strip()
    if not child_index:
        return sanitize_name(experiment.metadata.name, max_length=42)
    suffix = f"m{child_index}"
    prefix = sanitize_name(
        experiment.metadata.name,
        max_length=max(1, 42 - len(suffix) - 1),
    )
    return f"{prefix}-{suffix}"


def deployment_target(
    plan: DeploymentSource, *, namespace: str, release_name: str
) -> TargetSpec:
    """Rebuild generated target fields when a deployment's name or namespace changes."""
    deployment = plan.deployment
    target = deployment.target
    if (
        target.discovery == "static"
        and isinstance(plan, ResolvedRunPlan)
        and not plan.stages.deploy
    ):
        return target  # An existing endpoint has its own identity.

    def generated(release, ns):
        return _target_for(
            deployment.platform,
            deployment.mode,
            release,
            ns,
            deployment.gateway,
            target.path,
            deployment.repo_ref,
            target.endpoint_scope,
        )

    previous = generated(deployment.release_name, deployment.namespace)
    current = generated(release_name, namespace)
    return replace(
        target,
        base_url=current.base_url
        if target.base_url in _release_service_urls(deployment, previous)
        else target.base_url,
        resource_name=current.resource_name
        if target.resource_name == previous.resource_name
        else target.resource_name.replace(deployment.release_name, release_name),
        metrics_release_name=release_name
        if target.metrics_release_name == deployment.release_name
        else target.metrics_release_name,
    )


def _release_service_urls(
    deployment: ResolvedDeployment, generated: TargetSpec
) -> set[str]:
    urls = {generated.base_url}
    if deployment.platform == "llm-d" and deployment.gateway == "standalone":
        urls.add(
            f"http://gaie-{deployment.release_name}-epp.{deployment.namespace}.svc.cluster.local:80"
        )
    return urls


def _targets_serving_release(deployment: ResolvedDeployment) -> bool:
    target = deployment.target
    expected = _target_for(
        deployment.platform,
        deployment.mode,
        deployment.release_name,
        deployment.namespace,
        deployment.gateway,
        target.path,
        deployment.repo_ref,
        target.endpoint_scope,
    )
    release_url = target.base_url.rstrip("/") in _release_service_urls(
        deployment, expected
    )
    return (
        release_url
        and replace(target, base_url=expected.base_url, metrics_release_name="")
        == expected
    )


def validate_replay_target(plan: ResolvedRunPlan) -> None:
    """Keep the endpoint measured by replay tied to the release checked on the GPU node."""
    if plan.benchmark.guidellm.replay and (
        plan_targets_external(plan) or not _targets_serving_release(plan.deployment)
    ):
        raise ValidationError(
            "Fixed-GPU replay requires the endpoint of the serving release whose physical GPUs "
            "are verified. Use its deployment reference or a RunPlan that deploys the model."
        )


def _rename_created_claims(plan, rename):
    options = dict(plan.deployment.options)
    offload = options.get("storage_offloading")
    if isinstance(offload, dict) and offload.get("enabled", True):
        from .storage_offloading import storage_offloading_config

        config = storage_offloading_config(plan)
        if config and config["type"] == "pvc":
            options["storage_offloading"] = {
                **offload,
                "pvc_name": rename(config["pvc_name"]),
            }

    scoped_pvc_mounts = []
    for pvc_mount in plan.deployment.runtime.pvc_mounts:
        if not pvc_mount.create:
            scoped_pvc_mounts.append(pvc_mount)
            continue
        scoped_pvc_mounts.append(
            replace(pvc_mount, claim_name=rename(pvc_mount.claim_name))
        )
    scoped_runtime = replace(
        plan.deployment.runtime,
        pvc_mounts=scoped_pvc_mounts,
    )
    return replace(plan.deployment, runtime=scoped_runtime, options=options)


def reset_matrix_child_release_for_rerun(plan: ResolvedRunPlan) -> ResolvedRunPlan:
    """Restore a recorded matrix child to its pre-matrix release for rerunning."""
    labels = dict(plan.metadata.labels)
    matrix_scope = str(labels.get(_MATRIX_RELEASE_SCOPE_LABEL) or "").strip()
    if not matrix_scope:
        raise ValidationError(
            "recorded matrix child RunPlan is missing its matrix release scope"
        )

    base_release = str(labels.get(_MATRIX_RELEASE_BASE_LABEL) or "").strip()
    child_index = str(labels.get(_MATRIX_CHILD_INDEX_LABEL) or "").strip()
    if not base_release and child_index:
        suffix = f"m{child_index}"
        prefix = sanitize_name(
            plan.metadata.name,
            max_length=max(1, 42 - len(suffix) - 1),
        )
        base_release = f"{prefix}-{suffix}"
    if not base_release:
        execution_base = str(labels.get(_EXECUTION_RELEASE_BASE_LABEL) or "").strip()
        matrix_suffix = f"-{matrix_scope}"
        if execution_base.endswith(matrix_suffix):
            base_release = execution_base[: -len(matrix_suffix)]
    if not base_release:
        raise ValidationError(
            "recorded matrix child RunPlan is missing its original release identity"
        )

    target = deployment_target(
        plan,
        namespace=plan.deployment.namespace,
        release_name=base_release,
    )
    labels.pop(_MATRIX_RELEASE_SCOPE_LABEL, None)
    labels.pop(_MATRIX_RELEASE_BASE_LABEL, None)
    labels.pop(_EXECUTION_RELEASE_BASE_LABEL, None)
    previous_execution = labels.pop(_EXECUTION_RELEASE_SCOPE_LABEL, None)
    deployment = plan.deployment
    if previous_execution:
        deployment = _rename_created_claims(
            plan, lambda name: name.removesuffix(f"-{previous_execution}")
        )

    return replace(
        plan,
        metadata=replace(plan.metadata, labels=labels),
        deployment=replace(
            deployment,
            release_name=base_release,
            target=target,
        ),
    )


def scope_matrix_child_release(
    plan: ResolvedRunPlan,
    *,
    matrix_execution_name: str,
) -> ResolvedRunPlan:
    """Give a matrix child a target-cluster release unique to its matrix run."""
    scope_source = matrix_execution_name.strip()
    if not scope_source:
        raise ValidationError(
            "matrix execution name is required to scope child releases"
        )
    scope = hashlib.sha1(scope_source.encode("utf-8")).hexdigest()[:10]
    existing_scope = str(plan.metadata.labels.get(_MATRIX_RELEASE_SCOPE_LABEL) or "")
    if existing_scope == scope:
        return plan
    if existing_scope:
        raise ValidationError(
            "matrix child RunPlan already belongs to a different matrix release scope"
        )

    previous_release = plan.deployment.release_name
    suffix = f"-{scope}"
    prefix = sanitize_name(
        previous_release,
        max_length=_release_max_length(plan) - len(suffix),
    )
    release_name = f"{prefix}{suffix}"
    scoped_target = deployment_target(
        plan,
        namespace=plan.deployment.namespace,
        release_name=release_name,
    )
    labels = dict(plan.metadata.labels)
    labels[_MATRIX_RELEASE_BASE_LABEL] = previous_release
    labels[_MATRIX_RELEASE_SCOPE_LABEL] = scope
    return replace(
        plan,
        metadata=replace(plan.metadata, labels=labels),
        deployment=replace(
            plan.deployment,
            release_name=release_name,
            target=scoped_target,
        ),
    )


def scope_execution_release(
    plan: DeploymentSource,
    *,
    execution_name: str,
) -> DeploymentSource:
    """Give one submitted execution its own target-cluster release.

    The execution name is concrete by submission time, unlike the RunPlan's
    experiment-derived release name. Persist the unscoped base in RunPlan
    labels so rerunning an already scoped RunPlan replaces the old execution
    suffix instead of accumulating suffixes.
    """
    scope_source = execution_name.strip()
    if not scope_source:
        raise ValidationError("execution name is required to scope its release")

    if plan.execution.namespace != plan.deployment.namespace:
        scope_source = f"{plan.execution.namespace}/{scope_source}"
    scope = hashlib.sha1(scope_source.encode("utf-8")).hexdigest()[:10]
    labels = dict(plan.metadata.labels)
    existing_scope = str(labels.get(_EXECUTION_RELEASE_SCOPE_LABEL) or "").strip()
    if existing_scope == scope:
        return plan

    base_release = str(
        labels.get(_EXECUTION_RELEASE_BASE_LABEL) or plan.deployment.release_name
    ).strip()
    if not base_release:
        raise ValidationError("execution release base must not be empty")

    suffix = f"-{scope}"
    prefix = sanitize_name(
        base_release,
        max_length=_release_max_length(plan) - len(suffix),
    )
    release_name = f"{prefix}{suffix}"
    scoped_target = deployment_target(
        plan,
        namespace=plan.deployment.namespace,
        release_name=release_name,
    )
    labels[_EXECUTION_RELEASE_BASE_LABEL] = base_release
    labels[_EXECUTION_RELEASE_SCOPE_LABEL] = scope
    previous_scope_suffix = f"-{existing_scope}" if existing_scope else ""

    def scoped_claim_name(name):
        base = (
            name.removesuffix(previous_scope_suffix) if previous_scope_suffix else name
        )
        prefix = base[: _PVC_CLAIM_MAX_LENGTH - len(suffix)].rstrip("-.")
        if not prefix:
            raise ValidationError("created PVC claim name must not be empty")
        return f"{prefix}{suffix}"

    scoped_deployment = _rename_created_claims(plan, scoped_claim_name)
    return replace(
        plan,
        metadata=replace(plan.metadata, labels=labels),
        deployment=replace(
            scoped_deployment,
            release_name=release_name,
            target=scoped_target,
        ),
    )


def _target_for(
    platform: str,
    mode: str,
    release_name: str,
    namespace: str,
    gateway: str,
    path: str,
    repo_ref: str,
    endpoint_scope: str,
) -> TargetSpec:
    if platform == "llm-d":
        if gateway == "standalone":
            base_url = f"http://{router_release_name(release_name)}-epp.{namespace}.svc.cluster.local:80"
        else:
            gateway_name = _llmd_recipe_gateway_name(release_name)
            return TargetSpec(
                discovery="gateway-status-url",
                resource_kind="Gateway",
                resource_name=gateway_name,
                path=path,
                endpoint_scope=endpoint_scope,
            )
        return TargetSpec(
            discovery="static",
            base_url=base_url,
            path=path,
            endpoint_scope=endpoint_scope,
        )

    if platform == "rhoai":
        if mode == "isvc":
            return TargetSpec(
                discovery="inferenceservice-status-url",
                resource_kind="InferenceService",
                resource_name=release_name,
                path=path,
                endpoint_scope=endpoint_scope,
            )
        return TargetSpec(
            discovery="llminferenceservice-status-url",
            resource_kind="LLMInferenceService",
            resource_name=release_name,
            path=path,
            endpoint_scope=endpoint_scope,
        )

    if platform == "vllm" and mode == "raw-vllm":
        return TargetSpec(
            discovery="static",
            base_url=f"http://{release_name}.{namespace}.svc.cluster.local:8000",
            path=path,
            endpoint_scope=endpoint_scope,
        )

    return TargetSpec(
        discovery="static",
        base_url=f"http://{release_name}-predictor.{namespace}.svc.cluster.local:8080",
        path=path,
        endpoint_scope=endpoint_scope,
    )


def _scalar_override(value, field_name: str):
    if isinstance(value, list):
        if len(value) != 1:
            raise ValidationError(
                f"{field_name} resolved to multiple values; expected a single combination"
            )
        return value[0]
    return value


def _parse_positive_int(value: str, *, field_name: str) -> int:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{field_name} must be a positive integer") from exc
    if parsed <= 0:
        raise ValidationError(f"{field_name} must be a positive integer")
    return parsed


def _strip_max_model_len(
    args: list[str], *, field_name: str
) -> tuple[list[str], int | None]:
    cleaned: list[str] = []
    resolved: int | None = None
    index = 0
    while index < len(args):
        item = str(args[index]).strip()
        if item.startswith(f"{_MAX_MODEL_LEN_FLAG}="):
            resolved = _parse_positive_int(item.split("=", 1)[1], field_name=field_name)
            index += 1
            continue
        if item == _MAX_MODEL_LEN_FLAG:
            if index + 1 >= len(args):
                raise ValidationError(f"{field_name} is missing a value")
            resolved = _parse_positive_int(args[index + 1], field_name=field_name)
            index += 2
            continue
        cleaned.append(str(args[index]))
        index += 1
    return cleaned, resolved


def _resolve_vllm_args(
    *,
    deployment_args: list[str],
    benchmark_min_max_model_len: int | None,
) -> list[str]:
    base_args, deployment_max_model_len = _strip_max_model_len(
        deployment_args,
        field_name="deployment runtime max-model-len",
    )
    candidates = [
        value
        for value in (
            deployment_max_model_len,
            benchmark_min_max_model_len,
        )
        if value is not None
    ]
    resolved_max_model_len = max(candidates) if candidates else None

    resolved_args = list(base_args)
    if resolved_max_model_len is not None:
        resolved_args.append(f"{_MAX_MODEL_LEN_FLAG}={resolved_max_model_len}")
    return resolved_args


def benchmark_for_release(
    source: DeploymentSource, profile: BenchmarkProfile | None
) -> ResolvedRunPlan:
    """Measure an existing release with its sealed serving configuration."""
    if profile is None:
        if not isinstance(source, ResolvedRunPlan):
            raise ValidationError(
                "This release was deployed independently. Supply --benchmark-profile to select its workload."
            )
        if source.replay is None or source.stages.benchmark:
            return source
        # A deploy-only sealed source recorded no client workload inputs.
        from .contracts.models import Metadata

        profile = BenchmarkProfile(
            source.api_version,
            "BenchmarkProfile",
            Metadata(source.profiles.benchmark),
            source.benchmark,
        )
    plan = release_measurement_plan(source, profile)
    if isinstance(source, ResolvedRunPlan) and source.replay is not None:
        from .replay.locking import seal_release_measurement

        return seal_release_measurement(plan, source)
    return plan


def release_measurement_plan(
    source: DeploymentSource, profile: BenchmarkProfile
) -> ResolvedRunPlan:
    """Compose the workload and its serving owner without reading external sources."""
    required = profile.spec.requirements.min_max_model_len
    _, configured = _strip_max_model_len(
        source.deployment.runtime.vllm_args,
        field_name="deployment runtime max-model-len",
    )
    if required and configured is not None and required > configured:
        raise ValidationError(
            f"Benchmark profile {profile.metadata.name} requires max-model-len of at least {required}; "
            f"the deployed server was configured for {configured}"
        )
    _validate_benchmark_env(profile.spec.env)
    stages = StageSpec(
        download=False, deploy=False, benchmark=True, collect=False, cleanup=False
    )
    if isinstance(source, ResolvedRunPlan):
        plan = replace(
            source,
            replay=None,
            report_metrics=source.report_metrics
            if profile.spec.tool in {"aiperf", "agentx"}
            else None,
            stages=stages,
            benchmark=profile.spec,
            profiles=replace(source.profiles, benchmark=profile.metadata.name),
            mlflow=replace(
                source.mlflow,
                tags={
                    **source.mlflow.tags,
                    "benchmark_profile": profile.metadata.name,
                    **(
                        {
                            "benchflow.deployment.owner_replay_sha256": source.replay.digest
                        }
                        if source.replay
                        else {}
                    ),
                },
            ),
        )
    else:
        tags = {
            "deployment_type": f"{source.deployment.platform}-{source.deployment.mode}",
            "deployment_profile": source.deployment_profile,
            "benchmark_profile": profile.metadata.name,
        }
        if source.metrics_profile:
            tags["metrics_profile"] = source.metrics_profile
        if is_inference_sim_image(source.deployment.runtime.image):
            tags.update(runtime_kind="inference-sim", accelerator="SIMULATED")
        plan = ResolvedRunPlan(
            api_version="benchflow.io/v1alpha1",
            kind="RunPlan",
            metadata=source.metadata,
            profiles=ProfileRefs(
                source.deployment_profile,
                profile.metadata.name,
                source.metrics_profile,
            ),
            execution=source.execution,
            target_cluster=source.target_cluster,
            model=source.model,
            deployment=source.deployment,
            benchmark=profile.spec,
            metrics=source.instrumentation,
            stages=stages,
            mlflow=MlflowSpec(tags=tags),
            service_account=source.service_account,
            ttl_seconds_after_finished=source.ttl_seconds_after_finished,
            resources=source.resources,
        )
    from .profiling.nsys import validate as validate_nsys
    from .profiling.py_spy import validate as validate_py_spy

    plan.mlflow = replace(
        plan.mlflow,
        tags={
            **plan.mlflow.tags,
            TARGET_SOURCE_TAG: "deployment-ref"
            if _targets_serving_release(plan.deployment)
            else "external",
        },
    )
    validate_nsys(plan)
    validate_py_spy(plan)
    return plan


def _scalar_model_override(value, fallback):
    return deepcopy(value) if value is not None else deepcopy(fallback)


def _optional_env_override(
    base: dict[str, str] | None, model: dict[str, str] | None
) -> dict[str, str] | None:
    if model is None:
        return deepcopy(base) if base is not None else None
    return {**(base or {}), **model}


def _merge_model_override(
    base: OverrideSpec, model_override: OverrideSpec | None
) -> OverrideSpec:
    if model_override is None:
        return deepcopy(base)
    return OverrideSpec(
        images=OverrideImagesSpec(
            runtime=_scalar_model_override(
                model_override.images.runtime, base.images.runtime
            ),
            scheduler=_scalar_model_override(
                model_override.images.scheduler, base.images.scheduler
            ),
        ),
        scale=OverrideScaleSpec(
            replicas=_scalar_model_override(
                model_override.scale.replicas, base.scale.replicas
            ),
            tensor_parallelism=_scalar_model_override(
                model_override.scale.tensor_parallelism,
                base.scale.tensor_parallelism,
            ),
        ),
        runtime=OverrideRuntimeSpec(
            env={**base.runtime.env, **model_override.runtime.env},
            vllm_args=(
                list(model_override.runtime.vllm_args)
                if model_override.runtime.vllm_args is not None
                else (
                    list(base.runtime.vllm_args)
                    if base.runtime.vllm_args is not None
                    else None
                )
            ),
            vllm_extra_args=[
                *base.runtime.vllm_extra_args,
                *model_override.runtime.vllm_extra_args,
            ],
            host_paths=_scalar_model_override(
                model_override.runtime.host_paths,
                base.runtime.host_paths,
            ),
            service_account_name=_scalar_model_override(
                model_override.runtime.service_account_name,
                base.runtime.service_account_name,
            ),
            node_selector=_scalar_model_override(
                model_override.runtime.node_selector,
                base.runtime.node_selector,
            ),
            affinity=_scalar_model_override(
                model_override.runtime.affinity,
                base.runtime.affinity,
            ),
            placement=_scalar_model_override(
                model_override.runtime.placement,
                base.runtime.placement,
            ),
            tolerations=_scalar_model_override(
                model_override.runtime.tolerations,
                base.runtime.tolerations,
            ),
            resources=_scalar_model_override(
                model_override.runtime.resources,
                base.runtime.resources,
            ),
        ),
        benchmark=OverrideBenchmarkSpec(
            rates=_scalar_model_override(
                model_override.benchmark.rates,
                base.benchmark.rates,
            ),
            concurrency=_scalar_model_override(
                model_override.benchmark.concurrency,
                base.benchmark.concurrency,
            ),
            max_seconds=_scalar_model_override(
                model_override.benchmark.max_seconds,
                base.benchmark.max_seconds,
            ),
            max_requests=_scalar_model_override(
                model_override.benchmark.max_requests,
                base.benchmark.max_requests,
            ),
            request_type=_scalar_model_override(
                model_override.benchmark.request_type,
                base.benchmark.request_type,
            ),
            env=_optional_env_override(
                base.benchmark.env,
                model_override.benchmark.env,
            ),
        ),
        llm_d=OverrideLlmdSpec(
            repo_ref=_scalar_model_override(
                model_override.llm_d.repo_ref,
                base.llm_d.repo_ref,
            ),
        ),
        rhoai=OverrideRhoaiSpec(
            enable_auth=_scalar_model_override(
                model_override.rhoai.enable_auth,
                base.rhoai.enable_auth,
            ),
        ),
    )


def _override_value(node: Any, path: list[str]) -> Any:
    for name in path:
        node = node.get(name) if isinstance(node, dict) else getattr(node, name, None)
    return node


def _replaced_override(
    requested: Any, merged: Any, path: list[str]
) -> tuple[list[str], Any, Any] | None:
    """Find a requested value that differs after model_overrides are applied."""
    if requested is None or path[-1] == "vllm_extra_args":  # Appended, not replaced.
        return None
    if is_dataclass(requested) and is_dataclass(merged):
        children = {
            field.name: value
            for field in fields(requested)
            if (value := getattr(requested, field.name)) not in (None, "", [], {})
        }
    elif isinstance(requested, dict) and isinstance(merged, dict):
        children = requested
    else:
        return None if requested == merged else (path, requested, merged)
    for name, value in children.items():
        kept = _override_value(merged, [name])
        if found := _replaced_override(value, kept, [*path, name]):
            return found
    return None


def require_effective_overrides(experiment: Experiment, paths: list[list[str]]) -> None:
    """Refuse command-line overrides that model_overrides would silently replace."""
    base = experiment.spec.overrides
    for model in normalize_model_names(experiment.spec.model.name, "spec.model.name"):
        merged = _merge_model_override(base, experiment.spec.model_overrides.get(model))
        for path in (path[1:] for path in paths if path[0] == "overrides"):
            replaced = _replaced_override(
                _override_value(base, path), _override_value(merged, path), path
            )
            if replaced is None:
                continue
            path, requested, used = replaced
            reason = (
                f"replaces {'.'.join(path[:2])}"
                if used is None
                else f"sets {'.'.join(path)} to {used}"
            )
            flag = ".".join(
                part.replace(".", "\\.") for part in ("model_overrides", model, *path)
            )
            # model_overrides cannot hold a matrix axis, so remove its value instead.
            is_axis = isinstance(requested, list) and not isinstance(used, list)
            fix = (
                f"To vary it, add --set '{flag}=null'"
                if is_axis
                else f"To change it, use --set '{flag}=VALUE'"
            )
            raise ValidationError(
                f"overrides.{'.'.join(path)} has no effect on {model} because "
                f"model_overrides {reason} for that model. {fix}."
            )


def _resolve_runtime_resources(
    profile: RuntimeResourcesSpec, override: RuntimeResourcesSpec | None
) -> RuntimeResourcesSpec:
    if override is None:
        return deepcopy(profile)
    requests = dict(profile.requests)
    limits = dict(profile.limits)
    for key in override.remove_requests:
        requests.pop(key, None)
    for key in override.remove_limits:
        limits.pop(key, None)
    requests.update(override.requests)
    limits.update(override.limits)
    return RuntimeResourcesSpec(
        requests=requests,
        limits=limits,
        remove_requests=list(
            dict.fromkeys([*profile.remove_requests, *override.remove_requests])
        ),
        remove_limits=list(
            dict.fromkeys([*profile.remove_limits, *override.remove_limits])
        ),
    )


def validate_serving_instrumentation(
    deployment: DeploymentProfileSpec | ResolvedDeployment,
    metrics: ServingInstrumentation | MetricsProfileSpec,
    *,
    existing_target: bool = False,
) -> None:
    if metrics.epp_pprof is not None and deployment.platform != "llm-d":
        raise ValidationError(
            "metrics profile epp_pprof is currently supported only for llm-d deployments"
        )
    if metrics.epp_pprof is not None and existing_target:
        raise ValidationError(
            "metrics profile epp_pprof requires a BenchFlow-managed llm-d deployment"
        )
    if metrics.tracing.scope == "epp":
        if deployment.platform != "llm-d" or existing_target:
            raise ValidationError(
                "EPP-only tracing scope requires a BenchFlow-managed llm-d deployment"
            )
    if metrics.tracing.enabled():
        tracing_platform = deployment.platform
        if tracing_platform not in {"llm-d", "rhoai"}:
            raise ValidationError(
                "metrics profile tracing is currently supported only for llm-d "
                "and the explicit RHOAI tracing deployment profile"
            )
        if tracing_platform == "rhoai":
            tracing_provider = str(
                deployment.options.get("tracing_provider") or ""
            ).strip()
            epp_config = str(deployment.options.get("epp_config") or "").strip()
            if (
                deployment.mode != "distributed-default"
                or tracing_provider != "explicit-epp"
                or not epp_config
                or str(deployment.platform_version).strip() != "RHOAI-3.5.0"
            ):
                raise ValidationError(
                    "RHOAI tracing is currently supported only by deployment "
                    "profile rhoai-distributed-default-tracing on RHOAI-3.5.0"
                )
    if metrics.tracing.enabled() and existing_target:
        raise ValidationError(
            "metrics profile tracing requires a BenchFlow-managed deployment; an "
            "existing target URL cannot be instrumented automatically"
        )


def resolve_deployment(
    deployment_profile: DeploymentProfile,
    *,
    model_name: str,
    release_name: str,
    namespace: str,
    coordination_namespace: str,
    overrides: OverrideSpec | None = None,
    target_override: ExperimentTargetSpec | None = None,
    profiling: ProfilingSpec | None = None,
    min_max_model_len: int | None = None,
    explicit_namespace: bool = False,
) -> ResolvedDeployment:
    """Resolve the same serving configuration for an experiment or an independent release."""
    overrides = overrides or OverrideSpec()
    target_override = target_override or ExperimentTargetSpec()
    profiling = profiling or ProfilingSpec()
    namespace = deployment_profile.spec.namespace or namespace
    runtime_image_override = _scalar_override(
        overrides.images.runtime, "spec.overrides.images.runtime"
    )
    scheduler_image_override = _scalar_override(
        overrides.images.scheduler, "spec.overrides.images.scheduler"
    )
    replicas_override = _scalar_override(
        overrides.scale.replicas, "spec.overrides.scale.replicas"
    )
    tp_override = _scalar_override(
        overrides.scale.tensor_parallelism, "spec.overrides.scale.tensor_parallelism"
    )

    runtime = RuntimeSpec(
        image=str(runtime_image_override or deployment_profile.spec.runtime.image),
        replicas=int(
            replicas_override
            if replicas_override is not None
            else deployment_profile.spec.runtime.replicas
        ),
        tensor_parallelism=int(
            tp_override
            if tp_override is not None
            else deployment_profile.spec.runtime.tensor_parallelism
        ),
        pipeline_parallelism=deployment_profile.spec.runtime.pipeline_parallelism,
        vllm_args=_resolve_vllm_args(
            deployment_args=[
                *(
                    overrides.runtime.vllm_args
                    if overrides.runtime.vllm_args is not None
                    else deployment_profile.spec.runtime.vllm_args
                ),
                *overrides.runtime.vllm_extra_args,
            ],
            benchmark_min_max_model_len=min_max_model_len,
        ),
        env={
            **deployment_profile.spec.runtime.env,
            **overrides.runtime.env,
        },
        shared_memory_size=deployment_profile.spec.runtime.shared_memory_size,
        host_paths=(
            deepcopy(overrides.runtime.host_paths)
            if overrides.runtime.host_paths is not None
            else deepcopy(deployment_profile.spec.runtime.host_paths)
        ),
        pvc_mounts=deepcopy(deployment_profile.spec.runtime.pvc_mounts),
        artifact_directories=deepcopy(
            deployment_profile.spec.runtime.artifact_directories
        ),
        service_account_name=str(
            overrides.runtime.service_account_name
            or deployment_profile.spec.runtime.service_account_name
        ).strip(),
        node_selector=(
            dict(overrides.runtime.node_selector)
            if overrides.runtime.node_selector is not None
            else dict(deployment_profile.spec.runtime.node_selector)
        ),
        affinity=(
            deepcopy(overrides.runtime.affinity)
            if overrides.runtime.affinity is not None
            else deepcopy(deployment_profile.spec.runtime.affinity)
        ),
        placement=(
            deepcopy(overrides.runtime.placement)
            if overrides.runtime.placement is not None
            else deepcopy(deployment_profile.spec.runtime.placement)
        ),
        tolerations=(
            deepcopy(overrides.runtime.tolerations)
            if overrides.runtime.tolerations is not None
            else deepcopy(deployment_profile.spec.runtime.tolerations)
        ),
        image_pull_secrets=deepcopy(deployment_profile.spec.runtime.image_pull_secrets),
        resources=(
            _resolve_runtime_resources(
                deployment_profile.spec.runtime.resources,
                overrides.runtime.resources,
            )
        ),
    )
    if claim := deployment_profile.spec.options.get("gpu_claim"):
        from .platforms.rhoai_dra import apply_serving_affinity

        apply_serving_affinity({"affinity": runtime.affinity}, claim)
    inference_sim = is_inference_sim_image(runtime.image)
    if inference_sim:
        _validate_inference_sim_runtime(
            runtime=runtime,
            platform=deployment_profile.spec.platform,
            mode=deployment_profile.spec.mode,
            options=deployment_profile.spec.options,
        )
    if (
        runtime.placement.mode == "same-node"
        and deployment_profile.spec.platform != "rhoai"
    ):
        raise ValidationError(
            "runtime.placement.mode 'same-node' is currently supported only for "
            "rhoai LLMInferenceService deployments"
        )
    if runtime.placement.mode == "same-node" and deployment_profile.spec.mode == "isvc":
        raise ValidationError(
            "runtime.placement.mode 'same-node' is not supported for rhoai isvc "
            "deployments"
        )
    if runtime.placement.mode == "topology-spread" and (
        deployment_profile.spec.platform not in {"llm-d", "rhoai", "vllm"}
    ):
        raise ValidationError(
            "runtime.placement.mode 'topology-spread' is supported only for "
            "llm-d, rhoai, and vllm deployments"
        )
    if runtime.pipeline_parallelism > 1 and not (
        deployment_profile.spec.platform == "vllm"
        and deployment_profile.spec.mode == "raw-vllm"
    ):
        raise ValidationError(
            "runtime.pipeline_parallelism is currently supported only for "
            "vllm deployments"
        )
    if runtime.host_paths and deployment_profile.spec.platform not in {
        "llm-d",
        "rhoai",
        "vllm",
    }:
        raise ValidationError(
            "runtime.host_paths is currently supported only for llm-d, rhoai, and vllm deployments"
        )
    if deployment_profile.spec.platform == "llm-d" and runtime.host_paths:
        if (
            runtime.service_account_name
            and runtime.service_account_name != "benchflow-hostpath-runtime"
        ):
            raise ValidationError(
                "llm-d hostPath deployments use BenchFlow-managed service account "
                "benchflow-hostpath-runtime; remove runtime.service_account_name"
            )
        unsupported_host_paths = [
            host_path.name
            for host_path in runtime.host_paths
            if host_path.read_only or host_path.type != "DirectoryOrCreate"
        ]
        if unsupported_host_paths:
            raise ValidationError(
                "llm-d writable host paths must use type DirectoryOrCreate; "
                f"unsupported entries: {', '.join(unsupported_host_paths)}"
            )
    if runtime.pvc_mounts and deployment_profile.spec.platform not in {
        "llm-d",
        "rhoai",
        "vllm",
    }:
        raise ValidationError(
            "runtime.pvc_mounts is currently supported only for llm-d, rhoai, and vllm deployments"
        )
    _validate_runtime_volume_mounts(runtime)
    _validate_profiling_support(
        platform=deployment_profile.spec.platform,
        profiling_enabled=profiling.enabled,
        backend=profiling.backend,
    )

    repo_ref = deployment_profile.spec.repo_ref
    platform_version = str(deployment_profile.spec.platform_version or "").strip()
    if deployment_profile.spec.platform == "llm-d":
        repo_ref_override = _scalar_override(
            overrides.llm_d.repo_ref, "spec.overrides.llm_d.repo_ref"
        )
        if repo_ref_override:
            repo_ref = str(repo_ref_override)
        validate_repo_ref(repo_ref)
        if not platform_version:
            platform_version = repo_ref
    elif deployment_profile.spec.platform == "vllm" and not platform_version:
        platform_version = _vllm_platform_version(runtime.image)

    scheduler_image = str(
        scheduler_image_override or deployment_profile.spec.scheduler_image
    )
    if scheduler_image and deployment_profile.spec.platform not in {"llm-d", "rhoai"}:
        raise ValidationError(
            f"scheduler image override is not supported for platform "
            f"{deployment_profile.spec.platform!r}"
        )
    if (
        scheduler_image
        and deployment_profile.spec.platform == "rhoai"
        and deployment_profile.spec.mode == "isvc"
    ):
        raise ValidationError(
            "scheduler image override is not supported for rhoai isvc deployments"
        )

    options = dict(deployment_profile.spec.options)
    if (
        deployment_profile.spec.platform == "rhoai"
        and overrides.rhoai.enable_auth is not None
    ):
        options["enable_auth"] = overrides.rhoai.enable_auth

    target = (
        TargetSpec(
            discovery="static",
            base_url=target_override.base_url.rstrip("/"),
            path=target_override.path,
            metrics_release_name=target_override.metrics_release_name,
            endpoint_scope=target_override.endpoint_scope or "external",
        )
        if target_override.enabled()
        else _target_for(
            platform=deployment_profile.spec.platform,
            mode=deployment_profile.spec.mode,
            release_name=release_name,
            namespace=namespace,
            gateway=deployment_profile.spec.gateway,
            path=deployment_profile.spec.endpoint_path,
            repo_ref=repo_ref,
            endpoint_scope=(
                target_override.endpoint_scope or deployment_profile.spec.endpoint_scope
            ),
        )
    )

    deployment = ResolvedDeployment(
        _namespace_explicit=explicit_namespace
        or bool(deployment_profile.spec.namespace),
        platform=deployment_profile.spec.platform,
        mode=deployment_profile.spec.mode,
        namespace=namespace,
        release_name=release_name,
        runtime=runtime,
        model_storage=deployment_profile.spec.model_storage,
        repo_url=deployment_profile.spec.repo_url,
        repo_ref=repo_ref,
        platform_version=platform_version,
        platform_channel=deployment_profile.spec.platform_channel,
        gateway=deployment_profile.spec.gateway,
        scheduler_profile=deployment_profile.spec.scheduler_profile,
        scheduler_image=scheduler_image,
        options=options,
        target=target,
    )

    from .lmcache import configure_lmcache

    deployment = configure_lmcache(
        deployment,
        model_name=model_name,
        namespace=coordination_namespace,
    )
    return deployment


def resolve_run_plan(
    experiment: Experiment, catalog: ProfileCatalog
) -> ResolvedRunPlan:
    deployment_profile_names = normalize_profile_refs(
        experiment.spec.deployment_profile, "spec.deployment_profile"
    )
    benchmark_profile_names = normalize_profile_refs(
        experiment.spec.benchmark_profile, "spec.benchmark_profile"
    )
    metrics_profile_names = normalize_profile_refs(
        experiment.spec.metrics_profile, "spec.metrics_profile"
    )

    if len(deployment_profile_names) != 1:
        raise ValidationError(
            "resolve_run_plan requires exactly one deployment profile"
        )
    if len(benchmark_profile_names) != 1:
        raise ValidationError("resolve_run_plan requires exactly one benchmark profile")
    if len(metrics_profile_names) != 1:
        raise ValidationError("resolve_run_plan requires exactly one metrics profile")

    deployment_profile = catalog.require_deployment(deployment_profile_names[0])
    benchmark_profile = catalog.require_benchmark(benchmark_profile_names[0])
    metrics_profile = catalog.require_metrics(metrics_profile_names[0])
    validate_serving_instrumentation(
        deployment_profile.spec,
        metrics_profile.spec,
        existing_target=experiment.spec.target.enabled(),
    )
    model_names = normalize_model_names(experiment.spec.model.name, "spec.model.name")
    if len(model_names) != 1:
        raise ValidationError("resolve_run_plan requires exactly one model name")
    model_name = model_names[0]

    release_name = _release_name_for(experiment)
    overrides = _merge_model_override(
        experiment.spec.overrides,
        experiment.spec.model_overrides.get(model_name),
    )

    deployment = resolve_deployment(
        deployment_profile,
        model_name=model_name,
        release_name=release_name,
        namespace=experiment.spec.namespace,
        coordination_namespace=experiment.spec.target_cluster.coordination_namespace,
        overrides=overrides,
        target_override=experiment.spec.target,
        profiling=experiment.spec.execution.profiling,
        min_max_model_len=benchmark_profile.spec.requirements.min_max_model_len,
        explicit_namespace=experiment.spec._namespace_explicit,
    )
    inference_sim = is_inference_sim_image(deployment.runtime.image)

    benchmark = deepcopy(benchmark_profile.spec)
    if benchmark.tool == "agentx":
        for field_name in ("rates", "max_requests", "request_type"):
            if getattr(overrides.benchmark, field_name) is not None:
                raise ValidationError(
                    f"benchmark.{field_name} is not supported for agentx; "
                    "use its closed-loop chat replay profile"
                )
    if overrides.benchmark.concurrency is not None:
        concurrency = _scalar_override(
            overrides.benchmark.concurrency,
            "spec.overrides.benchmark.concurrency",
        )
        if benchmark.tool not in {"aiperf", "agentx"}:
            raise ValidationError(
                "benchmark.concurrency is currently supported only for aiperf and agentx"
                + ("; use benchmark.rates" if benchmark.tool == "guidellm" else "")
            )
        getattr(benchmark, benchmark.tool).args["concurrency"] = int(concurrency)
    if overrides.benchmark.rates is not None:
        if benchmark.tool == "guidellm":
            _set_guidellm_load_values(
                benchmark.guidellm.args,
                list(overrides.benchmark.rates),
            )
        elif benchmark.tool == "inference-perf":
            raise ValidationError(
                "benchmark.rates is not supported for inference-perf; "
                "define load.stages in the benchmark profile"
            )
    if overrides.benchmark.max_seconds is not None:
        if benchmark.tool in {"aiperf", "agentx"}:
            getattr(
                benchmark, benchmark.tool
            ).max_seconds = overrides.benchmark.max_seconds
        elif benchmark.tool == "guidellm":
            _set_guidellm_constraint(
                benchmark.guidellm.args,
                kind="max_duration",
                field="seconds",
                value=overrides.benchmark.max_seconds,
            )
        elif benchmark.tool == "inference-perf":
            raise ValidationError(
                "benchmark.max_seconds is not supported for inference-perf; "
                "define load stage durations in the benchmark profile"
            )
    if overrides.benchmark.max_requests is not None:
        if benchmark.tool == "guidellm":
            _set_guidellm_constraint(
                benchmark.guidellm.args,
                kind="max_requests",
                field="count",
                value=overrides.benchmark.max_requests,
            )
        elif benchmark.tool == "inference-perf":
            raise ValidationError(
                "benchmark.max_requests is not supported for inference-perf; "
                "define the workload limit in the benchmark profile"
            )
    if overrides.benchmark.request_type is not None:
        if benchmark.tool == "guidellm":
            _set_guidellm_backend_field(
                benchmark.guidellm.args,
                "request_format",
                overrides.benchmark.request_type,
            )
        elif benchmark.tool == "aiperf":
            _set_aiperf_request_type(
                benchmark.aiperf.args,
                overrides.benchmark.request_type,
            )
        elif benchmark.tool == "inference-perf":
            _set_inference_perf_request_type(
                benchmark.inference_perf.config,
                overrides.benchmark.request_type,
            )
    if overrides.benchmark.env is not None:
        benchmark.env = {
            **benchmark_profile.spec.env,
            **overrides.benchmark.env,
        }
    _validate_benchmark_env(benchmark.env)

    tags = dict(experiment.spec.mlflow.tags)
    external = experiment.spec.target.enabled()
    if external:
        tags[TARGET_SOURCE_TAG] = "external"
    else:
        tags.pop(TARGET_SOURCE_TAG, None)
        tags.setdefault("deployment_type", f"{deployment.platform}-{deployment.mode}")
    tags.setdefault("deployment_profile", deployment_profile.metadata.name)
    tags.setdefault("benchmark_profile", benchmark_profile.metadata.name)
    tags.setdefault("metrics_profile", metrics_profile.metadata.name)
    if inference_sim and not external:
        tags["runtime_kind"] = "inference-sim"
        tags["accelerator"] = "SIMULATED"
        if metrics_profile.spec.tracing.enabled():
            tags["tracing_scope"] = "epp-only"
    if (
        metrics_profile.spec.tracing.enabled()
        or metrics_profile.spec.tracing.scope == "epp"
    ):
        if metrics_profile.spec.tracing.scope == "epp":
            tags["tracing_scope"] = "epp-only"
        tags.setdefault("tracing_mode", metrics_profile.spec.tracing.mode)
        tags.setdefault(
            "tracing_sample_ratio", str(metrics_profile.spec.tracing.sample_ratio)
        )

    model_name_fragment = (
        model_name.lower().replace("/", "-").replace(".", "").strip("-")
    )
    default_experiment_name = (
        f"{model_name_fragment}-{benchmark_profile.metadata.name}"
        if model_name_fragment
        else benchmark_profile.metadata.name
    )
    mlflow = MlflowSpec(
        experiment=experiment.spec.mlflow.experiment.strip() or default_experiment_name,
        version=experiment.spec.mlflow.version.strip(),
        tags=tags,
    )

    plan = ResolvedRunPlan(
        api_version="benchflow.io/v1alpha1",
        kind="RunPlan",
        metadata=experiment.metadata,
        profiles=ProfileRefs(
            deployment=deployment_profile.metadata.name,
            benchmark=benchmark_profile.metadata.name,
            metrics=metrics_profile.metadata.name,
        ),
        execution=experiment.spec.execution,
        target_cluster=experiment.spec.target_cluster,
        model=experiment.spec.model.__class__(name=model_name),
        deployment=deployment,
        benchmark=benchmark,
        metrics=metrics_profile.spec,
        stages=_resolved_stage_spec(
            experiment, metrics_profile.spec, inference_sim=inference_sim
        ),
        mlflow=mlflow,
        service_account=experiment.spec.service_account,
        ttl_seconds_after_finished=experiment.spec.ttl_seconds_after_finished,
    )
    if plan.stages.benchmark:
        validate_replay_target(plan)
        if plan.stages.collect and benchmark.tool in {"aiperf", "agentx"}:
            plan.report_metrics = deepcopy(catalog.aiperf_report_profile())
    from .profiling.nsys import validate as validate_nsys

    validate_nsys(plan)
    from .platforms.options import validate_features

    return validate_features(plan)
