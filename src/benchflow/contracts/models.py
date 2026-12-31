from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from .platform_options import PlatformOptions
    from .replay import ReplayLock


class BenchFlowError(Exception):
    """A failure with a stable code and, when one is known, the command to run next."""

    code = "failed"

    def __init__(
        self, *args: object, code: str | None = None, next_command: str | None = None
    ) -> None:
        super().__init__(*args)
        if code is not None:
            self.code = code
        self.next_command = next_command


class ValidationError(BenchFlowError, ValueError):
    """Raised when a config document is malformed."""

    code = "invalid_input"


_CALL_RANGE_RE = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$")
_CALL_COUNT_RE = re.compile(r"^\s*(\d+)\s*$")
_DURATION_PART_RE = re.compile(r"(?P<value>\d+(?:\.\d+)?)(?P<unit>ms|us|µs|ns|h|m|s)")


def duration_ns(value: str) -> int:
    """Return the nanoseconds in an execution timeout such as 90m or 1h30m."""
    cleaned = str(value).strip().lower()
    parts = list(_DURATION_PART_RE.finditer(cleaned))
    if not parts or "".join(part.group() for part in parts) != cleaned:
        raise ValidationError(
            f"Invalid execution timeout: {value!r}. Use a duration such as 90m or 2h."
        )
    scales = {
        "h": 3_600_000_000_000,
        "m": 60_000_000_000,
        "s": 1_000_000_000,
        "ms": 1_000_000,
        "us": 1000,
        "µs": 1000,
        "ns": 1,
    }
    return int(sum(Decimal(part["value"]) * scales[part["unit"]] for part in parts))


def _require(value: Any, field_name: str) -> Any:
    if value in (None, "", []):
        raise ValidationError(f"missing required field: {field_name}")
    return value


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    raise ValidationError(f"invalid boolean value: {value!r}")


def normalize_call_ranges(value: Any, field_name: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        raise ValidationError(f"{field_name} must not be empty")

    normalized: list[str] = []
    for item in raw.split(","):
        candidate = item.strip()
        if not candidate:
            raise ValidationError(f"{field_name} contains an empty range entry")
        match = _CALL_RANGE_RE.fullmatch(candidate)
        if match is None:
            raise ValidationError(
                f"{field_name} must contain ranges in start-end format, got: {candidate!r}"
            )
        start = int(match.group(1))
        end = int(match.group(2))
        if end < start:
            raise ValidationError(
                f"{field_name} range end must be greater than or equal to start: {candidate!r}"
            )
        normalized.append(f"{start}-{end}")

    if not normalized:
        raise ValidationError(f"{field_name} must contain at least one range")
    return ",".join(normalized)


def normalize_capture_call_count(value: Any, field_name: str) -> str:
    raw = str(value or "").strip()
    match = _CALL_COUNT_RE.fullmatch(raw)
    if match is None:
        raise ValidationError(
            f"{field_name} must be a positive call count when "
            "execution.profiling.idle_seconds is set"
        )
    count = int(match.group(1))
    if count <= 0:
        raise ValidationError(f"{field_name} must be greater than 0")
    return str(count)


def normalize_idle_seconds(value: Any, field_name: str) -> int | None:
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        raise ValidationError(f"{field_name} must be an integer")
    try:
        seconds = int(str(value).strip())
    except ValueError as exc:
        raise ValidationError(f"{field_name} must be an integer") from exc
    if seconds <= 0:
        raise ValidationError(f"{field_name} must be greater than 0")
    return seconds


def sanitize_name(value: str, max_length: int = 42) -> str:
    cleaned = value.lower().replace("/", "-").replace(".", "")
    cleaned = cleaned.strip("-")
    return cleaned[:max_length].rstrip("-")


def scoped_resource_name(owner: str, suffix: str) -> str:
    """Keep the resource purpose and owner identity within a Kubernetes label."""
    candidate = f"{owner}-{suffix}"
    if len(candidate) <= 63:
        return candidate
    digest = hashlib.sha1(candidate.encode("utf-8")).hexdigest()[:10]
    prefix_length = 63 - len(suffix) - len(digest) - 2
    return f"{owner[:prefix_length].rstrip('-')}-{digest}-{suffix}"


def normalize_profile_refs(value: str | list[str], field_name: str) -> list[str]:
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValidationError(f"missing required field: {field_name}")
        return [cleaned]
    if isinstance(value, list):
        cleaned_values = [str(item).strip() for item in value if str(item).strip()]
        if not cleaned_values:
            raise ValidationError(f"missing required field: {field_name}")
        return cleaned_values
    raise ValidationError(
        f"{field_name} must be a string or a list of strings, got: {value!r}"
    )


def normalize_model_names(value: str | list[str], field_name: str) -> list[str]:
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValidationError(f"missing required field: {field_name}")
        return [cleaned]
    if isinstance(value, list):
        cleaned_values = [str(item).strip() for item in value if str(item).strip()]
        if not cleaned_values:
            raise ValidationError(f"missing required field: {field_name}")
        return cleaned_values
    raise ValidationError(
        f"{field_name} must be a string or a list of strings, got: {value!r}"
    )


@dataclass(slots=True)
class Metadata:
    name: str
    labels: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class ModelSpec:
    name: str | list[str]

    def resolved_name(self) -> str:
        if isinstance(self.name, list):
            if len(self.name) != 1:
                raise ValidationError("resolved model name requires exactly one value")
            return self.name[0]
        return self.name

    @property
    def pvc_directory_name(self) -> str:
        return self.resolved_name().replace("/", "-")

    @property
    def resource_name(self) -> str:
        return sanitize_name(self.resolved_name())


@dataclass(slots=True)
class StageSpec:
    download: bool = True
    deploy: bool = True
    benchmark: bool = True
    collect: bool = True
    cleanup: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "StageSpec":
        raw = raw or {}
        return cls(
            download=_as_bool(raw.get("download"), True),
            deploy=_as_bool(raw.get("deploy"), True),
            benchmark=_as_bool(raw.get("benchmark"), True),
            collect=_as_bool(raw.get("collect"), True),
            cleanup=_as_bool(raw.get("cleanup"), True),
        )


@dataclass(slots=True)
class MlflowSpec:
    experiment: str = ""
    version: str = ""
    tags: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "MlflowSpec":
        raw = raw or {}
        tags = {str(key): str(value) for key, value in (raw.get("tags") or {}).items()}
        return cls(
            experiment=str(raw.get("experiment", "") or ""),
            version=str(raw.get("version", "") or ""),
            tags=tags,
        )


@dataclass(slots=True)
class ProfilingSpec:
    enabled: bool = False
    call_ranges: str = "100-150"
    idle_seconds: int | None = None
    backend: str = "torch"
    duration_seconds: int = 30
    start_delay_seconds: int = 0
    rate: int = 100

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "ProfilingSpec":
        raw = raw or {}
        if not isinstance(raw, dict):
            raise ValidationError("execution.profiling must be a mapping")
        backend = str(raw.get("backend", "torch")).strip()
        if backend not in {"torch", "nsys", "py-spy"}:
            raise ValidationError(
                "execution.profiling.backend must be torch, nsys or py-spy"
            )
        delay = raw.get("start_delay_seconds", 0)
        rate = raw.get("rate", 100)
        if (
            isinstance(delay, bool)
            or not isinstance(delay, int)
            or not 0 <= delay <= 86400
        ):
            raise ValidationError(
                "execution.profiling.start_delay_seconds must be an integer from 0 to 86400"
            )
        if isinstance(rate, bool) or not isinstance(rate, int) or not 1 <= rate <= 1000:
            raise ValidationError(
                "execution.profiling.rate must be an integer from 1 to 1000"
            )
        if backend != "py-spy" and (delay != 0 or rate != 100):
            raise ValidationError(
                "start_delay_seconds and rate currently require backend: py-spy"
            )
        # RunPlans serialize the legacy Torch default even for other backends.
        if backend == "py-spy" and (
            raw.get("call_ranges") not in (None, "100-150")
            or raw.get("profiling_ranges") is not None
            or raw.get("idle_seconds") is not None
        ):
            raise ValidationError(
                "py-spy does not support torch call ranges or idle_seconds"
            )
        duration = raw.get("duration_seconds", 30)
        if (
            isinstance(duration, bool)
            or not isinstance(duration, int)
            or not 1 <= duration <= 300
        ):
            raise ValidationError(
                "execution.profiling.duration_seconds must be an integer from 1 to 300"
            )
        if backend == "nsys" and raw.get("idle_seconds") is not None:
            raise ValidationError("nsys profiling does not support idle_seconds")
        call_ranges_raw = raw.get("call_ranges")
        if call_ranges_raw is None and "profiling_ranges" in raw:
            call_ranges_raw = raw.get("profiling_ranges")
        idle_seconds = normalize_idle_seconds(
            raw.get("idle_seconds"),
            "execution.profiling.idle_seconds",
        )
        if idle_seconds is not None and call_ranges_raw is None:
            raise ValidationError(
                "execution.profiling.call_ranges is required when "
                "execution.profiling.idle_seconds is set"
            )
        call_ranges_default = "100-150"
        call_ranges_value = (
            call_ranges_raw if call_ranges_raw is not None else call_ranges_default
        )
        call_ranges = (
            normalize_capture_call_count(
                call_ranges_value,
                "execution.profiling.call_ranges",
            )
            if idle_seconds is not None
            else normalize_call_ranges(
                call_ranges_value,
                "execution.profiling.call_ranges",
            )
        )
        return cls(
            enabled=_as_bool(raw.get("enabled"), False),
            call_ranges=call_ranges,
            idle_seconds=idle_seconds,
            backend=backend,
            duration_seconds=duration,
            start_delay_seconds=delay,
            rate=rate,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        # Keep older sealed plan digests when these backend-specific fields do not apply.
        if self.backend != "py-spy":
            del payload["start_delay_seconds"], payload["rate"]
        return payload


def resource_name(value: object, field_name: str) -> str:
    name = str(value).strip()
    if len(name) > 63 or not re.fullmatch(r"[a-z0-9](?:[-a-z0-9]*[a-z0-9])?", name):
        raise ValidationError(f"{field_name} must be a DNS label")
    return name


def pvc_name(value: object, field_name: str) -> str:
    """PersistentVolumeClaim names use Kubernetes DNS-subdomain syntax."""
    label = r"[a-z0-9](?:[-a-z0-9]*[a-z0-9])?"
    if (
        not isinstance(value, str)
        or len(value) > 253
        or not re.fullmatch(rf"{label}(?:\.{label})*", value)
    ):
        raise ValidationError(
            f"{field_name} must be a Kubernetes PVC name (DNS subdomain)"
        )
    return value


def node_names(values, field):
    if not isinstance(values, list) or not all(
        isinstance(node, str) for node in values
    ):
        raise ValidationError(f"{field} must be a list of Kubernetes hostnames")
    for node in values:
        if len(node) > 253 or not node or node.strip() != node:
            raise ValidationError(f"Invalid hostname in {field}")
        for label in node.split("."):
            resource_name(label, field)
    if len(set(values)) != len(values):
        raise ValidationError(f"Duplicate hostname in {field}")
    return values


@dataclass(slots=True)
class NamespaceResources:
    results_pvc: str = "benchmark-results"
    target_results_pvc: str = "benchmark-results"
    target_service_account: str = "benchflow-runner"
    hf_secret: str = "huggingface-token"
    mlflow_secret: str = "mlflow-ui-auth"
    mlflow_s3_secret: str = "mlflow-s3-secret"

    @classmethod
    def from_dict(cls, raw: dict | None) -> "NamespaceResources":
        raw = raw or {}
        if not isinstance(raw, dict):
            raise ValidationError("namespace resources must be an object")
        unknown = set(raw) - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValidationError(
                f"Unknown namespace resources: {', '.join(sorted(unknown))}"
            )
        return cls(
            **{
                k: pvc_name(v, k)
                if k in {"results_pvc", "target_results_pvc"}
                else resource_name(v, k)
                for k, v in raw.items()
            }
        )


@dataclass(slots=True)
class ExecutionSpec:
    namespace: str = "benchflow"
    _namespace_explicit: bool = field(default=False, repr=False, compare=False)
    mode: str = "parallel"
    timeout: str = "3h"
    priority: int = 0
    verify_completions: bool = True
    profiling: ProfilingSpec = field(default_factory=ProfilingSpec)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "ExecutionSpec":
        raw = raw or {}
        if not isinstance(raw, dict):
            raise ValidationError("execution must be a mapping")
        mode = str(raw.get("mode", "parallel") or "parallel").strip()
        if mode not in {"parallel", "sequential"}:
            raise ValidationError("execution.mode must be one of: parallel, sequential")
        timeout = str(raw.get("timeout", "3h") or "3h").strip()
        duration_ns(timeout)
        priority_raw = raw.get("priority", 0)
        if isinstance(priority_raw, bool) or not isinstance(priority_raw, (int, str)):
            raise ValidationError("execution.priority must be a non-negative integer")
        if isinstance(priority_raw, str) and not re.fullmatch(
            r"[+-]?\d+", priority_raw.strip()
        ):
            raise ValidationError("execution.priority must be a non-negative integer")
        try:
            priority = int(priority_raw)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                "execution.priority must be a non-negative integer"
            ) from exc
        if priority < 0 or priority > 2_147_483_647:
            raise ValidationError("execution.priority must be between 0 and 2147483647")
        return cls(
            namespace=resource_name(
                raw.get("namespace", "benchflow"), "execution.namespace"
            ),
            _namespace_explicit="namespace" in raw,
            mode=mode,
            timeout=timeout,
            priority=priority,
            verify_completions=_as_bool(raw.get("verify_completions"), True),
            profiling=ProfilingSpec.from_dict(raw.get("profiling")),
        )


@dataclass(slots=True)
class ClusterTargetSpec:
    grafana_url: str = ""
    coordination_namespace: str = "benchflow"
    name: str = ""
    kubeconfig: str = ""
    kubeconfig_secret: str = ""
    host_aliases: dict[str, str] = field(default_factory=dict)

    def enabled(self) -> bool:
        return bool(self.kubeconfig or self.kubeconfig_secret)


@dataclass(slots=True)
class ExperimentTargetSpec:
    base_url: str = ""
    path: str = "/v1/models"
    metrics_release_name: str = ""
    endpoint_scope: str = ""

    def enabled(self) -> bool:
        return bool(self.base_url.strip())


@dataclass(slots=True)
class OverrideImagesSpec:
    runtime: str | list[str] | None = None
    scheduler: str | list[str] | None = None


@dataclass(slots=True)
class OverrideScaleSpec:
    replicas: int | list[int] | None = None
    tensor_parallelism: int | list[int] | None = None


@dataclass(slots=True)
class OverrideRuntimeSpec:
    env: dict[str, str] = field(default_factory=dict)
    vllm_args: list[str] | None = None
    vllm_extra_args: list[str] = field(default_factory=list)
    host_paths: list["RuntimeHostPathSpec"] | None = None
    service_account_name: str | None = None
    node_selector: dict[str, str] | None = None
    affinity: dict[str, Any] | None = None
    placement: "RuntimePlacementSpec | None" = None
    tolerations: list[dict[str, Any]] | None = None
    resources: "RuntimeResourcesSpec | None" = None


@dataclass(slots=True)
class OverrideBenchmarkSpec:
    rates: list[int] | None = None
    concurrency: int | list[int] | None = None
    max_seconds: int | None = None
    max_requests: str | None = None
    request_type: str | None = None
    env: dict[str, str] | None = None


@dataclass(slots=True)
class OverrideLlmdSpec:
    repo_ref: str | list[str] | None = None


@dataclass(slots=True)
class OverrideRhoaiSpec:
    enable_auth: bool | None = None


@dataclass(slots=True)
class OverrideSpec:
    images: OverrideImagesSpec = field(default_factory=OverrideImagesSpec)
    scale: OverrideScaleSpec = field(default_factory=OverrideScaleSpec)
    runtime: OverrideRuntimeSpec = field(default_factory=OverrideRuntimeSpec)
    benchmark: OverrideBenchmarkSpec = field(default_factory=OverrideBenchmarkSpec)
    llm_d: OverrideLlmdSpec = field(default_factory=OverrideLlmdSpec)
    rhoai: OverrideRhoaiSpec = field(default_factory=OverrideRhoaiSpec)


@dataclass(slots=True)
class ExperimentSpec:
    model: ModelSpec
    deployment_profile: list[str]
    benchmark_profile: list[str]
    metrics_profile: list[str] = field(default_factory=lambda: ["detailed"])
    namespace: str = "benchflow"
    service_account: str = "benchflow-runner"
    ttl_seconds_after_finished: int = 3600
    stages: StageSpec = field(default_factory=StageSpec)
    mlflow: MlflowSpec = field(default_factory=MlflowSpec)
    execution: ExecutionSpec = field(default_factory=ExecutionSpec)
    target: ExperimentTargetSpec = field(default_factory=ExperimentTargetSpec)
    target_cluster: ClusterTargetSpec = field(default_factory=ClusterTargetSpec)
    overrides: OverrideSpec = field(default_factory=OverrideSpec)
    model_overrides: dict[str, OverrideSpec] = field(default_factory=dict)
    _namespace_explicit: bool = field(default=False, compare=False, repr=False)


@dataclass(slots=True)
class Experiment:
    api_version: str
    kind: str
    metadata: Metadata
    spec: ExperimentSpec


@dataclass(slots=True)
class RuntimeResourcesSpec:
    requests: dict[str, str] = field(default_factory=dict)
    limits: dict[str, str] = field(default_factory=dict)
    remove_requests: list[str] = field(default_factory=list)
    remove_limits: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RuntimePlacementSpec:
    mode: str = ""
    spread_pool: str = ""


@dataclass(slots=True)
class RuntimeHostPathSpec:
    name: str
    host_path: str
    mount_path: str
    type: str = ""
    read_only: bool = False
    cleanup: bool = False


@dataclass(slots=True)
class RuntimePVCMountSpec:
    name: str
    claim_name: str
    mount_path: str
    read_only: bool = False
    create: bool = False
    storage_class_name: str = ""
    size: str = ""
    access_modes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RuntimeArtifactDirectorySpec:
    name: str
    path: str


@dataclass(slots=True)
class RuntimeSpec:
    image: str = ""
    replicas: int = 1
    tensor_parallelism: int = 1
    pipeline_parallelism: int = 1
    vllm_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    shared_memory_size: str = ""
    host_paths: list[RuntimeHostPathSpec] = field(default_factory=list)
    pvc_mounts: list[RuntimePVCMountSpec] = field(default_factory=list)
    artifact_directories: list[RuntimeArtifactDirectorySpec] = field(
        default_factory=list
    )
    service_account_name: str = ""
    node_selector: dict[str, str] = field(default_factory=dict)
    affinity: dict[str, Any] = field(default_factory=dict)
    placement: RuntimePlacementSpec = field(default_factory=RuntimePlacementSpec)
    tolerations: list[dict[str, Any]] = field(default_factory=list)
    image_pull_secrets: list[dict[str, str]] = field(default_factory=list)
    resources: RuntimeResourcesSpec = field(default_factory=RuntimeResourcesSpec)


@dataclass(slots=True)
class ModelStorageSpec:
    pvc_name: str = "models-storage"
    cache_dir: str = "/models"
    mount_path: str = "/model-cache"
    model_subpath: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> ModelStorageSpec:
        if raw is not None and not isinstance(raw, dict):
            raise ValidationError("spec.model_storage must be a mapping")
        raw = raw or {}
        cache_dir = raw.get("cache_dir", "/models")
        mount_path = raw.get("mount_path", "/model-cache")
        model_subpath = raw.get("model_subpath")
        if model_subpath is None:
            model_subpath = ""
        for field_name, path in (
            ("cache_dir", cache_dir),
            ("mount_path", mount_path),
            ("model_subpath", model_subpath),
        ):
            if (
                not isinstance(path, str)
                or "\\" in path
                or any(ord(char) < 32 or ord(char) == 127 for char in path)
            ):
                raise ValidationError(
                    f"spec.model_storage.{field_name} must be a valid POSIX path"
                )
            if field_name == "model_subpath" and path in {"", "."}:
                continue
            relative = path if field_name == "model_subpath" else path.strip("/")
            if relative and any(
                part in {"", ".", ".."} for part in relative.split("/")
            ):
                raise ValidationError(
                    f"spec.model_storage.{field_name} must stay within its storage root"
                )
        if not mount_path.startswith("/"):
            raise ValidationError("spec.model_storage.mount_path must be absolute")
        return cls(
            pvc_name=pvc_name(
                raw.get("pvc_name", "models-storage"), "model_storage.pvc_name"
            ),
            cache_dir=cache_dir,
            mount_path=mount_path,
            model_subpath=model_subpath,
        )


def model_storage_relative_path(storage: ModelStorageSpec, model: ModelSpec) -> str:
    """Return the model path relative to the root of its storage volume."""
    cache_dir = storage.cache_dir.strip("/")
    model_subpath = storage.model_subpath or model.pvc_directory_name
    if model_subpath == ".":
        return cache_dir
    return "/".join(part for part in (cache_dir, model_subpath) if part)


@dataclass(slots=True)
class DeploymentProfileSpec:
    platform: str
    mode: str
    runtime: RuntimeSpec = field(default_factory=RuntimeSpec)
    model_storage: ModelStorageSpec = field(default_factory=ModelStorageSpec)
    namespace: str | None = None
    repo_url: str = "https://github.com/llm-d/llm-d.git"
    repo_ref: str = "main"
    platform_version: str = ""
    platform_channel: str = ""
    gateway: str = "istio"
    endpoint_path: str = "/v1/models"
    endpoint_scope: str = "external"
    scheduler_profile: str = ""
    scheduler_image: str = ""
    options: PlatformOptions = field(default_factory=dict)


@dataclass(slots=True)
class DeploymentProfile:
    api_version: str
    kind: str
    metadata: Metadata
    spec: DeploymentProfileSpec


@dataclass(slots=True)
class BenchmarkRequirementsSpec:
    min_max_model_len: int | None = None


@dataclass(slots=True)
class GuidellmBenchmarkSpec:
    args: dict[str, Any] = field(default_factory=dict)
    pre_warmup: "GuidellmPreWarmupSpec" = field(
        default_factory=lambda: GuidellmPreWarmupSpec()
    )
    replay: "GuidellmReplaySpec | None" = None


@dataclass(slots=True)
class GuidellmReplaySpec:
    rate: float
    duration_seconds: float
    tokenizer_revision: str
    drain_seconds: float = 120.0
    max_start_lag_seconds: float = 0.1


@dataclass(slots=True)
class GuidellmPreWarmupSpec:
    enabled: bool = False
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AiperfBenchmarkSpec:
    args: dict[str, Any] = field(default_factory=dict)
    dataset_url: str = ""
    dataset_name: str = ""
    dataset_cap: int | None = None
    max_seconds: int = 7200


@dataclass(slots=True)
class InferencePerfBenchmarkSpec:
    """Native Inference Perf configuration, excluding BenchFlow-owned wiring."""

    config: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class BenchmarkProfileSpec:
    tool: str = "guidellm"
    env: dict[str, str] = field(default_factory=dict)
    guidellm: GuidellmBenchmarkSpec = field(default_factory=GuidellmBenchmarkSpec)
    aiperf: AiperfBenchmarkSpec = field(default_factory=AiperfBenchmarkSpec)
    # AgentX uses the same CLI/export contract, in an isolated Python environment.
    agentx: AiperfBenchmarkSpec = field(default_factory=AiperfBenchmarkSpec)
    inference_perf: InferencePerfBenchmarkSpec = field(
        default_factory=InferencePerfBenchmarkSpec
    )
    requirements: BenchmarkRequirementsSpec = field(
        default_factory=BenchmarkRequirementsSpec
    )


@dataclass(slots=True)
class BenchmarkProfile:
    api_version: str
    kind: str
    metadata: Metadata
    spec: BenchmarkProfileSpec


@dataclass(slots=True)
class TracingSpec:
    mode: str = "off"
    sample_ratio: float = 0.1
    scope: str = "deployment"

    def enabled(self) -> bool:
        return self.mode != "off"

    def detailed(self) -> bool:
        return self.mode == "detailed"


@dataclass(slots=True)
class EppPprofSpec:
    start_delay_seconds: int = 60
    cpu_duration_seconds: int = 30
    collect_heap: bool = True


@dataclass(slots=True)
class ServingInstrumentation:
    tracing: TracingSpec = field(default_factory=TracingSpec)
    epp_pprof: EppPprofSpec | None = None


@dataclass(slots=True)
class MetricsProfileSpec:
    prometheus_url: str
    query_step: str
    query_timeout: str
    verify_tls: bool = False
    queries: dict[str, str] = field(default_factory=dict)
    tracing: TracingSpec = field(default_factory=TracingSpec)
    epp_pprof: EppPprofSpec | None = None


@dataclass(slots=True)
class MetricsProfile:
    api_version: str
    kind: str
    metadata: Metadata
    spec: MetricsProfileSpec


@dataclass(slots=True)
class TargetSpec:
    discovery: str
    base_url: str = ""
    resource_kind: str = ""
    resource_name: str = ""
    path: str = "/v1/models"
    metrics_release_name: str = ""
    endpoint_scope: str = "external"

    def scoped_release_name(self, default: str) -> str:
        return str(self.metrics_release_name or "").strip() or default


@dataclass(slots=True)
class ResolvedDeployment:
    platform: str
    mode: str
    namespace: str
    release_name: str
    runtime: RuntimeSpec
    model_storage: ModelStorageSpec
    repo_url: str
    repo_ref: str
    platform_version: str
    platform_channel: str
    gateway: str
    scheduler_profile: str
    scheduler_image: str
    options: PlatformOptions
    target: TargetSpec
    _namespace_explicit: bool = field(default=False, compare=False, repr=False)


@dataclass(slots=True)
class ProfileRefs:
    deployment: str
    benchmark: str
    metrics: str | None


@dataclass(slots=True)
class ResolvedRunPlan:
    api_version: str
    kind: str
    metadata: Metadata
    profiles: ProfileRefs
    execution: ExecutionSpec
    target_cluster: ClusterTargetSpec
    model: ModelSpec
    deployment: ResolvedDeployment
    benchmark: BenchmarkProfileSpec
    metrics: MetricsProfileSpec | ServingInstrumentation
    stages: StageSpec
    mlflow: MlflowSpec
    service_account: str
    ttl_seconds_after_finished: int
    resources: NamespaceResources = field(default_factory=NamespaceResources)

    replay: ReplayLock | None = None
    report_metrics: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["execution"].pop("_namespace_explicit", None)
        payload["execution"]["profiling"] = self.execution.profiling.to_dict()
        payload["deployment"].pop("_namespace_explicit", None)
        if isinstance(self.metrics, ServingInstrumentation):
            payload["instrumentation"] = payload.pop("metrics")
            if self.profiles.metrics is None:
                del payload["profiles"]["metrics"]
        if self.report_metrics is None:
            del payload["report_metrics"]
        if self.replay is None:
            del payload["replay"]
        else:
            from .replay import bind_wire_digest

            bind_wire_digest(payload)
        return payload

    def collection_profile(self) -> MetricsProfile:
        if (
            not isinstance(self.metrics, MetricsProfileSpec)
            or not self.metrics.prometheus_url
            or not self.profiles.metrics
        ):
            raise ValidationError(
                "This RunPlan has no Prometheus collection configuration. "
                "Run bflow collect metrics with --metrics-profile and --bundle to select queries separately."
            )
        return MetricsProfile(
            self.api_version,
            "MetricsProfile",
            Metadata(self.profiles.metrics),
            self.metrics,
        )


def parse_metadata(raw: dict[str, Any]) -> Metadata:
    metadata = raw.get("metadata") or {}
    return Metadata(
        name=str(_require(metadata.get("name"), "metadata.name")),
        labels={
            str(key): str(value)
            for key, value in (metadata.get("labels") or {}).items()
        },
    )


def parse_model_spec(raw: dict[str, Any]) -> ModelSpec:
    name = raw.get("name")
    if isinstance(name, str):
        cleaned = str(_require(name, "spec.model.name")).strip()
        return ModelSpec(name=cleaned)
    return ModelSpec(name=normalize_model_names(name, "spec.model.name"))
