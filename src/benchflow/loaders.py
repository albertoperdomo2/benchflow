from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


from .llmd_layout import validate_repo_ref
from .platforms.options import platform_options
from .config.schema import REGISTRATION_FIELDS, validate_experiment_fields
from .config.profiles import (
    AIPERF_REPORT_PROFILE,
    documents,
    file_document,
    named_document,
    read_mapping,
    unknown_profile,
)
from .contracts.deployment import (
    DeploymentRequest,
    DeploymentSource,
    ServingInstrumentation,
)
from .contracts.models import (
    NamespaceResources,
    resource_name,
    AiperfBenchmarkSpec,
    InferencePerfBenchmarkSpec,
    BenchmarkProfile,
    BenchmarkRequirementsSpec,
    BenchmarkProfileSpec,
    ClusterTargetSpec,
    DeploymentProfile,
    DeploymentProfileSpec,
    ExecutionSpec,
    Experiment,
    ExperimentSpec,
    ExperimentTargetSpec,
    GuidellmBenchmarkSpec,
    GuidellmPreWarmupSpec,
    GuidellmReplaySpec,
    MetricsProfile,
    MetricsProfileSpec,
    MlflowSpec,
    ModelStorageSpec,
    OverrideBenchmarkSpec,
    OverrideImagesSpec,
    OverrideLlmdSpec,
    OverrideRhoaiSpec,
    OverrideRuntimeSpec,
    OverrideScaleSpec,
    OverrideSpec,
    ProfileRefs,
    ResolvedDeployment,
    ResolvedRunPlan,
    RuntimeArtifactDirectorySpec,
    RuntimeHostPathSpec,
    RuntimePlacementSpec,
    RuntimePVCMountSpec,
    RuntimeResourcesSpec,
    RuntimeSpec,
    StageSpec,
    TargetSpec,
    EppPprofSpec,
    TracingSpec,
    ValidationError,
    _require,
    _as_bool,
    normalize_model_names,
    normalize_profile_refs,
    parse_metadata,
    parse_model_spec,
)

_AIPERF_REQUIRED_FIELDS = {"endpoint_type"}
_AIPERF_RESERVED_FIELDS = {"dataset_url", "dataset_name", "dataset_cap", "max_seconds"}
_GUIDELLM_RESERVED_FIELDS = {"pre_warmup", "replay"}
_HOST_PATH_TYPES = {
    "",
    "DirectoryOrCreate",
    "Directory",
    "FileOrCreate",
    "File",
    "Socket",
    "CharDevice",
    "BlockDevice",
}
_RESERVED_RUNTIME_VOLUME_NAMES = {"dshm", "model-storage", "vllm-profiler"}
_HOST_PATH_RESERVED_VOLUME_NAMES = _RESERVED_RUNTIME_VOLUME_NAMES
_KUBERNETES_VOLUME_NAME_RE = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")


def _string_or_list(raw: Any, field_name: str) -> str | list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        return cleaned or None
    if isinstance(raw, list):
        values = [str(item).strip() for item in raw if str(item).strip()]
        if not values:
            raise ValidationError(f"{field_name} must not be an empty list")
        return values
    raise ValidationError(
        f"{field_name} must be a string or list of strings, got: {raw!r}"
    )


def _string_list(raw: Any, field_name: str) -> list[str] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValidationError(f"{field_name} must be a list of strings")
    return [str(item).strip() for item in raw if str(item).strip()]


def _int_or_list(raw: Any, field_name: str) -> int | list[int] | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValidationError(f"{field_name} must be an integer or list of integers")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, list):
        try:
            values = [int(item) for item in raw]
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"{field_name} must be a list of integers, got: {raw!r}"
            ) from exc
        if not values:
            raise ValidationError(f"{field_name} must not be an empty list")
        return values
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"{field_name} must be an integer or list of integers, got: {raw!r}"
        ) from exc


def _positive_int_or_list(
    raw: Any, field_name: str, *, allow_repeats: bool = False
) -> int | list[int] | None:
    value = _int_or_list(raw, field_name)
    if value is None:
        return None
    values = value if isinstance(value, list) else [value]
    if any(item <= 0 for item in values):
        raise ValidationError(f"{field_name} must contain only positive integers")
    if not allow_repeats and len(values) != len(set(values)):
        raise ValidationError(f"{field_name} must not contain duplicate values")
    return value


def _int_list(raw: Any, field_name: str) -> list[int] | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValidationError(f"{field_name} must be an integer or list of integers")
    if isinstance(raw, int):
        if raw <= 0:
            raise ValidationError(f"{field_name} must contain only positive integers")
        return [raw]
    if isinstance(raw, list):
        try:
            values = [int(item) for item in raw]
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"{field_name} must be a list of integers, got: {raw!r}"
            ) from exc
        if not values:
            raise ValidationError(f"{field_name} must not be an empty list")
        if any(value <= 0 for value in values):
            raise ValidationError(f"{field_name} must contain only positive integers")
        return values
    try:
        parsed = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"{field_name} must be an integer or list of integers, got: {raw!r}"
        ) from exc
    if parsed <= 0:
        raise ValidationError(f"{field_name} must contain only positive integers")
    return [parsed]


def _positive_int(raw: Any, field_name: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValidationError(f"{field_name} must be a positive integer")
    try:
        parsed = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{field_name} must be a positive integer") from exc
    if parsed <= 0:
        raise ValidationError(f"{field_name} must be a positive integer")
    return parsed


def _retention_seconds(value: object) -> int:
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]+", str(value)):
        raise ValidationError(
            "ttl_seconds_after_finished must be a nonnegative integer"
        )
    return int(value)


def _optional_positive_int(raw: Any, field_name: str) -> int | None:
    if raw is None or str(raw).strip() == "":
        return None
    return _positive_int(raw, field_name)


def _reject_removed_runtime_security_fields(raw: Any, field_name: str) -> None:
    if not isinstance(raw, dict):
        return
    removed = [field for field in ("fs_group", "supplemental_groups") if field in raw]
    if removed:
        fields = ", ".join(f"{field_name}.{field}" for field in removed)
        raise ValidationError(
            f"{fields} are no longer supported; BenchFlow derives OpenShift "
            "runtime UID, groups, and MCS labels automatically"
        )


def _raw_value(raw: Any) -> Any | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        return cleaned or None
    if isinstance(raw, (dict, list)):
        return json.dumps(raw, separators=(",", ":"))
    return raw


def _passthrough_value(raw: Any, field_name: str) -> Any | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        return cleaned or None
    if isinstance(raw, (dict, list, bool, int, float)):
        return raw
    raise ValidationError(f"{field_name} has unsupported value: {raw!r}")


def _nonempty_string(raw: Any, field_name: str) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip()
    if not cleaned:
        raise ValidationError(f"{field_name} must not be empty")
    return cleaned


def _optional_string(raw: Any) -> str:
    if raw is None:
        return ""
    return str(raw).strip()


def _string_mapping(raw: Any, field_name: str) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValidationError(f"{field_name} must be a mapping")
    return {
        str(key): str(value)
        for key, value in raw.items()
        if str(key).strip() and str(value).strip()
    }


def _mapping(raw: Any, field_name: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValidationError(f"{field_name} must be a mapping")
    return dict(raw)


def _resource_mapping(raw: Any, field_name: str) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValidationError(f"{field_name} must be a mapping")
    values: dict[str, str] = {}
    for key, value in raw.items():
        cleaned_key = str(key).strip()
        cleaned_value = str(value).strip()
        if cleaned_key and cleaned_value:
            values[cleaned_key] = cleaned_value
    return values


def _resource_key_list(raw: Any, field_name: str) -> list[str]:
    values = _string_list(raw, field_name)
    if values is None:
        return []
    return list(dict.fromkeys(values))


def _runtime_resources_from_dict(
    raw: dict[str, Any] | None, field_name: str
) -> RuntimeResourcesSpec:
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ValidationError(f"{field_name} must be a mapping")
    requests = _resource_mapping(raw.get("requests"), f"{field_name}.requests")
    limits = _resource_mapping(raw.get("limits"), f"{field_name}.limits")
    remove_requests = _resource_key_list(
        raw.get("remove_requests"), f"{field_name}.remove_requests"
    )
    remove_limits = _resource_key_list(
        raw.get("remove_limits"), f"{field_name}.remove_limits"
    )
    request_conflicts = sorted(set(requests).intersection(remove_requests))
    limit_conflicts = sorted(set(limits).intersection(remove_limits))
    if request_conflicts:
        conflicts = ", ".join(request_conflicts)
        raise ValidationError(
            f"{field_name} cannot set and remove request resources: {conflicts}"
        )
    if limit_conflicts:
        conflicts = ", ".join(limit_conflicts)
        raise ValidationError(
            f"{field_name} cannot set and remove limit resources: {conflicts}"
        )
    return RuntimeResourcesSpec(
        requests=requests,
        limits=limits,
        remove_requests=remove_requests,
        remove_limits=remove_limits,
    )


def _runtime_placement_from_dict(
    raw: dict[str, Any] | None, field_name: str
) -> RuntimePlacementSpec:
    if raw is None:
        return RuntimePlacementSpec()
    if not isinstance(raw, dict):
        raise ValidationError(f"{field_name} must be a mapping")
    mode = str(raw.get("mode", "") or "").strip()
    spread_pool = str(raw.get("spread_pool", "") or "").strip()
    allowed_modes = {
        "same-node",
        "node-exclusive",
        "topology-spread",
    }
    if mode and mode not in allowed_modes:
        allowed = ", ".join(sorted(allowed_modes))
        raise ValidationError(f"{field_name}.mode must be one of: {allowed}")
    if mode in {"same-node", "node-exclusive", "topology-spread"} and not spread_pool:
        raise ValidationError(
            f"{field_name}.spread_pool is required when mode is '{mode}'"
        )
    if spread_pool and not mode:
        raise ValidationError(f"{field_name}.mode is required when spread_pool is set")
    return RuntimePlacementSpec(mode=mode, spread_pool=spread_pool)


def _runtime_host_paths_from_dict(
    raw: Any, field_name: str
) -> list[RuntimeHostPathSpec]:
    entries = _mapping_list(raw, field_name)
    host_paths: list[RuntimeHostPathSpec] = []
    names: set[str] = set()
    mount_paths: set[str] = set()
    for index, item in enumerate(entries):
        item_field = f"{field_name}[{index}]"
        name = _nonempty_string(item.get("name"), f"{item_field}.name")
        host_path = _nonempty_string(item.get("host_path"), f"{item_field}.host_path")
        mount_path = _nonempty_string(
            item.get("mount_path"), f"{item_field}.mount_path"
        )
        if name is None:
            raise ValidationError(f"{item_field}.name is required")
        if host_path is None:
            raise ValidationError(f"{item_field}.host_path is required")
        if mount_path is None:
            raise ValidationError(f"{item_field}.mount_path is required")
        if len(name) > 63 or not _KUBERNETES_VOLUME_NAME_RE.match(name):
            raise ValidationError(
                f"{item_field}.name must be a valid Kubernetes volume name"
            )
        if name in _HOST_PATH_RESERVED_VOLUME_NAMES:
            raise ValidationError(
                f"{item_field}.name uses reserved BenchFlow volume name {name!r}"
            )
        if name in names:
            raise ValidationError(f"{item_field}.name duplicates host path {name!r}")
        if not host_path.startswith("/"):
            raise ValidationError(f"{item_field}.host_path must be an absolute path")
        if not mount_path.startswith("/"):
            raise ValidationError(f"{item_field}.mount_path must be an absolute path")
        if mount_path in mount_paths:
            raise ValidationError(
                f"{item_field}.mount_path duplicates mount path {mount_path!r}"
            )
        host_path_type = str(item.get("type", "") or "").strip()
        if host_path_type not in _HOST_PATH_TYPES:
            allowed = ", ".join(value for value in sorted(_HOST_PATH_TYPES) if value)
            raise ValidationError(f"{item_field}.type must be one of: {allowed}")
        host_paths.append(
            RuntimeHostPathSpec(
                name=name,
                host_path=host_path,
                mount_path=mount_path,
                type=host_path_type,
                read_only=_as_bool(item.get("read_only"), False),
                cleanup=_as_bool(item.get("cleanup"), False),
            )
        )
        names.add(name)
        mount_paths.add(mount_path)
    return host_paths


def _runtime_pvc_mounts_from_dict(
    raw: Any, field_name: str
) -> list[RuntimePVCMountSpec]:
    entries = _mapping_list(raw, field_name)
    pvc_mounts: list[RuntimePVCMountSpec] = []
    names: set[str] = set()
    mount_paths: set[str] = set()
    for index, item in enumerate(entries):
        item_field = f"{field_name}[{index}]"
        name = _nonempty_string(item.get("name"), f"{item_field}.name")
        claim_name = _nonempty_string(
            item.get("claim_name") or item.get("pvc_name"),
            f"{item_field}.claim_name",
        )
        mount_path = _nonempty_string(
            item.get("mount_path"), f"{item_field}.mount_path"
        )
        if name is None:
            raise ValidationError(f"{item_field}.name is required")
        if claim_name is None:
            raise ValidationError(f"{item_field}.claim_name is required")
        if mount_path is None:
            raise ValidationError(f"{item_field}.mount_path is required")
        if len(name) > 63 or not _KUBERNETES_VOLUME_NAME_RE.match(name):
            raise ValidationError(
                f"{item_field}.name must be a valid Kubernetes volume name"
            )
        if name in _RESERVED_RUNTIME_VOLUME_NAMES:
            raise ValidationError(
                f"{item_field}.name uses reserved BenchFlow volume name {name!r}"
            )
        if name in names:
            raise ValidationError(f"{item_field}.name duplicates PVC mount {name!r}")
        if len(claim_name) > 253 or not _KUBERNETES_VOLUME_NAME_RE.match(claim_name):
            raise ValidationError(
                f"{item_field}.claim_name must be a valid Kubernetes PVC name"
            )
        if not mount_path.startswith("/"):
            raise ValidationError(f"{item_field}.mount_path must be an absolute path")
        if mount_path in mount_paths:
            raise ValidationError(
                f"{item_field}.mount_path duplicates mount path {mount_path!r}"
            )

        create = _as_bool(item.get("create"), False)
        storage_class_name = str(
            item.get("storage_class_name") or item.get("storage_class") or ""
        ).strip()
        size = str(item.get("size") or "").strip()
        access_modes_raw = item.get("access_modes")
        if access_modes_raw is None and item.get("access_mode") is not None:
            access_modes_raw = [item.get("access_mode")]
        access_modes = [
            _nonempty_string(value, f"{item_field}.access_modes[]") or ""
            for value in (access_modes_raw or [])
        ]
        access_modes = [value for value in access_modes if value]
        if create:
            if not size:
                raise ValidationError(f"{item_field}.size is required when create=true")
            if not access_modes:
                raise ValidationError(
                    f"{item_field}.access_modes is required when create=true"
                )

        pvc_mounts.append(
            RuntimePVCMountSpec(
                name=name,
                claim_name=claim_name,
                mount_path=mount_path,
                read_only=_as_bool(item.get("read_only"), False),
                create=create,
                storage_class_name=storage_class_name,
                size=size,
                access_modes=access_modes,
            )
        )
        names.add(name)
        mount_paths.add(mount_path)
    return pvc_mounts


def _runtime_artifact_directories_from_dict(
    raw: Any, field_name: str
) -> list[RuntimeArtifactDirectorySpec]:
    entries = _mapping_list(raw, field_name)
    artifact_directories: list[RuntimeArtifactDirectorySpec] = []
    names: set[str] = set()
    paths: set[str] = set()
    forbidden_paths = {"/", "/var/run/secrets", "/run/secrets"}
    for index, item in enumerate(entries):
        item_field = f"{field_name}[{index}]"
        name = _nonempty_string(item.get("name"), f"{item_field}.name")
        path = _nonempty_string(item.get("path"), f"{item_field}.path")
        if name is None:
            raise ValidationError(f"{item_field}.name is required")
        if path is None:
            raise ValidationError(f"{item_field}.path is required")
        if len(name) > 63 or not _KUBERNETES_VOLUME_NAME_RE.match(name):
            raise ValidationError(
                f"{item_field}.name must be a valid Kubernetes-style name"
            )
        if name in names:
            raise ValidationError(
                f"{item_field}.name duplicates artifact directory {name!r}"
            )
        if not path.startswith("/"):
            raise ValidationError(f"{item_field}.path must be an absolute path")
        path_parts = [part for part in path.split("/") if part]
        if ".." in path_parts:
            raise ValidationError(f"{item_field}.path must not contain '..'")
        normalized_path = "/" + "/".join(path_parts)
        if normalized_path in forbidden_paths or any(
            normalized_path.startswith(f"{prefix}/")
            for prefix in forbidden_paths
            if prefix != "/"
        ):
            raise ValidationError(
                f"{item_field}.path must not target a root or runtime secret directory"
            )
        if normalized_path in paths:
            raise ValidationError(
                f"{item_field}.path duplicates artifact path {normalized_path!r}"
            )
        artifact_directories.append(
            RuntimeArtifactDirectorySpec(name=name, path=normalized_path)
        )
        names.add(name)
        paths.add(normalized_path)
    return artifact_directories


def _mapping_list(raw: Any, field_name: str) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValidationError(f"{field_name} must be a list")
    values: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValidationError(f"{field_name}[{index}] must be a mapping")
        values.append(dict(item))
    return values


def _local_object_reference_list(raw: Any, field_name: str) -> list[dict[str, str]]:
    values = _mapping_list(raw, field_name)
    refs: list[dict[str, str]] = []
    for index, item in enumerate(values):
        name = str(item.get("name", "") or "").strip()
        if not name:
            raise ValidationError(f"{field_name}[{index}].name must not be empty")
        refs.append({"name": name})
    return refs


def _overrides_from_dict(
    raw: dict[str, Any] | None, *, field_name: str = "spec.overrides"
) -> OverrideSpec:
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ValidationError(f"{field_name} must be a mapping")
    images = raw.get("images") or {}
    scale = raw.get("scale") or {}
    runtime = raw.get("runtime") or {}
    _reject_removed_runtime_security_fields(runtime, f"{field_name}.runtime")
    benchmark = raw.get("benchmark") or {}
    llm_d = raw.get("llm_d") or {}
    rhoai = raw.get("rhoai") or {}

    return OverrideSpec(
        images=OverrideImagesSpec(
            runtime=_string_or_list(
                images.get("runtime"), f"{field_name}.images.runtime"
            ),
            scheduler=_string_or_list(
                images.get("scheduler"), f"{field_name}.images.scheduler"
            ),
        ),
        scale=OverrideScaleSpec(
            replicas=_positive_int_or_list(
                scale.get("replicas"),
                f"{field_name}.scale.replicas",
                allow_repeats=True,
            ),
            tensor_parallelism=_positive_int_or_list(
                scale.get("tensor_parallelism"),
                f"{field_name}.scale.tensor_parallelism",
                allow_repeats=True,
            ),
        ),
        runtime=OverrideRuntimeSpec(
            env={
                str(key): str(value)
                for key, value in (runtime.get("env") or {}).items()
            },
            vllm_args=(
                _string_list(
                    runtime.get("vllm_args"), f"{field_name}.runtime.vllm_args"
                )
                if "vllm_args" in runtime
                else None
            ),
            vllm_extra_args=(
                _string_list(
                    runtime.get("vllm_extra_args"),
                    f"{field_name}.runtime.vllm_extra_args",
                )
                or []
            ),
            host_paths=(
                _runtime_host_paths_from_dict(
                    runtime.get("host_paths"), f"{field_name}.runtime.host_paths"
                )
                if "host_paths" in runtime
                else None
            ),
            service_account_name=(
                _nonempty_string(
                    runtime.get("service_account_name"),
                    f"{field_name}.runtime.service_account_name",
                )
                if "service_account_name" in runtime
                else None
            ),
            node_selector=(
                _string_mapping(
                    runtime.get("node_selector"),
                    f"{field_name}.runtime.node_selector",
                )
                if "node_selector" in runtime
                else None
            ),
            affinity=(
                _mapping(runtime.get("affinity"), f"{field_name}.runtime.affinity")
                if "affinity" in runtime
                else None
            ),
            placement=(
                _runtime_placement_from_dict(
                    runtime.get("placement"), f"{field_name}.runtime.placement"
                )
                if "placement" in runtime
                else None
            ),
            tolerations=(
                _mapping_list(
                    runtime.get("tolerations"),
                    f"{field_name}.runtime.tolerations",
                )
                if "tolerations" in runtime
                else None
            ),
            resources=(
                _runtime_resources_from_dict(
                    runtime.get("resources"), f"{field_name}.runtime.resources"
                )
                if "resources" in runtime
                else None
            ),
        ),
        benchmark=OverrideBenchmarkSpec(
            rates=_int_list(benchmark.get("rates"), f"{field_name}.benchmark.rates"),
            concurrency=_positive_int_or_list(
                benchmark.get("concurrency"),
                f"{field_name}.benchmark.concurrency",
            ),
            max_seconds=_positive_int(
                benchmark.get("max_seconds"),
                f"{field_name}.benchmark.max_seconds",
            ),
            max_requests=_nonempty_string(
                benchmark.get("max_requests"),
                f"{field_name}.benchmark.max_requests",
            ),
            request_type=_nonempty_string(
                benchmark.get("request_type"),
                f"{field_name}.benchmark.request_type",
            ),
            env=(
                _string_mapping(
                    benchmark.get("env"),
                    f"{field_name}.benchmark.env",
                )
                if "env" in benchmark
                else None
            ),
        ),
        llm_d=OverrideLlmdSpec(
            repo_ref=_string_or_list(
                llm_d.get("repo_ref"), f"{field_name}.llm_d.repo_ref"
            )
        ),
        rhoai=OverrideRhoaiSpec(
            enable_auth=(
                _as_bool(rhoai.get("enable_auth"), False)
                if "enable_auth" in rhoai
                else None
            )
        ),
    )


def _reject_model_override_axes(override: OverrideSpec, *, field_name: str) -> None:
    axis_fields = {
        "images.runtime": override.images.runtime,
        "images.scheduler": override.images.scheduler,
        "scale.replicas": override.scale.replicas,
        "scale.tensor_parallelism": override.scale.tensor_parallelism,
        "benchmark.concurrency": override.benchmark.concurrency,
        "llm_d.repo_ref": override.llm_d.repo_ref,
    }
    for suffix, value in axis_fields.items():
        if isinstance(value, list):
            raise ValidationError(
                f"{field_name}.{suffix} must be a scalar; "
                "model_overrides do not define matrix axes"
            )


def _model_overrides_from_dict(raw: Any) -> dict[str, OverrideSpec]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValidationError("spec.model_overrides must be a mapping")
    overrides: dict[str, OverrideSpec] = {}
    for model_name, override_raw in raw.items():
        cleaned_model_name = str(model_name).strip()
        if not cleaned_model_name:
            raise ValidationError("spec.model_overrides keys must not be empty")
        field_name = f"spec.model_overrides.{cleaned_model_name}"
        override = _overrides_from_dict(
            override_raw,
            field_name=field_name,
        )
        _reject_model_override_axes(override, field_name=field_name)
        overrides[cleaned_model_name] = override
    return overrides


def _target_cluster_from_dict(raw: dict[str, Any] | None) -> ClusterTargetSpec:
    raw = raw or {}
    host_aliases_raw = raw.get("host_aliases") or {}
    if not isinstance(host_aliases_raw, dict):
        raise ValidationError("target_cluster.host_aliases must be a mapping")
    return ClusterTargetSpec(
        grafana_url=str(raw.get("grafana_url") or ""),
        name=str(raw.get("name") or ""),
        coordination_namespace=str(raw.get("coordination_namespace") or "benchflow"),
        kubeconfig=str(raw.get("kubeconfig", "") or ""),
        kubeconfig_secret=str(raw.get("kubeconfig_secret", "") or ""),
        host_aliases={
            str(hostname).strip(): str(ip_address).strip()
            for hostname, ip_address in host_aliases_raw.items()
            if str(hostname).strip() and str(ip_address).strip()
        },
    )


def _endpoint_scope(raw: object, field_name: str, *, default: str = "external") -> str:
    value = str(raw or default).strip() or default
    if not value:
        return ""
    if value not in {"external", "internal"}:
        raise ValidationError(f"{field_name} must be 'external' or 'internal'")
    return value


def _experiment_target_from_dict(raw: dict[str, Any] | None) -> ExperimentTargetSpec:
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ValidationError("target must be a mapping")
    base_url = str(raw.get("base_url", "") or "").strip()
    path = str(raw.get("path", "/v1/models") or "/v1/models").strip()
    metrics_release_name = str(raw.get("metrics_release_name", "") or "").strip()
    endpoint_scope = _endpoint_scope(
        raw.get("endpoint_scope"), "target.endpoint_scope", default=""
    )
    if not path:
        raise ValidationError("target.path must not be empty")
    if raw and not base_url and set(raw) - {"endpoint_scope"}:
        raise ValidationError("target.base_url must not be empty")
    return ExperimentTargetSpec(
        base_url=base_url,
        path=path,
        metrics_release_name=metrics_release_name,
        endpoint_scope=endpoint_scope,
    )


load_yaml_file = read_mapping


def _runtime_from_dict(raw: dict[str, Any] | None) -> RuntimeSpec:
    raw = raw or {}
    _reject_removed_runtime_security_fields(raw, "spec.runtime")
    env = {str(key): str(value) for key, value in (raw.get("env") or {}).items()}
    image_pull_secrets = raw.get("image_pull_secrets")
    if image_pull_secrets is None:
        image_pull_secrets = raw.get("imagePullSecrets")
    return RuntimeSpec(
        image=str(raw.get("image", "")),
        replicas=_positive_int(raw.get("replicas", 1), "spec.runtime.replicas") or 1,
        tensor_parallelism=(
            _positive_int(
                raw.get("tensor_parallelism", 1), "spec.runtime.tensor_parallelism"
            )
            or 1
        ),
        pipeline_parallelism=(
            _positive_int(
                raw.get("pipeline_parallelism", 1),
                "spec.runtime.pipeline_parallelism",
            )
            or 1
        ),
        vllm_args=[str(item) for item in (raw.get("vllm_args") or [])],
        env=env,
        shared_memory_size=_optional_string(raw.get("shared_memory_size")),
        host_paths=_runtime_host_paths_from_dict(
            raw.get("host_paths"), "spec.runtime.host_paths"
        ),
        pvc_mounts=_runtime_pvc_mounts_from_dict(
            raw.get("pvc_mounts"), "spec.runtime.pvc_mounts"
        ),
        artifact_directories=_runtime_artifact_directories_from_dict(
            raw.get("artifact_directories"),
            "spec.runtime.artifact_directories",
        ),
        service_account_name=str(raw.get("service_account_name", "") or "").strip(),
        node_selector=_string_mapping(
            raw.get("node_selector"), "spec.runtime.node_selector"
        ),
        affinity=_mapping(raw.get("affinity"), "spec.runtime.affinity"),
        placement=_runtime_placement_from_dict(
            raw.get("placement"), "spec.runtime.placement"
        ),
        tolerations=_mapping_list(raw.get("tolerations"), "spec.runtime.tolerations"),
        image_pull_secrets=_local_object_reference_list(
            image_pull_secrets, "spec.runtime.image_pull_secrets"
        ),
        resources=_runtime_resources_from_dict(
            raw.get("resources"), "spec.runtime.resources"
        ),
    )


def _vllm_options_from_dict(raw: Any) -> dict[str, Any]:
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ValidationError("spec.options must be a mapping")
    unknown = sorted(set(raw) - {"model_path", "distributed"})
    if unknown:
        raise ValidationError(
            "unsupported vllm spec.options fields: " + ", ".join(unknown)
        )

    normalized: dict[str, Any] = {}
    model_path = str(raw.get("model_path") or "").strip()
    if model_path:
        if not model_path.startswith("/"):
            raise ValidationError(
                "spec.options.model_path must be an absolute container path"
            )
        normalized["model_path"] = model_path

    distributed_raw = raw.get("distributed") or {}
    if not isinstance(distributed_raw, dict):
        raise ValidationError("spec.options.distributed must be a mapping")
    unknown_distributed = sorted(
        set(distributed_raw) - {"enabled", "master_port", "host_network", "host_ipc"}
    )
    if unknown_distributed:
        raise ValidationError(
            "unsupported spec.options.distributed fields: "
            + ", ".join(unknown_distributed)
        )
    enabled = _as_bool(distributed_raw.get("enabled"), False)
    if distributed_raw or enabled:
        master_port = int(distributed_raw.get("master_port", 29500))
        if not 1 <= master_port <= 65535:
            raise ValidationError(
                "spec.options.distributed.master_port must be between 1 and 65535"
            )
        normalized["distributed"] = {
            "enabled": enabled,
            "master_port": master_port,
            "host_network": _as_bool(distributed_raw.get("host_network"), False),
            "host_ipc": _as_bool(distributed_raw.get("host_ipc"), False),
        }
    return normalized


def _benchmark_requirements_from_dict(
    raw: dict[str, Any] | None,
) -> BenchmarkRequirementsSpec:
    raw = raw or {}
    min_max_model_len = raw.get("min_max_model_len")
    if min_max_model_len is None:
        return BenchmarkRequirementsSpec()
    try:
        resolved = int(min_max_model_len)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            "spec.requirements.min_max_model_len must be an integer"
        ) from exc
    if resolved <= 0:
        raise ValidationError(
            "spec.requirements.min_max_model_len must be greater than zero"
        )
    return BenchmarkRequirementsSpec(min_max_model_len=resolved)


def load_experiment(path: Path) -> Experiment:
    return load_experiment_data(load_yaml_file(path), path)


def load_experiment_data(raw: dict, path: Path | str = "experiment") -> Experiment:
    if raw.get("kind") != "Experiment":
        raise ValidationError(f"{path} is not an Experiment")

    metadata = parse_metadata(raw)
    spec = raw.get("spec") or {}

    validate_experiment_fields(spec)

    if REGISTRATION_FIELDS.intersection(spec.get("target_cluster") or {}):
        raise ValidationError(
            "Target registration controls the target name and coordination namespace"
        )
    experiment_spec = ExperimentSpec(
        model=parse_model_spec(spec.get("model") or {}),
        deployment_profile=normalize_profile_refs(
            spec.get("deployment_profile") or "", "spec.deployment_profile"
        ),
        benchmark_profile=normalize_profile_refs(
            spec.get("benchmark_profile") or "", "spec.benchmark_profile"
        ),
        metrics_profile=normalize_profile_refs(
            spec.get("metrics_profile", "detailed"), "spec.metrics_profile"
        ),
        namespace=resource_name(spec.get("namespace", "benchflow"), "spec.namespace"),
        _namespace_explicit="namespace" in spec,
        service_account=resource_name(
            spec.get("service_account", "benchflow-runner"), "spec.service_account"
        ),
        ttl_seconds_after_finished=_retention_seconds(
            spec.get("ttl_seconds_after_finished", 3600)
        ),
        stages=StageSpec.from_dict(spec.get("stages")),
        mlflow=MlflowSpec.from_dict(spec.get("mlflow")),
        execution=ExecutionSpec.from_dict(spec.get("execution")),
        target=_experiment_target_from_dict(spec.get("target")),
        target_cluster=_target_cluster_from_dict(spec.get("target_cluster")),
        overrides=_overrides_from_dict(spec.get("overrides")),
        model_overrides=_model_overrides_from_dict(spec.get("model_overrides")),
    )

    return Experiment(
        api_version=str(raw.get("apiVersion", "benchflow.io/v1alpha1")),
        kind="Experiment",
        metadata=metadata,
        spec=experiment_spec,
    )


def _guidellm_benchmark_from_dict(raw: dict[str, Any]) -> GuidellmBenchmarkSpec:
    args: dict[str, Any] = {}
    for key, value in raw.items():
        if key in _GUIDELLM_RESERVED_FIELDS:
            continue
        field_name = f"spec.guidellm.{key}"
        normalized = _passthrough_value(value, field_name)
        if normalized is not None:
            args[key] = normalized
    return GuidellmBenchmarkSpec(
        args=args,
        pre_warmup=_guidellm_pre_warmup_from_dict(raw.get("pre_warmup")),
        replay=_guidellm_replay_from_dict(raw.get("replay")),
    )


def _guidellm_replay_from_dict(raw: Any) -> GuidellmReplaySpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValidationError("guidellm.replay must be a mapping")
    allowed = {
        "rate",
        "duration_seconds",
        "tokenizer_revision",
        "drain_seconds",
        "max_start_lag_seconds",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValidationError(f"unknown guidellm.replay fields: {sorted(unknown)}")
    values: dict[str, float] = {}
    for key, default in (
        ("rate", None),
        ("duration_seconds", None),
        ("drain_seconds", 120.0),
        ("max_start_lag_seconds", 0.1),
    ):
        value = raw.get(key, default)
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValidationError(f"guidellm.replay.{key} must be positive") from None
        if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
            raise ValidationError(f"guidellm.replay.{key} must be finite and positive")
        values[key] = number
    revision = str(raw.get("tokenizer_revision", "") or "").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValidationError(
            "guidellm.replay.tokenizer_revision must be a full commit SHA"
        )
    return GuidellmReplaySpec(tokenizer_revision=revision, **values)


def _guidellm_pre_warmup_from_dict(raw: Any) -> GuidellmPreWarmupSpec:
    if raw is None:
        return GuidellmPreWarmupSpec()
    if not isinstance(raw, dict):
        raise ValidationError("spec.guidellm.pre_warmup must be a mapping")

    enabled = _as_bool(raw.get("enabled"), True)
    raw_rate = raw.get("rate")
    raw_rates = raw.get("rates")
    if raw_rate is not None and raw_rates is not None:
        raise ValidationError("spec.guidellm.pre_warmup cannot set both rate and rates")
    rate = _positive_int(raw_rate, "spec.guidellm.pre_warmup.rate")
    if raw_rates is not None:
        rates = _int_list(raw_rates, "spec.guidellm.pre_warmup.rates")
        if rates is None or len(rates) != 1:
            raise ValidationError(
                "spec.guidellm.pre_warmup.rates must contain exactly one value"
            )
        rate = rates[0]
    if enabled and rate is None:
        raise ValidationError(
            "spec.guidellm.pre_warmup requires a single rate; use rate: 15 or rates: [15]"
        )

    args: dict[str, Any] = {}
    for key, value in raw.items():
        if key in {"enabled", "rates"}:
            continue
        field_name = f"spec.guidellm.pre_warmup.{key}"
        if key == "rate":
            normalized = _positive_int(value, field_name)
        else:
            normalized = _passthrough_value(value, field_name)
        if normalized is not None:
            args[key] = normalized
    if rate is not None:
        args["rate"] = rate
    return GuidellmPreWarmupSpec(enabled=enabled, args=args)


def _aiperf_benchmark_from_dict(
    raw: dict[str, Any], *, tool: str = "aiperf"
) -> AiperfBenchmarkSpec:
    args: dict[str, Any] = {}
    for key, value in raw.items():
        if key in _AIPERF_RESERVED_FIELDS:
            continue
        field_name = f"spec.{tool}.{key}"
        if key in {
            "endpoint_type",
            "endpoint_path",
            "tokenizer",
            "dataset_type",
            "public_dataset",
            "export_level",
        }:
            normalized = _nonempty_string(value, field_name)
        elif key in {"streaming", "fixed_schedule", "fixed_schedule_auto_offset"}:
            normalized = _as_bool(value, True)
        elif key == "export_http_trace":
            normalized = _as_bool(value, False)
        elif key in {"synthesis_max_isl", "fixed_schedule_end_offset"}:
            normalized = _optional_positive_int(value, field_name)
        elif key == "concurrency":
            normalized = _positive_int(value, field_name)
        else:
            normalized = _passthrough_value(value, field_name)
        if normalized is not None:
            args[key] = normalized
    public_dataset = str(args.get("public_dataset", "") or "").strip()
    dataset_url = str(raw.get("dataset_url", "") or "").strip()
    dataset_type = str(args.get("dataset_type", "") or "").strip()
    args.setdefault("streaming", True)
    if not public_dataset and (dataset_url or dataset_type):
        args.setdefault("fixed_schedule", True)
        args.setdefault("fixed_schedule_auto_offset", True)
    missing = [
        field_name
        for field_name in sorted(_AIPERF_REQUIRED_FIELDS)
        if not str(args.get(field_name, "") or "").strip()
    ]
    if missing:
        joined = ", ".join(f"spec.{tool}.{field_name}" for field_name in missing)
        raise ValidationError(f"{tool} benchmark profile is missing {joined}")
    if public_dataset:
        if dataset_url:
            raise ValidationError(
                f"spec.{tool}.public_dataset cannot be combined with spec.{tool}.dataset_url"
            )
        if dataset_type:
            raise ValidationError(
                f"spec.{tool}.public_dataset cannot be combined with spec.{tool}.dataset_type"
            )
        if raw.get("dataset_cap") is not None:
            raise ValidationError(
                f"spec.{tool}.dataset_cap is not supported with spec.{tool}.public_dataset"
            )
    else:
        required_dataset_fields = []
        if dataset_type and not dataset_url:
            required_dataset_fields.append(f"spec.{tool}.dataset_url")
        if dataset_url and not dataset_type:
            required_dataset_fields.append(f"spec.{tool}.dataset_type")
        if required_dataset_fields:
            raise ValidationError(
                f"{tool} benchmark profile is missing "
                + ", ".join(required_dataset_fields)
            )
        if raw.get("dataset_cap") is not None and not dataset_url:
            raise ValidationError(
                f"spec.{tool}.dataset_cap requires spec.{tool}.dataset_url"
            )

    return AiperfBenchmarkSpec(
        args=args,
        dataset_url=dataset_url,
        dataset_name=str(raw.get("dataset_name", "") or "").strip(),
        dataset_cap=_optional_positive_int(
            raw.get("dataset_cap"), f"spec.{tool}.dataset_cap"
        ),
        max_seconds=int(raw.get("max_seconds", 7200)),
    )


def _agentx_benchmark_from_dict(raw: dict[str, Any]) -> AiperfBenchmarkSpec:
    """Use the official AgentX scenario and public corpus, without local slicing."""
    if any(
        raw.get(key) is not None
        for key in ("dataset_url", "dataset_type", "dataset_cap", "dataset_name")
    ):
        raise ValidationError(
            "spec.agentx requires public_dataset; local datasets and dataset caps are unsupported"
        )
    args = {"scenario": "agentx", "endpoint_type": "chat", "streaming": True, **raw}
    if args["scenario"] != "agentx":
        raise ValidationError("spec.agentx.scenario must be agentx")
    if args.get("public_dataset") not in {
        "semianalysis_cc_traces_weka_062126",
        "semianalysis_cc_traces_weka_062126_256k",
    }:
        raise ValidationError(
            "spec.agentx.public_dataset must select an official AgentX corpus"
        )
    args.setdefault("max_seconds", 10800)
    spec = _aiperf_benchmark_from_dict(args, tool="agentx")
    spec.max_seconds = _positive_int(args["max_seconds"], "spec.agentx.max_seconds")
    return spec


def _inference_perf_benchmark_from_dict(
    raw: dict[str, Any], *, field_name: str
) -> InferencePerfBenchmarkSpec:
    config = raw.get("config")
    if not isinstance(config, dict) or not config:
        raise ValidationError(f"{field_name}.config must be a non-empty mapping")
    normalized = _passthrough_value(config, f"{field_name}.config")
    if not isinstance(
        normalized, dict
    ):  # Defensive: _passthrough_value preserves mappings.
        raise ValidationError(f"{field_name}.config must be a mapping")
    return InferencePerfBenchmarkSpec(config=normalized)


def _benchmark_profile_spec_from_dict(raw: dict[str, Any]) -> BenchmarkProfileSpec:
    tool = str(raw.get("tool", "guidellm") or "guidellm").strip()
    if tool not in {"guidellm", "aiperf", "agentx", "inference-perf"}:
        raise ValidationError(
            "unsupported benchmark tool: "
            f"{tool}; supported tools are guidellm, aiperf, agentx, and inference-perf"
        )
    env = {str(key): str(value) for key, value in (raw.get("env") or {}).items()}
    guidellm_raw = raw.get("guidellm")
    if tool == "guidellm" and guidellm_raw is None:
        raise ValidationError("spec.guidellm is required when spec.tool is guidellm")
    if guidellm_raw is None:
        guidellm_raw = {}
    if not isinstance(guidellm_raw, dict):
        raise ValidationError("spec.guidellm must be a mapping")

    aiperf_raw = raw.get("aiperf")
    if tool == "aiperf" and aiperf_raw is None:
        raise ValidationError("spec.aiperf is required when spec.tool is aiperf")
    if aiperf_raw is None:
        aiperf_raw = {}
    if not isinstance(aiperf_raw, dict):
        raise ValidationError("spec.aiperf must be a mapping")

    agentx_raw = raw.get("agentx")
    if tool == "agentx" and not isinstance(agentx_raw, dict):
        raise ValidationError("spec.agentx must be a mapping when spec.tool is agentx")

    inference_perf_raw = raw.get("inference_perf")
    if tool == "inference-perf" and inference_perf_raw is None:
        raise ValidationError(
            "spec.inference_perf is required when spec.tool is inference-perf"
        )
    if inference_perf_raw is None:
        inference_perf_raw = {}
    if not isinstance(inference_perf_raw, dict):
        raise ValidationError("spec.inference_perf must be a mapping")

    return BenchmarkProfileSpec(
        tool=tool,
        env=env,
        guidellm=_guidellm_benchmark_from_dict(guidellm_raw),
        aiperf=_aiperf_benchmark_from_dict(aiperf_raw)
        if tool == "aiperf"
        else AiperfBenchmarkSpec(),
        agentx=_agentx_benchmark_from_dict(agentx_raw)
        if tool == "agentx"
        else AiperfBenchmarkSpec(),
        inference_perf=(
            _inference_perf_benchmark_from_dict(
                inference_perf_raw, field_name="spec.inference_perf"
            )
            if tool == "inference-perf"
            else InferencePerfBenchmarkSpec()
        ),
        requirements=_benchmark_requirements_from_dict(raw.get("requirements")),
    )


def _resolved_guidellm_pre_warmup_from_dict(raw: Any) -> GuidellmPreWarmupSpec:
    if raw is None:
        return GuidellmPreWarmupSpec()
    if not isinstance(raw, dict):
        raise ValidationError("benchmark.guidellm.pre_warmup must be a mapping")
    enabled = _as_bool(raw.get("enabled"), False)
    args_raw = raw.get("args")
    if args_raw is None:
        return _guidellm_pre_warmup_from_dict(raw)
    if not isinstance(args_raw, dict):
        raise ValidationError("benchmark.guidellm.pre_warmup.args must be a mapping")
    args = {
        str(key): _passthrough_value(value, f"benchmark.guidellm.pre_warmup.args.{key}")
        for key, value in args_raw.items()
    }
    return GuidellmPreWarmupSpec(
        enabled=enabled, args={k: v for k, v in args.items() if v is not None}
    )


def _resolved_guidellm_benchmark_from_dict(
    raw: dict[str, Any],
) -> GuidellmBenchmarkSpec:
    args_raw = raw.get("args")
    if args_raw is None:
        return _guidellm_benchmark_from_dict(raw)
    if not isinstance(args_raw, dict):
        raise ValidationError("benchmark.guidellm.args must be a mapping")
    args = {
        str(key): _passthrough_value(value, f"benchmark.guidellm.args.{key}")
        for key, value in args_raw.items()
    }
    return GuidellmBenchmarkSpec(
        args={k: v for k, v in args.items() if v is not None},
        pre_warmup=_resolved_guidellm_pre_warmup_from_dict(raw.get("pre_warmup")),
        replay=_guidellm_replay_from_dict(raw.get("replay")),
    )


def _resolved_aiperf_benchmark_from_dict(raw: dict[str, Any]) -> AiperfBenchmarkSpec:
    args_raw = raw.get("args")
    if args_raw is None:
        return _aiperf_benchmark_from_dict(raw)
    if not isinstance(args_raw, dict):
        raise ValidationError("benchmark.aiperf.args must be a mapping")
    args = {
        str(key): _passthrough_value(value, f"benchmark.aiperf.args.{key}")
        for key, value in args_raw.items()
    }
    return AiperfBenchmarkSpec(
        args={k: v for k, v in args.items() if v is not None},
        dataset_url=str(raw.get("dataset_url", "") or "").strip(),
        dataset_name=str(raw.get("dataset_name", "") or "").strip(),
        dataset_cap=_optional_positive_int(
            raw.get("dataset_cap"), "benchmark.aiperf.dataset_cap"
        ),
        max_seconds=int(raw.get("max_seconds", 7200)),
    )


def _resolved_inference_perf_benchmark_from_dict(
    raw: dict[str, Any], *, field_name: str
) -> InferencePerfBenchmarkSpec:
    return _inference_perf_benchmark_from_dict(raw, field_name=field_name)


def _resolved_benchmark_profile_spec_from_dict(
    raw: dict[str, Any],
) -> BenchmarkProfileSpec:
    tool = str(raw.get("tool", "guidellm") or "guidellm").strip()
    if tool not in {"guidellm", "aiperf", "agentx", "inference-perf"}:
        raise ValidationError(
            "unsupported benchmark tool: "
            f"{tool}; supported tools are guidellm, aiperf, agentx, and inference-perf"
        )
    env = {str(key): str(value) for key, value in (raw.get("env") or {}).items()}
    guidellm_raw = raw.get("guidellm") or {}
    aiperf_raw = raw.get("aiperf") or {}
    agentx_raw = raw.get("agentx") or {}
    if not isinstance(agentx_raw, dict):
        raise ValidationError("benchmark.agentx must be a mapping")
    if tool == "agentx" and "args" in agentx_raw:
        agentx_args = agentx_raw["args"]
        if not isinstance(agentx_args, dict):
            raise ValidationError("benchmark.agentx.args must be a mapping")
        agentx_raw = {
            **{
                key: value
                for key, value in agentx_raw.items()
                if key != "args" and value not in (None, "")
            },
            **agentx_args,
        }
    inference_perf_raw = raw.get("inference_perf") or {}
    if not isinstance(guidellm_raw, dict):
        raise ValidationError("benchmark.guidellm must be a mapping")
    if not isinstance(aiperf_raw, dict):
        raise ValidationError("benchmark.aiperf must be a mapping")
    if not isinstance(inference_perf_raw, dict):
        raise ValidationError("benchmark.inference_perf must be a mapping")
    return BenchmarkProfileSpec(
        tool=tool,
        env=env,
        guidellm=_resolved_guidellm_benchmark_from_dict(guidellm_raw),
        aiperf=_resolved_aiperf_benchmark_from_dict(aiperf_raw)
        if tool == "aiperf"
        else AiperfBenchmarkSpec(),
        agentx=_agentx_benchmark_from_dict(agentx_raw)
        if tool == "agentx"
        else AiperfBenchmarkSpec(),
        inference_perf=(
            _resolved_inference_perf_benchmark_from_dict(
                inference_perf_raw, field_name="benchmark.inference_perf"
            )
            if tool == "inference-perf"
            else InferencePerfBenchmarkSpec()
        ),
        requirements=_benchmark_requirements_from_dict(raw.get("requirements")),
    )


def _platform_id(value: object) -> str:
    # Old saved RunPlans still identify direct vLLM deployment by its former name.
    return "vllm" if value == "rhaiis" else str(value)


def load_deployment_profile(
    path: Path, *, raw: dict | None = None, profiles_dir: Path | None = None
) -> DeploymentProfile:
    raw = file_document(path, profiles_dir) if raw is None else raw
    if raw.get("kind") != "DeploymentProfile":
        raise ValidationError(f"{path} is not a DeploymentProfile")

    metadata = parse_metadata(raw)
    spec = raw.get("spec") or {}
    profile_spec = DeploymentProfileSpec(
        platform=_platform_id(spec.get("platform", "")),
        mode=str(spec.get("mode", "")),
        runtime=_runtime_from_dict(spec.get("runtime")),
        model_storage=ModelStorageSpec.from_dict(spec.get("model_storage")),
        namespace=spec.get("namespace"),
        repo_url=str(spec.get("repo_url", "https://github.com/llm-d/llm-d.git")),
        repo_ref=str(spec.get("repo_ref", "main")),
        platform_version=str(spec.get("platform_version", "")),
        platform_channel=str(spec.get("platform_channel", "")),
        gateway=str(spec.get("gateway", "istio")),
        endpoint_path=str(spec.get("endpoint_path", "/v1/models")),
        endpoint_scope=_endpoint_scope(
            spec.get("endpoint_scope"), "spec.endpoint_scope"
        ),
        scheduler_profile=str(spec.get("scheduler_profile", "")),
        scheduler_image=str(spec.get("scheduler_image", "")),
        options=platform_options(
            _platform_id(spec.get("platform", "")), spec.get("options")
        ),
    )
    if profile_spec.platform == "llm-d":
        validate_repo_ref(profile_spec.repo_ref)
    if not profile_spec.platform:
        raise ValidationError(f"{path} is missing spec.platform")
    if not profile_spec.mode:
        raise ValidationError(f"{path} is missing spec.mode")

    return DeploymentProfile(
        api_version=str(raw.get("apiVersion", "benchflow.io/v1alpha1")),
        kind="DeploymentProfile",
        metadata=metadata,
        spec=profile_spec,
    )


def load_benchmark_profile(
    path: Path, *, raw: dict | None = None, profiles_dir: Path | None = None
) -> BenchmarkProfile:
    raw = file_document(path, profiles_dir) if raw is None else raw
    if raw.get("kind") != "BenchmarkProfile":
        raise ValidationError(f"{path} is not a BenchmarkProfile")

    metadata = parse_metadata(raw)
    spec = raw.get("spec") or {}
    profile_spec = _benchmark_profile_spec_from_dict(spec)
    return BenchmarkProfile(
        api_version=str(raw.get("apiVersion", "benchflow.io/v1alpha1")),
        kind="BenchmarkProfile",
        metadata=metadata,
        spec=profile_spec,
    )


def load_tracing_spec(raw: object, field_name: str) -> TracingSpec:
    if raw is None:
        return TracingSpec()
    if not isinstance(raw, dict):
        raise ValidationError(f"{field_name} must be a mapping")

    unknown = set(raw) - {"mode", "sample_ratio", "scope"}
    if unknown:
        names = ", ".join(sorted(str(item) for item in unknown))
        raise ValidationError(f"{field_name} contains unsupported fields: {names}")

    mode = str(raw.get("mode", "off") or "off").strip().lower()
    if mode not in {"off", "standard", "detailed"}:
        raise ValidationError(
            f"{field_name}.mode must be one of off, standard, or detailed"
        )
    raw_ratio = raw.get("sample_ratio", 0.1)
    if isinstance(raw_ratio, bool):
        raise ValidationError(f"{field_name}.sample_ratio must be a number")
    try:
        sample_ratio = float(raw_ratio)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{field_name}.sample_ratio must be a number") from exc
    if not 0.0 <= sample_ratio <= 1.0:
        raise ValidationError(f"{field_name}.sample_ratio must be between 0.0 and 1.0")
    scope = str(raw.get("scope", "deployment")).strip().lower()
    if scope not in {"deployment", "epp"}:
        raise ValidationError(f"{field_name}.scope must be deployment or epp")
    return TracingSpec(mode=mode, sample_ratio=sample_ratio, scope=scope)


def _epp_pprof_spec_from_dict(raw: object, field_name: str) -> EppPprofSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValidationError(f"{field_name} must be a mapping")

    unknown = set(raw) - {
        "start_delay_seconds",
        "cpu_duration_seconds",
        "collect_heap",
    }
    if unknown:
        names = ", ".join(sorted(str(item) for item in unknown))
        raise ValidationError(f"{field_name} contains unsupported fields: {names}")

    def positive_integer(name: str, default: int, *, allow_zero: bool = False) -> int:
        value = raw.get(name, default)
        if isinstance(value, bool) or not (
            isinstance(value, int)
            or (isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()))
        ):
            raise ValidationError(f"{field_name}.{name} must be an integer")
        parsed = int(value)
        minimum = 0 if allow_zero else 1
        if parsed < minimum:
            qualifier = "zero or greater" if allow_zero else "greater than zero"
            raise ValidationError(f"{field_name}.{name} must be {qualifier}")
        return parsed

    return EppPprofSpec(
        start_delay_seconds=positive_integer(
            "start_delay_seconds", 60, allow_zero=True
        ),
        cpu_duration_seconds=positive_integer("cpu_duration_seconds", 30),
        collect_heap=_as_bool(raw.get("collect_heap"), True),
    )


def load_serving_instrumentation(spec: dict, field: str) -> ServingInstrumentation:
    """Read only the fields that change the serving workload."""
    return ServingInstrumentation(
        tracing=load_tracing_spec(spec.get("tracing"), f"{field}.tracing"),
        epp_pprof=_epp_pprof_spec_from_dict(
            spec.get("epp_pprof"), f"{field}.epp_pprof"
        ),
    )


def _metrics_spec(spec: dict, field: str, prometheus_url: str) -> MetricsProfileSpec:
    instrumentation = load_serving_instrumentation(spec, field)
    return MetricsProfileSpec(
        prometheus_url=prometheus_url,
        query_step=str(spec.get("query_step", "15s")),
        query_timeout=str(spec.get("query_timeout", "30s")),
        verify_tls=_as_bool(spec.get("verify_tls"), False),
        queries={
            str(key): str(value) for key, value in (spec.get("queries") or {}).items()
        },
        tracing=instrumentation.tracing,
        epp_pprof=instrumentation.epp_pprof,
    )


def load_metrics_profile(
    path: Path, *, raw: dict | None = None, profiles_dir: Path | None = None
) -> MetricsProfile:
    raw = file_document(path, profiles_dir) if raw is None else raw
    if raw.get("kind") != "MetricsProfile":
        raise ValidationError(f"{path} is not a MetricsProfile")

    metadata = parse_metadata(raw)
    spec = raw.get("spec") or {}
    profile_spec = _metrics_spec(spec, "spec", str(spec.get("prometheus_url") or ""))
    if not profile_spec.prometheus_url:
        raise ValidationError(f"{path} is missing spec.prometheus_url")

    return MetricsProfile(
        api_version=str(raw.get("apiVersion", "benchflow.io/v1alpha1")),
        kind="MetricsProfile",
        metadata=metadata,
        spec=profile_spec,
    )


def load_resolved_deployment(
    deployment_raw: dict, *, model_name: str, coordination_namespace: str
) -> ResolvedDeployment:
    target_raw = deployment_raw.get("target") or {}
    deployment = ResolvedDeployment(
        platform=_platform_id(
            _require(deployment_raw.get("platform"), "deployment.platform")
        ),
        mode=str(_require(deployment_raw.get("mode"), "deployment.mode")),
        namespace=str(
            _require(deployment_raw.get("namespace"), "deployment.namespace")
        ),
        release_name=str(
            _require(deployment_raw.get("release_name"), "deployment.release_name")
        ),
        runtime=_runtime_from_dict(deployment_raw.get("runtime")),
        model_storage=ModelStorageSpec.from_dict(deployment_raw.get("model_storage")),
        repo_url=str(
            deployment_raw.get("repo_url", "https://github.com/llm-d/llm-d.git")
        ),
        repo_ref=str(deployment_raw.get("repo_ref", "main")),
        platform_version=str(deployment_raw.get("platform_version", "")),
        platform_channel=str(deployment_raw.get("platform_channel", "")),
        gateway=str(deployment_raw.get("gateway", "istio")),
        scheduler_profile=str(deployment_raw.get("scheduler_profile", "")),
        scheduler_image=str(deployment_raw.get("scheduler_image", "")),
        options=platform_options(
            _platform_id(deployment_raw.get("platform", "")),
            deployment_raw.get("options"),
        ),
        target=TargetSpec(
            discovery=str(
                _require(target_raw.get("discovery"), "deployment.target.discovery")
            ),
            base_url=str(target_raw.get("base_url", "")),
            resource_kind=str(target_raw.get("resource_kind", "")),
            resource_name=str(target_raw.get("resource_name", "")),
            path=str(target_raw.get("path", "/v1/models")),
            metrics_release_name=str(target_raw.get("metrics_release_name", "")),
            endpoint_scope=_endpoint_scope(
                target_raw.get("endpoint_scope"), "deployment.target.endpoint_scope"
            ),
        ),
    )

    from .lmcache import configure_lmcache

    return configure_lmcache(
        deployment,
        model_name=model_name,
        namespace=coordination_namespace or deployment.namespace,
    )


def load_deployment_source(raw: dict[str, Any]) -> DeploymentSource:
    """Recover a sealed deployment owner or target probe, including older RunPlans."""
    if raw.get("kind") == "RunPlan":
        return load_run_plan_data(raw)
    if raw.get("kind") != "DeploymentRequest":
        raise ValidationError("Expected a DeploymentRequest or RunPlan")
    model = parse_model_spec(raw.get("model") or {})
    model.name = model.resolved_name()
    target = _target_cluster_from_dict(raw.get("target_cluster"))
    deployment = load_resolved_deployment(
        raw.get("deployment") or {},
        model_name=model.name,
        coordination_namespace=target.coordination_namespace,
    )
    if deployment.platform == "llm-d":
        validate_repo_ref(deployment.repo_ref)
    instrumentation = raw.get("instrumentation") or {}
    request = DeploymentRequest(
        metadata=parse_metadata(raw),
        deployment_profile=str(
            _require(raw.get("deployment_profile"), "deployment_profile")
        ),
        metrics_profile=raw.get("metrics_profile") or None,
        model=model,
        deployment=deployment,
        execution=ExecutionSpec.from_dict(raw.get("execution")),
        target_cluster=target,
        instrumentation=load_serving_instrumentation(
            instrumentation, "instrumentation"
        ),
        service_account=resource_name(
            raw.get("service_account", "benchflow-runner"), "service_account"
        ),
        ttl_seconds_after_finished=_retention_seconds(
            raw.get("ttl_seconds_after_finished", 3600)
        ),
        resources=NamespaceResources.from_dict(raw.get("resources")),
    )
    from .plans import validate_serving_instrumentation
    from .platforms.options import validate_features

    validate_serving_instrumentation(deployment, request.instrumentation)
    return validate_features(request)


def _run_plan_metrics(
    raw: dict, stages: StageSpec, profile_name: str | None
) -> tuple[str | None, MetricsProfileSpec | ServingInstrumentation]:
    measurement_only = stages.benchmark and not any(
        (stages.download, stages.deploy, stages.collect, stages.cleanup)
    )
    if "instrumentation" in raw:
        if not measurement_only or "metrics" in raw:
            raise ValidationError(
                "A RunPlan with instrumentation alone must enable only the benchmark stage "
                "and omit the metrics block."
            )
        instrumentation = raw["instrumentation"]
        if not isinstance(instrumentation, dict) or instrumentation.keys() - {
            "tracing",
            "epp_pprof",
        }:
            raise ValidationError(
                "instrumentation must be a mapping of serving instrumentation fields"
            )
        if profile_name is not None:
            profile_name = str(_require(profile_name, "profiles.metrics"))
        return profile_name, load_serving_instrumentation(
            instrumentation, "instrumentation"
        )

    # Older release benchmarks explicitly recorded an empty profile or URL.
    # Preserve the archived representation so bundle and owner digests still match.
    if not (measurement_only and profile_name == ""):
        profile_name = str(_require(profile_name, "profiles.metrics"))
    metrics = raw.get("metrics") or {}
    url = metrics.get("prometheus_url")
    if not (measurement_only and url == ""):
        url = _require(url, "metrics.prometheus_url")
    return profile_name, _metrics_spec(metrics, "metrics", str(url))


def load_run_plan_data(raw: dict[str, Any]) -> ResolvedRunPlan:
    from .contracts.replay import ReplayLock
    from .contracts.transport import unpack_run_plan

    raw = unpack_run_plan(raw)
    if raw.get("kind") != "RunPlan":
        raise ValidationError("document is not a RunPlan")

    lock = ReplayLock.from_plan(raw)
    metadata = parse_metadata(raw)
    model = parse_model_spec(raw.get("model") or {})
    model_names = normalize_model_names(model.name, "model.name")
    if len(model_names) != 1:
        raise ValidationError("RunPlan model.name must contain exactly one value")
    model = model.__class__(name=model_names[0])

    profiles_raw = raw.get("profiles") or {}
    stages = StageSpec.from_dict(raw.get("stages"))
    metrics_name, metrics = _run_plan_metrics(raw, stages, profiles_raw.get("metrics"))
    profiles = ProfileRefs(
        deployment=str(_require(profiles_raw.get("deployment"), "profiles.deployment")),
        benchmark=str(_require(profiles_raw.get("benchmark"), "profiles.benchmark")),
        metrics=metrics_name,
    )

    deployment = load_resolved_deployment(
        raw.get("deployment") or {},
        model_name=model.name,
        coordination_namespace=(raw.get("target_cluster") or {}).get(
            "coordination_namespace", ""
        ),
    )
    benchmark_raw = raw.get("benchmark") or {}
    benchmark = _resolved_benchmark_profile_spec_from_dict(benchmark_raw)

    report_metrics = raw.get("report_metrics")
    if report_metrics is not None:
        from .reporting.metric_profiles import parse_report_metrics_spec

        parse_report_metrics_spec(report_metrics)
    plan = ResolvedRunPlan(
        report_metrics=report_metrics,
        resources=NamespaceResources.from_dict(raw.get("resources")),
        api_version=str(
            raw.get("api_version", raw.get("apiVersion", "benchflow.io/v1alpha1"))
        ),
        replay=lock,
        kind="RunPlan",
        metadata=metadata,
        profiles=profiles,
        execution=ExecutionSpec.from_dict(
            {"namespace": deployment.namespace, **(raw.get("execution") or {})}
        ),
        target_cluster=_target_cluster_from_dict(
            {
                "coordination_namespace": deployment.namespace,
                **(raw.get("target_cluster") or {}),
            }
        ),
        model=model,
        deployment=deployment,
        benchmark=benchmark,
        metrics=metrics,
        stages=stages,
        mlflow=MlflowSpec.from_dict(raw.get("mlflow")),
        service_account=resource_name(
            raw.get("service_account", "benchflow-runner"), "service_account"
        ),
        ttl_seconds_after_finished=_retention_seconds(
            raw.get("ttl_seconds_after_finished", 3600)
        ),
    )

    if plan.deployment.platform == "llm-d":
        validate_repo_ref(plan.deployment.repo_ref)

    from .plans import validate_replay_target
    from .platforms.options import validate_features

    if plan.stages.benchmark:
        validate_replay_target(plan)
    if lock is not None:
        from .replay.locking import validate_locked_plan

        validate_locked_plan(plan)
    return validate_features(plan)


def load_run_plan_file(path: Path) -> ResolvedRunPlan:
    return load_run_plan_data(load_yaml_file(path))


@dataclass(slots=True)
class ProfileIndexEntry:
    name: str
    kind: str
    path: str
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def list_profile_entries(
    profiles_dir: Path | None = None, *, kind: str | None = None
) -> list[ProfileIndexEntry]:
    from .resources import builtin_profiles

    shipped = builtin_profiles().resolve()
    entries: list[ProfileIndexEntry] = []

    selected = documents(profiles_dir, kinds=(kind,) if kind else ())
    for (kind, name), document in selected.items():
        spec = document.data["spec"]
        display_path = str(
            document.path.relative_to(shipped)
            if document.root == shipped
            else document.path
        )
        if kind == "ReportMetricsProfile":
            entries.append(
                ProfileIndexEntry(
                    name,
                    "report-metrics",
                    display_path,
                    {"metric_count": len(spec.get("metrics", []))},
                )
            )
        if kind == "DeploymentProfile":
            details = {
                "platform": str(spec.get("platform", "")),
                "mode": str(spec.get("mode", "")),
            }
            entries.append(
                ProfileIndexEntry(
                    name=name, kind="deployment", path=display_path, details=details
                )
            )
        elif kind == "BenchmarkProfile":
            tool = str(spec.get("tool", "guidellm") or "guidellm")
            guidellm = spec.get("guidellm") or {}
            aiperf = spec.get(tool) or {}
            details = {"tool": tool}
            if tool in {"aiperf", "agentx"}:
                details["endpoint_type"] = str(aiperf.get("endpoint_type", ""))
                details["dataset_type"] = str(aiperf.get("dataset_type", ""))
            elif tool == "inference-perf":
                inference_perf = spec.get("inference_perf") or {}
                config = (
                    inference_perf.get("config")
                    if isinstance(inference_perf, dict)
                    else {}
                )
                if isinstance(config, dict):
                    data = config.get("data") or {}
                    load = config.get("load") or {}
                    if isinstance(data, dict):
                        details["data_type"] = str(data.get("type", ""))
                    if isinstance(load, dict):
                        details["load_type"] = str(load.get("type", ""))
            else:
                profile = guidellm.get("profile") or {}
                if isinstance(profile, dict):
                    details["profile"] = str(profile.get("kind", "") or "")
                else:
                    details["profile"] = str(profile or "")
            entries.append(
                ProfileIndexEntry(
                    name=name, kind="benchmark", path=display_path, details=details
                )
            )
        elif kind == "MetricsProfile":
            details = {
                "prometheus_url": str(spec.get("prometheus_url", "")),
                "query_count": len(spec.get("queries") or {}),
            }
            entries.append(
                ProfileIndexEntry(
                    name=name, kind="metrics", path=display_path, details=details
                )
            )

    return entries


# Resolve Experiment sources written before the direct-serving platform was renamed.
_RENAMED_DEPLOYMENT_PROFILES = {
    "rhaiis-raw-vllm": "vllm",
    "rhaiis-py-spy-smoke": "vllm-py-spy-smoke",
    "rhaiis-glm-5-2-fp8-h200-node2": "vllm-glm-5-2-fp8-h200-node2",
    "rhaiis-kimi-k3-tp8-dp4-ep32": "vllm-kimi-k3-tp8-dp4-ep32",
}


@dataclass(slots=True)
class ProfileCatalog:
    deployments: dict[str, DeploymentProfile]
    benchmarks: dict[str, BenchmarkProfile]
    metrics: dict[str, MetricsProfile]
    profiles_dir: Path | None = None
    _report_profiles: dict[str, dict] = field(
        default_factory=dict, init=False, repr=False
    )

    def aiperf_report_profile(self) -> dict:
        if AIPERF_REPORT_PROFILE not in self._report_profiles:
            from .reporting.metric_profiles import parse_report_metrics_spec

            document = named_document(
                AIPERF_REPORT_PROFILE, "report-metrics", self.profiles_dir
            )
            spec = document.data["spec"]
            parse_report_metrics_spec(spec)
            self._report_profiles[AIPERF_REPORT_PROFILE] = spec
        return self._report_profiles[AIPERF_REPORT_PROFILE]

    @classmethod
    def load(
        cls,
        profiles_dir: Path | None = None,
        *,
        kinds: tuple[str, ...] = (),
        experiment: Experiment | None = None,
    ) -> "ProfileCatalog":
        deployments: dict[str, DeploymentProfile] = {}
        benchmarks: dict[str, BenchmarkProfile] = {}
        metrics: dict[str, MetricsProfile] = {}

        selected = None
        if experiment is not None:
            spec = experiment.spec
            selected = {("DeploymentProfile", name) for name in spec.deployment_profile}
            selected.update(
                ("BenchmarkProfile", name) for name in spec.benchmark_profile
            )
            selected.update(("MetricsProfile", name) for name in spec.metrics_profile)
            for name in spec.deployment_profile:
                if name in _RENAMED_DEPLOYMENT_PROFILES:
                    selected.add(
                        ("DeploymentProfile", _RENAMED_DEPLOYMENT_PROFILES[name])
                    )

        for (kind, _), document in documents(
            profiles_dir, kinds=kinds, selected=selected
        ).items():
            path, raw = document.path, document.data
            if kind == "DeploymentProfile":
                profile = load_deployment_profile(path, raw=raw)
                deployments[profile.metadata.name] = profile
            elif kind == "BenchmarkProfile":
                profile = load_benchmark_profile(path, raw=raw)
                benchmarks[profile.metadata.name] = profile
            elif kind == "MetricsProfile":
                profile = load_metrics_profile(path, raw=raw)
                metrics[profile.metadata.name] = profile

        return cls(
            deployments=deployments,
            benchmarks=benchmarks,
            metrics=metrics,
            profiles_dir=profiles_dir,
        )

    def require_deployment(self, name: str) -> DeploymentProfile:
        if name not in self.deployments:
            name = _RENAMED_DEPLOYMENT_PROFILES.get(name, name)
        try:
            return self.deployments[name]
        except KeyError as exc:
            raise unknown_profile("deployment", name) from exc

    def require_benchmark(self, name: str) -> BenchmarkProfile:
        try:
            return self.benchmarks[name]
        except KeyError as exc:
            raise unknown_profile("benchmark", name) from exc

    def require_metrics(self, name: str) -> MetricsProfile:
        try:
            return self.metrics[name]
        except KeyError as exc:
            raise unknown_profile("metrics", name) from exc
