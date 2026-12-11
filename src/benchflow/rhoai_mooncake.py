from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
import json
from typing import Any

from .contracts.deployment import source_labels
from .contracts.models import ResolvedRunPlan, ValidationError, scoped_resource_name

MOONCAKE_CONFIG_MOUNT_PATH = "/etc/benchflow/mooncake"
MOONCAKE_CONFIG_FILENAME = "mooncake_config.json"
MOONCAKE_MASTER_PORT = 50051
MOONCAKE_STORE_PORT = 50053
MOONCAKE_MASTER_METRICS_PORT = 9003
MOONCAKE_STORE_ENV_KEYS = (
    "MC_TCP_MAX_QUEUED_TRANSFERS_PER_PEER",
    "MC_TCP_MAX_PENDING_ADMISSIONS_PER_PEER",
    "MC_TCP_ADMISSION_TIMEOUT_MS",
    "MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS",
)


@dataclass(frozen=True, slots=True)
class RhoaiMooncakeSpec:
    mode: str
    global_segment_size: str
    local_buffer_size: str
    protocol: str
    device_name: str
    store_global_segment_size: str = ""
    volume_name: str = ""
    offload_path: str = ""
    offload_size_limit_bytes: str = ""
    store_resources: dict[str, dict[str, str]] = field(default_factory=dict)
    kv_lease_ttl_ms: int | None = None
    offload_local_buffer_size_bytes: int | None = None
    eviction_high_watermark_ratio: float | None = None

    @property
    def is_standalone(self) -> bool:
        return self.mode == "standalone-store"


def mooncake_configmap_name(plan: ResolvedRunPlan) -> str:
    return scoped_resource_name(plan.deployment.release_name, "mooncake-config")


def mooncake_master_name(plan: ResolvedRunPlan) -> str:
    return scoped_resource_name(plan.deployment.release_name, "mooncake-master")


def mooncake_master_service_name(plan: ResolvedRunPlan) -> str:
    return scoped_resource_name(plan.deployment.release_name, "mooncake-master")


def mooncake_config_path() -> str:
    return f"{MOONCAKE_CONFIG_MOUNT_PATH}/{MOONCAKE_CONFIG_FILENAME}"


def kv_lease_ttl_ms(options: dict) -> int | None:
    if "kv_lease_ttl_ms" not in options:
        return None
    value = options["kv_lease_ttl_ms"]
    if type(value) is not int or not 0 < value < 2**64:
        raise ValidationError(
            "options.mooncake_store.kv_lease_ttl_ms must be a positive integer "
            "in the uint64 range (milliseconds)"
        )
    return value


def validate_mooncake_options(raw: dict) -> None:
    eviction_high_watermark_ratio = raw.get("eviction_high_watermark_ratio")
    if "eviction_high_watermark_ratio" in raw:
        if (
            type(eviction_high_watermark_ratio) not in (int, float)
            or not 0 <= eviction_high_watermark_ratio <= 1
        ):
            raise ValidationError(
                "options.mooncake_store.eviction_high_watermark_ratio must be "
                "a number between 0 and 1 (inclusive)"
            )
    kv_lease_ttl_ms(raw)

    offload_local_buffer_size_bytes = raw.get("offload_local_buffer_size_bytes")
    if "offload_local_buffer_size_bytes" in raw:
        if raw.get("mode") != "standalone-store":
            raise ValidationError(
                "options.mooncake_store.offload_local_buffer_size_bytes is supported "
                "only for standalone-store mode"
            )
        if (
            type(offload_local_buffer_size_bytes) is not int
            or not 0 < offload_local_buffer_size_bytes < 2**63
        ):
            raise ValidationError(
                "options.mooncake_store.offload_local_buffer_size_bytes must be a "
                "positive integer in the int64 range (bytes)"
            )


def mooncake_store_release_directory(plan: ResolvedRunPlan) -> str | None:
    spec = rhoai_mooncake_spec(plan)
    if spec is None or not spec.is_standalone:
        return None
    return f"{spec.offload_path.rstrip('/')}/{plan.deployment.release_name}"


def rhoai_mooncake_spec(plan: ResolvedRunPlan) -> RhoaiMooncakeSpec | None:
    raw = plan.deployment.options.get("mooncake_store")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValidationError("options.mooncake_store must be a mapping")
    if plan.deployment.platform != "rhoai" or plan.deployment.mode == "isvc":
        raise ValidationError(
            "options.mooncake_store is supported only for rhoai "
            "LLMInferenceService deployments"
        )
    if not plan.deployment.runtime.image:
        raise ValidationError("Mooncake deployments require runtime.image")

    mode = str(raw.get("mode") or "").strip()
    if mode not in {"embedded", "standalone-store"}:
        raise ValidationError(
            "options.mooncake_store.mode must be 'embedded' or 'standalone-store'"
        )
    protocol = str(raw.get("protocol") or "").strip()
    if protocol not in {"rdma", "tcp"}:
        raise ValidationError("options.mooncake_store.protocol must be 'rdma' or 'tcp'")
    local_buffer_size = str(raw.get("local_buffer_size") or "").strip()
    if not local_buffer_size:
        raise ValidationError("options.mooncake_store.local_buffer_size is required")
    device_name = str(raw.get("device_name") or "").strip()
    validate_mooncake_options(raw)
    lease_ttl = raw.get("kv_lease_ttl_ms")
    offload_local_buffer_size_bytes = raw.get("offload_local_buffer_size_bytes")
    ratio = raw.get("eviction_high_watermark_ratio")
    eviction_high_watermark_ratio = float(ratio) if ratio is not None else None

    if mode == "embedded":
        global_segment_size = str(raw.get("global_segment_size") or "").strip()
        if not global_segment_size:
            raise ValidationError(
                "options.mooncake_store.global_segment_size is required for "
                "embedded mode"
            )
        return RhoaiMooncakeSpec(
            mode=mode,
            global_segment_size=global_segment_size,
            local_buffer_size=local_buffer_size,
            protocol=protocol,
            device_name=device_name,
            kv_lease_ttl_ms=lease_ttl,
            eviction_high_watermark_ratio=eviction_high_watermark_ratio,
        )

    store_global_segment_size = str(raw.get("store_global_segment_size") or "").strip()
    host_path_name = str(raw.get("host_path_name") or "").strip()
    volume_name = str(raw.get("volume_name") or "").strip()
    if host_path_name and volume_name:
        raise ValidationError(
            "options.mooncake_store must set only one of volume_name or host_path_name"
        )
    mount_name = volume_name or host_path_name
    offload_path = str(raw.get("offload_path") or "").strip()
    offload_size_limit_bytes = str(raw.get("offload_size_limit_bytes") or "").strip()
    if not store_global_segment_size:
        raise ValidationError(
            "options.mooncake_store.store_global_segment_size is required for "
            "standalone-store mode"
        )
    if not mount_name:
        raise ValidationError(
            "options.mooncake_store.volume_name is required for standalone-store mode"
        )
    if not offload_path.startswith("/"):
        raise ValidationError(
            "options.mooncake_store.offload_path must be an absolute path"
        )
    if not offload_size_limit_bytes.isdigit() or int(offload_size_limit_bytes) <= 0:
        raise ValidationError(
            "options.mooncake_store.offload_size_limit_bytes must be a positive integer"
        )

    mounts = list(plan.deployment.runtime.host_paths)
    if volume_name:
        mounts.extend(plan.deployment.runtime.pvc_mounts)
    matching_mounts = [
        mount for mount in mounts if mount.name == mount_name and not mount.read_only
    ]
    if len(matching_mounts) != 1:
        raise ValidationError(
            "options.mooncake_store volume must reference exactly one writable "
            "runtime.host_paths or runtime.pvc_mounts entry"
        )
    if matching_mounts[0].mount_path != offload_path:
        raise ValidationError(
            "options.mooncake_store.offload_path must match the referenced "
            "volume mount_path"
        )
    resources = raw.get("resources", {})
    if not isinstance(resources, dict) or set(resources) - {"requests", "limits"}:
        raise ValidationError("mooncake_store.resources must contain requests/limits")
    for kind, quantities in resources.items():
        if (
            not isinstance(quantities, dict)
            or set(quantities) - {"cpu", "memory", "ephemeral-storage"}
            or any(
                not isinstance(value, str) or not value.strip()
                for value in quantities.values()
            )
        ):
            raise ValidationError(
                f"mooncake_store.resources.{kind} must map CPU/memory/storage to quantities"
            )
    return RhoaiMooncakeSpec(
        mode=mode,
        global_segment_size="0",
        local_buffer_size=local_buffer_size,
        protocol=protocol,
        device_name=device_name,
        store_global_segment_size=store_global_segment_size,
        volume_name=mount_name,
        offload_path=offload_path,
        offload_size_limit_bytes=offload_size_limit_bytes,
        store_resources=deepcopy(resources),
        kv_lease_ttl_ms=lease_ttl,
        offload_local_buffer_size_bytes=offload_local_buffer_size_bytes,
        eviction_high_watermark_ratio=eviction_high_watermark_ratio,
    )


def _labels(plan: ResolvedRunPlan, component: str) -> dict[str, str]:
    return {
        "app.kubernetes.io/name": mooncake_master_name(plan),
        "app.kubernetes.io/component": component,
        "app.kubernetes.io/managed-by": "benchflow",
        **source_labels(plan),
        "benchflow.io/release": plan.deployment.release_name,
    }


def _master_address(plan: ResolvedRunPlan) -> str:
    return (
        f"{mooncake_master_service_name(plan)}."
        f"{plan.deployment.namespace}.svc:{MOONCAKE_MASTER_PORT}"
    )


def render_rhoai_mooncake_manifests(plan: ResolvedRunPlan) -> list[dict[str, Any]]:
    spec = rhoai_mooncake_spec(plan)
    if spec is None:
        return []
    master_name = mooncake_master_name(plan)
    master_labels = _labels(plan, "mooncake-master")
    config = {
        "mode": spec.mode,
        "metadata_server": "P2PHANDSHAKE",
        "master_server_address": _master_address(plan),
        "global_segment_size": spec.global_segment_size,
        "local_buffer_size": spec.local_buffer_size,
        "protocol": spec.protocol,
        "device_name": spec.device_name,
        "enable_offload": spec.is_standalone,
    }
    configmap = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": mooncake_configmap_name(plan),
            "namespace": plan.deployment.namespace,
            "labels": _labels(plan, "mooncake-config"),
        },
        "data": {MOONCAKE_CONFIG_FILENAME: json.dumps(config, indent=2) + "\n"},
    }
    service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {
            "name": mooncake_master_service_name(plan),
            "namespace": plan.deployment.namespace,
            "labels": master_labels,
        },
        "spec": {
            "selector": master_labels,
            "ports": [
                {
                    "name": "rpc",
                    "port": MOONCAKE_MASTER_PORT,
                    "targetPort": "rpc",
                    "protocol": "TCP",
                }
            ],
        },
    }
    master_flags = [
        "--rpc_address=0.0.0.0",
        f"--rpc_port={MOONCAKE_MASTER_PORT}",
        f"--metrics_port={MOONCAKE_MASTER_METRICS_PORT}",
    ]
    if spec.kv_lease_ttl_ms is not None:
        master_flags.append(f"--default_kv_lease_ttl={spec.kv_lease_ttl_ms}")
    eviction_high_watermark_ratio = spec.eviction_high_watermark_ratio
    if spec.is_standalone:
        master_flags.extend(
            [
                "--enable_offload",
                "--offload_on_evict",
                "--enable_disk_eviction",
            ]
        )
        if eviction_high_watermark_ratio is None:
            eviction_high_watermark_ratio = 0.99
    if eviction_high_watermark_ratio is not None:
        master_flags.append(
            f"--eviction_high_watermark_ratio={eviction_high_watermark_ratio}"
        )
    if spec.is_standalone:
        master_flags.append("--eviction_ratio=0.05")
    # The vLLM image packages Mooncake's shared libraries outside the default
    # loader path. Copying the binary to /tmp also avoids executing it from the
    # Python package directory under OpenShift's restricted runtime policy.
    master_script = "\n".join(
        [
            "set -eu",
            "MOONCAKE_DIR=\"$(python3 -c 'from importlib.util import find_spec; "
            'print(next(iter(find_spec("mooncake").submodule_search_locations)))'
            "')\"",
            "MOONCAKE_LIB_DIRS=\"$(python3 -c 'from pathlib import Path; "
            "from importlib.util import find_spec; "
            'p = Path(next(iter(find_spec("mooncake").submodule_search_locations))); '
            'print(":".join(str(d) for d in sorted(p.parent.glob("mooncake_transfer_engine*.libs"))))'
            "')\"",
            'cp "$MOONCAKE_DIR/mooncake_master" /tmp/mooncake_master',
            "chmod +x /tmp/mooncake_master",
            (
                'export LD_LIBRARY_PATH="$MOONCAKE_DIR:$MOONCAKE_LIB_DIRS:${LD_LIBRARY_PATH:-}"'
            ),
            "exec /tmp/mooncake_master " + " ".join(master_flags),
        ]
    )
    pod_spec: dict[str, Any] = {
        "containers": [
            {
                "name": "mooncake-master",
                "image": plan.deployment.runtime.image,
                "command": ["/bin/bash", "-c"],
                "args": [master_script],
                "ports": [
                    {
                        "name": "rpc",
                        "containerPort": MOONCAKE_MASTER_PORT,
                        "protocol": "TCP",
                    },
                    {
                        "name": "metrics",
                        "containerPort": MOONCAKE_MASTER_METRICS_PORT,
                        "protocol": "TCP",
                    },
                ],
                "readinessProbe": {
                    "tcpSocket": {"port": "rpc"},
                    "initialDelaySeconds": 2,
                    "periodSeconds": 5,
                },
                "livenessProbe": {
                    "tcpSocket": {"port": "rpc"},
                    "initialDelaySeconds": 10,
                    "periodSeconds": 10,
                },
                "resources": {
                    "requests": {"cpu": "1", "memory": "512Mi"},
                    "limits": {"cpu": "4", "memory": "4Gi"},
                },
            }
        ]
    }
    # Keep the coordinator on the same permitted nodes as the serving workload.
    # Copy only placement fields; the master must never request model GPUs.
    runtime = plan.deployment.runtime
    for key, value in (
        ("nodeSelector", runtime.node_selector),
        ("affinity", runtime.affinity),
        ("tolerations", runtime.tolerations),
    ):
        if value:
            pod_spec[key] = deepcopy(value)
    if plan.deployment.runtime.image_pull_secrets:
        pod_spec["imagePullSecrets"] = list(plan.deployment.runtime.image_pull_secrets)
    deployment = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {
            "name": master_name,
            "namespace": plan.deployment.namespace,
            "labels": master_labels,
        },
        "spec": {
            "replicas": 1,
            "selector": {"matchLabels": master_labels},
            "template": {
                "metadata": {"labels": master_labels},
                "spec": pod_spec,
            },
        },
    }
    monitor = {
        "apiVersion": "monitoring.coreos.com/v1",
        "kind": "PodMonitor",
        "metadata": {
            "name": master_name,
            "namespace": plan.deployment.namespace,
            "labels": master_labels,
        },
        "spec": {
            "selector": {"matchLabels": master_labels},
            "namespaceSelector": {"matchNames": [plan.deployment.namespace]},
            "podMetricsEndpoints": [
                {
                    "port": "metrics",
                    "path": "/metrics",
                    "interval": "15s",
                    "relabelings": [
                        {
                            "targetLabel": "benchflow_release",
                            "replacement": plan.deployment.release_name,
                        }
                    ],
                }
            ],
        },
    }
    from .platforms.rhoai_dra import exclude_helper_nodes, helper_exclusions

    exclude_helper_nodes(
        deployment["spec"]["template"]["spec"], helper_exclusions(plan)
    )
    return [configmap, service, deployment, monitor]


def rhoai_mooncake_model_volume(plan: ResolvedRunPlan) -> dict[str, Any] | None:
    if rhoai_mooncake_spec(plan) is None:
        return None
    return {
        "name": "mooncake-config",
        "configMap": {"name": mooncake_configmap_name(plan)},
    }


def rhoai_mooncake_model_volume_mount(plan: ResolvedRunPlan) -> dict[str, Any] | None:
    if rhoai_mooncake_spec(plan) is None:
        return None
    return {
        "name": "mooncake-config",
        "mountPath": MOONCAKE_CONFIG_MOUNT_PATH,
        "readOnly": True,
    }


def rhoai_mooncake_model_env(plan: ResolvedRunPlan) -> list[dict[str, Any]]:
    spec = rhoai_mooncake_spec(plan)
    if spec is None:
        return []
    env = [{"name": "MOONCAKE_CONFIG_PATH", "value": mooncake_config_path()}]
    if spec.is_standalone:
        env.append(
            {
                "name": "MOONCAKE_STORE_HOST",
                "valueFrom": {
                    "fieldRef": {"apiVersion": "v1", "fieldPath": "status.podIP"}
                },
            }
        )
        env.append(
            {
                "name": "MOONCAKE_PREFERRED_SEGMENT",
                "value": f"$(MOONCAKE_STORE_HOST):{MOONCAKE_STORE_PORT}",
            }
        )
    return env


def rhoai_mooncake_store_sidecar(plan: ResolvedRunPlan) -> dict[str, Any] | None:
    spec = rhoai_mooncake_spec(plan)
    if spec is None or not spec.is_standalone:
        return None
    release_dir = mooncake_store_release_directory(plan)
    if release_dir is None:
        raise AssertionError(
            "Standalone Mooncake sidecar is missing its release directory"
        )
    pod_dir = f"{release_dir}/$POD_NAME"
    command = "\n".join(
        [
            "set -eu",
            f"release_dir={json.dumps(release_dir)}",
            f"pod_dir={json.dumps(pod_dir)}",
            'mkdir -p -m 1777 "$release_dir"',
            'rm -rf -- "$pod_dir"',
            'mkdir -p "$pod_dir"',
            'export MOONCAKE_OFFLOAD_FILE_STORAGE_PATH="$pod_dir"',
            "exec mooncake_client "
            '--host="$MOONCAKE_LOCAL_HOSTNAME" '
            f"--port={MOONCAKE_STORE_PORT} "
            '--master_server_address="$MOONCAKE_MASTER" '
            '--metadata_server="$MOONCAKE_TE_META_DATA_SERVER" '
            '--protocol="$MOONCAKE_PROTOCOL" '
            '--device_names="$MOONCAKE_DEVICE" '
            '--global_segment_size="$MOONCAKE_GLOBAL_SEGMENT_SIZE" '
            "--local_buffer_size=0 --enable_offload=true",
        ]
    )
    sidecar = {
        "name": "mooncake-store",
        "image": plan.deployment.runtime.image,
        "command": ["/bin/sh", "-ec"],
        "args": [command],
        "ports": [
            {
                "name": "store",
                "containerPort": MOONCAKE_STORE_PORT,
                "protocol": "TCP",
            }
        ],
        "env": [
            # The CUDA-enabled Mooncake client links libcuda even in TCP mode.
            # Request driver libraries through the NVIDIA runtime, without GPUs.
            {"name": "NVIDIA_VISIBLE_DEVICES", "value": "none"},
            {"name": "NVIDIA_DRIVER_CAPABILITIES", "value": "compute,utility"},
            {
                "name": "POD_NAME",
                "valueFrom": {
                    "fieldRef": {"apiVersion": "v1", "fieldPath": "metadata.name"}
                },
            },
            {
                "name": "MOONCAKE_LOCAL_HOSTNAME",
                "valueFrom": {
                    "fieldRef": {"apiVersion": "v1", "fieldPath": "status.podIP"}
                },
            },
            {"name": "MOONCAKE_TE_META_DATA_SERVER", "value": "P2PHANDSHAKE"},
            {"name": "MOONCAKE_MASTER", "value": _master_address(plan)},
            {"name": "MOONCAKE_PROTOCOL", "value": spec.protocol},
            {"name": "MOONCAKE_DEVICE", "value": spec.device_name},
            {
                "name": "MOONCAKE_GLOBAL_SEGMENT_SIZE",
                "value": spec.store_global_segment_size,
            },
            {"name": "MOONCAKE_LOCAL_BUFFER_SIZE", "value": "0"},
            {
                "name": "MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES",
                "value": spec.offload_size_limit_bytes,
            },
            {
                # The default bucket backend has its own eviction quota.
                "name": "MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE",
                "value": spec.offload_size_limit_bytes,
            },
        ],
        "volumeMounts": [{"name": spec.volume_name, "mountPath": spec.offload_path}],
        "lifecycle": {
            "preStop": {
                "exec": {
                    "command": [
                        "/bin/sh",
                        "-ec",
                        f"rm -rf -- {json.dumps(pod_dir)}",
                    ]
                }
            }
        },
        "resources": deepcopy(spec.store_resources),
    }
    if spec.offload_local_buffer_size_bytes is not None:
        sidecar["env"].append(
            {
                "name": "MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES",
                "value": str(spec.offload_local_buffer_size_bytes),
            }
        )
    sidecar["env"].extend(
        {"name": name, "value": plan.deployment.runtime.env[name]}
        for name in MOONCAKE_STORE_ENV_KEYS
        if name in plan.deployment.runtime.env
    )
    return sidecar
