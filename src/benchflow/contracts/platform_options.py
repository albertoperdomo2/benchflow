"""Supported profile options, kept in their portable RunPlan representation."""

from typing import TypedDict


class CacheOptions(TypedDict, total=False):
    cpu_gib: int
    chunk_size: int
    verify_readback: bool


class OffloadOptions(TypedDict, total=False):
    enabled: bool
    type: str
    mount_path: str
    directory_path: str
    storage_events_port: int
    pvc_name: str
    storage_class: str
    size: str
    access_mode: str
    host_path: str
    host_path_type: str


class MooncakeOptions(TypedDict, total=False):
    mode: str
    offload_local_buffer_size_bytes: int
    eviction_high_watermark_ratio: float
    kv_lease_ttl_ms: int
    global_segment_size: str
    local_buffer_size: str
    protocol: str
    device_name: str
    store_global_segment_size: str
    host_path_name: str
    volume_name: str
    offload_path: str
    offload_size_limit_bytes: str
    resources: dict


class ProbeOptions(TypedDict, total=False):
    httpGet: dict
    tcpSocket: dict
    grpc: dict
    exec: dict
    initialDelaySeconds: int
    periodSeconds: int
    timeoutSeconds: int
    successThreshold: int
    failureThreshold: int
    terminationGracePeriodSeconds: int


class EppOptions(TypedDict, total=False):
    epp_config: str
    epp_verbosity: int
    epp_allow_experimental_plugins: bool
    lmcache: CacheOptions


class LlmdOptions(EppOptions, total=False):
    accelerator: str
    infra_provider: str
    epp_node_name: str
    request_diagnostics: bool
    storage_offloading: OffloadOptions | bool


class GpuClaimOptions(TypedDict, total=False):
    template: str
    nodes: list
    exclude_helpers_from: list


class RhoaiOptions(EppOptions, total=False):
    precise_prefix_cache_routing: bool
    enable_auth: bool
    tracing_provider: str
    startup_probe: ProbeOptions | bool
    mooncake_store: MooncakeOptions
    gpu_claim: GpuClaimOptions


class DistributedOptions(TypedDict, total=False):
    enabled: bool
    master_port: int
    host_network: bool
    host_ipc: bool


class VllmOptions(TypedDict, total=False):
    model_path: str
    distributed: DistributedOptions


PlatformOptions = LlmdOptions | RhoaiOptions | VllmOptions
