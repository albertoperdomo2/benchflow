"""Patch the pod and runtime container selected by the platform renderer."""

from typing import Any, Protocol

from ..contracts.deployment import DeploymentSource
from ..profiling import nsys, py_spy


class PodPatch(Protocol):
    def apply(self, container: dict, pod: dict, plan: DeploymentSource) -> None: ...


def _merge_named(items: list[dict], item: dict[str, Any]) -> None:
    for index, existing in enumerate(items):
        if existing.get("name") == item["name"]:
            items[index] = item
            return
    items.append(item)


class RuntimeVolumes:
    def apply(self, container, pod, plan):
        runtime = plan.deployment.runtime
        if not (runtime.host_paths or runtime.pvc_mounts or runtime.shared_memory_size):
            return
        mounts = container.setdefault("volumeMounts", [])
        volumes = pod.setdefault("volumes", [])
        if runtime.shared_memory_size:
            _merge_named(mounts, {"name": "dshm", "mountPath": "/dev/shm"})
            _merge_named(
                volumes,
                {
                    "name": "dshm",
                    "emptyDir": {
                        "medium": "Memory",
                        "sizeLimit": runtime.shared_memory_size,
                    },
                },
            )
        for mount in (*runtime.host_paths, *runtime.pvc_mounts):
            _merge_named(
                mounts,
                {
                    "name": mount.name,
                    "mountPath": mount.mount_path,
                    "readOnly": mount.read_only,
                },
            )
        for mount in runtime.host_paths:
            spec = {"path": mount.host_path}
            if mount.type:
                spec["type"] = mount.type
            _merge_named(volumes, {"name": mount.name, "hostPath": spec})
        for mount in runtime.pvc_mounts:
            _merge_named(
                volumes,
                {
                    "name": mount.name,
                    "persistentVolumeClaim": {"claimName": mount.claim_name},
                },
            )


class NsightInstrumentation:
    def apply(self, container, pod, plan):
        nsys.instrument(container, pod, plan)


class PySpyInstrumentation:
    def apply(self, container, pod, plan):
        py_spy.instrument(container, pod, plan)


POD_PATCHES: tuple[PodPatch, ...] = (
    RuntimeVolumes(),
    NsightInstrumentation(),
    PySpyInstrumentation(),
)


def patch_runtime_pod(container: dict, pod: dict, plan: DeploymentSource) -> None:
    for patch in POD_PATCHES:
        patch.apply(container, pod, plan)
