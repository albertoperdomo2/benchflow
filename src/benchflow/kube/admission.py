"""Target-wide capacity and platform ownership shared by independent Kueue controllers."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..cluster import (
    CommandError,
    require_any_command,
    run_command,
    run_json_command,
    use_kubeconfig,
)
from ..gpu_resources import NVIDIA_GPU_RESOURCE
from .registration import ADMISSION_NAME


POD_RELEASE = "benchflow.io/release"
RELEASE_NAMESPACE = "benchflow.io/release-namespace"


def _container_gpu_request(container):
    resources = container.get("resources", {})
    value = resources.get("requests", {}).get(
        NVIDIA_GPU_RESOURCE, resources.get("limits", {}).get(NVIDIA_GPU_RESOURCE, 0)
    )
    try:
        return int(value)
    except (ValueError, TypeError) as exc:
        raise CommandError(f"Invalid GPU request on a target pod: {value!r}") from exc


@dataclass(frozen=True)
class GpuUsage:
    total: int = 0
    by_release: dict[tuple[str, str], int] = field(default_factory=dict)

    @classmethod
    def from_pods(cls, pods):
        total = 0
        by_release = Counter()
        for pod in pods:
            if pod.get("status", {}).get("phase") not in {"Pending", "Running"}:
                continue
            spec = pod.get("spec", {})

            # Kubernetes schedules the greater of the concurrent app containers
            # and the peak init-container request, including restartable sidecars.
            apps = sum(
                _container_gpu_request(container)
                for container in spec.get("containers", [])
            )
            sidecars = peak = 0
            for init in spec.get("initContainers", []):
                count = _container_gpu_request(init)
                peak = max(peak, sidecars + count)
                if init.get("restartPolicy") == "Always":
                    sidecars += count
            count = max(apps + sidecars, peak)
            total += count
            if release := _pod_release(pod):
                by_release[release] += count
        return cls(total, dict(by_release))

    @classmethod
    def from_claims(cls, claims, pods):
        pods_by_uid = {p["metadata"]["uid"]: _pod_release(p) for p in pods}
        devices = {}
        for claim in claims:
            status = claim.get("status", {})
            users = {
                pods_by_uid.get(ref.get("uid")) for ref in status.get("reservedFor", [])
            }
            release = next(iter(users)) if len(users) == 1 else None
            for gpu in (
                status.get("allocation", {}).get("devices", {}).get("results", [])
            ):
                if (
                    gpu.get("driver") == "gpu.nvidia.com"
                    and gpu.get("pool")
                    and gpu.get("device")
                ):
                    key = (gpu["pool"], gpu["device"])
                    devices.setdefault(key, set()).add(release)
        by_release = Counter(
            next(iter(owners))
            for owners in devices.values()
            if len(owners) == 1 and None not in owners
        )
        return cls(len(devices), dict(by_release))


def _pod_release(pod):
    meta = pod["metadata"]
    labels = meta.get("labels", {})
    release = labels.get(POD_RELEASE)
    if not release:
        # RHOAI creates these pods itself and names them after its own resource,
        # which BenchFlow names after the release.
        if labels.get("app.kubernetes.io/part-of") == "llminferenceservice":
            release = labels.get("app.kubernetes.io/name")
        else:
            release = labels.get("serving.kserve.io/inferenceservice")
    return (meta["namespace"], release) if release else None


@dataclass(frozen=True)
class Reservation:
    authority: str
    namespace: str
    name: str
    uid: str
    created: str
    setup: str
    gpus: int
    exclusive: bool
    release: str
    release_namespace: str
    execution: str = ""
    owner: str = ""
    operation: str = ""

    def __post_init__(self):
        if (
            not self.authority
            or not self.uid
            or type(self.gpus) is not int
            or self.gpus < 0
        ):
            raise CommandError("Invalid target reservation identity or GPU count")

    @property
    def order(self):
        return self.created, self.name, self.namespace, self.uid

    @property
    def serving_release(self):
        return self.release_namespace, self.release


def _records(data, prefix):
    try:
        records = {
            key: Reservation(**json.loads(value))
            for key, value in data.items()
            if key.startswith(prefix)
        }
        for key, record in records.items():
            if key != prefix + record.uid:
                raise ValueError(f"Invalid reservation {key}")
        return records
    except (TypeError, ValueError) as exc:
        raise CommandError(
            f"Invalid target admission record in {ADMISSION_NAME}"
        ) from exc


class TargetAdmission:
    """Compare-and-swap one target ConfigMap before reporting Ready to Kueue."""

    def __init__(self, namespace: str, authority: str, kubeconfig: Path | None):
        self.namespace = namespace
        self.authority = authority
        self.kubeconfig = kubeconfig

    def _read(self):
        with use_kubeconfig(self.kubeconfig, inherit=False):
            return run_json_command(
                [
                    require_any_command("oc", "kubectl"),
                    "get",
                    "configmap",
                    ADMISSION_NAME,
                    "-n",
                    self.namespace,
                    "-o",
                    "json",
                ]
            )

    def _patch(self, version, changes):
        patch = {"metadata": {"resourceVersion": version}, "data": changes}
        with use_kubeconfig(self.kubeconfig, inherit=False):
            result = run_command(
                [
                    require_any_command("oc", "kubectl"),
                    "patch",
                    "configmap",
                    ADMISSION_NAME,
                    "-n",
                    self.namespace,
                    "--type=merge",
                    "-p",
                    json.dumps(patch),
                ],
                check=False,
                capture_output=True,
            )
        if result.returncode:
            error = result.stderr or result.stdout
            if "(Conflict)" in error or "object has been modified" in error:
                return False
            raise CommandError(
                f"Cannot update target admission in {self.namespace}: {error}"
            )
        return True

    def _update(self, decide):
        for _ in range(5):
            resource = self._read()
            data = resource.get("data") or {}
            if data.get(f"draining.{self.authority}"):
                raise CommandError("Target registration is being removed")
            changes, reason = decide(data)
            if not changes or self._patch(
                resource["metadata"]["resourceVersion"], changes
            ):
                return reason
        raise CommandError(
            "Concurrent target admission updates; retry on the next reconciliation"
        )

    def sync(self, active, held, waiting, retired, lookup, using_target):
        """Adopt pre-upgrade grants and remove only this controller's finished records.

        An unlisted workload can belong to a newly onboarded namespace. Consult
        the issuing control cluster before freeing its physical reservation.
        """
        ready = f"ready.{self.authority}"

        def decide(data):
            changes = {}
            grants = held.copy()
            migrating = data.get(ready) != "v1"
            for uid, (reservation, quota) in active.items():
                if uid in grants:
                    continue
                recorded = "held." + uid in data
                if (recorded and quota) or (
                    (recorded or migrating)
                    and using_target(reservation, granted=recorded)
                ):
                    # Remember an owner attached after admission. It can outlive
                    # both the Kueue quota and the original PipelineRun.
                    grants[uid] = reservation
            for prefix, wanted in (("held.", grants), ("waiting.", waiting)):
                records = _records(data, prefix)
                for key, reservation in records.items():
                    if (
                        reservation.authority != self.authority
                        or reservation.uid in wanted
                    ):
                        continue
                    uid = reservation.uid
                    if uid not in active and uid not in retired:
                        existing = lookup(reservation.namespace, reservation.name)
                        if existing and existing["metadata"]["uid"] == uid:
                            continue
                    if prefix == "held." and using_target(
                        reservation, granted=uid not in retired
                    ):
                        continue
                    changes[key] = None
                for uid, reservation in wanted.items():
                    key = prefix + uid
                    if key in records and records[key].authority != self.authority:
                        raise CommandError(
                            f"Workload UID {uid} is held by another target controller"
                        )
                    encoded = json.dumps(asdict(reservation), sort_keys=True)
                    if data.get(key) != encoded:
                        changes[key] = encoded
            if data.get(ready) != "v1":
                changes[ready] = "v1"
            return changes, ""

        self._update(decide)

    def reserve(self, request: Reservation, capacity: int, usage: GpuUsage) -> str:
        key = "held." + request.uid

        def decide(data):
            held = _records(data, "held.")
            if key in held:
                if held[key] != request:
                    raise CommandError(
                        f"Target reservation changed for Workload {request.uid}"
                    )
                return {}, ""
            if data.get(f"ready.{self.authority}") != "v1":
                raise CommandError(
                    "Target admission has not synchronized this controller"
                )
            if any(record.exclusive or request.exclusive for record in held.values()):
                return {}, "exclusive platform teardown requires the target to drain"
            barriers = _records(data, "waiting.")
            if any(barrier.order < request.order for barrier in barriers.values()):
                return {}, "an earlier exclusive platform teardown must finish"
            if any(record.setup != request.setup for record in held.values()):
                return (
                    {},
                    "another workload holds an incompatible platform setup on this target",
                )
            if request.release and any(
                record.serving_release == request.serving_release
                for record in held.values()
            ):
                return (
                    {},
                    "another workload holds this serving release in the target namespace",
                )

            # A grant can precede its serving pods. Count each release's live GPUs
            # once, and count unlabelled pods and externally allocated devices in full.
            reserved = Counter()
            for record in held.values():
                reserved[record.serving_release] += record.gpus
            pending = sum(
                max(0, count - usage.by_release.get(release, 0))
                for release, count in reserved.items()
            )
            available = max(0, capacity - usage.total - pending)
            if request.gpus > available:
                return (
                    {},
                    f"physical target has {available}/{capacity} GPU(s) free across its controllers",
                )
            return {key: json.dumps(asdict(request), sort_keys=True)}, ""

        return self._update(decide)

    def release(self, request: Reservation):
        key = "held." + request.uid

        def decide(data):
            if (
                key in data
                and _records({key: data[key]}, "held.")[key].authority == self.authority
            ):
                return {key: None}, ""
            return {}, ""

        self._update(decide)
