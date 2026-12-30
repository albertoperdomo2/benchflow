"""Choose the caller or a target Job from network reachability and volume locality."""

from __future__ import annotations

from abc import ABC, abstractmethod
import fcntl
import os
import re
import shutil
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar
from urllib.parse import urlparse

from ..bundle import load_bundle, write_manifest
from ..bundle.manifest import EVIDENCE_ROOTS, locked_bundle
from ..cluster import CommandError, remaining_command_time, resolve_target_base_url
from ..contracts import ValidationError
from ..contracts.deployment import DeploymentSource
from ..contracts.model_cache import ModelCacheRequest, workload_namespace
from ..json_io import read_object, write_object
from ..remote_jobs import (
    RemoteJobFailed,
    copy_remote_results_directory,
    generate_remote_job_name,
    remote_job_prefix,
    remote_job_results_dir,
    remote_run_plan_json,
    run_remote_job,
    stop_target_job,
)
from ..waiting import wait_for_completions, wait_for_endpoint
from . import target_plan

T = TypeVar("T")
Source = TypeVar("Source", bound=DeploymentSource | ModelCacheRequest)
_POD_NAMESPACE = Path("/var/run/secrets/kubernetes.io/serviceaccount/namespace")


@dataclass(frozen=True)
class TargetCommand:
    """A public worker command with its required volumes and deadline."""

    kind: str
    args: list[str]
    timeout_seconds: int | None = 3600
    models_pvc: str | None = None


@dataclass(frozen=True)
class CollectionJournal:
    """Commit a standalone producer's evidence while its durable bundle lock is held."""

    root: Path
    job_kind: str
    evidence: tuple[str, ...]
    merge_previous: Callable[[Path], None]


class Executor(ABC):
    @abstractmethod
    def run_step(
        self,
        plan: Source,
        *,
        command: TargetCommand,
        local: Callable[[Source], T],
        bundle: Path | None = None,
    ) -> T | None:
        """Run an action whose durable output stays on the target."""

    @abstractmethod
    def run_bundle(
        self,
        plan: Source,
        *,
        job_kind: str,
        bundle: Path,
        args: Callable[[Path], list[str]],
        local: Callable[[Source], T],
        evidence: tuple[str, ...],
        journal: CollectionJournal | None = None,
    ) -> T | None:
        """Run a producer and return its evidence to the caller's bundle."""


@dataclass(frozen=True)
class LocalExecutor(Executor):
    requires_context: bool = True

    def run_step(self, plan, *, command, local, bundle=None):
        return local(plan)

    def run_bundle(
        self,
        plan: Source,
        *,
        job_kind: str,
        bundle: Path,
        args: Callable[[Path], list[str]],
        local: Callable[[Source], T],
        evidence: tuple[str, ...],
        journal: CollectionJournal | None = None,
    ) -> T:
        if not self.requires_context:
            return local(plan)
        with target_plan(plan) as scoped:
            return local(scoped)


class TargetJobExecutor(Executor):
    def run_step(self, plan, *, command, local, bundle=None):
        job = generate_remote_job_name(plan, command.kind)
        mount = {"name": "models-storage", "mountPath": "/models-storage"}
        volume = {
            "name": "models-storage",
            "persistentVolumeClaim": {"claimName": command.models_pvc},
        }
        record = {
            "job_kind": command.kind,
            "remote_path": None,
            "evidence": [],
            "materialized": False,
        }
        with target_plan(plan) as scoped:
            if bundle is not None:
                _job_journal(bundle, update={job: record})
            try:
                run_remote_job(
                    scoped,
                    job_kind=command.kind,
                    job_name=job,
                    args=command.args,
                    timeout_seconds=command.timeout_seconds,
                    volume_mounts=[mount] if command.models_pvc else [],
                    volumes=[volume] if command.models_pvc else [],
                )
            except (CommandError, KeyboardInterrupt) as exc:
                if not isinstance(exc, RemoteJobFailed):
                    try:
                        stop_target_job(scoped, job_name=job, job_kind=command.kind)
                    except CommandError as stop_error:
                        exc.add_note(str(stop_error))
                        raise exc from stop_error
                if bundle is not None:
                    _job_journal(bundle, update={job: {**record, "materialized": True}})
                raise
            if bundle is not None:
                _job_journal(bundle, update={job: {**record, "materialized": True}})

    def run_bundle(
        self,
        plan: Source,
        *,
        job_kind: str,
        bundle: Path,
        args: Callable[[Path], list[str]],
        local: Callable[[Source], T],
        evidence: tuple[str, ...],
        journal: CollectionJournal | None = None,
    ) -> None:
        job = generate_remote_job_name(plan, job_kind)
        remote = Path(remote_job_results_dir(job)) / "bundle"
        record = {
            "job_kind": job_kind,
            "remote_path": str(remote),
            "evidence": list(evidence),
            "materialized": False,
        }
        ledger = journal.root if journal is not None else bundle
        collection = journal is not None
        with target_plan(plan) as scoped:
            _job_journal(ledger, update={job: record}, collection=collection)
            failure = None
            try:
                run_remote_job(
                    scoped,
                    job_kind=job_kind,
                    job_name=job,
                    args=args(remote),
                    mount_results_pvc=True,
                    timeout_seconds=remaining_command_time(
                        3600 if job_kind in {"artifacts", "metrics"} else None
                    ),
                )
            except (CommandError, KeyboardInterrupt) as exc:
                failure = exc
            try:
                if failure is not None and not isinstance(failure, RemoteJobFailed):
                    stop_target_job(scoped, job_name=job, job_kind=job_kind)
                _materialize_job(
                    scoped,
                    bundle,
                    job,
                    record,
                    allow_missing=failure is not None,
                    journal=journal,
                )
            except CommandError as exc:
                if failure:
                    failure.add_note(str(exc))
                    raise failure from exc
                raise
            if failure:
                raise failure


def _job_journal(
    bundle: Path, *, update: dict | None = None, collection: bool = False
) -> dict:
    directory = "collection" if collection else "metadata"
    journal = bundle / directory / "target-jobs.json"
    lock_path = bundle / ".target-jobs.lock"
    if journal.parent.is_symlink() or journal.is_symlink() or lock_path.is_symlink():
        raise ValidationError(
            "The target Job journal and its lock must belong to the bundle"
        )
    if update is None:
        return read_object(journal) if journal.is_file() else {}
    journal.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        entries = _job_journal(bundle, collection=collection)
        entries.update(update)
        write_object(journal, entries)
    return entries


def _materialize_job(
    plan,
    bundle: Path,
    job: str,
    record: dict,
    *,
    allow_missing: bool,
    journal: CollectionJournal | None = None,
) -> None:
    remote = str(Path(remote_job_results_dir(job)) / "bundle")
    with TemporaryDirectory(
        prefix=".bflow-evidence-", dir=journal.root if journal is not None else None
    ) as work:
        source = Path(work)

        def finish():
            evidence = tuple(record["evidence"])
            if journal is not None:
                journal.merge_previous(source)
            _merge_evidence(source, bundle, evidence)
            if journal is not None:
                # The standalone producer holds the durable bundle's operation lock.
                # Keep the durable files before the target PVC is cleaned up.
                from ..bundle.collection import write_collected_evidence

                write_collected_evidence(source, journal.root, evidence)
            _job_journal(
                journal.root if journal is not None else bundle,
                update={job: {**record, "materialized": True}},
                collection=journal is not None,
            )

        copy_remote_results_directory(
            plan,
            remote_path=remote,
            local_dir=source,
            before_cleanup=finish,
            allow_missing=allow_missing,
        )


def _validate_job_record(plan, job, record):
    if not isinstance(record, dict):
        raise ValidationError(f"Invalid target Job record for {job!r}")
    kind, evidence = record.get("job_kind"), record.get("evidence")
    if not isinstance(kind, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", kind):
        raise ValidationError(f"Invalid target Job kind for {job!r}")
    prefix, _, suffix = job.rpartition("-")
    if not re.fullmatch(
        r"(?:[a-f0-9]{4}|[a-f0-9]{12})", suffix
    ) or prefix + "-" not in (
        remote_job_prefix(plan, kind),
        remote_job_prefix(plan, kind, legacy=True),
    ):
        raise ValidationError(f"Invalid target Job identity {job!r}")
    if not isinstance(evidence, list) or not all(
        isinstance(name, str) and name in (EVIDENCE_ROOTS | {"bundle.json"})
        for name in evidence
    ):
        raise ValidationError(f"Invalid evidence for target Job {job!r}")
    if isinstance(plan, ModelCacheRequest) and (kind != "model-download" or evidence):
        raise ValidationError(f"Unexpected Job in model cache recovery: {job!r}")
    remote = str(Path(remote_job_results_dir(job)) / "bundle") if evidence else None
    if record.get("remote_path") != remote:
        raise ValidationError(f"Invalid result directory for target Job {job!r}")


def recover_target_jobs(
    plan: DeploymentSource | ModelCacheRequest,
    bundle: Path,
    *,
    cancel_running: bool = True,
    journal: CollectionJournal | None = None,
) -> None:
    """Recover partial evidence left by a terminated caller, repeatably."""
    outstanding = {
        j: r
        for j, r in _job_journal(
            journal.root if journal is not None else bundle,
            collection=journal is not None,
        ).items()
        if not isinstance(r, dict) or r.get("materialized") is not True
        if journal is None
        or not isinstance(r, dict)
        or r.get("job_kind") == journal.job_kind
    }
    if not outstanding:
        return
    errors = []
    with target_plan(plan) as scoped:
        for job, record in sorted(outstanding.items()):
            try:
                _validate_job_record(plan, job, record)
                if journal is not None and record["evidence"] != list(journal.evidence):
                    raise ValidationError(
                        f"Unexpected evidence for collection Job {job!r}"
                    )
                stop_target_job(
                    scoped,
                    job_name=job,
                    job_kind=record["job_kind"],
                    cancel_running=cancel_running,
                )
                if record["evidence"]:
                    _materialize_job(
                        scoped, bundle, job, record, allow_missing=True, journal=journal
                    )
                else:
                    _job_journal(bundle, update={job: {**record, "materialized": True}})
            except Exception as exc:
                errors.append(f"{job}: {exc}")
    if errors:
        raise CommandError("Could not recover every target Job: " + "; ".join(errors))


def _merge_evidence(source: Path, destination: Path, evidence: tuple[str, ...]) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with locked_bundle(destination):
        for name in evidence:
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise ValidationError(f"Invalid evidence path {name!r}")
            if name == "bundle.json":
                continue
            item = source / path
            if item.is_dir():
                shutil.copytree(item, destination / path, dirs_exist_ok=True)
            elif item.is_file():
                (destination / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, destination / path)
        if (source / "bundle.json").is_file():
            incoming = load_bundle(source)
            added = {
                k: v for k, v in incoming.evidence.items() if (destination / v).exists()
            }
            if (destination / "bundle.json").is_file():
                old = load_bundle(destination)
                fields = incoming.to_dict()
                if "benchmark" not in evidence and old.outcome is not None:
                    fields.pop("outcome", None)
                    fields.pop("error_summary", None)
                for field in (
                    "evidence",
                    "steps",
                    "params",
                    "tags",
                    "grafana",
                    "measurement_window",
                ):
                    fields[field] = {
                        **getattr(old, field),
                        **(added if field == "evidence" else getattr(incoming, field)),
                    }
                incoming = replace(old, **fields)
            else:
                incoming = replace(incoming, evidence=added)
            write_manifest(destination, incoming)


def endpoint_is_internal(plan: DeploymentSource, endpoint: str | None = None) -> bool:
    target = plan.deployment.target
    host = urlparse(endpoint or target.base_url).hostname or ""
    labels = host.rstrip(".").split(".")
    if labels[-1] == "svc" or (len(labels) > 2 and labels[2] == "svc"):
        return True
    return (
        not endpoint or endpoint == target.base_url
    ) and target.endpoint_scope == "internal"


def select_executor(
    plan: DeploymentSource | ModelCacheRequest,
    *,
    network: bool = False,
    endpoint: str | None = None,
    target_api: bool = False,
    models_path: Path | None = None,
    require_models: bool = False,
    require_replay_cache: bool = False,
) -> LocalExecutor | TargetJobExecutor:
    if os.environ.get("BENCHFLOW_TARGET_JOB") == "1":
        return LocalExecutor()
    remote = plan.target_cluster.enabled()
    in_cluster = (
        bool(os.environ.get("KUBERNETES_SERVICE_HOST")) or _POD_NAMESPACE.is_file()
    )
    caller_namespace = (
        _POD_NAMESPACE.read_text().strip()
        if _POD_NAMESPACE.is_file()
        else plan.execution.namespace
    )
    if (
        require_replay_cache
        and getattr(plan, "replay", None)
        and in_cluster
        and (remote or caller_namespace != workload_namespace(plan))
    ):
        return TargetJobExecutor()
    if require_models and (
        models_path is None
        or not models_path.is_dir()
        or (in_cluster and remote)
        or (in_cluster and caller_namespace != workload_namespace(plan))
    ):
        return TargetJobExecutor()
    if (target_api or (network and endpoint_is_internal(plan, endpoint))) and (
        remote or not in_cluster
    ):
        return TargetJobExecutor()
    return LocalExecutor(
        requires_context=target_api
        or not (network and (endpoint or plan.deployment.target.discovery == "static"))
    )


def select_endpoint_executor(
    plan: DeploymentSource, *, endpoint: str | None = None, **options
) -> LocalExecutor | TargetJobExecutor:
    """Choose where the serving endpoint is reachable, discovering it when needed."""
    executor = select_executor(plan, network=True, endpoint=endpoint, **options)
    on_target = select_executor(
        plan, network=True, endpoint="http://service.namespace.svc", **options
    )
    if (
        endpoint
        or plan.deployment.target.discovery == "static"
        or not isinstance(on_target, TargetJobExecutor)
        or isinstance(executor, TargetJobExecutor)
    ):
        return executor
    with target_plan(plan) as scoped:
        discovered = resolve_target_base_url(
            scoped.deployment.target, scoped.deployment.namespace
        )
    return on_target if endpoint_is_internal(plan, discovered) else executor


def probe_endpoint(
    plan: DeploymentSource,
    *,
    timeout_seconds: int = 900,
    retry_interval: int = 10,
    bundle: Path | None = None,
) -> str:
    executor = select_executor(plan, network=True)
    context = (
        nullcontext(plan)
        if isinstance(executor, LocalExecutor) and not executor.requires_context
        else target_plan(plan)
    )
    with context as scoped:
        url = resolve_target_base_url(
            scoped.deployment.target, scoped.deployment.namespace
        )
        # The platform can publish an address that exists only on the target.
        if endpoint_is_internal(plan, url):
            executor = select_executor(plan, network=True, endpoint=url)

        def local(scoped):
            deadline = time.monotonic() + timeout_seconds
            wait_for_endpoint(
                target_url=url,
                endpoint_path=scoped.deployment.target.path,
                timeout_seconds=timeout_seconds,
                retry_interval_seconds=retry_interval,
            )
            if scoped.execution.verify_completions:
                wait_for_completions(
                    target_url=url,
                    model_name=scoped.model.resolved_name(),
                    timeout_seconds=max(1, int(deadline - time.monotonic())),
                    retry_interval_seconds=retry_interval,
                )

        command = TargetCommand(
            "endpoint-probe",
            [
                "internal",
                "probe",
                "--run-plan-json",
                remote_run_plan_json(scoped),
                "--timeout-seconds",
                str(timeout_seconds),
                "--retry-interval",
                str(retry_interval),
            ],
            timeout_seconds=timeout_seconds + 60,
        )
        executor.run_step(scoped, command=command, local=local, bundle=bundle)
    return url
