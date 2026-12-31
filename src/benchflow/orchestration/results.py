"""Retrieve the evidence stored by a PipelineRun on its execution workspace."""

from dataclasses import replace
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory

from ..bundle import inspect_bundle, load_bundle, write_manifest
from ..bundle.manifest import evidence_path, read_publication_receipt
from ..cluster import (
    INTERACTIVE_RETRY_SECONDS,
    CommandError,
    transient_retry_limit,
)
from ..contracts import BundleManifest, ValidationError
from ..contracts.bundle import FINALIZED_AT_TAG
from ..contracts.models import resource_name
from ..json_io import read_object, write_object
from ..remote_jobs import (
    DEFAULT_REMOTE_IMAGE,
    REMOTE_RESULTS_MOUNT,
    ResultsVolume,
    copy_results_volume,
)
from .matrix_payloads import is_matrix_manifest
from .service import (
    MATRIX_CHILD_INDEX_LABEL,
    MATRIX_PARENT_EXECUTION_LABEL,
    MATRIX_SIZE_LABEL,
    get_execution,
    list_execution_payloads,
)
from .tekton import TektonOrchestrator, cancellation_requested, pipeline_parameter


def _copy_execution(namespace: str, run: dict, directory: Path) -> tuple[str, str]:
    meta, spec = run["metadata"], run["spec"]
    name = resource_name(meta["name"], "execution name")
    experiment = meta.get("labels", {}).get("benchflow.io/experiment")
    if not experiment:
        raise ValidationError(f"{name} is missing the BenchFlow experiment label")
    workspace = next(
        (w for w in spec.get("workspaces", []) if w["name"] == "results"), {}
    )
    claim = workspace.get("persistentVolumeClaim", {}).get("claimName")
    if not claim:
        raise ValidationError(f"Execution {name} has no retained results claim")
    subpath = PurePosixPath(workspace.get("subPath") or ".")
    if subpath.is_absolute() or ".." in subpath.parts or "$(" in str(subpath):
        raise ValidationError(
            f"Unsupported results workspace subPath on {name}: {subpath}"
        )
    pod_template = spec.get("taskRunTemplate", {}).get("podTemplate") or {}
    selector = pod_template.get("nodeSelector") or {}
    architecture = (
        selector.get("kubernetes.io/arch")
        if selector.get("kubernetes.io/os") == "linux"
        else None
    )
    volume = ResultsVolume(
        namespace=namespace,
        claim=claim,
        service_account=spec.get("taskRunTemplate", {}).get("serviceAccountName")
        or spec.get("serviceAccountName")
        or "default",
        image=pipeline_parameter(run, "BENCHFLOW_IMAGE") or DEFAULT_REMOTE_IMAGE,
        experiment=experiment,
        runner_platform=f"linux/{architecture}" if architecture else "",
        affinity=pod_template.get("affinity"),
        owner_reference=(
            {
                "apiVersion": run.get("apiVersion", "tekton.dev/v1"),
                "kind": "PipelineRun",
                "name": name,
                "uid": meta["uid"],
            }
            if meta.get("uid")
            else None
        ),
    )
    copy_results_volume(
        volume,
        remote_path=str(REMOTE_RESULTS_MOUNT / subpath / name),
        local_dir=directory,
    )
    return _snapshot_manifest(directory, run)


def _finalized_outcome(directory: Path, manifest: BundleManifest) -> str | None:
    final = manifest.steps.get("finalize")
    if final not in {"succeeded", "failed", "cancelled"} or manifest.outcome != final:
        return None
    if FINALIZED_AT_TAG in manifest.tags:
        return final
    # Older finalizers marked the step terminal before cleanup. Their
    # publication receipt is written only once reporting has completed.
    try:
        read_publication_receipt(directory / "publish.json")
    except ValidationError:
        return None
    return final


def _snapshot_manifest(directory: Path, run: dict) -> tuple[str, str]:
    name = run["metadata"]["name"]
    path = directory / "bundle.json"
    manifest = None
    damaged = ""
    original = {}
    saved = None
    if path.is_symlink():
        raise ValidationError(
            f"The retrieved manifest for {name} must be a regular file"
        )
    if path.exists():
        try:
            manifest = load_bundle(directory)
        except ValidationError as exc:
            try:
                original = read_object(path)
            except ValidationError:
                original = {}
            if original.get("schema_version", 1) != 1 or not path.is_file():
                raise
            with NamedTemporaryFile(
                prefix="original-bundle-", suffix=".json", dir=directory, delete=False
            ) as copy:
                saved = Path(copy.name)
            path.replace(saved)
            damaged = f"Recovered partial evidence for {name}. Original manifest saved in {saved.name}: {exc}"
    if manifest is None:
        tool = original.get("tool")
        manifest = inspect_bundle(
            directory,
            tool=tool if isinstance(tool, str) and tool else None,
            fallback_tool="unknown",
            partial=True,
        )
        if saved:
            evidence = dict(manifest.evidence)
            for entry in directory.iterdir():
                if (
                    not entry.is_symlink()
                    and not entry.name.startswith(".")
                    and entry.name not in {"bundle.json", "publish.json", saved.name}
                ):
                    evidence.setdefault(entry.name, entry.name)
            entries = original.get("evidence")
            for key, raw in entries.items() if isinstance(entries, dict) else ():
                try:
                    item = evidence_path(directory.resolve(), key, raw)
                except ValidationError:
                    continue
                if not item.is_symlink():
                    evidence[key] = raw
            manifest = replace(
                manifest, evidence={**evidence, "original_manifest": saved.name}
            )
        if not manifest.evidence:
            raise ValidationError(
                f"No recorded evidence found in the results workspace for {name}"
            )
    state = TektonOrchestrator().summarize(run)
    # Keep the PipelineRun observation outside the published evidence. A failed
    # notification can follow a successful result that already exists in MLflow.
    status_path = directory / "pipelinerun-status.json"
    if status_path.exists() or status_path.is_symlink():
        with NamedTemporaryFile(
            prefix="pipelinerun-status-", suffix=".json", dir=directory, delete=False
        ) as copy:
            status_path = Path(copy.name)
    write_object(status_path, state.to_dict())

    final_result = _finalized_outcome(directory, manifest) if state.finished else None
    if final_result is not None:
        outcome = final_result
    elif not state.finished:
        outcome = "running"
    elif cancellation_requested(run) or "cancel" in state.status.lower():
        outcome = "cancelled"
    elif not state.succeeded:
        outcome = "failed"
    else:
        outcome = (
            manifest.outcome
            if manifest.outcome in {"failed", "cancelled"}
            else "succeeded"
        )
    error = manifest.error_summary
    if final_result is None and outcome in {"failed", "cancelled"} and not error:
        error = state.message or state.status
    if damaged:
        error = "\n".join(filter(None, (error, damaged)))
    if not path.exists() or (manifest.outcome, manifest.error_summary) != (
        outcome,
        error,
    ):
        write_manifest(
            directory, replace(manifest, outcome=outcome, error_summary=error)
        )
    return outcome, damaged


def fetch_execution_results(namespace: str, name: str, destination: Path) -> Path:
    """Download a run or matrix. Retain available children when a matrix is incomplete."""
    destination = destination.absolute()
    if (
        destination.is_symlink()
        or destination.exists()
        and (not destination.is_dir() or any(destination.iterdir()))
    ):
        raise ValidationError(f"Choose an empty or new output directory: {destination}")
    with transient_retry_limit(INTERACTIVE_RETRY_SECONDS):
        run = get_execution(namespace, name)
    labels = run["metadata"].get("labels", {})
    if not labels.get("benchflow.io/experiment"):
        raise ValidationError(
            f"{name} in {namespace} is missing the BenchFlow experiment label"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    diagnostic = ""
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        if is_matrix_manifest(run):
            children = list_execution_payloads(
                namespace, label_selector=f"{MATRIX_PARENT_EXECUTION_LABEL}={name}"
            )
            records = []
            for child in sorted(children, key=lambda item: item["metadata"]["name"]):
                meta = child["metadata"]
                child_name = resource_name(meta["name"], "matrix child name")
                record = {
                    "execution": child_name,
                    "index": meta.get("labels", {}).get(MATRIX_CHILD_INDEX_LABEL),
                    "tekton_status": TektonOrchestrator().summarize(child).status,
                }
                with TemporaryDirectory(dir=temp) as download:
                    source = Path(download) / "child"
                    try:
                        outcome, damaged = _copy_execution(namespace, child, source)
                        source.rename(stage / child_name)
                        record.update(path=child_name, outcome=outcome)
                        if damaged:
                            record["error"] = damaged
                    except (CommandError, ValidationError) as exc:
                        record["error"] = str(exc)
                records.append(record)
            sizes = {
                str(child["metadata"].get("labels", {}).get(MATRIX_SIZE_LABEL, ""))
                for child in children
            }
            size = str(
                labels.get(MATRIX_SIZE_LABEL)
                or (sizes.pop() if len(sizes) == 1 else "")
            )
            expected = int(size) if size.isascii() and size.isdigit() else None
            indexes = {record["index"] for record in records}
            missing = [
                i for i in range(1, (expected or 0) + 1) if str(i) not in indexes
            ]
            incomplete = (
                not records
                or expected != len(records)
                or bool(missing)
                or any(
                    "error" in record or record.get("outcome") == "running"
                    for record in records
                )
            )
            write_object(
                stage / "matrix.json",
                {
                    "execution": name,
                    "expected": expected,
                    "missing_indices": missing,
                    "complete": not incomplete,
                    "children": records,
                },
            )
            if incomplete:
                diagnostic = f"Some matrix results are unavailable or incomplete. See {destination / 'matrix.json'} for retrieved children and missing indices."
        else:
            _, diagnostic = _copy_execution(namespace, run, stage)
        stage.replace(destination)
    if diagnostic:
        raise CommandError(f"{diagnostic} Retrieved evidence is in {destination}.")
    return destination
