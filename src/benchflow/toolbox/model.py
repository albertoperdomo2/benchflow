from __future__ import annotations

from pathlib import Path

from ..contracts import ExecutionContext, ValidationError
from ..contracts.deployment import DeploymentRequest, DeploymentSource
from ..contracts.model_cache import ModelCacheRequest, model_storage
from ..kube.executors import TargetCommand, select_executor
from ..model import download_model, download_model_files
from ..contracts.models import ModelSpec, ModelStorageSpec, model_storage_relative_path
from ..remote_jobs import remote_run_plan_json


def _validate_model_id(name: str) -> None:
    from huggingface_hub.utils import HFValidationError, validate_repo_id

    try:
        validate_repo_id(name)
    except HFValidationError as exc:
        raise ValidationError(f"Invalid Hugging Face model ID: {exc}") from exc


def download_local_model(
    name: str, *, models_storage_path: Path, skip_if_exists: bool = True
) -> Path:
    _validate_model_id(name)
    return download_model_files(
        ModelSpec(name),
        ModelStorageSpec(),
        models_storage_path=models_storage_path,
        skip_if_exists=skip_if_exists,
    )


def download_cached_model(
    plan: DeploymentSource | ModelCacheRequest,
    *,
    context: ExecutionContext,
    skip_if_exists: bool = True,
    bundle: Path | None = None,
) -> Path:
    if isinstance(plan, (DeploymentRequest, ModelCacheRequest)):
        _validate_model_id(plan.model.resolved_name())
    storage = model_storage(plan)
    executor = select_executor(
        plan, require_models=True, models_path=context.models_storage_path
    )

    def local(scoped):
        if context.models_storage_path is None:
            raise ValidationError("model download requires a models storage path")
        return download_model(
            scoped,
            models_storage_path=context.models_storage_path,
            skip_if_exists=skip_if_exists,
        )

    command = TargetCommand(
        "model-download",
        [
            "model",
            "download",
            "--run-plan-json",
            remote_run_plan_json(plan),
            "--models-storage-path",
            "/models-storage",
            *([] if skip_if_exists else ["--no-skip-if-exists"]),
        ],
        timeout_seconds=None,
        models_pvc=storage.pvc_name,
    )
    downloaded = executor.run_step(plan, command=command, local=local, bundle=bundle)
    if downloaded is not None:
        return downloaded
    return Path("/models-storage") / model_storage_relative_path(storage, plan.model)
