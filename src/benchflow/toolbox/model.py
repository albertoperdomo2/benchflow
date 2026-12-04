from __future__ import annotations

from pathlib import Path

from ..contracts import ExecutionContext, ResolvedRunPlan, ValidationError
from ..kube.executors import TargetCommand, select_executor
from ..model import download_model
from ..contracts.models import model_storage_relative_path
from ..remote_jobs import remote_run_plan_json


def download_cached_model(
    plan: ResolvedRunPlan,
    *,
    context: ExecutionContext,
    skip_if_exists: bool = True,
    bundle: Path | None = None,
) -> Path:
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
        models_pvc=plan.deployment.model_storage.pvc_name,
    )
    downloaded = executor.run_step(plan, command=command, local=local, bundle=bundle)
    if downloaded is not None:
        return downloaded
    return Path("/models-storage") / model_storage_relative_path(
        plan.deployment.model_storage, plan.model
    )
