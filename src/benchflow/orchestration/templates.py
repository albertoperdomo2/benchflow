"""Record complete Tekton templates that do not depend on cluster-side Tasks."""

from copy import deepcopy
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from ..contracts import ValidationError
from ..contracts.transport import PIPELINE_PLAN
from ..resources import tekton_assets

PIPELINE_ANNOTATION = "benchflow.io/pipeline-template"


@cache
def _packaged_specs(root: Path) -> dict[str, dict]:
    def specs(directory, kind):
        result = {}
        for path in sorted((root / directory).rglob("*.yaml")):
            resource = yaml.safe_load(path.read_text(encoding="utf-8"))
            name = resource["metadata"]["name"]
            if resource["kind"] != kind or name in result:
                raise ValidationError(
                    f"Expected a unique packaged Tekton {kind} in {path}"
                )
            result[name] = resource["spec"]
        return result

    tasks = specs("tasks", "Task")
    pipelines = specs("pipelines", "Pipeline")
    for name, pipeline in pipelines.items():
        for call in [*pipeline.get("tasks", []), *pipeline.get("finally", [])]:
            ref = call.pop("taskRef", None)
            if ref is None and "taskSpec" in call:
                continue
            if (
                not isinstance(ref, dict)
                or set(ref) != {"name"}
                or ref["name"] not in tasks
            ):
                raise ValidationError(
                    f"Cannot seal task reference for {name}/{call['name']}"
                )
            call["taskSpec"] = tasks[ref["name"]]
            # Each worker reads the canonical scoped plan on its own PipelineRun.
            # Passing a full model inventory as a container argument can exceed
            # the OS limit, even when it fits in a Kubernetes resource.
            for param in call.get("params", []):
                if (
                    param.get("name") == "RUN_PLAN"
                    and param.get("value") == "$(params.RUN_PLAN)"
                ):
                    param["value"] = (
                        PIPELINE_PLAN
                        + "$(context.pipelineRun.namespace)/$(context.pipelineRun.name)"
                    )
    return pipelines


def packaged_pipeline_specs() -> dict[str, dict]:
    return deepcopy(_packaged_specs(tekton_assets()))


def pipeline_specs_for(plan, specs):
    """Include the DRA availability wait in the recorded deploy task budget."""
    if not plan.stages.deploy or not plan.deployment.options.get("gpu_claim"):
        return specs
    specs = deepcopy(specs)
    deploy = next(
        task for task in specs["benchflow-e2e"]["tasks"] if task["name"] == "deploy"
    )
    deploy["timeout"] = "8h"
    return specs


def pipeline_binding(
    plan, name: str, requested_image: str | None
) -> tuple[dict[str, Any], str | None]:
    replay = getattr(plan, "replay", None)
    if replay is None:
        if (
            name == "benchflow-e2e"
            and plan.stages.deploy
            and plan.deployment.options.get("gpu_claim")
        ):
            return {
                "pipelineSpec": pipeline_specs_for(plan, packaged_pipeline_specs())[
                    name
                ]
            }, requested_image
        return {"pipelineRef": {"name": name}}, requested_image
    if requested_image and requested_image != replay.runner_image:
        raise ValidationError(
            "The runner image differs from the sealed RunPlan. Seal a new plan to change it."
        )
    if name not in replay.pipelines:
        raise ValidationError(f"The sealed RunPlan does not contain Pipeline {name!r}")
    pipeline = replay.pipelines[name]
    if not pipeline.get("tasks") or any(
        "taskRef" in call or "taskSpec" not in call
        for call in [*pipeline.get("tasks", []), *pipeline.get("finally", [])]
    ):
        raise ValidationError(f"Sealed Pipeline {name!r} requires embedded Task specs")
    return {"pipelineSpec": deepcopy(pipeline)}, replay.runner_image


def recorded_pipeline_name(payload: dict) -> str:
    ref = (payload.get("spec") or {}).get("pipelineRef") or {}
    annotations = (payload.get("metadata") or {}).get("annotations") or {}
    return str(annotations.get(PIPELINE_ANNOTATION) or ref.get("name") or "")
