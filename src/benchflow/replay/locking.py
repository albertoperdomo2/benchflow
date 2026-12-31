"""Resolve a fresh experiment's execution dependencies exactly once."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import os

from ..contracts import ResolvedRunPlan, ValidationError
from ..contracts.replay import ReplayLock, SEALED_VERSION
from ..remote_jobs import DEFAULT_REMOTE_IMAGE
from .git import COMMIT, resolve_commit, validate_git_source
from .images import check_reference, image_fields, image_repository, pin_image
from .input_store import cache_root
from .runner_image import pin_runner_image, verify_runner_selection


def _tracing_images(plan):
    from ..tracing import tracing_enabled, tracing_spec
    from ..assets import render_yaml_documents

    if plan.stages.deploy and (
        tracing_enabled(plan) or tracing_spec(plan).scope == "epp"
    ):
        return [
            obj[key]
            for obj, key in image_fields(
                render_yaml_documents("setup/llmd/tracing.yaml", {})
            )
        ]
    return []


def seal_plans(
    plans: list[ResolvedRunPlan],
    *,
    benchflow_image: str | None = None,
    cache_dir: Path | None = None,
) -> list[ResolvedRunPlan]:
    from ..orchestration.templates import packaged_pipeline_specs, pipeline_specs_for
    from .inputs import bind_model_storage, lock_inputs

    # A tag resolves only once per matrix, even if a registry changes during resolution.
    images: dict[str, str] = {}
    commits: dict[tuple[str, str], str] = {}
    charts = {}
    origins = {}

    def pin(ref):
        if ref not in images:
            images[ref] = pin_image(ref)
        return images[ref]

    root = cache_root(cache_dir)
    runner_ref = (
        benchflow_image or os.environ.get("BENCHFLOW_IMAGE") or DEFAULT_REMOTE_IMAGE
    )
    runner, runner_platform, runner_index = pin_runner_image(runner_ref)
    images[runner_ref] = runner
    templates = packaged_pipeline_specs()
    sealed = []
    for plan in plans:
        if plan.replay is not None:
            raise ValidationError("A saved RunPlan already has a replay lock")
        plan = replace(plan, api_version=SEALED_VERSION)
        if plan.stages.deploy:
            from ..profiling.py_spy import bind_runner_platform

            plan = bind_runner_platform(plan, runner_platform)
        refs = {runner_ref}
        git, platform = {}, {}
        inputs = lock_inputs(plan, cache_dir=root, origins=origins)
        plan = bind_model_storage(plan, inputs)
        if plan.stages.deploy:
            dep = plan.deployment
            if dep.platform == "llm-d":
                from .llmd import prepare_llmd

                key = dep.repo_url, dep.repo_ref
                if key not in commits:
                    commits[key] = resolve_commit(*key)
                git = {"url": dep.repo_url, "commit": commits[key]}
                plan = replace(plan, deployment=replace(dep, repo_ref=git["commit"]))
                git, inherited = prepare_llmd(plan, git, root, charts=charts)
                refs.update(inherited)
            elif dep.platform == "rhoai":
                from .rhoai import prepare_rhoai

                plan, platform = prepare_rhoai(plan)
                refs.update(platform.get("images", []))
            dep = plan.deployment
            refs.update(filter(None, (dep.runtime.image, dep.scheduler_image)))
            refs.update(_tracing_images(plan))
            runtime = (
                replace(dep.runtime, image=pin(dep.runtime.image))
                if dep.runtime.image
                else dep.runtime
            )
            plan = replace(
                plan,
                deployment=replace(
                    dep,
                    runtime=runtime,
                    scheduler_image=pin(dep.scheduler_image)
                    if dep.scheduler_image
                    else "",
                ),
            )
        referenced = {ref: pin(ref) for ref in sorted(refs)}
        lock = ReplayLock.create(
            plan=plan.to_dict(),
            runner_image=runner,
            runner_platform=runner_platform,
            runner_index=runner_index,
            images=referenced,
            git=git,
            platform=platform,
            pipelines=pipeline_specs_for(plan, templates),
            inputs=inputs,
        )
        plan = replace(plan, replay=lock)
        validate_locked_plan(plan)
        sealed.append(plan)
    return sealed


def seal_release_measurement(
    plan: ResolvedRunPlan, owner: ResolvedRunPlan, *, recorded: ReplayLock | None = None
) -> ResolvedRunPlan:
    """Bind this client's dependencies to its serving owner or verify its archived lock."""
    from .inputs import lock_inputs, retained_client_sources

    original = owner.replay
    retained = retained_client_sources(plan, owner)
    if recorded is None:
        inputs = lock_inputs(
            plan, retained=retained, retained_inline=original.inputs["inline"]
        )
    else:
        inputs = recorded.inputs
        if any(
            inputs["sources"].get(role) != source for role, source in retained.items()
        ):
            raise ValidationError(
                "This benchmark bundle belongs to a different deployment or execution"
            )
    images = {original.runner_image: original.runner_image}
    for spec in original.pipelines.values():
        for task in [*spec["tasks"], *spec.get("finally", [])]:
            for obj, key in image_fields(task["taskSpec"]):
                if (ref := obj[key]) != "$(params.IMAGE)":
                    images[ref] = ref
    lock = ReplayLock.create(
        plan=plan.to_dict(),
        runner_image=original.runner_image,
        runner_platform=original.runner_platform,
        runner_index=original.runner_index,
        images=images,
        git={},
        platform={},
        pipelines=original.pipelines,
        inputs=inputs,
    )
    if recorded is not None and lock.digest != recorded.digest:
        raise ValidationError(
            "This benchmark bundle belongs to a different deployment or execution"
        )
    result = replace(plan, replay=lock)
    validate_locked_plan(result)
    return result


def validate_locked_plan(plan: ResolvedRunPlan) -> None:
    from .inputs import validate_inputs

    lock = plan.replay
    if lock is None:
        raise ValidationError("A sealed RunPlan is required")
    check_reference(lock.runner_image, pinned=True)
    runner_index_digest = verify_runner_selection(lock)
    for reference, pinned in lock.images.items():
        check_reference(reference)
        check_reference(pinned, pinned=True)
        if image_repository(reference) != image_repository(pinned) or (
            "@" in reference
            and reference != pinned
            and not (
                pinned == lock.runner_image
                and reference.split("@")[1] == runner_index_digest
            )
        ):
            raise ValidationError(f"Sealed image does not match {reference!r}")
    allowed = set(lock.images.values())
    if lock.runner_image not in allowed:
        raise ValidationError(
            "The runner image is missing from the RunPlan image inventory"
        )
    for name in ("benchflow-e2e", "benchflow-matrix"):
        spec = lock.pipelines.get(name)
        if not isinstance(spec, dict) or not spec.get("tasks"):
            raise ValidationError(f"Missing sealed Pipeline {name}")
        for task in [*spec["tasks"], *spec.get("finally", [])]:
            if (
                not isinstance(task, dict)
                or "taskRef" in task
                or not isinstance(task.get("taskSpec"), dict)
            ):
                raise ValidationError(
                    f"Sealed Pipeline {name} has a missing embedded Task"
                )
            for obj, key in image_fields(task["taskSpec"]):
                if obj[key] != "$(params.IMAGE)" and obj[key] not in allowed:
                    raise ValidationError(
                        f"Unrecorded step image in sealed Pipeline {name}"
                    )
    dep = plan.deployment
    if plan.stages.deploy:
        from ..profiling.py_spy import bind_runner_platform

        if bind_runner_platform(plan, lock.runner_platform) != plan:
            raise ValidationError(
                "Sealed py-spy deployment is missing the recorded runner architecture"
            )
    if plan.stages.deploy and any(
        ref and ref not in allowed for ref in [dep.runtime.image, dep.scheduler_image]
    ):
        raise ValidationError("The serving image differs from the RunPlan replay lock")
    if plan.stages.deploy and dep.platform == "llm-d":
        if (
            lock.git.get("url") != dep.repo_url
            or not COMMIT.fullmatch(dep.repo_ref)
            or lock.git.get("commit") != dep.repo_ref
        ):
            raise ValidationError(
                "The llm-d source differs from the RunPlan replay lock"
            )
        validate_git_source(dep.repo_url)
        from .llmd import validate_chart

        validate_chart(lock.git)
    elif lock.git:
        raise ValidationError("Unexpected llm-d sources in RunPlan")
    if plan.stages.deploy and dep.platform == "rhoai":
        from .rhoai import validate_rhoai

        validate_rhoai(plan, lock.platform)
    elif lock.platform:
        raise ValidationError("Unexpected managed platform snapshot in RunPlan")
    validate_inputs(plan, lock.inputs)
