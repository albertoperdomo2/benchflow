"""Experiment resolution and execution commands."""

from pathlib import Path
import os
import click

from ..cluster import (
    INTERACTIVE_RETRY_SECONDS,
    CommandError,
    get_current_namespace,
    transient_retry_limit,
)
from ..config.inputs import create_experiment, resolve_inputs
from ..orchestration import (
    cancel_execution,
    execution_status,
    follow_execution,
    list_benchflow_executions,
    list_execution_steps,
    render_execution_manifest,
    render_matrix_execution_manifest,
    stream_execution_logs,
    submit_execution_manifest,
    summarize_execution,
)
from ..orchestration.rerun import render_rerun
from ..orchestration.results import fetch_execution_results
from ..plan_summary import summarize_plans
from ..ui import detail, warning
from .inputs import experiment_options
from .shared import (
    dump,
    dump_yaml,
    format_experiment_list,
    format_fields,
    format_option,
    format_table,
    print_path,
    print_result,
    text_format,
)

_execution_namespace = click.option(
    "--namespace",
    help="Execution namespace. Defaults to BENCHFLOW_NAMESPACE, then the current context.",
)
_follow = click.option(
    "--follow",
    is_flag=True,
    help="Wait for completion. Exits 1 when the execution fails.",
)
_manifest_output = click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Also write the submitted PipelineRun to this YAML file.",
)
_plan_format = format_option("yaml", "json")

LIST_STATUS_CHOICES = (
    "all",
    "active",
    "pending",
    "queued",
    "starting",
    "running",
    "succeeded",
    "failed",
)


def _list_status_matches(summary: dict[str, object], status: str) -> bool:
    if status == "all":
        return True
    finished = bool(summary.get("finished"))
    if status == "active":
        return not finished
    if status == "succeeded":
        return finished and bool(summary.get("succeeded"))
    if status == "failed":
        return finished and not bool(summary.get("succeeded"))
    return str(summary.get("status") or "").strip().lower() == status


def _list_entries_with_matrix_context(
    all_entries: list[dict[str, object]],
    matching_entries: list[dict[str, object]],
) -> list[dict[str, object]]:
    selected_names = {str(entry.get("name") or "") for entry in matching_entries}
    parent_names = {
        str(entry.get("parent_execution") or "")
        for entry in matching_entries
        if entry.get("parent_execution")
    }
    selected_names.update(parent_names)
    selected_names.update(
        str(entry.get("name") or "")
        for entry in all_entries
        if str(entry.get("parent_execution") or "") in selected_names
    )
    return [
        entry for entry in all_entries if str(entry.get("name") or "") in selected_names
    ]


def _resolve_cancel_targets(
    namespace: str, identifier: str, *, cancel_all: bool
) -> list[dict[str, object]]:
    try:
        exact = summarize_execution(namespace, identifier)
    except CommandError:
        exact = None
    else:
        if not exact.get("experiment"):
            raise CommandError(
                f"execution {identifier} exists in {namespace} but is not a BenchFlow experiment",
                code="conflict",
            )
        if exact.get("finished"):
            raise CommandError(
                f"execution {identifier} is already finished", code="conflict"
            )
        return [exact]

    entries = list_benchflow_executions(namespace, include_completed=False)
    matches = [entry for entry in entries if entry.get("experiment") == identifier]
    if not matches:
        raise CommandError(
            f"no active BenchFlow experiment found for {identifier!r} in namespace {namespace}",
            code="not_found",
            next_command=f"bflow experiment list --namespace {namespace} --status active",
        )
    if len(matches) > 1 and not cancel_all:
        names = ", ".join(str(entry["name"]) for entry in matches)
        raise CommandError(
            f"multiple active executions match experiment {identifier!r}: {names}; "
            "use the execution name or pass --all",
            code="conflict",
        )
    return matches if cancel_all else [matches[0]]


@click.group("experiment")
def experiment_group():
    """Resolve profiles into RunPlans and manage their executions."""


@experiment_group.command("create")
@experiment_options
@click.option(
    "--output",
    "-o",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="A new Experiment YAML file.",
)
@text_format
def experiment_create(output, fmt, source, profiles_dir, run_plan_json, **selection):
    """Write an Experiment from options, or from SOURCE with changes.

    The file is written only if it resolves. Comments in SOURCE are not kept.
    """
    if run_plan_json is not None:
        raise click.UsageError("A resolved RunPlan cannot become an Experiment.")
    plans = create_experiment(source, output, profiles_dir=profiles_dir, **selection)
    print_result({"path": str(output), **summarize_plans(plans)}, output, fmt)


@experiment_group.command("validate")
@experiment_options
@text_format
def experiment_validate(fmt, **selection):
    """Check all inputs offline and summarize the runs they expand to.

    The summary lists shared settings once and only the differences for each run
    of a matrix, and warns about runs that are identical. Images are not resolved.
    """
    summary = {"valid": True, **summarize_plans(resolve_inputs(**selection))}
    if fmt == "json":
        click.echo(dump(summary, fmt))
        return
    click.echo("valid")
    click.echo(
        format_fields(
            {"name": summary["name"], "runs": summary["runs"], **summary["shared"]}
        )
    )
    if "matrix" in summary:
        click.echo(f"\n{format_table(summary['matrix'])}")
    for message in summary.get("warnings", []):
        warning(message)


@experiment_group.command("resolve")
@experiment_options
@click.option(
    "--benchflow-image", help="Runner image to lock when resolving a new Experiment."
)
@_plan_format
def experiment_resolve(fmt, benchflow_image, **selection):
    """Print an immutable RunPlan or an array of matrix plans.

    Sealing a new Experiment needs skopeo and access to its image registries and
    Hugging Face repositories.
    """
    plans = [
        plan.to_dict()
        for plan in resolve_inputs(
            seal=True, benchflow_image=benchflow_image, **selection
        )
    ]
    click.echo(dump(plans[0] if len(plans) == 1 else plans, fmt))


@experiment_group.command("pack")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--output",
    "-o",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory for the offline pack.",
)
@text_format
def experiment_pack(source, output, fmt):
    """Export a saved RunPlan and its verified images, sources and workload bytes."""
    from ..replay.pack import write_pack

    write_pack(resolve_inputs(source), output)
    print_path(output, fmt)


def _manifest(plans, image):
    image = None if plans[0].replay else image or os.environ.get("BENCHFLOW_IMAGE")
    if len(plans) == 1:
        return render_execution_manifest(plans[0], benchflow_image=image)
    return render_matrix_execution_manifest(plans, benchflow_image=image)


@experiment_group.command("render")
@experiment_options
@click.option("--benchflow-image", help="Runner image to lock for a new Experiment.")
@_plan_format
def experiment_render(benchflow_image, fmt, **selection):
    """Print the Tekton PipelineRun without submitting it.

    A saved RunPlan renders offline. A new Experiment is sealed first, which
    needs skopeo, as in resolve.
    """
    plans = resolve_inputs(seal=True, benchflow_image=benchflow_image, **selection)
    click.echo(dump(_manifest(plans, benchflow_image), fmt))


def _submit(manifest, namespace, follow, output, fmt):
    if output:
        output.write_text(dump_yaml(manifest), encoding="utf-8")
    name = submit_execution_manifest(manifest, namespace)
    print_result({"name": name, "namespace": namespace}, name, fmt)
    if follow and not follow_execution(namespace, name):
        raise _execution_failed(namespace, name)


def _execution_failed(namespace, name, status=None):
    if status is None:
        with transient_retry_limit(INTERACTIVE_RETRY_SECONDS):
            status = execution_status(namespace, name)
    reason = f": {status['message']}" if status.get("message") else ""
    return CommandError(
        f"Execution {name} ended with status {status['status']}{reason}",
        code="execution_failed",
        next_command=status.get("next"),
    )


@experiment_group.command("run")
@experiment_options
@click.option("--benchflow-image", help="Runner image to lock for a new Experiment.")
@_follow
@_manifest_output
@text_format
def experiment_run(benchflow_image, follow, output, fmt, **selection):
    """Submit one execution or a matrix supervisor.

    A new Experiment is sealed first, which needs skopeo, as in resolve.
    """
    from ..replay.inputs import require_portable_submission

    plans = resolve_inputs(
        configure=True, seal=True, benchflow_image=benchflow_image, **selection
    )
    source = selection.get("source")
    from_pack = bool(source and source.is_dir())
    if any(plan.replay is None for plan in plans):
        click.echo(
            "Historical RunPlan. The original execution did not record image and workload digests.",
            err=True,
        )
    for plan in plans:
        if plan.replay:
            require_portable_submission(plan.replay.inputs, cache_preloaded=from_pack)
    _submit(
        _manifest(plans, benchflow_image),
        plans[0].execution.namespace,
        follow,
        output,
        fmt,
    )


@experiment_group.command("rerun")
@click.argument("identifier")
@_execution_namespace
@click.option(
    "--status",
    type=click.Choice(["failed", "succeeded", "all"]),
    default="failed",
    help="Rerun only the run or matrix children with this outcome.",
)
@_follow
@_manifest_output
@click.option(
    "--benchflow-image",
    help="Select the runner for an execution whose historical plan has no image lock.",
)
@text_format
def experiment_rerun(
    identifier, namespace, status, follow, output, benchflow_image, fmt
):
    """Submit a new execution from the recorded plans of a completed run.

    The settings cannot change. To change one, submit a new Experiment.
    """
    if not namespace and not Path(identifier).is_file():
        namespace = get_current_namespace()
    with transient_retry_limit(INTERACTIVE_RETRY_SECONDS):
        manifest = render_rerun(
            namespace or "", identifier, status, benchflow_image=benchflow_image
        )
    _submit(
        manifest,
        manifest["metadata"].get("namespace") or namespace,
        follow,
        output,
        fmt,
    )


@experiment_group.command("results")
@click.argument("identifier")
@_execution_namespace
@click.option(
    "--output",
    "-o",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="A new or empty directory for the retrieved bundle or matrix.",
)
@text_format
def experiment_results(identifier, namespace, output, fmt):
    """Download locally the evidence retained on an execution's results claim."""
    print_path(
        fetch_execution_results(
            namespace or get_current_namespace(), identifier, output
        ),
        fmt,
    )


@experiment_group.command("list")
@_execution_namespace
@click.option(
    "--status",
    type=click.Choice(LIST_STATUS_CHOICES),
    default="all",
    help="Show only executions in this state.",
)
@format_option("table", "yaml", "json")
def experiment_list(namespace, status, fmt):
    """List BenchFlow jobs and their admission and execution status."""
    with transient_retry_limit(INTERACTIVE_RETRY_SECONDS):
        all_entries = list_benchflow_executions(
            namespace or get_current_namespace(), include_completed=True
        )
    entries = [entry for entry in all_entries if _list_status_matches(entry, status)]
    if fmt in {"yaml", "json"}:
        click.echo(dump(entries, fmt))
    elif entries:
        click.echo(
            format_experiment_list(
                _list_entries_with_matrix_context(all_entries, entries)
            )
        )
    else:
        click.echo("No BenchFlow experiments found.")


@experiment_group.command("cancel")
@click.argument("identifier")
@_execution_namespace
@click.option(
    "--all",
    "all_matches",
    is_flag=True,
    help="Cancel every active execution of the named experiment.",
)
@text_format
def experiment_cancel(identifier, namespace, all_matches, fmt):
    """Request cancellation and allow finalization to finish."""
    namespace = namespace or get_current_namespace()
    cancelled = []
    with transient_retry_limit(INTERACTIVE_RETRY_SECONDS):
        for target in _resolve_cancel_targets(
            namespace, identifier, cancel_all=all_matches
        ):
            name = str(target["name"])
            cancel_execution(namespace, name)
            cancelled.append(name)
            if fmt == "text":
                click.echo(name)
    if fmt == "json":
        click.echo(dump({"cancelled": cancelled, "namespace": namespace}, fmt))


@experiment_group.command("watch")
@click.argument("identifier")
@_execution_namespace
@click.option(
    "--timeout",
    type=click.IntRange(min=1),
    help="Stop watching after this many seconds and exit 124. The execution continues.",
)
@text_format
def experiment_watch(identifier, namespace, timeout, fmt):
    """Follow an execution until it finishes. Exits 1 when it failed."""
    namespace = namespace or get_current_namespace()
    succeeded = follow_execution(namespace, identifier, timeout_seconds=timeout)
    if succeeded and fmt == "text":
        return
    with transient_retry_limit(INTERACTIVE_RETRY_SECONDS):
        status = execution_status(namespace, identifier)
    if fmt == "json":
        click.echo(dump(status, fmt))
    if succeeded is None:
        raise CommandError(
            f"Execution {identifier} is still {status['status']} after {timeout}s",
            code="timeout",
            next_command=status["next"],
        )
    if not succeeded:
        raise _execution_failed(namespace, identifier, status)


def _format_status(status):
    fields = {
        key: value
        for key, value in status.items()
        if key not in {"tasks", "children", "finished", "succeeded", "backend"}
        and key != "settings"
    }
    children = [
        {k: v for k, v in child.items() if k != "settings"} | child.get("settings", {})
        for child in status.get("children", [])
    ]
    sections = [format_fields(fields), format_fields(status.get("settings", {}))]
    sections += [format_table(rows) for rows in (status.get("tasks"), children) if rows]
    return "\n\n".join(filter(None, sections))


@experiment_group.command("status")
@click.argument("identifier")
@_execution_namespace
@format_option("text", "yaml", "json")
def experiment_status(identifier, namespace, fmt):
    """Show one execution's state, settings, tasks and matrix children, then exit.

    Exits 0 whenever the state was read, including for a failed execution.
    """
    with transient_retry_limit(INTERACTIVE_RETRY_SECONDS):
        status = execution_status(namespace or get_current_namespace(), identifier)
    click.echo(_format_status(status) if fmt == "text" else dump(status, fmt))


@experiment_group.command("logs")
@click.argument("identifier")
@_execution_namespace
@click.option("--step", "step_name", help="Show the logs of this pipeline task.")
@click.option("--all", "all_logs", is_flag=True, help="Show the logs of every task.")
@click.option(
    "--all-containers",
    is_flag=True,
    help="With --step, include sidecar and init containers.",
)
@click.option(
    "--tail",
    type=click.IntRange(min=1),
    help="Print the last N lines per container and exit instead of following.",
)
@text_format
def experiment_logs(
    identifier, namespace, step_name, all_logs, all_containers, tail, fmt
):
    """List task names or stream logs for the selected tasks."""
    if all_logs and step_name:
        raise click.UsageError("Choose --step or --all.")
    if tail is not None and not (all_logs or step_name):
        raise click.UsageError("Use --tail with --step or --all.")
    if fmt == "json" and (all_logs or step_name):
        raise click.UsageError(
            "Logs are plain text. Leave out --format json with --step or --all."
        )
    namespace = namespace or get_current_namespace()
    with transient_retry_limit(INTERACTIVE_RETRY_SECONDS):
        if all_logs or step_name:
            stream_execution_logs(
                namespace,
                identifier,
                step_name=step_name,
                all_logs=all_logs,
                all_containers=all_containers,
                tail=tail,
            )
            return
        steps = list_execution_steps(namespace, identifier)
    if fmt == "json":
        click.echo(dump({"tasks": steps}, fmt))
        return
    if not steps:
        detail("No selectable pipeline tasks were found yet")
    for task in steps:
        click.echo(task)
