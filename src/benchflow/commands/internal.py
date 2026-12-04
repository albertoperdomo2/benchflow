"""Adapters for the pieces of coordination that are specific to Tekton."""

import json
import os
from pathlib import Path

import click

from ..kueue import run_remote_capacity_controller
from ..loaders import load_run_plan_data
from ..orchestration import run_matrix_supervisor
from ..orchestration.matrix_payloads import read_matrix_run_plans
from ..orchestration.stages import resolve_run_plan_stages
from .execution import internal_finalize
from .inputs import single_plan


@click.group("internal", hidden=True)
def internal_group():
    """Tekton and controller entry points."""


internal_group.add_command(internal_finalize)


@internal_group.command("resolve-stages")
@click.option("--run-plan-json", required=True)
@click.option("--stage-download-path", type=Path, required=True)
@click.option("--stage-wait-path", type=Path, required=True)
@click.option("--stage-deploy-path", type=Path, required=True)
@click.option("--stage-benchmark-path", type=Path, required=True)
@click.option("--stage-collect-path", type=Path, required=True)
def resolve_stages(run_plan_json, **paths):
    resolve_run_plan_stages(single_plan(run_plan_json=run_plan_json), **paths)


@internal_group.command("matrix-supervisor")
@click.option("--namespace", required=True)
@click.option("--configmap-name", required=True)
@click.option("--child-pipeline-name", default="benchflow-e2e")
@click.option("--parent-execution-name", required=True)
def matrix_supervisor(
    namespace, configmap_name, child_pipeline_name, parent_execution_name
):
    data = read_matrix_run_plans(namespace=namespace, configmap_name=configmap_name)
    run_matrix_supervisor(
        [load_run_plan_data(item) for item in json.loads(data)],
        child_execution_name=child_pipeline_name,
        parent_execution_name=parent_execution_name,
        benchflow_image=os.environ.get("BENCHFLOW_IMAGE"),
    )


@internal_group.command("cancel-matrix-children")
@click.option("--namespace", required=True)
@click.option("--parent", required=True)
def cancel_children(namespace, parent):
    from ..orchestration.service import cancel_matrix_children

    cancel_matrix_children(namespace, parent)


@internal_group.command("capacity-controller")
@click.option("--namespace", default="benchflow", envvar="BENCHFLOW_NAMESPACE")
@click.option("--poll-interval-seconds", type=click.IntRange(min=1), default=10)
def capacity_controller(namespace, poll_interval_seconds):
    run_remote_capacity_controller(
        namespace=namespace, poll_interval_seconds=poll_interval_seconds
    )
