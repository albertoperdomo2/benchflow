from __future__ import annotations

import sys

import click

from .cluster import CommandError
from .commands.bootstrap import bootstrap_command, cluster_group
from .commands.deployment import deploy_group, platform_group
from .commands.collection import collect
from .commands.execution import benchmark
from .commands.experiment import experiment_group
from .commands.image import image_group
from .commands.internal import internal_group
from .commands.model import model_group, probe_command
from .commands.profiles import profiles_group
from .commands.results import bundle_group, report_group, mlflow_group
from .commands.skill import skill_group
from .contracts.models import ValidationError
from .ui import error as ui_error


CONTEXT_SETTINGS = {
    "help_option_names": ["-h", "--help"],
    "show_default": True,
}


@click.group(context_settings=CONTEXT_SETTINGS)
def cli():
    """Run inference experiments and work with their results."""


internal_group.add_command(probe_command)
for group in (
    bootstrap_command,
    cluster_group,
    experiment_group,
    platform_group,
    deploy_group,
    model_group,
    benchmark,
    collect,
    report_group,
    mlflow_group,
    bundle_group,
    profiles_group,
    image_group,
    skill_group,
    internal_group,
):
    cli.add_command(group)


def _recorded_worker_plan(namespace: str, name: str) -> str:
    from .orchestration.service import get_execution
    from .orchestration.tekton import pipeline_parameter

    plan = pipeline_parameter(get_execution(namespace, name), "RUN_PLAN")
    if not plan:
        raise ValidationError(f"PipelineRun {namespace}/{name} has no recorded RunPlan")
    return plan


def main(argv: list[str] | None = None) -> int:
    from .contracts.transport import local_worker_args

    try:
        args = local_worker_args(
            sys.argv[1:] if argv is None else argv, _recorded_worker_plan
        )
        result = cli.main(args=args, prog_name="bflow", standalone_mode=False)
    except KeyboardInterrupt:
        return 130
    except click.Abort:
        return 130
    except click.ClickException as exc:
        exc.show()
        return exc.exit_code
    except FileNotFoundError as exc:
        ui_error(str(exc))
        return 1
    except (CommandError, ValidationError) as exc:
        ui_error(str(exc))
        return 1
    return int(result or 0)


if __name__ == "__main__":
    sys.exit(main())
