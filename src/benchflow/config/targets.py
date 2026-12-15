"""Shell defaults for public commands selecting a Kubernetes namespace or target."""

import os

from ..contracts.models import resource_name


def _environment_name(variable: str) -> str | None:
    value = os.environ.get(variable, "").strip()
    return resource_name(value, variable) if value else None


def default_namespace() -> str | None:
    return _environment_name("BENCHFLOW_NAMESPACE")


def default_cluster() -> str | None:
    return _environment_name("BENCHFLOW_CLUSTER")
