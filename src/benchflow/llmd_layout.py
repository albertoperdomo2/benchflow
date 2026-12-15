from __future__ import annotations

import re


from .contracts.models import ValidationError


def validate_repo_ref(repo_ref: str) -> None:
    version = re.fullmatch(
        r"(?:refs/tags/)?v?(\d+)\.(\d+)\.(\d+)(?P<extra>[-+].*)?", repo_ref.strip()
    )
    if not version:
        return  # Named refs and commits are checked against the actual guide layout.
    parts = tuple(map(int, version.groups()[:3]))
    if parts < (0, 9, 0) or (
        parts == (0, 9, 0) and (version["extra"] or "").startswith("-")
    ):
        raise ValidationError(f"llm-d requires v0.9.0 or newer; received {repo_ref!r}")


def router_release_name(release: str) -> str:
    """The router charts truncate Helm release names to 40 characters before '-epp'."""
    name = f"gaie-{release}"
    if len(name) <= 40:
        return name
    # Keep the execution suffix that distinguishes simultaneously serving children.
    return f"{name[:29].rstrip('-')}-{name[-10:]}"


def recipe_gateway_name(release_name: str) -> str:
    """Return the release-scoped Gateway name used by the llm-d recipe."""
    # Istio appends ``-istio`` to generated infrastructure names. Keep the
    # Gateway name below the Kubernetes label limit while retaining the
    # release suffix that makes concurrent matrix children distinct.
    max_release_length = 33
    if len(release_name) > max_release_length:
        suffix = release_name[-10:]
        prefix_length = max_release_length - len(suffix) - 1
        release_name = f"{release_name[:prefix_length].rstrip('-')}-{suffix}"
    return f"infra-{release_name}-inference-gateway"


LLMD_REVISION_ANNOTATION = "benchflow.io/llm-d-revision"
