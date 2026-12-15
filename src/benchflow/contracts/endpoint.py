"""HTTP service roots shared by endpoint discovery and load generators."""

from urllib.parse import urlsplit, urlunsplit

from .bundle import BundleManifest
from .models import ResolvedRunPlan, ValidationError


TARGET_SOURCE_TAG = "benchflow.target_source"


def external_target(
    source: str | None, *, deploy: bool | None, discovery: str | None
) -> bool:
    """Old static plans without a deploy stage do not establish ownership of an endpoint."""
    if source in {"external", "deployment-ref"}:
        return source == "external"
    return deploy is False and discovery == "static"


def plan_targets_external(plan: ResolvedRunPlan) -> bool:
    return external_target(
        plan.mlflow.tags.get(TARGET_SOURCE_TAG),
        deploy=plan.stages.deploy,
        discovery=plan.deployment.target.discovery,
    )


def endpoint_identity(url: str) -> tuple[str, str, int, str]:
    """Canonical HTTP service root shared by measurement and scheduling."""
    parts = urlsplit(endpoint_base_url(url))
    default_port = 443 if parts.scheme == "https" else 80
    return (
        parts.scheme,
        parts.hostname or "",
        parts.port if parts.port is not None else default_port,
        parts.path,
    )


def same_endpoint(first: str | None, second: str | None) -> bool:
    if (
        not isinstance(first, str)
        or not isinstance(second, str)
        or not first
        or not second
    ):
        return False

    try:
        return endpoint_identity(first) == endpoint_identity(second)
    except ValidationError:
        return False


def redirected_target(
    *, external: bool, planned_external: bool, planned: str | None, measured: str | None
) -> bool:
    """A benchmark can override either its owned release or a configured external URL."""
    return external and (
        not planned_external or bool(measured and not same_endpoint(measured, planned))
    )


def has_serving_scope(plan: ResolvedRunPlan, manifest: BundleManifest) -> bool:
    """Whether this measurement can use the plan's serving and monitoring selectors."""
    planned_external = plan_targets_external(plan)
    external = planned_external or manifest.tags.get(TARGET_SOURCE_TAG) == "external"
    if not external:
        return True
    target = plan.deployment.target
    return bool(target.metrics_release_name) and not redirected_target(
        external=True,
        planned_external=planned_external,
        planned=target.base_url,
        measured=manifest.params.get("target"),
    )


def endpoint_base_url(url: str) -> str:
    """Return the service root used by clients that append their own API routes."""
    message = "Use an absolute HTTP or HTTPS --target-url with a valid host and port"
    try:
        parts = urlsplit(url)
        if (
            parts.scheme not in {"http", "https"}
            or not parts.hostname
            or "\\" in url
            or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url)
        ):
            raise ValueError
        # Accessing port validates its syntax and range.
        _ = parts.port
    except ValueError:
        raise ValidationError(message) from None
    if parts.username is not None or parts.query or parts.fragment:
        raise ValidationError(
            "The endpoint URL must be a service root or /v1 base without "
            "credentials, a query string, or a fragment"
        )
    path = parts.path.rstrip("/")
    if path.endswith(
        (
            "/v1/models",
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/embeddings",
            "/v1/responses",
            "/v1/audio/transcriptions",
            "/v1/audio/translations",
        )
    ):
        raise ValidationError("Supply the service root or /v1 base for --target-url")
    return urlunsplit((parts.scheme, parts.netloc, path.removesuffix("/v1"), "", ""))
