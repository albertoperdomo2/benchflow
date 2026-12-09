"""The HTTP queries and serving identity needed to archive one metrics window."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from ..contracts import ValidationError


_NAME = r"[A-Za-z_][A-Za-z_0-9]*"
_VARIABLE = re.compile(rf"\$\$|\$\{{({_NAME})\}}|\$({_NAME})")
DEFAULT_QUERY_VALUES = {
    "hostpath_filesystem_exclude_regex": "tmpfs|overlay|squashfs|proc|sysfs|devtmpfs|cgroup2"
}
_DURATION_UNIT = {
    "ms": 0.001,
    "s": 1,
    "m": 60,
    "h": 3600,
    "d": 86400,
    "w": 604800,
    "y": 31536000,
}
_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|[smhdwy])")


def duration_seconds(value: str) -> float:
    """Prometheus accepts numeric seconds or a duration such as 250ms or 1m30s."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        pieces = list(_DURATION.finditer(value)) if isinstance(value, str) else []
        if not pieces or "".join(match[0] for match in pieces) != value:
            raise ValidationError(f"Invalid Prometheus duration: {value!r}") from None
        seconds = sum(float(match[1]) * _DURATION_UNIT[match[2]] for match in pieces)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValidationError(
            f"Prometheus duration must be positive and finite: {value!r}"
        )
    return seconds


def variables(queries: dict[str, str]) -> set[str]:
    return {
        match[1] or match[2]
        for query in queries.values()
        for match in _VARIABLE.finditer(query)
        if match[0] != "$$"
    }


def render_query(query: str, values: dict[str, str]) -> str:
    return _VARIABLE.sub(lambda m: "$" if m[0] == "$$" else values[m[1] or m[2]], query)


def validate_url(url: str) -> None:
    try:
        parts = urlsplit(url)
        if (
            parts.scheme not in {"https", "http"}
            or not parts.hostname
            or parts.username is not None
            or parts.query
            or parts.fragment
            or "\\" in url
            or any(c.isspace() or ord(c) < 32 for c in url)
        ):
            raise ValueError
        _ = parts.port
    except (TypeError, ValueError):
        raise ValidationError(
            "Supply an absolute HTTP(S) Prometheus base URL without credentials, "
            "a query string, or a fragment"
        ) from None


def cluster_service(url: str, *, validate_domain: bool = False) -> bool:
    """Recognize Service URLs. Only trust the cluster DNS domain for bearer credentials."""
    labels = (urlsplit(url).hostname or "").lower().rstrip(".").split(".")
    if len(labels) < 3 or labels[2] != "svc":
        return False
    if not validate_domain or labels[2:] in (["svc"], ["svc", "cluster", "local"]):
        return True
    # A target Pod's DNS search list advertises its custom Service domain.
    try:
        resolver = Path("/etc/resolv.conf").read_text(encoding="utf-8")
    except OSError:
        return False
    suffix = ".".join(labels[2:])
    return any(
        suffix in line.split()[1:]
        for line in resolver.splitlines()
        if line.startswith("search ")
    )


@dataclass(frozen=True)
class PrometheusRequest:
    profile: str
    prometheus_url: str
    query_step: str
    query_timeout: str
    verify_tls: bool
    queries: dict[str, str]
    query_values: dict[str, str]
    namespace: str | None = None
    release: str | None = None
    scheduler_gateway: str | None = None
    lmcache_final_scrapes: bool = False

    def __post_init__(self):
        validate_url(self.prometheus_url)
        duration_seconds(self.query_step)
        duration_seconds(self.query_timeout)
        if not isinstance(self.queries, dict) or not isinstance(
            self.query_values, dict
        ):
            raise ValidationError(
                "Prometheus queries and query values must be mappings"
            )
        for name, query in self.queries.items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or name in {".", ".."}
                or "/" in name
                or "\\" in name
                or any(ord(char) < 32 for char in name)
            ):
                raise ValidationError("Each metric name must be a single filename")
            if not isinstance(query, str) or not query.strip():
                raise ValidationError(f"Prometheus query {name!r} is empty")
        if any(
            not isinstance(key, str)
            or not re.fullmatch(_NAME, key)
            or not isinstance(value, str)
            for key, value in self.query_values.items()
        ):
            raise ValidationError(
                "Each Prometheus query value needs a variable name and text value"
            )
        if (
            type(self.verify_tls) is not bool
            or type(self.lmcache_final_scrapes) is not bool
        ):
            raise ValidationError(
                "The metrics request requires boolean TLS and scrape settings"
            )
        if self.scheduler_gateway is not None and not (
            self.namespace and self.release and isinstance(self.scheduler_gateway, str)
        ):
            raise ValidationError(
                "Resolving the llm-d scheduler requires a namespace and release"
            )
        missing = variables(self.queries).difference(self.query_values)
        if self.scheduler_gateway is not None:
            missing.discard("scheduler_pod_regex")
        if missing:
            flags = [
                f"--{name}"
                if name in {"namespace", "release"}
                else f"--query-value {name}=VALUE"
                for name in sorted(missing)
            ]
            raise ValidationError(
                "Missing Prometheus query inputs: " + ", ".join(flags)
            )

    @classmethod
    def from_json(cls, payload: str) -> PrometheusRequest:
        try:
            return cls(**json.loads(payload))
        except (json.JSONDecodeError, TypeError):
            raise ValidationError(
                "Invalid serialized Prometheus collection request"
            ) from None
