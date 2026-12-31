"""Report one failure as text for people or as one JSON line for programs."""

from __future__ import annotations

import json
import re
from itertools import pairwise

import click

from ..cluster import is_transient_kubernetes_error
from ..contracts.models import BenchFlowError
from ..ui import detail
from ..ui import error as ui_error

RETRYABLE_CODES = frozenset({"timeout", "unavailable"})
# The convention of timeout(1), so a script can tell "still running" from "failed".
TIMEOUT_EXIT_CODE = 124
_KUBERNETES_REASONS = {
    "notfound": "not_found",
    "forbidden": "forbidden",
    "unauthorized": "unauthorized",
    "alreadyexists": "conflict",
    "conflict": "conflict",
}
_KUBERNETES_REASON = re.compile(rf"\(({'|'.join(_KUBERNETES_REASONS)})\)")


def json_requested(args: list[str]) -> bool:
    """Read the arguments directly, since a usage error stops option parsing."""
    return "--format=json" in args or ("--format", "json") in pairwise(args)


def _code(exc: Exception) -> str:
    if isinstance(exc, click.UsageError):
        return "usage"
    if isinstance(exc, FileNotFoundError):
        return "not_found"
    if isinstance(exc, BenchFlowError):
        if exc.code != type(exc).code:
            return exc.code
        message = str(exc).lower()
        if reason := _KUBERNETES_REASON.search(message):
            return _KUBERNETES_REASONS[reason[1]]
        if is_transient_kubernetes_error(message):
            return "unavailable"
        if "timed out" in message:
            return "timeout"
        return exc.code
    return "failed" if isinstance(exc, click.ClickException) else "internal"


def error_record(exc: Exception) -> dict[str, object]:
    code = _code(exc)
    following = getattr(exc, "next_command", None)
    if isinstance(exc, click.UsageError) and exc.ctx is not None:
        following = f"{exc.ctx.command_path} --help"
    return {
        "code": code,
        "message": exc.format_message()
        if isinstance(exc, click.ClickException)
        else str(exc),
        "retryable": code in RETRYABLE_CODES,
        "next": following,
    }


def report_error(exc: Exception, *, as_json: bool) -> int:
    """Write the failure to stderr and return the process exit code."""
    record = error_record(exc)
    if as_json:
        click.echo(json.dumps({"error": record}), err=True)
    elif isinstance(exc, click.ClickException):
        exc.show()
    else:
        ui_error(str(exc))
        if record["next"]:
            detail(f"Next: {record['next']}")
    if record["code"] == "timeout":
        return TIMEOUT_EXIT_CODE
    return getattr(exc, "exit_code", 1)
