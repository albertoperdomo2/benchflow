"""One-shot OpenAI endpoint checks and retrying deployment readiness probes."""

from __future__ import annotations

import json
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from http.client import HTTPException

from .cluster import CommandError
from .contracts.endpoint import endpoint_base_url
from .ui import detail, step, success

_MODELS_PATH = "/v1/models"
_COMPLETIONS_PATH = "/v1/completions"


def _request(
    url: str,
    *,
    timeout: float,
    verify_tls: bool,
    payload: dict | None = None,
    read_json: bool = True,
):
    headers = {"Accept": "application/json"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers)
    context = None
    if not verify_tls and url.startswith("https://"):
        context = ssl._create_unverified_context()
    operation = f"{request.get_method()} {url}"
    try:
        with urllib.request.urlopen(
            request, timeout=timeout, context=context
        ) as response:
            if not 200 <= response.status < 400:
                raise CommandError(f"{operation} returned HTTP {response.status}")
            if read_json:
                try:
                    return json.load(response)
                except ValueError as exc:
                    raise CommandError(f"{operation} returned invalid JSON") from exc
    except urllib.error.HTTPError as exc:
        exc.close()
        raise CommandError(
            f"{operation} returned HTTP {exc.code} {exc.reason}"
        ) from exc
    except (OSError, HTTPException, ValueError) as exc:
        raise CommandError(f"{operation} failed: {exc}") from exc


def _model_ids(url: str, *, timeout: float, verify_tls: bool) -> list[str]:
    result = _request(url, timeout=timeout, verify_tls=verify_tls)
    models = result.get("data") if isinstance(result, dict) else None
    if not isinstance(models, list):
        raise CommandError(f"GET {url} must return a JSON object with a data array")
    ids = []
    for model in models:
        model_id = model.get("id") if isinstance(model, dict) else None
        if not isinstance(model_id, str) or not model_id.strip():
            raise CommandError(f"GET {url} returned a model without a valid id")
        ids.append(model_id)
    return ids


def _completion_choices(
    url: str, model: str, *, timeout: float, verify_tls: bool
) -> list:
    result = _request(
        url,
        timeout=timeout,
        verify_tls=verify_tls,
        payload={
            "model": model,
            "prompt": "Say hello in one sentence.",
            "max_tokens": 8,
            "stream": False,
        },
    )
    choices = result.get("choices") if isinstance(result, dict) else None
    if not isinstance(choices, list):
        raise CommandError(f"POST {url} returned no choices array for {model!r}")
    return choices


def check_endpoint(target_url: str, model: str | None = None) -> list[str]:
    """List advertised model IDs and verify one text completion when a model is supplied."""
    root = endpoint_base_url(target_url)
    if model is not None:
        model = model.strip()
        if not model:
            raise CommandError("--model must name a served model")
    ids = _model_ids(root + _MODELS_PATH, timeout=10, verify_tls=True)
    if model is not None:
        if model not in ids:
            advertised = (
                f"It advertises {', '.join(ids)}."
                if ids
                else "It advertises no models."
            )
            raise CommandError(f"Model {model!r} is not served at {root}. {advertised}")
        url = root + _COMPLETIONS_PATH
        choices = _completion_choices(url, model, timeout=30, verify_tls=True)
        if not any(
            isinstance(choice, dict)
            and isinstance(choice.get("text"), str)
            and choice["text"].strip()
            for choice in choices
        ):
            raise CommandError(
                f"POST {url} returned no text completion in choices for {model!r}"
            )
    return ids


def _wait(
    probe: Callable[[float], None],
    *,
    label: str,
    url: str,
    timeout_seconds: int,
    retry_interval_seconds: int,
    request_timeout: float,
    verify_tls: bool,
) -> None:
    step(f"Waiting for {label} {url}")
    detail(
        f"Timeout: {timeout_seconds}s, retry interval: {retry_interval_seconds}s, "
        f"TLS verification: {'enabled' if verify_tls else 'disabled'}"
    )
    deadline = time.monotonic() + timeout_seconds
    attempt = 0
    last_status = ""
    while (remaining := deadline - time.monotonic()) > 0:
        attempt += 1
        try:
            probe(min(remaining, request_timeout))
        except CommandError as exc:
            if str(exc) != last_status:
                last_status = str(exc)
                detail(f"{label.capitalize()} not ready yet: {last_status}")
        else:
            success(
                f"{label.capitalize()} ready after {attempt} attempt{'' if attempt == 1 else 's'}: {url}"
            )
            return
        time.sleep(min(retry_interval_seconds, max(0, deadline - time.monotonic())))
    reason = f" ({last_status})" if last_status else ""
    raise CommandError(f"timed out waiting for {label}: {url}{reason}")


def _probe_url(target_url: str, endpoint_path: str) -> str:
    root = target_url.rstrip("/")
    path = "/" + endpoint_path.lstrip("/")
    if path.startswith("/v1/") and root.endswith("/v1"):
        root = root.removesuffix("/v1")
    return root + path


def wait_for_endpoint(
    *,
    target_url: str,
    endpoint_path: str = _MODELS_PATH,
    timeout_seconds: int = 3600,
    retry_interval_seconds: int = 10,
    verify_tls: bool = False,
) -> None:
    url = _probe_url(target_url, endpoint_path)

    def probe(timeout):
        # Deployment readiness checks use HTTP status, including at /v1/models.
        _request(url, timeout=timeout, verify_tls=verify_tls, read_json=False)

    _wait(
        probe,
        label="endpoint",
        url=url,
        timeout_seconds=timeout_seconds,
        retry_interval_seconds=retry_interval_seconds,
        request_timeout=30,
        verify_tls=verify_tls,
    )


def wait_for_completions(
    *,
    target_url: str,
    model_name: str,
    endpoint_path: str = _COMPLETIONS_PATH,
    timeout_seconds: int = 600,
    retry_interval_seconds: int = 10,
    verify_tls: bool = False,
) -> None:
    url = _probe_url(target_url, endpoint_path)

    def probe(timeout):
        # Some simulators and immediately finished generations yield empty choices.
        _completion_choices(url, model_name, timeout=timeout, verify_tls=verify_tls)

    _wait(
        probe,
        label="completions endpoint",
        url=url,
        timeout_seconds=timeout_seconds,
        retry_interval_seconds=retry_interval_seconds,
        request_timeout=45,
        verify_tls=verify_tls,
    )
