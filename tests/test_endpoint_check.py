"""Model discovery, generation and readiness with a scripted HTTP transport."""

import io
import json
import ssl
import urllib.error

import pytest

from benchflow import waiting
from benchflow.cluster import CommandError


class Response(io.BytesIO):
    def __init__(self, value, *, status=200):
        super().__init__(
            value if isinstance(value, bytes) else json.dumps(value).encode()
        )
        self.status = status


@pytest.fixture
def http(monkeypatch):
    calls = []
    replies = []

    def open_request(request, *, timeout, context):
        calls.append((request, timeout, context))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(waiting.urllib.request, "urlopen", open_request)
    return calls, replies


def test_discovery_uses_verified_tls_and_one_get(http):
    calls, replies = http
    replies.append(Response({"data": [{"id": "staging/A"}, {"id": "staging/B"}]}))

    assert waiting.check_endpoint("https://models.example/team/v1/") == [
        "staging/A",
        "staging/B",
    ]
    assert len(calls) == 1
    request, timeout, context = calls[0]
    assert request.full_url == "https://models.example/team/v1/models"
    assert request.get_method() == "GET"
    assert 0 < timeout <= 10
    assert context is None  # urllib's system-verified HTTPS context.


def test_advertised_model_gets_one_real_text_completion(http):
    calls, replies = http
    replies.extend(
        [
            Response({"data": [{"id": "local"}]}),
            Response({"choices": [{"text": "Hi!"}]}),
        ]
    )

    assert waiting.check_endpoint("https://models.example/team/", "local") == ["local"]
    assert [request.get_method() for request, _, _ in calls] == ["GET", "POST"]
    request, timeout, context = calls[1]
    assert request.full_url == "https://models.example/team/v1/completions"
    assert json.loads(request.data) == {
        "model": "local",
        "prompt": "Say hello in one sentence.",
        "max_tokens": 8,
        "stream": False,
    }
    assert 0 < timeout <= 30
    assert context is None


def test_empty_list_and_missing_or_blank_model(http):
    calls, replies = http
    replies.extend([Response({"data": []}), Response({"data": [{"id": "other"}]})])
    assert waiting.check_endpoint("http://models.example") == []
    with pytest.raises(CommandError, match="missing.*not served.*other"):
        waiting.check_endpoint("http://models.example", "missing")
    with pytest.raises(CommandError, match="--model"):
        waiting.check_endpoint("http://models.example", "  ")
    assert [request.get_method() for request, _, _ in calls] == ["GET", "GET"]


@pytest.mark.parametrize(
    "reply,error",
    [
        (b"<html>login</html>", "invalid JSON"),
        ({"models": ["wrong"]}, "data array"),
        ({"data": [{"id": "valid"}, {}]}, "valid id"),
        ({"data": [{"id": "  "}]}, "valid id"),
    ],
)
def test_models_response_must_be_an_openai_list(http, reply, error):
    calls, replies = http
    replies.append(Response(reply))
    with pytest.raises(CommandError, match=error):
        waiting.check_endpoint("https://models.example", "valid")
    assert len(calls) == 1


@pytest.mark.parametrize(
    "reply,error",
    [
        ({}, "no choices array"),
        ({"choices": []}, "no text completion"),
        ({"choices": [{}]}, "no text completion"),
        ({"choices": [{"text": ""}]}, "no text completion"),
        ({"choices": [{"message": {"content": "chat"}}]}, "no text completion"),
    ],
)
def test_completion_requires_generated_text_without_retry(http, reply, error):
    calls, replies = http
    replies.extend([Response({"data": [{"id": "served"}]}), Response(reply)])
    with pytest.raises(CommandError, match=error + ".*served"):
        waiting.check_endpoint("http://models.example", "served")
    assert len(calls) == 2


def test_failed_discovery_preserves_http_error_and_never_retries(http):
    calls, replies = http
    replies.append(
        urllib.error.HTTPError(
            "https://models.example/v1/models", 401, "Unauthorized", {}, None
        )
    )
    with pytest.raises(CommandError, match=r"GET .*v1/models returned HTTP 401"):
        waiting.check_endpoint("https://models.example")
    assert len(calls) == 1


def test_managed_probes_retry_and_keep_custom_health_response_semantics(
    http, monkeypatch
):
    calls, replies = http
    now = [0]
    monkeypatch.setattr(waiting.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        waiting.time, "sleep", lambda delay: now.__setitem__(0, now[0] + delay)
    )
    replies.extend(
        [
            Response(b"warming", status=503),
            Response(b""),
            Response(b"warming", status=503),
            Response(b"ready"),
            Response({"error": "initializing"}),
            Response({"choices": [{"text": "", "finish_reason": "stop"}]}),
        ]
    )
    base = "https://models.example/team/v1"
    options = dict(target_url=base, timeout_seconds=4, retry_interval_seconds=1)
    waiting.wait_for_endpoint(endpoint_path="/my/health", **options)
    waiting.wait_for_endpoint(**options)
    waiting.wait_for_completions(
        model_name="served", endpoint_path="/legacy/completion", **options
    )
    assert [call.full_url for call, _, _ in calls] == (
        [base + "/my/health"] * 2
        + [base + "/models"] * 2
        + [base + "/legacy/completion"] * 2
    )
    assert [timeout for _, timeout, _ in calls] == [4, 3] * 3
    assert all(ctx.verify_mode == ssl.CERT_NONE for _, _, ctx in calls)
    assert now[0] == 3


def test_managed_empty_model_list_and_empty_choices_are_ready(http):
    calls, replies = http
    replies.extend([Response({"data": []}), Response({"choices": []})])
    waiting.wait_for_endpoint(target_url="https://models.example")
    waiting.wait_for_completions(target_url="https://models.example", model_name="sim")
    assert [req.full_url for req, _, _ in calls] == [
        "https://models.example/v1/models",
        "https://models.example/v1/completions",
    ]


@pytest.mark.parametrize("completion", [False, True])
def test_managed_timeout_ends_with_the_last_observed_error(
    http, monkeypatch, completion
):
    calls, replies = http
    now = [0]
    monkeypatch.setattr(waiting.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        waiting.time, "sleep", lambda delay: now.__setitem__(0, now[0] + delay)
    )
    options = dict(
        target_url="https://models.example",
        timeout_seconds=2,
        retry_interval_seconds=10,
    )
    if completion:
        replies.append(Response(b"still starting"))
        with pytest.raises(
            CommandError,
            match="timed out waiting for completions endpoint.*invalid JSON",
        ):
            waiting.wait_for_completions(model_name="sim", **options)
    else:
        replies.append(Response(b"still starting", status=503))
        with pytest.raises(
            CommandError, match="timed out waiting for endpoint.*HTTP 503"
        ):
            waiting.wait_for_endpoint(**options)
    assert len(calls) == 1
    assert now[0] == 2
