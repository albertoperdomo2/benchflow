import json
from pathlib import Path

import pytest
import yaml

from benchflow.benchmark import aiperf, inference_perf, run_benchmark, runtime
from benchflow.config.inputs import resolve_endpoint_benchmark
from benchflow.contracts import ValidationError
from benchflow.contracts.endpoint import endpoint_base_url


@pytest.mark.parametrize(
    ("url", "root"),
    [
        ("http://localhost:8000", "http://localhost:8000"),
        ("http://[::1]:8000/v1/", "http://[::1]:8000"),
        ("https://example.test/team/a/", "https://example.test/team/a"),
        ("https://example.test/team/a/v1/", "https://example.test/team/a"),
        ("https://example.test/v1/proxy", "https://example.test/v1/proxy"),
        ("https://example.test/team%2Fmodel/v1", "https://example.test/team%2Fmodel"),
    ],
)
def test_endpoint_base_accepts_server_and_versioned_urls(url, root):
    assert endpoint_base_url(url) == root


@pytest.mark.parametrize(
    "url",
    [
        "localhost:8000/v1",
        "file:///tmp/server",
        "https:///v1",
        "http://[::1/v1",
        "https://example.test:99999/v1",
        "https://example.test/a b",
        "https://example.test/\nmodel",
        "https://example.test/v1/chat/completions",
        "https://example.test/tenant/v1/models/",
        "https://user:dummy-credential@example.test/v1",
        "https://example.test/v1?token=dummy-credential",
        "https://example.test/v1#dummy-credential",
    ],
)
def test_endpoint_base_rejects_ambiguous_urls_and_keeps_credentials_out_of_errors(url):
    with pytest.raises(ValidationError) as error:
        endpoint_base_url(url)
    assert "dummy-credential" not in str(error.value)


@pytest.mark.parametrize(
    "profile", ["guidellm-smoke", "aiperf-smoke", "agentx", "inference-perf-smoke"]
)
def test_native_clients_use_prefixed_root_and_callers_tokenizer_cache(
    profile, tmp_path, monkeypatch
):
    base = "https://example.test/teams/demo"
    plan = resolve_endpoint_benchmark(f"{base}/v1/", "served/model", profile)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "custom-hub"))
    monkeypatch.delenv("HF_HOME", raising=False)
    resolved = []

    def observe(root, path, env):
        assert env["HOME"] == str(tmp_path)
        assert env["HF_HUB_CACHE"] == str(tmp_path / "custom-hub")
        # An unset HF_HOME lets a saved Hub login resolve relative to the real HOME.
        assert "HF_HOME" not in env
        resolved.append(f"{root}/{path.lstrip('/')}")

    def guide(target, model, benchmark_args, output_path, environment):
        command = runtime.build_guidellm_v07_command(
            target, model, benchmark_args, output_path
        )
        backend = json.loads(command[command.index("--backend") + 1])
        observe(
            backend["target"],
            backend.get("request_format", "/v1/chat/completions"),
            environment,
        )
        Path(output_path).write_text(
            '{"benchmarks":[{"metrics":{"request_totals":{"total":1}}}]}'
        )
        return output_path, ""

    def aiperf_process(command, *, env, **_):
        observe(
            command[command.index("--url") + 1],
            command[command.index("--endpoint") + 1],
            env,
        )
        (tmp_path / "profile_export_aiperf.json").write_text(
            '{"request_count":1,"metadata":{"submission_valid":true}}'
        )

    def inference_process(command, *, env, **_):
        config = yaml.safe_load(Path(command[-1]).read_text())
        assert config["api"]["type"] == "completion"
        observe(config["server"]["base_url"], "/v1/completions", env)
        destination = Path(config["storage"]["local_storage"]["path"])
        destination.mkdir()
        (destination / "summary_lifecycle_metrics.json").write_text(
            '{"successes":{"count":1}}'
        )

    monkeypatch.setattr(runtime, "run_guidellm_cli", guide)
    monkeypatch.setattr(aiperf, "require_command", lambda *_: None)
    monkeypatch.setattr(aiperf, "_run_subprocess", aiperf_process)
    monkeypatch.setattr(inference_perf, "require_command", lambda *_: None)
    monkeypatch.setattr(inference_perf, "_run_command", inference_process)
    run_benchmark(plan=plan, target=plan.endpoint, output_dir=tmp_path)
    path = "completions" if "inference-perf" in profile else "chat/completions"
    assert resolved == [f"{base}/v1/{path}"]
