"""Exercise frozen replay through GuideLLM's real HTTP and scheduler entrypoints.

Set BENCHFLOW_GUIDELLM_REPLAY_SOURCE to an isolated GuideLLM v0.7.3 checkout
when the local environment contains a different development installation.
"""

from __future__ import annotations

import hashlib
import gzip
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from benchflow.benchmark.replay import PreparedReplay, _audit_phase, body_hash
from benchflow.models import GuidellmPreWarmupSpec


def _body_hash(body: dict) -> str:
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@contextmanager
def _streaming_server(delay_order: str):
    captured: list[dict] = []
    completed: list[int] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps({"data": [{"id": "replay-test-model"}]}).encode()
            )

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = body["messages"][-1]["content"][0]["text"]
            index = int(text.rsplit(" ", 1)[1])
            captured.append({"index": index, "body": body, "received": time.time()})
            if delay_order == "slow":
                delay = 0.13
            else:
                slow = index % 2 == (0 if delay_order == "even" else 1)
                delay = 0.18 if slow else 0.005
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            time.sleep(delay)
            for token in range(4):
                event = {
                    "id": f"chatcmpl-{index}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": "replay-test-model",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": " word"},
                            "finish_reason": None,
                        }
                    ],
                }
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                self.wfile.flush()
                time.sleep(0.003)
            end = {
                "id": f"chatcmpl-{index}",
                "choices": [],
                "usage": {
                    "prompt_tokens": 8,
                    "completion_tokens": 4,
                    "total_tokens": 12,
                },
            }
            self.wfile.write(
                ("data: " + json.dumps(end) + "\n\ndata: [DONE]\n\n").encode()
            )
            self.wfile.flush()
            completed.append(index)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", captured, completed
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _run_replay(tmp_path: Path, trace: Path, mode: str, concurrency: int) -> dict:
    output = tmp_path / f"{mode}.json"
    environment = os.environ.copy()
    source = environment.get("BENCHFLOW_GUIDELLM_REPLAY_SOURCE")
    if source:
        environment["PYTHONPATH"] = str(Path(source) / "src")
    environment.update(
        {
            "GUIDELLM__MAX_WORKER_PROCESSES": "2",
            "GUIDELLM__MAX_CONCURRENCY": str(concurrency),
            "GUIDELLM__MP_CONTEXT_TYPE": "spawn",
            "HF_HOME": str(tmp_path / "huggingface"),
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "GUIDELLM__LOGGING__CONSOLE_LOG_LEVEL": "ERROR",
        }
    )
    with _streaming_server(mode) as (target, captured, completion_order):
        backend = {
            "kind": "openai_http",
            "target": target,
            "model": "replay-test-model",
            "validate_backend": False,
            "request_format": "/v1/chat/completions",
            "stream": True,
            "timeout": 15,
            "extras": {"body": {"temperature": 0, "seed": 42}},
        }
        args = [
            os.environ.get("BENCHFLOW_GUIDELLM_REPLAY_PYTHON", sys.executable),
            "-m",
            "guidellm",
            "run",
            "--disable-console",
            "--backend",
            json.dumps(backend),
            "--profile",
            "kind=replay,time_scale=1",
            "--data",
            json.dumps(
                {
                    "kind": "json_file",
                    "path": str(trace),
                    "load_kwargs": {"split": "train"},
                }
            ),
            "--data-loader",
            "kind=pytorch,samples=24,num_workers=0,shuffle=false",
            "--tokenizer",
            "kind=huggingface_auto,model=replay-test-model",
            "--metrics",
            '{"kind":"generative","sample_size":null}',
            "--constraint",
            "kind=max_requests,count=24",
            "--constraint",
            "kind=max_duration,seconds=20",
            "--output",
            json.dumps({"kind": "json", "path": str(output)}),
        ]
        result = subprocess.run(
            args, env=environment, capture_output=True, text=True, timeout=90
        )
        (tmp_path / f"{mode}.log").write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
    benchmark = json.loads(output.read_text())["benchmarks"][0]
    return {
        "benchmark": benchmark,
        "output_path": output,
        "captured": captured,
        "completion_order": completion_order,
    }


def _audit(result: dict, trace_rows: list[dict]) -> dict:
    requests = result["benchmark"]["requests"]
    assert not requests["errored"]
    assert not requests["incomplete"]
    assert len(requests["successful"]) == len(trace_rows) == len(result["captured"])
    by_index = {}
    for request in requests["successful"]:
        arguments = request["request_args"]
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        body = arguments["body"]
        index = int(body["messages"][-1]["content"][0]["text"].rsplit(" ", 1)[1])
        assert index not in by_index
        info = request["info"]
        timings = info["timings"]
        offset = info["settings"]["relative_timestamp"]
        target = timings["targeted_start"]
        assert offset == trace_rows[index]["relative_timestamp"]
        assert target == pytest.approx(info["scheduler_start_time"] + offset, abs=1e-6)
        assert request["output_tokens"] == 4
        by_index[index] = {
            "body_hash": _body_hash(body),
            "offset": offset,
            "lag": request["request_start_time"] - target,
            "end": request["request_end_time"],
            "target": target,
        }
    assert set(by_index) == set(range(len(trace_rows)))
    captured = {item["index"]: _body_hash(item["body"]) for item in result["captured"]}
    assert captured == {
        index: record["body_hash"] for index, record in by_index.items()
    }
    assert max(row["end"] for row in by_index.values()) > max(
        row["target"] for row in by_index.values()
    )
    return by_index


def _production_audit(result: dict, trace_rows: list[dict]) -> dict:
    """Audit real transmitted bodies against independently constructed expectations."""
    directory = result["output_path"].with_suffix("")
    directory.mkdir()
    with gzip.open(directory / "measurement-requests.jsonl.gz", "wt") as stream:
        for index, row in enumerate(trace_rows):
            body = {
                "model": "replay-test-model",
                "stream": True,
                "stream_options": {
                    "include_usage": True,
                    "continuous_usage_stats": True,
                },
                "max_completion_tokens": 4,
                "ignore_eos": True,
                "temperature": 0,
                "seed": 42,
                "messages": [
                    {"role": "system", "content": row["prefix"]},
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": row["text"]}],
                    },
                ],
            }
            stream.write(
                json.dumps(
                    {
                        "index": index,
                        "body": body,
                        "body_sha256": body_hash(body),
                        "offset_seconds": row["relative_timestamp"],
                        "output_tokens": 4,
                    }
                )
                + "\n"
            )
    prepared = PreparedReplay(
        args={},
        pre_warmup=GuidellmPreWarmupSpec(),
        artifact_dir=directory,
        metadata={
            "trace_sha256": body_hash({"rows": trace_rows}),
            "duration_seconds": 1.0,
            "drain_seconds": 10.0,
            "max_start_lag_seconds": 0.2,
        },
    )
    audit = _audit_phase(prepared, result["output_path"], "measurement")
    (directory / "audit.json").write_text(json.dumps(audit, indent=2))
    return audit


def test_native_replay_keeps_body_targets_and_drains_despite_completion_order(tmp_path):
    """Changed server delays must not change offered work; overload is rejected."""
    if not os.environ.get("BENCHFLOW_GUIDELLM_REPLAY_PYTHON"):
        pytest.importorskip("guidellm")
    rows = [
        {
            "text": f"Frozen request {index}",
            "prefix": "Fixed prefix",
            "prompt_tokens_count": 8,
            "output_tokens_count": 4,
            "relative_timestamp": round(0.15 + index * 0.035, 6),
        }
        for index in range(24)
    ]
    trace = tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    first = _run_replay(tmp_path, trace, "even", 64)
    second = _run_replay(tmp_path, trace, "odd", 64)
    first_audit, second_audit = _audit(first, rows), _audit(second, rows)
    for result in (first, second):
        workers = {
            request["info"]["scheduler_node_id"]
            for request in result["benchmark"]["requests"]["successful"]
        }
        assert len(workers) == 2

    def identity(audit):
        return {
            index: (row["body_hash"], row["offset"]) for index, row in audit.items()
        }

    assert identity(first_audit) == identity(second_audit)
    assert first["completion_order"] != second["completion_order"]
    assert max(row["lag"] for row in first_audit.values()) < 0.2
    assert max(row["lag"] for row in second_audit.values()) < 0.2
    for result in (first, second):
        audit = _production_audit(result, rows)
        assert audit["valid"], audit["reasons"]
    slow = _run_replay(tmp_path, trace, "slow", 1)
    slow_audit = _audit(slow, rows)
    assert identity(slow_audit) == identity(first_audit)
    assert max(row["lag"] for row in slow_audit.values()) > 0.5
    rejected = _production_audit(slow, rows)
    assert not rejected["valid"]
    assert (
        "Maximum target-to-start lag exceeded the declared limit" in rejected["reasons"]
    )
    summary = {
        "requests": len(rows),
        "paired_identity_equal": True,
        "completion_orders_differ": True,
        "max_dispatch_lag_s": {
            "even": max(row["lag"] for row in first_audit.values()),
            "odd": max(row["lag"] for row in second_audit.values()),
            "slow": max(row["lag"] for row in slow_audit.values()),
        },
    }
    (tmp_path / "validation-summary.json").write_text(json.dumps(summary, indent=2))
