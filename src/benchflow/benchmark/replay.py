"""Materialize and verify the single-turn synthetic trace used by replay profiles."""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from ..contracts.models import GuidellmPreWarmupSpec, GuidellmReplaySpec


SYNTHETIC_V073_SHA256 = (
    "ab2b23c1de0b9d3df7f2e848b768d4921c4d4469683ff8c076634a3859e6ddaf"
)
# Let client processes initialize before the first offered request, without
# deriving their target times from process startup or request completion.
START_DELAY_SECONDS = 5.0


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def body_hash(body: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(body).encode()).hexdigest()


def poisson_offsets(rate: float, duration: float, seed: int) -> list[float]:
    """Draw each independent exponential gap once before dispatch starts."""
    if (
        not math.isfinite(rate)
        or rate <= 0
        or not math.isfinite(duration)
        or duration <= START_DELAY_SECONDS
    ):
        raise ValueError("Replay needs a positive finite rate and duration above 5s")
    rng = random.Random(seed)
    offsets = []
    elapsed = START_DELAY_SECONDS
    while (elapsed := elapsed + rng.expovariate(rate)) < duration:
        offsets.append(elapsed)
    if not offsets:
        raise ValueError("Replay schedule contains no requests")
    return offsets


@dataclass
class PreparedReplay:
    args: dict[str, Any]
    pre_warmup: GuidellmPreWarmupSpec
    artifact_dir: Path
    metadata: dict[str, Any]


def _dataset_args(path: Path, count: int) -> dict[str, Any]:
    return {
        "data": {
            "kind": "json_file",
            "path": str(path),
            "load_kwargs": {"split": "train"},
        },
        "data_loader": {
            "kind": "pytorch",
            "shuffle": False,
            "num_workers": 0,
            "samples": count,
        },
        "metrics": {"kind": "generative", "sample_size": None},
    }


def prepare_replay(
    *,
    model: str,
    benchmark_args: dict[str, Any],
    pre_warmup: GuidellmPreWarmupSpec,
    config: GuidellmReplaySpec,
    output_dir: str | Path,
) -> PreparedReplay:
    """Freeze the dataset and complete expected HTTP bodies before warmup."""
    from guidellm.backends.openai.request_handlers import ChatCompletionsRequestHandler
    from guidellm.data.deserializers import synthetic
    from guidellm.schemas import (
        GenerationRequest,
        GenerationRequestArguments,
        UsageMetrics,
    )
    from guidellm.utils.dict import deep_filter
    from transformers import AutoTokenizer

    args = copy.deepcopy(benchmark_args)
    backend = args.get("backend", {})
    data = args.get("data", {})
    if (
        backend.get("kind") != "openai_http"
        or backend.get("request_format") != "/v1/chat/completions"
        or not backend.get("stream")
        or args.get("profile", {}).get("kind") != "replay"
    ):
        raise ValueError(
            "Frozen replay requires streaming openai_http chat and profile.kind=replay"
        )
    if args.get("override") or args.get("overrides") or args.get("warmup"):
        raise ValueError("Frozen replay cannot use load overrides or inline warmup")
    if args.get("seed", {}).get("kind") != "static":
        raise ValueError("Frozen replay requires a static seed")
    seed = int(args["seed"]["value"])
    warmup = copy.deepcopy(pre_warmup)
    if not warmup.enabled or warmup.args.get("profile", {}).get("kind") != "concurrent":
        raise ValueError("Frozen replay requires an explicit concurrent pre_warmup")
    warmup_data = warmup.args.get("data", data)
    for spec in (data, warmup_data):
        if (
            spec.get("kind") != "synthetic_text"
            or spec.get("turns", 1) != 1
            or spec.get("tool_call_turns")
            or spec.get("server_tool_call_turns")
        ):
            raise ValueError("Frozen replay supports single-turn synthetic_text only")
    constraints = warmup.args.get("constraint", [])
    if len(constraints) != 1 or constraints[0].get("kind") != "max_requests":
        raise ValueError("Frozen warmup requires exactly one max_requests constraint")
    warmup_count = int(constraints[0]["count"])
    if warmup_count <= 0:
        raise ValueError("Warmup count must be positive")
    source = Path(synthetic.__file__)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != SYNTHETIC_V073_SHA256:
        raise ValueError(
            "Replay requires the unmodified GuideLLM v0.7.3 synthetic generator"
        )
    tokenizer_args = args.get("tokenizer", {})
    local = (
        tokenizer_args.get("load_kwargs", {}).get("local_files_only")
        and Path(tokenizer_args.get("model", "")).is_dir()
    )
    tokenizer = (
        AutoTokenizer.from_pretrained(
            tokenizer_args["model"], **tokenizer_args["load_kwargs"]
        )
        if local
        else AutoTokenizer.from_pretrained(model, revision=config.tokenizer_revision)
    )
    offsets = poisson_offsets(config.rate, config.duration_seconds, seed)
    directory = Path(output_dir) / "replay"
    directory.mkdir(parents=True, exist_ok=True)
    handler = ChatCompletionsRequestHandler()
    extras = GenerationRequestArguments.model_validate(backend.get("extras", {}))
    fingerprints = {}
    for phase, spec, targets in (
        ("measurement", data, offsets),
        ("warmup", warmup_data, [None] * warmup_count),
    ):
        examples = iter(
            synthetic._SyntheticTextExamplesIterable(
                synthetic.SyntheticTextDataArgs(**spec), tokenizer, seed
            )
        )
        request_digests = set()
        manifest_digest = hashlib.sha256()
        with (
            (directory / f"{phase}.jsonl").open("w") as dataset,
            gzip.open(directory / f"{phase}-requests.jsonl.gz", "wt") as manifest,
        ):
            for index, offset in enumerate(targets):
                _, row = next(examples)
                output_tokens = row["output_tokens_count_0"]
                frozen = {
                    "text": row["prompt_0"],
                    "prefix": row["prefix"],
                    "output_tokens_count": output_tokens,
                }
                if offset is not None:
                    frozen["relative_timestamp"] = offset
                dataset.write(canonical_json(frozen) + "\n")
                request = GenerationRequest(
                    columns={
                        "text_column": [frozen["text"]],
                        "prefix_column": [frozen["prefix"]],
                    },
                    output_metrics=UsageMetrics(text_tokens=output_tokens),
                )
                body = handler.format(
                    data=request, model=model, stream=True, extras=extras
                ).body
                deep_filter(body, lambda _key, value: value is not None)
                digest = body_hash(body)
                if digest in request_digests:
                    raise ValueError(
                        "Duplicate request bodies cannot be unambiguously replay-audited"
                    )
                request_digests.add(digest)
                record = {
                    "index": index,
                    "offset_seconds": offset,
                    "body_sha256": digest,
                    "body": body,
                    "output_tokens": output_tokens,
                }
                encoded = canonical_json(record) + "\n"
                manifest_digest.update(encoded.encode())
                manifest.write(encoded)
        fingerprints[phase] = {
            "requests": len(targets),
            "requests_sha256": manifest_digest.hexdigest(),
            "dataset_sha256": hashlib.sha256(
                (directory / f"{phase}.jsonl").read_bytes()
            ).hexdigest(),
        }
    args.update(_dataset_args(directory / "measurement.jsonl", len(offsets)))
    args["profile"] = {"kind": "replay", "time_scale": 1}
    args.pop("constraints", None)
    # This is a watchdog, not the acceptance window. max_requests drains the trace.
    args["constraint"] = [
        {"kind": "max_requests", "count": len(offsets)},
        {
            "kind": "max_duration",
            "seconds": config.duration_seconds + config.drain_seconds,
        },
    ]
    if not local:
        args["tokenizer"] = {
            "kind": "huggingface_auto",
            "model": model,
            "load_kwargs": {"revision": config.tokenizer_revision},
        }
    warmup.args.update(_dataset_args(directory / "warmup.jsonl", warmup_count))
    warmup.args["constraint"] = [{"kind": "max_requests", "count": warmup_count}]
    info = {
        "schema_version": 1,
        "model": model,
        "seed": seed,
        "rate": config.rate,
        "duration_seconds": config.duration_seconds,
        "start_delay_seconds": START_DELAY_SECONDS,
        "drain_seconds": config.drain_seconds,
        "max_start_lag_seconds": config.max_start_lag_seconds,
        "tokenizer_revision": config.tokenizer_revision,
        "tokenizer_sha256": hashlib.sha256(
            tokenizer.backend_tokenizer.to_str().encode()
        ).hexdigest(),
        "chat_template_sha256": body_hash({"template": tokenizer.chat_template}),
        "synthetic_source_sha256": source_hash,
        "packages": {
            name: metadata.version(name)
            for name in ("guidellm", "transformers", "datasets", "Faker")
        },
        "phases": fingerprints,
    }
    info["trace_sha256"] = body_hash(
        {
            "model": model,
            "phases": fingerprints,
            "duration_seconds": config.duration_seconds,
        }
    )
    (directory / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    return PreparedReplay(args, warmup, directory, info)


def _audit_phase(
    prepared: PreparedReplay, path: str | Path, phase: str
) -> dict[str, Any]:
    reasons: list[str] = []
    with gzip.open(
        prepared.artifact_dir / f"{phase}-requests.jsonl.gz", "rt"
    ) as stream:
        manifest = [json.loads(line) for line in stream]
    expected = {row["body_sha256"]: row for row in manifest}
    result: dict[str, Any] = {
        "phase": phase,
        "trace_sha256": prepared.metadata["trace_sha256"],
        "expected_requests": len(manifest),
        "valid": False,
        "reasons": reasons,
    }
    source = Path(path) if path is not None else None
    if source is None or not source.is_file():
        reasons.append(f"Missing {phase} request archive")
        return result
    document = json.loads(source.read_text())
    benchmarks = document.get("benchmarks", [])
    if len(benchmarks) != 1:
        reasons.append("Replay must produce exactly one benchmark")
        return result
    benchmark = benchmarks[0]
    state = benchmark["scheduler_state"]
    origin = state["start_time"]
    seen: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    lags = []
    records = []
    completions_in_window = 0
    cutoff = origin + prepared.metadata["duration_seconds"]
    for status, requests in benchmark["requests"].items():
        if status not in {"successful", "errored", "incomplete"}:
            continue
        for record in requests:
            statuses[status] += 1
            arguments = record.get("request_args")
            arguments = (
                json.loads(arguments) if isinstance(arguments, str) else arguments
            )
            body = (arguments or {}).get("body")
            digest = body_hash(body) if isinstance(body, dict) and body else None
            timings = record["info"]["timings"]
            frozen = expected.get(digest)
            seen[digest] += 1
            target = timings.get("targeted_start")
            start = timings.get("request_start")
            end = timings.get("request_end") or timings.get("resolve_end")
            lag = start - target if start is not None and target is not None else None
            if lag is not None:
                lags.append(lag)
            if frozen is None:
                reasons.append("Missing or unexpected transmitted HTTP body")
            elif phase == "measurement" and (
                target is None or abs(target - origin - frozen["offset_seconds"]) > 1e-5
            ):
                reasons.append("Transmitted body has the wrong intended arrival offset")
            if (
                status == "successful"
                and frozen
                and record.get("output_tokens") != frozen["output_tokens"]
            ):
                reasons.append("Successful request has unexpected output-token count")
            if status == "successful" and end is not None and end < cutoff:
                completions_in_window += 1
            records.append(
                {
                    "index": frozen["index"] if frozen else None,
                    "body_sha256": digest,
                    "status": status,
                    "targeted_start": target,
                    "request_start": start,
                    "request_end": end,
                    "start_lag_seconds": lag,
                    "expected_offset_seconds": frozen["offset_seconds"]
                    if frozen
                    else None,
                }
            )
    if len(records) != len(manifest) or set(seen) != set(expected):
        reasons.append("Missing or extra requests in the drained trace")
    if any(count != 1 for count in seen.values()):
        reasons.append("Duplicate transmitted request body")
    if state.get("created_requests") != len(manifest):
        reasons.append("Scheduler-created count differs from immutable trace")
    if statuses.get("errored") or statuses.get("incomplete"):
        reasons.append("Trace contains errored or incomplete requests")
    if statuses.get("successful", 0) != len(manifest):
        reasons.append("Trace did not drain all expected successful requests")
    if phase == "measurement":
        if len(lags) != len(records):
            reasons.append("Missing request admission timestamps")
        if lags and max(lags) > prepared.metadata["max_start_lag_seconds"]:
            reasons.append("Maximum target-to-start lag exceeded the declared limit")
        if lags and min(lags) < -0.01:
            reasons.append("Request dispatched before its intended arrival")
        for key in (
            "end_queuing_constraints",
            "end_processing_constraints",
            "scheduler_constraints",
        ):
            watchdog = (state.get(key) or {}).get("max_duration", {})
            if (
                watchdog.get("metadata", {}).get("duration_exceeded") is True
                or watchdog.get("request_queuing", "continue").startswith("stop")
                or watchdog.get("request_processing", "continue").startswith("stop")
            ):
                reasons.append("Measurement reached its duration watchdog")
        if records and any(
            row["request_end"] is None
            or row["request_end"] > cutoff + prepared.metadata["drain_seconds"]
            for row in records
        ):
            reasons.append("Request did not terminate within the drain deadline")
    events: Counter[float] = Counter()
    for row in records:
        if row["request_start"] is not None and row["request_end"] is not None:
            events[row["request_start"]] += 1
            events[row["request_end"]] -= 1
    active = peak = 0
    for _when, change in sorted(events.items()):
        active += change
        peak = max(peak, active)
    result.update(
        {
            "valid": not reasons,
            "reasons": sorted(set(reasons)),
            "statuses": dict(statuses),
            "scheduler_created_requests": state.get("created_requests"),
            "recorded_requests": len(records),
            "max_start_lag_seconds": max(lags, default=None),
            "max_http_in_flight": peak,
            "scheduler_origin_epoch_seconds": origin,
            "completed_within_offered_window": completions_in_window,
            "successful_after_cutoff": statuses.get("successful", 0)
            - completions_in_window,
            "offered_window_seconds": prepared.metadata["duration_seconds"],
            "drained_successful_requests": statuses.get("successful", 0),
        }
    )
    with (prepared.artifact_dir / f"{phase}-actual.jsonl").open("w") as stream:
        for row in records:
            stream.write(canonical_json(row) + "\n")
    return result


def _safe_audit_phase(
    prepared: PreparedReplay, path: str | Path | None, phase: str
) -> dict[str, Any]:
    try:
        return _audit_phase(prepared, path, phase)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {
            "valid": False,
            "phase": phase,
            "trace_sha256": prepared.metadata["trace_sha256"],
            "reasons": [f"Missing or malformed {phase} evidence: {exc}"],
        }


def audit_replay_warmup(
    *, prepared: PreparedReplay, warmup_json_path: str | Path
) -> dict[str, Any]:
    result = _safe_audit_phase(prepared, warmup_json_path, "warmup")
    (prepared.artifact_dir / "warmup-audit.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


def audit_replay(
    *,
    prepared: PreparedReplay,
    benchmark_json_path: str | Path,
    warmup_json_path: str | Path,
) -> dict[str, Any]:
    warmup = audit_replay_warmup(prepared=prepared, warmup_json_path=warmup_json_path)
    result = _safe_audit_phase(prepared, benchmark_json_path, "measurement")
    if not warmup["valid"]:
        result["valid"] = False
        result["reasons"].append("Warmup failed its frozen-input validation")
    (prepared.artifact_dir / "audit.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


def compare_replays(directories: list[Path]) -> dict[str, Any]:
    """Accept a same-seed group only when all local gates and trace hashes agree."""
    reasons = []
    manifests = []
    placements = []
    for directory in directories:
        manifest = json.loads((directory / "manifest.json").read_text())
        audit = json.loads((directory / "audit.json").read_text())
        gpu = json.loads((directory / "gpu-preflight.json").read_text())
        manifests.append(manifest)
        placement = {
            key: gpu[key]
            for key in (
                "expected_node",
                "expected_image",
                "expected_cuda_uuids",
                "reserved_gpu_count",
            )
        }
        placement["actual_cuda_uuids"] = gpu["device_probe"]["cuda_uuids"]
        placement["image_id"] = gpu["image_id"]
        placements.append(placement)
        if not audit.get("valid") or not gpu.get("passed"):
            reasons.append(f"Invalid per-run evidence: {directory}")
        if audit.get("trace_sha256") != manifest["trace_sha256"]:
            reasons.append(f"Audit belongs to another manifest: {directory}")
    if len(directories) < 2:
        reasons.append("At least two replay artifact directories are required")
    if len({directory.resolve() for directory in directories}) != len(directories):
        reasons.append("Replay artifact directories must be distinct")
    if len({item["trace_sha256"] for item in manifests}) != 1:
        reasons.append(
            "Frozen request bodies or intended timestamps differ across arms"
        )
    if len({canonical_json(item) for item in placements}) != 1:
        reasons.append(
            "Physical GPUs, node, reservation or runtime image differ across arms"
        )
    if len({canonical_json(item.get("packages")) for item in manifests}) != 1:
        reasons.append("Load-generator package versions differ across arms")
    contract_fields = (
        "rate",
        "duration_seconds",
        "start_delay_seconds",
        "drain_seconds",
        "max_start_lag_seconds",
        "tokenizer_revision",
        "tokenizer_sha256",
        "chat_template_sha256",
        "synthetic_source_sha256",
    )
    contracts = {
        canonical_json({key: item.get(key) for key in contract_fields})
        for item in manifests
    }
    if len(contracts) != 1:
        reasons.append("Replay preparation or acceptance contract differs across arms")
    return {
        "valid": not reasons,
        "reasons": reasons,
        "trace_sha256": manifests[0]["trace_sha256"] if manifests else None,
    }
