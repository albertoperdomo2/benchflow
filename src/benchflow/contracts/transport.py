"""Lossless RunPlan transport through Kubernetes container arguments."""

import base64
import gzip
import json
import zlib
from typing import Any

from .models import ValidationError


def run_plan_argument(raw: dict[str, Any]) -> str:
    lock = raw.get("replay")
    if lock is not None:
        snapshot = json.dumps(lock, sort_keys=True, separators=(",", ":")).encode()
        raw = {
            **raw,
            "replay": {
                "encoding": "gzip+base64",
                "snapshot": base64.b64encode(gzip.compress(snapshot, mtime=0)).decode(
                    "ascii"
                ),
            },
        }
    # Kubernetes expands $(ENV_VAR) even in exec-form arguments. Encoding the
    # dollar sign in JSON preserves literal expressions in benchmark options.
    value = json.dumps(raw, sort_keys=True, separators=(",", ":")).replace(
        "$", r"\u0024"
    )
    return value


def unpack_run_plan(raw: dict[str, Any]) -> dict[str, Any]:
    lock = raw.get("replay")
    if not isinstance(lock, dict) or "encoding" not in lock:
        return raw
    if lock.get("encoding") != "gzip+base64":
        raise ValidationError("Unsupported sealed RunPlan transport encoding")
    try:
        packed = base64.b64decode(lock["snapshot"], validate=True)
        data = json.loads(gzip.decompress(packed))
    except (KeyError, TypeError, ValueError, OSError, EOFError, zlib.error) as exc:
        raise ValidationError("Invalid compressed sealed RunPlan") from exc
    if not isinstance(data, dict):
        raise ValidationError("A sealed RunPlan requires a replay lock object")
    return {**raw, "replay": data}


# Large model inventories can exceed Linux's limit on an individual exec argument.
_CHUNK_BYTES = 48 * 1024
_CHUNKS = "@benchflow-worker-chunks"
_PARTS = "--bflow-worker-parts"
PIPELINE_PLAN = "@benchflow-run/"


def remote_worker_args(args: list[str]) -> list[str]:
    if "--run-plan-json" not in args:
        return args
    index = args.index("--run-plan-json") + 1
    raw = args[index]
    if len(raw.encode()) <= _CHUNK_BYTES:
        return args
    # run_plan_argument emits ASCII JSON. Each item stays below the kernel limit.
    pieces = [
        raw[offset : offset + _CHUNK_BYTES]
        for offset in range(0, len(raw), _CHUNK_BYTES)
    ]
    return [*args[:index], _CHUNKS, *args[index + 1 :], _PARTS, *pieces]


def local_worker_args(args: list[str], lookup) -> list[str]:
    if "--run-plan-json" not in args:
        return args
    index = args.index("--run-plan-json") + 1
    if index >= len(args):
        return args
    ref = args[index]
    if ref == _CHUNKS:
        if _PARTS not in args[index + 1 :]:
            raise ValidationError("Incomplete worker RunPlan arguments")
        split = args.index(_PARTS, index + 1)
        return [*args[:index], "".join(args[split + 1 :]), *args[index + 1 : split]]
    if ref.startswith(PIPELINE_PLAN):
        names = ref[len(PIPELINE_PLAN) :].split("/")
        if len(names) != 2 or not all(names):
            raise ValidationError("Invalid execution RunPlan locator")
        return [*args[:index], lookup(*names), *args[index + 1 :]]
    return args
