"""Select and bind Inference Perf's tokenizer and synthetic or recorded workload."""

from pathlib import Path

from ...contracts import ValidationError
from ...contracts.replay import InputRequest
from . import seed_value, validate_tokenizer_options


def select(profile, model):
    from ...replay.input_sources import source_location

    inputs = {}
    spec = profile.inference_perf
    config = spec.config
    tokenizer = config.get("tokenizer", {})
    validate_tokenizer_options(tokenizer)
    inputs["tokenizer"] = InputRequest(
        "tokenizer",
        tokenizer.get("pretrained_model_name_or_path") or model,
        str(tokenizer.get("revision") or ""),
    )
    data = config.get("data", {})
    kind = data.get("type")
    if kind == "shareGPT":
        value = data.get("path")
        if not isinstance(value, str) or not value:
            raise ValidationError(
                "Sealed Inference Perf shareGPT requires data.path to a local JSON file/directory or a JSON URL"
            )
        location = source_location(value)
        inputs["data"] = InputRequest(
            "file"
            if location.scheme or Path(value).suffix.lower() in {".json", ".jsonl"}
            else "directory",
            value,
        )
    elif kind == "otel_trace_replay":
        traces = data.get(kind, {})
        files = traces.get("trace_files")
        directory = traces.get("trace_directory")
        if bool(files) == bool(directory):
            raise ValidationError(
                "Sealed OTel replay requires either trace_files or a local trace_directory"
            )
        if directory:
            inputs["data"] = InputRequest("directory", directory)
        elif not isinstance(files, list) or any(
            not isinstance(item, str)
            or not source_location(item).path.endswith(".json")
            for item in files
        ):
            raise ValidationError(
                "OTel trace_files must be an ordered list of JSON inputs"
            )
        else:
            for index, value in enumerate(files):
                inputs[f"trace_{index}"] = InputRequest("file", value)
    elif data.get("path") or data.get("trace") or data.get("otel_trace_replay"):
        raise ValidationError(
            "This Inference Perf profile references additional trace files; use a verified file workload or a self-contained synthetic recipe"
        )
    if kind == "synthetic" and any(
        not isinstance(distribution, dict)
        or distribution.get("min") is None
        or distribution.get("min") != distribution.get("max")
        for distribution in (
            data.get("input_distribution"),
            data.get("output_distribution"),
        )
    ):
        raise ValidationError(
            "Sealed Inference Perf synthetic workloads require fixed input and output lengths; use seeded shared_prefix for varying lengths"
        )
    if kind not in {
        "synthetic",
        "shared_prefix",
        "conversation_replay",
        "shareGPT",
        "otel_trace_replay",
    }:
        raise ValidationError(
            f"Cannot seal Inference Perf data.type {kind!r}; select verified traces, shareGPT, synthetic, shared_prefix or conversation_replay with a pinned tokenizer"
        )
    seed = config.get("load", {}).get("base_seed", 42)
    if kind != "synthetic":
        seed_value(data.get(kind, {}).get("seed", seed))
    return inputs, seed_value(seed)


def bind(profile, *, paths, sources, seed, cache):
    config = profile.inference_perf.config
    tokenizer = config.setdefault("tokenizer", {})
    tokenizer["pretrained_model_name_or_path"] = str(paths["tokenizer"])
    tokenizer.pop("revision", None)
    config.setdefault("load", {})["base_seed"] = seed
    data = config["data"]
    if data["type"] == "shareGPT":
        source = sources["data"]
        data["path"] = str(
            paths["data"] / source["files"][0]["path"]
            if len(source["files"]) == 1
            else paths["data"]
        )
    elif data["type"] == "otel_trace_replay":
        trace = data["otel_trace_replay"]
        if trace.get("trace_directory"):
            trace["trace_directory"] = str(paths["data"])
        else:
            roles = [f"trace_{i}" for i in range(len(trace["trace_files"]))]
            trace["trace_files"] = [
                str(paths[role] / sources[role]["files"][0]["path"]) for role in roles
            ]
    elif data["type"] in {"shared_prefix", "conversation_replay"}:
        data.setdefault(data["type"], {}).setdefault("seed", seed)
