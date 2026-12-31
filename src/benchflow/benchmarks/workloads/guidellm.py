"""Select GuideLLM's tokenizer, datasets and seed and bind them to its two benchmark phases."""

from ...contracts import ValidationError
from ...contracts.replay import InputRequest
from . import seed_value, validate_tokenizer_options


def _select_data(data, inputs, role):
    kind = data.get("kind", "synthetic_text")
    if kind == "synthetic_text":
        return
    if kind in {"huggingface", "hf"}:
        names = [
            data[k] for k in ("source", "src", "from", "path", "name") if k in data
        ]
        if len(names) != 1 or not isinstance(names[0], str):
            raise ValidationError(
                "GuideLLM Hugging Face data requires one repository ID or local directory"
            )
        kwargs = data.get("load_kwargs", {})
        if any(
            key in kwargs
            for key in (
                "data_files",
                "data_dir",
                "storage_options",
                "download_config",
                "trust_remote_code",
                "cache_dir",
            )
        ):
            raise ValidationError(
                "Sealed GuideLLM Hugging Face inputs require a self-contained repository, without external data_files or loader overrides"
            )
        inputs[role] = InputRequest(
            "dataset", names[0], str(kwargs.get("revision") or "")
        )
    elif kind in {"json_file", "csv_file", "parquet_file", "text_file"} and isinstance(
        data.get("path"), str
    ):
        if any(
            key in data.get("load_kwargs", {})
            for key in ("data_files", "storage_options", "download_config")
        ):
            raise ValidationError("GuideLLM file input must be its only data source")
        inputs[role] = InputRequest("file", data["path"])
    else:
        raise ValidationError(
            f"Sealing does not support the GuideLLM dataset loader {kind!r}. Supply a local json_file or Hugging Face dataset"
        )


def select(profile, model):
    inputs = {}
    spec = profile.guidellm
    args = spec.args

    def check_phase(phase):
        for key in ("override", "overrides"):
            overrides = phase.get(key) or {}
            if not isinstance(overrides, dict) or any(
                str(path).split(".")[0] in {"tokenizer", "data", "data_loader", "seed"}
                for path in overrides
            ):
                raise ValidationError(
                    "GuideLLM load overrides cannot replace sealed tokenizer, data or seed"
                )

    check_phase(args)
    tokenizer = args.get("tokenizer", {})
    if (
        not isinstance(tokenizer, dict)
        or tokenizer.get("kind", "huggingface_auto") != "huggingface_auto"
    ):
        raise ValidationError("Sealed GuideLLM requires a huggingface_auto tokenizer")
    validate_tokenizer_options(tokenizer.get("load_kwargs", {}))
    tokenizer_revision = tokenizer.get("load_kwargs", {}).get("revision", "")
    if spec.replay:
        if tokenizer_revision and tokenizer_revision != spec.replay.tokenizer_revision:
            raise ValidationError(
                "GuideLLM replay and tokenizer select different revisions"
            )
        tokenizer_revision = spec.replay.tokenizer_revision
    inputs["tokenizer"] = InputRequest(
        "tokenizer", tokenizer.get("model") or model, str(tokenizer_revision)
    )
    seed = args.get("seed", {"kind": "static", "value": 42})
    if not isinstance(seed, dict) or seed.get("kind") != "static":
        raise ValidationError("GuideLLM sealing requires seed.kind=static")
    _select_data(args.get("data") or {}, inputs, "data")
    if spec.pre_warmup.enabled:
        warm = spec.pre_warmup.args
        check_phase(warm)
        if "tokenizer" in warm or "seed" in warm:
            raise ValidationError(
                "Sealed GuideLLM warmup must use the measured tokenizer and seed"
            )
        if "data" in warm:
            _select_data(warm["data"], inputs, "warmup_data")
    return inputs, seed_value(seed.get("value"))


def _bind_data(phase, paths, role, sources):
    if role not in paths:
        return
    data = phase["data"]
    if data["kind"] in {"huggingface", "hf"}:
        for key in ("src", "from", "path", "name"):
            data.pop(key, None)
        data["source"] = str(paths[role])
        data.get("load_kwargs", {}).pop("revision", None)
    else:
        data["path"] = str(paths[role] / sources[role]["files"][0]["path"])


def bind(profile, *, paths, sources, seed, cache):
    args = profile.guidellm.args
    tokenizer = args.setdefault("tokenizer", {})
    tokenizer.update(kind="huggingface_auto", model=str(paths["tokenizer"]))
    kwargs = tokenizer.setdefault("load_kwargs", {})
    kwargs.pop("revision", None)
    kwargs["local_files_only"] = True
    args["seed"] = {"kind": "static", "value": seed}
    _bind_data(args, paths, "data", sources)
    _bind_data(profile.guidellm.pre_warmup.args, paths, "warmup_data", sources)
