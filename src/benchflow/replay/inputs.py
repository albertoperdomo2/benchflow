"""Resolve, transport, and check the immutable files used by a sealed RunPlan."""

from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import json
import io
import re
from dataclasses import asdict, replace
from pathlib import Path

from ..benchmarks.registry import sealed_workload
from ..contracts import ValidationError
from ..contracts.replay import InputRequest
from . import input_store as store
from .input_sources import (
    check_native_configs,
    data_file,
    hf_source,
    local_directory,
    local_identifier,
    source_location,
    tokenizer_assets,
    tokenizer_file,
)

_INLINE_LIMIT = 32 * 1024


def _reject_native_credentials(value):
    if isinstance(value, dict):
        for key, child in value.items():
            name = str(key).lower().replace("-", "_")
            if (
                isinstance(child, str)
                and child
                and (
                    name
                    in {
                        "authorization",
                        "cookie",
                        "password",
                        "hf_token",
                    }
                    or name.endswith(
                        (
                            "_api_key",
                            "api_key",
                            "_access_token",
                            "_auth_token",
                            "_secret_key",
                            "_client_secret",
                            "_password",
                        )
                    )
                )
            ):
                raise ValidationError(
                    "Sealed workloads must receive credentials from the runtime environment. Remove literal authentication from the benchmark profile"
                )
            if (
                name in {"header", "headers", "extra_headers"}
                and isinstance(child, (str, list))
                and re.search(
                    r"(?:authorization|cookie|api[_-]key)\s*:", str(child), re.I
                )
            ):
                raise ValidationError(
                    "Remove embedded authentication headers from the sealed benchmark workload"
                )
            _reject_native_credentials(child)
    elif isinstance(value, list):
        for item in value:
            _reject_native_credentials(item)


def _requirements(plan):
    model = plan.model.resolved_name()
    inputs = {}
    if plan.stages.deploy or plan.stages.download:
        if plan.stages.deploy:
            if plan.deployment.options.get("model_path"):
                raise ValidationError(
                    "A sealed deployment requires the revision-bound models PVC. Remove the external model_path override"
                )
            serving_args = iter(plan.deployment.runtime.vllm_args)
            for arg in serving_args:
                if arg.split("=")[0] == "--speculative-config":
                    raw = arg.split("=", 1)[1] if "=" in arg else next(serving_args, "")
                    try:
                        draft = json.loads(raw)
                    except (ValueError, TypeError):
                        raise ValidationError(
                            "A sealed deployment requires an explicit JSON speculative configuration"
                        ) from None
                    if not isinstance(draft, dict) or any(
                        draft.get(key)
                        for key in ("model", "draft_model", "draft_model_config")
                    ):
                        raise ValidationError(
                            "This speculative runtime requests a separate draft model. A sealed deployment requires a verified draft snapshot"
                        )
                if arg.split("=")[0] in {
                    "--model",
                    "--tokenizer",
                    "--revision",
                    "--code-revision",
                    "--tokenizer-revision",
                    "--lora-modules",
                    "--hf-config-path",
                    "--chat-template",
                    "--config",
                    "--quantization-param-path",
                    "--prompt-adapters",
                }:
                    raise ValidationError(
                        "A serving argument supplies an independent model, tokenizer or adapter that cannot be sealed"
                    )
        inputs["model"] = InputRequest("model", model)
    if not plan.stages.benchmark:
        return inputs, {}
    spec = plan.benchmark
    _reject_native_credentials(asdict(spec))
    # Native loaders can fetch auxiliary files via these flags or environment
    # variables, independently of the resolved dataset and tokenizer.
    if any(
        key in spec.env
        for key in (
            "HF_ENDPOINT",
            "HF_HOME",
            "HF_DATASETS_CACHE",
            "HF_HUB_CACHE",
            "HF_DATASETS_OFFLINE",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
        )
    ):
        raise ValidationError(
            "Sealed benchmark profiles must let BenchFlow provide the verified offline input environment"
        )
    client_sources, seed = sealed_workload(spec.tool).select(spec, model)
    inputs.update(client_sources)
    for source in inputs.values():
        if not isinstance(source.location, str) or not source.location:
            raise ValidationError("A sealed source requires a repository or file")
        if source.kind == "file":
            source_location(source.location)
    return inputs, {
        "tool": spec.tool,
        "spec_sha256": store.snapshot_key(asdict(spec)),
        "seed": seed,
    }


def _local(request):
    return request.kind in {"file", "directory"} or local_identifier(request.location)


def _tokenizer_files(source):
    return [row for row in source["files"] if tokenizer_file(row["path"])]


def _check_data(source, kind):
    paths = [row["path"] for row in source["files"]]
    if kind == "model" and not any(
        path.lower().endswith((".safetensors", ".bin", ".pt", ".pth", ".gguf"))
        for path in paths
    ):
        raise ValidationError(
            "The sealed model snapshot contains no supported serving weights"
        )
    if kind == "model" and "adapter_config.json" in paths:
        raise ValidationError(
            "A standalone adapter repository requires a separately verified base model before sealing"
        )
    if kind in {"dataset", "weka"} and any(path.endswith(".py") for path in paths):
        raise ValidationError(
            "Sealed datasets must be self-contained data files without executable dataset scripts"
        )
    if kind == "weka" and not any(
        re.fullmatch(r"(?:data/)?train(?:[-.][^/]*)?\.parquet", path) for path in paths
    ):
        raise ValidationError(
            "The sealed WEKA repository must contain train Parquet shards"
        )


def retained_client_sources(plan, owner) -> dict:
    """Match the new client's source requests to inputs already selected by the owner."""
    old, _ = _requirements(owner)
    new, _ = _requirements(plan)
    pins = owner.replay.inputs["sources"]
    matching = {}
    for role, request in new.items():
        for old_role, previous in old.items():
            source = pins[old_role]
            if previous.location != request.location or previous.cap != request.cap:
                continue
            same_revision = (
                request.revision == previous.revision
                or request.revision == source.get("revision")
                or {request.revision, previous.revision} <= {"", "main"}
            )
            if not same_revision:
                continue
            if previous.kind == request.kind:
                matching[role] = source
                break
            if previous.kind == "model" and request.kind == "tokenizer":
                files = _tokenizer_files(source)
                if not tokenizer_assets({"files": files}):
                    raise ValidationError(
                        "The retained model revision has no tokenizer assets. Select an explicit tokenizer in the new benchmark profile"
                    )
                matching[role] = {**source, "files": files}
                break
    return matching


def lock_inputs(
    plan,
    *,
    cache_dir: Path | None = None,
    origins: dict | None = None,
    retained: dict | None = None,
    retained_inline: dict | None = None,
) -> dict:
    origins = {} if origins is None else origins
    requirements, workload = _requirements(plan)
    cache = store.cache_root(cache_dir)
    sources = {}
    for role, request in requirements.items():
        if retained and role in retained:
            sources[role] = copy.deepcopy(retained[role])
            continue
        key = ("source", request)
        if key in origins:
            sources[role] = copy.deepcopy(origins[key])
            continue
        if request.kind == "file":
            source = data_file(request.location, cache, request.cap, origins)
        elif _local(request):
            source = local_directory(
                Path(request.location).expanduser(),
                cache,
                tokenizer_only=request.kind == "tokenizer",
            )
        elif (
            request.kind == "tokenizer"
            and (model := sources.get("model"))
            and model.get("repo") == request.location
            and request.revision in {"", model["revision"]}
        ):
            source = {
                **model,
                "files": [row for row in model["files"] if tokenizer_file(row["path"])],
            }
        else:
            source = hf_source(
                request.location,
                repo_type="dataset" if request.kind in {"dataset", "weka"} else "model",
                revision=request.revision,
                tokenizer_only=request.kind == "tokenizer",
                cache=cache,
                origins=origins,
            )
        store.validate_source(source)
        if request.kind == "tokenizer" and not tokenizer_assets(source):
            raise ValidationError("The sealed tokenizer source has no tokenizer assets")
        _check_data(source, request.kind)
        if request.kind in {"model", "tokenizer"}:
            check_native_configs(source, cache)
        if request.kind in {"model", "tokenizer"} and _local(request):
            other = origins.get(
                (
                    "source",
                    InputRequest(
                        "model" if request.kind == "tokenizer" else "tokenizer",
                        request.location,
                    ),
                )
            )
            if other:
                if _tokenizer_files(other) != _tokenizer_files(source):
                    raise ValidationError(
                        "Local model/tokenizer contents changed during matrix resolution"
                    )
        origins[key] = copy.deepcopy(source)
        sources[role] = source
    inline = {}
    remaining = _INLINE_LIMIT
    for role, source in sources.items():
        if source["kind"] == "file":
            for row in source["files"]:
                digest = row["sha256"]
                if digest in inline or row["size"] > remaining:
                    continue
                if retained and role in retained:
                    if digest not in (retained_inline or {}):
                        continue  # This owner's input remains a detached pack blob.
                    inline[digest] = retained_inline[digest]
                else:
                    inline[digest] = base64.b64encode(
                        store.verified_blob(cache, row).read_bytes()
                    ).decode("ascii")
                remaining -= row["size"]
    pins = {
        "schema_version": 1,
        "sources": sources,
        "workload": workload,
        "inline": inline,
    }
    if "model" in sources and plan.deployment.model_storage.model_subpath:
        # Binding below gives the server an immutable directory. Keep the profile's
        # existing location as a source of verifiable bytes on the target PVC.
        pins["model_cache_subpath"] = plan.deployment.model_storage.model_subpath
    return pins


def bind_model_storage(plan, pins):
    if not (model := pins["sources"].get("model")):
        return plan
    subpath = f"benchflow-revisions/{store.snapshot_key(model)}"
    storage = replace(plan.deployment.model_storage, model_subpath=subpath)
    runtime = plan.deployment.runtime
    if plan.stages.deploy:
        runtime = replace(
            runtime,
            env={**runtime.env, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
    return replace(
        plan,
        deployment=replace(plan.deployment, model_storage=storage, runtime=runtime),
    )


def _validate_pins(pins):
    if (
        not isinstance(pins, dict)
        or pins.keys() - {"model_cache_subpath"}
        != {"schema_version", "sources", "workload", "inline"}
        or type(pins["schema_version"]) is not int
        or pins["schema_version"] != 1
        or not isinstance(pins["sources"], dict)
        or not isinstance(pins["workload"], dict)
    ):
        raise ValidationError("Invalid sealed input document")
    if "model_cache_subpath" in pins:
        from ..contracts.models import ModelStorageSpec

        if "model" not in pins["sources"] or not pins["model_cache_subpath"]:
            raise ValidationError(
                "A model cache subpath requires a sealed model source"
            )
        ModelStorageSpec.from_dict({"model_subpath": pins["model_cache_subpath"]})
    files = {}
    for source in pins["sources"].values():
        store.validate_source(source)
        if source["kind"] == "file":
            files.update({r["sha256"]: r for r in source["files"]})
    inline = pins["inline"]
    if (
        not isinstance(inline, dict)
        or not inline.keys() <= files.keys()
        or sum(files[key]["size"] for key in inline) > _INLINE_LIMIT
    ):
        raise ValidationError("Invalid or oversized embedded sealed inputs")
    for key, value in inline.items():
        if not isinstance(value, str) or len(value) != 4 * (
            (files[key]["size"] + 2) // 3
        ):
            raise ValidationError("Invalid size for embedded sealed input")
        try:
            content = base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError):
            raise ValidationError("Invalid base64 for embedded sealed input") from None
        if (
            hashlib.sha256(content).hexdigest() != key
            or len(content) != files[key]["size"]
        ):
            raise ValidationError("SHA-256 mismatch for embedded sealed input")


def validate_inputs(plan, pins) -> None:
    _validate_pins(pins)
    requirements, workload = _requirements(plan)
    if workload != pins["workload"] or requirements.keys() != pins["sources"].keys():
        raise ValidationError(
            "Sealed inputs do not match the plan's workload or required source roles"
        )
    for role, req in requirements.items():
        src = pins["sources"][role]
        if _local(req):
            if src["kind"] != "file" or (req.kind == "file" and len(src["files"]) != 1):
                raise ValidationError(
                    f"Sealed {role} must contain the selected local input"
                )
        elif (
            src.get("repo") != req.location
            or src["repo_type"]
            != ("dataset" if req.kind in {"weka", "dataset"} else "model")
            or (
                re.fullmatch(r"[a-f0-9]{40}", req.revision)
                and src["revision"] != req.revision
            )
        ):
            raise ValidationError(
                f"Sealed {role} repository or revision does not match the plan"
            )
        if req.kind == "tokenizer" and (
            not tokenizer_assets(src)
            or any(not tokenizer_file(r["path"]) for r in src["files"])
        ):
            raise ValidationError("Invalid sealed tokenizer source")
        _check_data(src, req.kind)
    model = pins["sources"].get("model")
    tokenizer = pins["sources"].get("tokenizer")
    if (
        model
        and tokenizer
        and requirements["model"].location == requirements["tokenizer"].location
        and requirements["tokenizer"].revision in {"", "main", model.get("revision")}
    ):
        if (
            model.get("revision") != tokenizer.get("revision")
            or _tokenizer_files(model) != tokenizer["files"]
        ):
            raise ValidationError(
                "The benchmark tokenizer does not match the selected model revision"
            )
    if plan.stages.deploy and any(
        plan.deployment.runtime.env.get(k) != "1"
        for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    ):
        raise ValidationError(
            "A sealed serving runtime must consume offline model assets"
        )
    if (
        "model" in requirements
        and plan.deployment.model_storage.model_subpath
        != bind_model_storage(plan, pins).deployment.model_storage.model_subpath
    ):
        raise ValidationError(
            "The deployed model storage path does not match its sealed snapshot"
        )


def _restore_inline(pins, root):
    rows = {r["sha256"]: r for src in pins["sources"].values() for r in src["files"]}
    for digest, encoded in pins["inline"].items():
        row = rows[digest]
        store.store_stream(
            io.BytesIO(base64.b64decode(encoded)), root, row["path"], row
        )


def detached_input_digests(pins) -> tuple[str, ...]:
    _validate_pins(pins)
    return tuple(
        sorted(
            {
                r["sha256"]
                for src in pins["sources"].values()
                if src["kind"] == "file"
                for r in src["files"]
            }
            - pins["inline"].keys()
        )
    )


def require_portable_submission(pins, *, cache_preloaded=False) -> None:
    if detached_input_digests(pins) and not cache_preloaded:
        raise ValidationError(
            "This sealed RunPlan has detached local or URL inputs. Export an experiment pack, preload its blobs into the target BENCHFLOW_REPLAY_CACHE and use the preloaded-cache submission path"
        )


def _unique_files(pins, seen):
    for source in pins["sources"].values():
        for row in source["files"]:
            digest, size = row["sha256"], row["size"]
            if digest in seen:
                if seen[digest] != size:
                    raise ValidationError(
                        "Conflicting sizes for the same sealed file digest"
                    )
                continue
            yield source, row
            seen[digest] = size


def export_inputs(
    pins, directory: Path, *, cache_dir: Path | None = None, seen: dict | None = None
) -> None:
    _validate_pins(pins)
    root = store.cache_root(cache_dir)
    _restore_inline(pins, root)
    for source, row in _unique_files(pins, {} if seen is None else seen):
        with store.obtain_blob(source, row, root).open("rb") as file:
            store.store_stream(file, directory, row["path"], row)


def verify_input_pack(pins, directory: Path, *, seen: dict | None = None) -> None:
    _validate_pins(pins)
    for _, row in _unique_files(pins, {} if seen is None else seen):
        store.verified_blob(directory, row)


def install_inputs(pins, directory: Path, *, cache_dir: Path | None = None) -> None:
    verify_input_pack(pins, directory)
    destination = store.cache_root(cache_dir)
    for source in pins["sources"].values():
        for row in source["files"]:
            with store.verified_blob(directory, row).open("rb") as file:
                store.store_stream(file, destination, row["path"], row)


def worker_inputs(plan, *, include_model=False, cache_dir=None):
    pins = plan.replay.inputs
    validate_inputs(plan, pins)
    cache = store.cache_root(cache_dir)
    _restore_inline(pins, cache)
    roles = {"model"} if include_model else set(pins["sources"]) - {"model"}
    return {
        role: store.materialize(pins["sources"][role], cache=cache) for role in roles
    }


def materialize_model(plan, mount: Path) -> Path:
    from ..contracts.models import model_storage_relative_path

    pins = plan.replay.inputs
    validate_inputs(plan, pins)
    if "model" not in pins["sources"]:
        raise ValidationError(
            "This sealed RunPlan did not request or identify serving weights"
        )
    storage = plan.deployment.model_storage
    path = Path(model_storage_relative_path(storage, plan.model))
    target = mount / path
    if target.exists() or target.is_symlink():
        # A previously published snapshot is immutable. It can be verified on a
        # read-only claim without writing a lock or materializing benchmark inputs.
        store._directory(mount, path.parts[:-1], create=False)
        store.verify_snapshot(pins["sources"]["model"], target)
        return target
    cache = store.cache_root()
    _restore_inline(pins, cache)
    parent = store._directory(mount, path.parts[:-1], create=True)
    previous_storage = replace(
        storage, model_subpath=pins.get("model_cache_subpath", "")
    )
    previous = mount / model_storage_relative_path(previous_storage, plan.model)
    return store.materialize(
        pins["sources"]["model"],
        cache=cache,
        target=parent / path.name,
        existing_model=(mount, previous),
    )
