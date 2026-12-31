"""Select and bind offline inputs for AIPerf and AgentX scenarios."""

import re
from pathlib import Path

from ...contracts import ValidationError
from ...contracts.replay import InputRequest
from . import seed_value


_WEKA_REPOS = {
    "semianalysis_cc_traces_weka_with_subagents": "semianalysisai/cc-traces-weka-061526",
    "semianalysis_cc_traces_weka_with_subagents_060826": "semianalysisai/cc-traces-weka-with-subagents-060826",
    "semianalysis_cc_traces_weka_062126": "semianalysisai/cc-traces-weka-062126",
}


def select(profile, model):
    inputs = {}
    spec = getattr(profile, profile.tool)
    if any(
        (
            key.endswith(("_file", "_path", "_url", "_directory"))
            and key not in {"input_file", "endpoint_path"}
        )
        or key in {"prompt_corpus_file", "tokenizer_kwargs"}
        for key in spec.args
    ):
        raise ValidationError(
            "AIPerf workload references an auxiliary source. Materialize it as the sealed input_file before submission"
        )
    args = spec.args
    keys = [
        name for name in ("hf_tokenizer_revision", "tokenizer_revision") if name in args
    ]
    inputs["tokenizer"] = InputRequest(
        "tokenizer",
        args.get("tokenizer") or model,
        str(args.get(keys[0], "")) if keys else "",
    )
    public = args.get("public_dataset")
    if (
        sum(bool(value) for value in (spec.dataset_url, public, args.get("input_file")))
        > 1
    ):
        raise ValidationError("Select exactly one AIPerf dataset source to seal")
    if public:
        repo = (
            args.get("hf_weka_dataset")
            if public == "weka_hf"
            else _WEKA_REPOS.get(public)
        )
        if not repo:
            raise ValidationError(
                "Unsupported AIPerf public dataset. Select weka_hf with hf_weka_dataset, or provide an input file"
            )
        if args.get("hf_weka_dataset") and args["hf_weka_dataset"] != repo:
            raise ValidationError("AIPerf dataset preset and repository disagree")
        inputs["data"] = InputRequest("weka", repo)
    elif value := (spec.dataset_url or args.get("input_file")):
        if not isinstance(value, str):
            raise ValidationError("AIPerf sealing requires one dataset file")
        inputs["data"] = InputRequest("file", value, cap=spec.dataset_cap)
    elif args.get("scenario"):
        raise ValidationError(
            "Set the public_dataset or input_file used by this AIPerf scenario before sealing"
        )
    return inputs, seed_value(args.get("random_seed", 42))


def _offline_weka(source, snapshot: Path, cache: Path):
    # The native scenario validates the original preset and repo name before it
    # loads train via datasets.load_dataset(). Build its offline Arrow split
    # using the verified Parquet files. Give it only this one revision.
    from datasets.data_files import DataFilesDict
    from datasets.naming import camelcase_to_snakecase
    from datasets.packaged_modules.parquet.parquet import Parquet

    repo = source["repo"]
    org, name = repo.split("/")
    name = camelcase_to_snakecase(name)
    paths = sorted(
        str(snapshot / row["path"])
        for row in source["files"]
        if re.fullmatch(r"(?:data/)?train(?:[-.][^/]*)?\.parquet", row["path"])
    )
    if not paths:
        raise ValidationError("The pinned WEKA dataset has no train Parquet shards")
    builder = Parquet(
        dataset_name=name,
        repo_id=repo,
        config_name="default",
        data_files=DataFilesDict.from_patterns({"train": paths}),
        cache_dir=str(cache / "build"),
    )
    out = (
        cache
        / f"{org}___{name}"
        / "default"
        / str(builder.config.version)
        / source["revision"]
    )
    builder.download_and_prepare(output_dir=str(out))


def _cached_tokenizer(path: Path, cache: Path) -> str:
    """Offer the sealed tokenizer under a repository name in the worker's hub cache.

    Offline, AIPerf looks a tokenizer up in that cache and rejects a directory.
    """
    owner, name = "benchflow", "sealed-tokenizer"
    repository = cache / "hub" / f"models--{owner}--{name}"
    commit = "0" * 40
    (repository / "refs").mkdir(parents=True)
    (repository / "refs" / "main").write_text(commit, encoding="utf-8")
    (repository / "snapshots").mkdir()
    (repository / "snapshots" / commit).symlink_to(path, target_is_directory=True)
    return f"{owner}/{name}"


def bind(profile, *, paths, sources, seed, cache):
    native = getattr(profile, profile.tool)
    native.args.update(
        tokenizer=_cached_tokenizer(paths["tokenizer"], cache), random_seed=seed
    )
    native.args.pop("hf_tokenizer_revision", None)
    native.args.pop("tokenizer_revision", None)
    if "data" in paths:
        if native.args.get("public_dataset"):
            _offline_weka(sources["data"], paths["data"], cache / "datasets")
        else:
            payload = paths["data"] / sources["data"]["files"][0]["path"]
            if native.dataset_url:
                from ...benchmark.aiperf import _dataset_filename

                # Some HTTP downloads have no extension. The profile's
                # dataset_name selects the file format for the native loader.
                suffix = "".join(
                    Path(
                        _dataset_filename(native.dataset_url, native.dataset_name)
                    ).suffixes[-2:]
                )
                if suffix and suffix != "".join(payload.suffixes[-2:]):
                    if not re.fullmatch(r"(?:\.[a-zA-Z0-9]{1,10}){1,2}", suffix):
                        raise ValidationError(
                            "Unsupported sealed AIPerf dataset filename extension"
                        )
                    alias = cache / ("selected-data" + suffix)
                    alias.symlink_to(payload)
                    payload = alias
            native.args["input_file"] = str(payload)
            native.dataset_url = ""
            native.dataset_cap = None
