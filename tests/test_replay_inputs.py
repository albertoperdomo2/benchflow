"""Sealing and worker consumption use local files and a disposable Hub double."""

import concurrent.futures
import hashlib
import io
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from huggingface_hub import snapshot_download

from benchflow.benchmark import run_benchmark
from benchflow.benchmarks import runners
from benchflow.contracts import ValidationError
from benchflow.loaders import ProfileCatalog, load_experiment
from benchflow.matrix import resolve_experiment_matrix
from benchflow.model import download_model
from benchflow.replay import input_store
from benchflow.replay.inputs import (
    bind_model_storage,
    detached_input_digests,
    export_inputs,
    install_inputs,
    lock_inputs,
    require_portable_submission,
    validate_inputs,
    verify_input_pack,
    worker_inputs,
)
from benchflow.replay.native_inputs import native_inputs


@pytest.fixture
def plan():
    root = Path(__file__).resolve().parents[1]
    (result,) = resolve_experiment_matrix(
        load_experiment(root / "experiments/smoke/qwen3-06b-llm-d-smoke.yaml"),
        ProfileCatalog.load(root / "profiles"),
    )
    result.model.name = "org/model"
    return result


@pytest.fixture
def hub(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []
    data = {
        "config.json": b"{}",
        "tokenizer.json": b'{"vocab":"native"}',
        "tokenizer_config.json": b"{}",
        "weights.safetensors": b"weights",
    }
    upstream = {("org/model", "a" * 40): data}
    heads = {"org/model": "a" * 40}

    def info(self, *, repo_id, repo_type, revision, files_metadata, token):
        commit = heads[repo_id] if revision == "main" else revision
        entries = []
        for name, value in upstream[(repo_id, commit)].items():
            lfs = (
                {"sha256": hashlib.sha256(value).hexdigest()}
                if name.endswith((".safetensors", ".parquet"))
                else None
            )
            entries.append(
                SimpleNamespace(
                    rfilename=name,
                    size=len(value),
                    lfs=lfs,
                    blob_id=hashlib.sha1(
                        f"blob {len(value)}\0".encode() + value, usedforsecurity=False
                    ).hexdigest(),
                )
            )
        calls.append(("info", repo_id, commit))
        return SimpleNamespace(sha=commit, siblings=entries)

    def download(*, repo_id, repo_type, revision, filename, local_dir, token):
        calls.append(("bytes", repo_id, revision, filename))
        path = tmp_path / "hub-cache" / revision / repo_id / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(upstream[(repo_id, revision)][filename])
        return str(path)

    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", info)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(tmp_path / "author"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return upstream, heads, calls


def seal(plan):
    pins = lock_inputs(plan)
    bound = bind_model_storage(plan, pins)
    validate_inputs(bound, pins)
    return replace(bound, replay=SimpleNamespace(inputs=pins))


def test_model_worker_and_pack_check_bytes_and_old_revision(
    hub, plan, tmp_path, monkeypatch
):
    upstream, heads, calls = hub
    plan.stages.download = False
    sealed = seal(plan)
    pins = sealed.replay.inputs
    assert pins["sources"]["tokenizer"]["revision"] == "a" * 40
    assert not any(c[0] == "bytes" and c[-1] == "weights.safetensors" for c in calls)
    upstream[("org/model", "b" * 40)] = {
        **upstream[("org/model", "a" * 40)],
        "weights.safetensors": b"changed",
    }
    heads["org/model"] = "b" * 40
    second = seal(plan)
    assert (
        sealed.deployment.model_storage.model_subpath
        != second.deployment.model_storage.model_subpath
    )
    export_inputs(pins, tmp_path / "pack")
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(tmp_path / "worker"))
    monkeypatch.setattr(
        input_store, "_hf_file", lambda *_: pytest.fail("worker contacted Hub")
    )
    install_inputs(pins, tmp_path / "pack")

    def run(_):
        return download_model(sealed, models_storage_path=tmp_path / "mounted")

    with concurrent.futures.ThreadPoolExecutor(4) as threads:
        a, b, c, d = list(threads.map(run, range(4)))
    assert a == b == c == d
    assert (a / "weights.safetensors").read_bytes() == b"weights"
    (a / "weights.safetensors").chmod(0o600)
    (a / "weights.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValidationError, match="SHA-256"):
        run(None)
    weight_hash = hashlib.sha256(b"weights").hexdigest()
    (tmp_path / "pack/blobs/sha256" / weight_hash).chmod(0o600)
    (tmp_path / "pack/blobs/sha256" / weight_hash).write_bytes(b"changed")
    with pytest.raises(ValidationError, match="SHA-256"):
        verify_input_pack(pins, tmp_path / "pack")


@pytest.mark.parametrize("tool", ["guidellm", "aiperf", "agentx", "inference-perf"])
def test_workers_receive_a_verified_tokenizer_and_the_original_model_id(
    tool, hub, plan, tmp_path, monkeypatch
):
    plan.stages.deploy = plan.stages.download = False
    plan.benchmark.tool = tool
    if tool == "inference-perf":
        plan.benchmark.inference_perf.config = {
            "data": {"type": "shared_prefix", "shared_prefix": {"seed": 9}},
            "load": {"base_seed": 17},
        }
    sealed = seal(plan)
    assert "model" not in sealed.replay.inputs["sources"]
    result = {}

    class Native:
        def run(self, prepared, *args):
            result["model"] = prepared.model.name
            spec = prepared.benchmark
            if tool == "guidellm":
                native = spec.guidellm.args
                result["seed"] = native["seed"]["value"]
                path = native["tokenizer"]["model"]
            elif tool == "inference-perf":
                native = spec.inference_perf.config
                result["seed"] = native["load"]["base_seed"]
                assert native["data"]["shared_prefix"]["seed"] == 9
                path = native["tokenizer"]["pretrained_model_name_or_path"]
            else:
                native = getattr(spec, tool).args
                result["seed"] = native["random_seed"]
                # AIPerf looks the name up in the offline hub cache.
                path = snapshot_download(
                    native["tokenizer"],
                    cache_dir=spec.env["HF_HUB_CACHE"],
                    local_files_only=True,
                )
            assert spec.env["HF_HUB_OFFLINE"] == "1"
            result["tokenizer"] = (Path(path) / "tokenizer.json").read_bytes()

    monkeypatch.setattr(runners, "benchmark_runner", lambda _tool: Native())
    run_benchmark(plan=sealed, target="http://127.0.0.1:99", output_dir=tmp_path)
    assert result == {
        "model": "org/model",
        "seed": 17 if tool == "inference-perf" else 42,
        "tokenizer": b'{"vocab":"native"}',
    }
    assert plan.benchmark.env == sealed.benchmark.env


def test_local_source_inline_survives_lost_original_and_detects_tampering(
    plan, hub, tmp_path, monkeypatch
):
    plan.stages.deploy = plan.stages.download = False
    plan.benchmark.tool = "aiperf"
    file = tmp_path / "secret-path.jsonl"
    file.write_bytes(b'\n{"seq":1}\n{"seq":2}\n')
    plan.benchmark.aiperf.dataset_url = str(file)
    plan.benchmark.aiperf.dataset_cap = 1
    sealed = seal(plan)
    pins = sealed.replay.inputs
    assert str(file) not in json.dumps(pins)
    assert not detached_input_digests(pins)
    file.unlink()
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(tmp_path / "new-worker"))
    with native_inputs(sealed) as native:
        assert native.benchmark.aiperf.dataset_url == ""
        assert (
            Path(native.benchmark.aiperf.args["input_file"]).read_bytes()
            == b'{"seq":1}\n'
        )
    (key,) = pins["inline"]
    pins["inline"][key] = pins["inline"][key][::-1]
    with pytest.raises(ValidationError, match="embedded"):
        validate_inputs(sealed, pins)


def test_detached_dataset_requires_pack_and_checks_immediate_cache_corruption(
    plan, hub, tmp_path, monkeypatch
):
    plan.stages.deploy = plan.stages.download = False
    path = tmp_path / "data.jsonl"
    path.write_bytes(b"x" * 40000)
    plan.benchmark.guidellm.args["data"] = {"kind": "json_file", "path": str(path)}
    sealed = seal(plan)
    pins = sealed.replay.inputs
    with pytest.raises(ValidationError, match="preload"):
        require_portable_submission(pins)
    require_portable_submission(pins, cache_preloaded=True)
    export_inputs(pins, tmp_path / "pack")
    path.unlink()
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(tmp_path / "new-worker"))
    with pytest.raises(ValidationError, match="Missing sealed blob"):
        worker_inputs(sealed)
    install_inputs(pins, tmp_path / "pack")
    with native_inputs(sealed) as native:
        assert (
            Path(native.benchmark.guidellm.args["data"]["path"]).read_bytes()
            == b"x" * 40000
        )
    (digest,) = detached_input_digests(pins)
    (tmp_path / "new-worker/blobs/sha256" / digest).chmod(0o600)
    (tmp_path / "new-worker/blobs/sha256" / digest).write_bytes(b"y" * 40000)
    with pytest.raises(ValidationError, match="SHA-256"):
        export_inputs(pins, tmp_path / "bad")


def test_actual_native_dataset_lookup_uses_only_the_pinned_train_split(
    plan, hub, tmp_path
):
    upstream, heads, _ = hub
    data = io.BytesIO()
    pq.write_table(pa.table({"id": ["known", "rows"]}), data)
    repo = "semianalysisai/cc-traces-weka-062126"
    heads[repo] = "d" * 40
    upstream[(repo, "d" * 40)] = {"data/train-00000-of-00001.parquet": data.getvalue()}
    plan.stages.deploy = plan.stages.download = False
    plan.benchmark.tool = "aiperf"
    plan.benchmark.aiperf.args = {
        "scenario": "inferencex-agentx-mvp",
        "public_dataset": "weka_hf",
        "hf_weka_dataset": repo,
    }
    sealed = seal(plan)
    with native_inputs(sealed) as native:
        assert native.benchmark.aiperf.args["hf_weka_dataset"] == repo
        env = {
            **os.environ,
            **native.benchmark.env,
            "HF_HOME": str(tmp_path / "isolated-hf-home"),
        }
        check = subprocess.run(
            [
                sys.executable,
                "-c",
                "from datasets import load_dataset; import sys; assert list(load_dataset(sys.argv[1],split='train')['id']) == ['known','rows']",
                repo,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert check.returncode == 0, check.stderr


def test_seal_rejects_opaque_sources_and_model_path_before_retrieval(plan, hub):
    _, _, calls = hub
    plan.benchmark.tool = "aiperf"
    plan.benchmark.aiperf.args = {"public_dataset": "dynamic-loader"}
    with pytest.raises(ValidationError, match="Unsupported AIPerf"):
        lock_inputs(plan)
    assert not calls
    plan.benchmark.aiperf.args = {}
    plan.benchmark.aiperf.dataset_url = "https://invalid/path?secret=credential"
    with pytest.raises(ValidationError, match="without credentials") as exc:
        lock_inputs(plan)
    assert "secret" not in str(exc.value)
    assert not calls


def test_matrix_resolves_a_moving_repo_and_corpus_once_across_roles(
    plan, hub, tmp_path
):
    upstream, heads, calls = hub
    plan.stages.deploy = plan.stages.download = False
    plan.benchmark.tool = "aiperf"
    path = tmp_path / "changing.jsonl"
    path.write_text("before\nsecond\n")
    plan.benchmark.aiperf.dataset_url = str(path)
    plan.benchmark.aiperf.dataset_cap = 1
    origins = {}
    external = lock_inputs(plan, origins=origins)
    upstream[("org/model", "b" * 40)] = {
        **upstream[("org/model", "a" * 40)],
        "weights.safetensors": b"new",
        "tokenizer.json": b"new",
    }
    heads["org/model"] = "b" * 40
    path.write_text("after\nsecond\n")
    plan.benchmark.aiperf.dataset_cap = 2
    plan.stages.deploy = True
    owned = lock_inputs(plan, origins=origins)
    assert [call for call in calls if call[0] == "info"] == [
        ("info", "org/model", "a" * 40)
    ]
    assert owned["sources"]["tokenizer"] == external["sources"]["tokenizer"]
    assert owned["sources"]["model"]["revision"] == "a" * 40
    assert (
        owned["sources"]["data"]["files"][0]["sha256"]
        == hashlib.sha256(b"before\nsecond\n").hexdigest()
    )
    new = lock_inputs(plan, origins={})
    assert new["sources"]["model"]["revision"] == "b" * 40
    assert (
        new["sources"]["data"]["files"][0]["sha256"]
        == hashlib.sha256(b"after\nsecond\n").hexdigest()
    )


def test_standalone_deploy_verifies_pvc_before_using_the_model_when_download_disabled(
    plan, hub, tmp_path, monkeypatch
):
    from benchflow import deployment_lifecycle as life
    from benchflow.toolbox import model

    plan.stages.download = False
    sealed = seal(plan)
    assert sealed.stages.deploy and not sealed.stages.download
    assert sealed.deployment.runtime.env["HF_HUB_OFFLINE"] == "1"
    assert sealed.deployment.runtime.env["TRANSFORMERS_OFFLINE"] == "1"
    reference = tmp_path / "bundle/deployment-ref.json"
    ref = SimpleNamespace(
        phase="Requested",
        release="unit",
        namespace="ns",
        scope="uid",
        plan_digest="digest",
        to_dict=lambda: {},
    )
    monkeypatch.setattr(type(plan), "to_dict", lambda self: {})
    monkeypatch.setattr(life, "_registered", lambda _: False)
    monkeypatch.setattr(life, "_scoped_request", lambda *a: (sealed, ref))
    monkeypatch.setattr(life, "_create_or_get", lambda doc: doc)
    monkeypatch.setattr(life, "_ref", lambda _: ref)
    calls = []

    def materialize(p, *, context, bundle):
        assert bundle == reference.parent
        target = download_model(p, models_storage_path=tmp_path / "pvc")
        assert (target / "weights.safetensors").read_bytes() == b"weights"
        calls.append("weights")

    monkeypatch.setattr(model, "download_cached_model", materialize)

    class Done(Exception):
        pass

    def before_apply(p):
        assert calls == ["weights"]
        raise Done

    monkeypatch.setattr(life, "target_plan", before_apply)
    with pytest.raises(Done):
        life._apply_deployment(sealed, reference=reference, execution_name="")


def test_bytes_published_by_a_different_process_can_be_served_from_same_pvc(tmp_path):
    cache = tmp_path / "cache"
    row = input_store.store_stream(io.BytesIO(b"complete"), cache, "weights.bin")
    source = {"kind": "file", "files": [row]}
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    command = [
        sys.executable,
        "-B",
        "-c",
        "import json,sys; from pathlib import Path; from benchflow.replay.input_store import materialize; materialize(json.loads(sys.argv[1]),cache=Path(sys.argv[2]),target=Path(sys.argv[3]))",
        json.dumps(source),
        str(cache),
        str(tmp_path / "mounted"),
    ]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        results = list(
            pool.map(
                lambda _: subprocess.run(
                    command, env=env, capture_output=True, text=True, timeout=60
                ),
                range(2),
            )
        )
    assert all(r.returncode == 0 for r in results), [r.stderr for r in results]
    assert (tmp_path / "mounted/weights.bin").read_bytes() == b"complete"
    assert (tmp_path / "mounted").stat().st_mode & 0o005 == 0o005
    assert (tmp_path / "mounted/weights.bin").stat().st_mode & 0o004


def test_url_dataset_is_hashed_once_and_never_appears_in_input_pins(
    plan, hub, monkeypatch, tmp_path
):
    import requests

    plan.stages.deploy = plan.stages.download = False
    plan.benchmark.tool = "agentx"
    url = "https://data.invalid/download"
    plan.benchmark.agentx.dataset_name = "captures.jsonl"
    plan.benchmark.agentx.dataset_url = url

    class Reply:
        raw = io.BytesIO(b"actual trace")

        def raise_for_status(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        requests,
        "get",
        lambda location, **kw: Reply() if location == url else pytest.fail(),
    )
    sealed = seal(plan)
    assert "data.invalid" not in json.dumps(sealed.replay.inputs)
    monkeypatch.setattr(
        requests, "get", lambda *a, **kw: pytest.fail("worker used mutable URL")
    )
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(tmp_path / "worker"))
    with native_inputs(sealed) as native:
        assert (
            Path(native.benchmark.agentx.args["input_file"]).read_bytes()
            == b"actual trace"
        )


def test_inference_perf_trace_inputs_keep_order_and_exact_bytes_after_move(
    plan, hub, tmp_path
):
    plan.stages.deploy = plan.stages.download = False
    plan.benchmark.tool = "inference-perf"
    traces = [tmp_path / f"{n}.json" for n in (2, 1)]
    for trace in traces:
        trace.write_text(trace.stem)
    plan.benchmark.inference_perf.config = {
        "data": {
            "type": "otel_trace_replay",
            "otel_trace_replay": {"trace_files": [str(t) for t in traces]},
        }
    }
    sealed = seal(plan)
    for trace in traces:
        trace.unlink()
    with native_inputs(sealed) as native:
        paths = native.benchmark.inference_perf.config["data"]["otel_trace_replay"][
            "trace_files"
        ]
        assert [Path(t).read_text() for t in paths] == ["2", "1"]


def test_unpinned_side_inputs_and_embedded_auth_fail_before_hub_access(hub, plan):
    _, _, calls = hub
    plan.benchmark.guidellm.args.setdefault("tokenizer", {}).setdefault(
        "load_kwargs", {}
    )["tokenizer_file"] = "/mutable/tokenizer.json"
    with pytest.raises(ValidationError, match="independent files"):
        lock_inputs(plan)
    assert not calls
    plan.benchmark.guidellm.args["tokenizer"]["load_kwargs"].pop("tokenizer_file")
    plan.benchmark.env["OPENAI_API_KEY"] = "mock-sensitive-value"
    with pytest.raises(ValidationError, match="credentials") as caught:
        lock_inputs(plan)
    assert "mock-sensitive-value" not in str(caught.value)
    assert not calls


def test_native_tokenizer_cannot_load_external_repository_code(hub, plan):
    upstream, _, _ = hub
    upstream[("org/model", "a" * 40)]["tokenizer_config.json"] = (
        b'{"auto_map":{"AutoTokenizer":"elsewhere/loader--custom.Tokenizer"}}'
    )
    with pytest.raises(ValidationError, match="external repository"):
        lock_inputs(plan)


def test_kimi_node_local_serving_and_draft_require_verified_node_inventories(hub):
    from benchflow.renderers.deployment import render_vllm_manifests

    root = Path(__file__).resolve().parents[1]
    (plan,) = resolve_experiment_matrix(
        load_experiment(root / "experiments/vllm/kimi-k3-tp8-dp4-ep32.yaml"),
        ProfileCatalog.load(root / "profiles"),
    )
    with pytest.raises(ValidationError, match="model_path"):
        lock_inputs(plan)
    assert not hub[2]
    rendered = json.dumps(render_vllm_manifests(plan))
    assert "/mnt/local/kimi-k3/models" in rendered
    assert "--model=/models" in rendered
    assert "Inferact/Kimi-K3-DSpark" in rendered
    from benchflow.replay.inputs import _requirements

    plan.deployment.options["model_path"] = ""
    with pytest.raises(ValidationError, match="draft model"):
        _requirements(plan)


def test_legacy_model_directory_seeds_verified_files_and_fetches_only_mismatches(
    hub, plan, tmp_path, monkeypatch
):
    upstream, _, calls = hub
    sealed = seal(plan)
    assert "model_cache_subpath" not in sealed.replay.inputs
    volume = tmp_path / "pvc"
    prior = volume / "models/org-model"
    prior.mkdir(parents=True)
    for name, value in upstream["org/model", "a" * 40].items():
        (prior / name).write_bytes(value)
    (prior / "weights.safetensors").write_bytes(b"changed")
    (prior / ".operator-note").write_text("preserve")
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(tmp_path / "worker"))
    monkeypatch.setenv("BENCHFLOW_REPLAY_OFFLINE", "1")
    calls.clear()
    with pytest.raises(ValidationError, match="offline replay cache"):
        download_model(sealed, models_storage_path=volume)
    assert calls == []
    assert not list((volume / "models/benchflow-revisions").glob("*-partial-*"))
    monkeypatch.setenv("BENCHFLOW_REPLAY_OFFLINE", "0")
    target = download_model(sealed, models_storage_path=volume)
    assert [c[-1] for c in calls if c[0] == "bytes"] == ["weights.safetensors"]
    assert (target / "weights.safetensors").read_bytes() == b"weights"
    assert (prior / "weights.safetensors").read_bytes() == b"changed" and (
        prior / ".operator-note"
    ).is_file()


def test_sealed_root_source_rejects_an_external_symlink_even_for_matching_bytes(
    hub, plan, tmp_path, monkeypatch
):
    upstream, _, _ = hub
    plan.deployment.model_storage = replace(
        plan.deployment.model_storage, cache_dir="/", model_subpath="."
    )
    sealed = seal(plan)
    volume = tmp_path / "pvc"
    volume.mkdir()
    for name, value in upstream["org/model", "a" * 40].items():
        (volume / name).write_bytes(value)
    (volume / "weights.safetensors").rename(tmp_path / "outside")
    (volume / "weights.safetensors").symlink_to(tmp_path / "outside")
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(tmp_path / "worker"))
    monkeypatch.setenv("BENCHFLOW_REPLAY_OFFLINE", "1")
    with pytest.raises(ValidationError, match="escapes the mounted cache"):
        download_model(sealed, models_storage_path=volume)
    (volume / "weights.safetensors").unlink()
    (volume / "weights.safetensors").write_bytes(b"weights")
    target = download_model(sealed, models_storage_path=volume)
    assert (
        target.parent == volume / "benchflow-revisions"
        and (target / "weights.safetensors").read_bytes() == b"weights"
    )
