from dataclasses import replace
from pathlib import Path

import pytest

from benchflow.benchmarks.registry import TOOLS, sealed_workload
from benchflow.config.inputs import resolve_inputs
from benchflow.contracts import ValidationError
from benchflow.contracts.replay import InputRequest
from benchflow.replay.inputs import lock_inputs, validate_inputs
from benchflow.replay.native_inputs import native_inputs


def test_registered_workload_selects_and_binds_an_independent_input(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    (plan,) = resolve_inputs(
        Path(__file__).resolve().parents[1]
        / "experiments/smoke/qwen3-06b-vllm-smoke.yaml"
    )
    plan.stages = replace(plan.stages, deploy=False, download=False)
    plan.benchmark = replace(plan.benchmark, tool="example")
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("test data")

    def select(profile, model):
        assert profile is plan.benchmark and model == plan.model.resolved_name()
        return {"prompts": InputRequest("file", str(prompts))}, 21

    def bind(profile, *, paths, sources, seed, cache):
        assert profile is not plan.benchmark
        local = paths["prompts"] / sources["prompts"]["files"][0]["path"]
        profile.env["PROMPT_CONTENT"] = local.read_text()
        profile.env["SEED"] = str(seed)

    monkeypatch.setitem(
        TOOLS,
        "example",
        replace(TOOLS["guidellm"], workload=SimpleNamespace(select=select, bind=bind)),
    )
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(tmp_path / "assets"))
    pins = lock_inputs(plan)
    assert pins["workload"]["seed"] == 21
    validate_inputs(plan, pins)
    prompts.unlink()
    with native_inputs(replace(plan, replay=SimpleNamespace(inputs=pins))) as loaded:
        assert loaded.benchmark.env["PROMPT_CONTENT"] == "test data"
        assert loaded.benchmark.env["SEED"] == "21"
    assert "PROMPT_CONTENT" not in plan.benchmark.env


def test_registry_declares_runtime_and_import_only_workloads():
    assert sealed_workload("aiperf") is sealed_workload("agentx")
    assert all(
        tool.workload is not None for tool in TOOLS.values() if tool.runner is not None
    )
    with pytest.raises(ValidationError, match="No sealed workload adapter"):
        sealed_workload("forge")
