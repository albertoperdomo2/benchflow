"""Supply verified local inputs to native clients while retaining the served model ID."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from ..benchmarks.registry import sealed_workload
from .inputs import worker_inputs


@contextmanager
def native_inputs(plan):
    if getattr(plan, "replay", None) is None:
        yield plan
        return
    paths = worker_inputs(plan)
    pins = plan.replay.inputs
    sources = pins["sources"]
    spec = copy.deepcopy(plan.benchmark)
    seed = pins["workload"]["seed"]
    with TemporaryDirectory(prefix="benchflow-sealed-worker-") as directory:
        cache = Path(directory)
        spec.env.update(
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_DATASETS_CACHE=str(cache / "datasets"),
            HF_HUB_CACHE=str(cache / "hub"),
        )
        sealed_workload(spec.tool).bind(
            spec, paths=paths, sources=sources, seed=seed, cache=cache
        )
        yield replace(plan, benchmark=spec)
