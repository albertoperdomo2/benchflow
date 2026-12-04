"""Offline compatibility snapshots of the experiment catalog and its Tekton inputs.

After reviewing an intentional contract change, regenerate the fixture from the
repository root with PYTHONPATH=src python tests/test_experiment_compatibility.py --update.
"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from benchflow.loaders import ProfileCatalog, load_experiment, load_run_plan_data
from benchflow.matrix import resolve_experiment_matrix
from benchflow.models import ValidationError
from benchflow.orchestration.matrix_payloads import RUN_PLANS_ANNOTATION
from benchflow.orchestration.service import (
    render_execution_manifest,
    render_matrix_execution_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
FIXTURE = ROOT / "tests" / "fixtures" / "pipelinerun-compatibility.json"
EXPECTED = json.loads(FIXTURE.read_text())

# These examples were part of the original compatibility audit, but Git
# intentionally ignores *.experimental.yaml. Check their fingerprints when present.
OPTIONAL_EXAMPLES = {
    "experiments/llm-d/offloading/qwen3-32b-storage-offloading.experimental.yaml",
    "experiments/vllm/glm-5-2-fp8.experimental.yaml",
}


def _examples() -> set[str]:
    return {
        path.relative_to(ROOT).as_posix()
        for directory in (EXPERIMENTS, ROOT / "studies/experiments")
        for path in directory.rglob("*.yaml")
        if not path.name.endswith(".experimental.yaml")
    }


def _digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def _snapshot(path: Path, catalog: ProfileCatalog) -> dict[str, str | int]:
    try:
        plans = resolve_experiment_matrix(load_experiment(path), catalog)
    except ValidationError as exc:
        return {"error": str(exc)}

    manifests = []
    payloads = []
    for plan in plans:
        manifest = render_execution_manifest(plan)
        param = next(p for p in manifest["spec"]["params"] if p["name"] == "RUN_PLAN")
        payload = json.loads(param["value"])
        assert load_run_plan_data(payload).to_dict() == payload, path
        # Compare the task input as JSON so whitespace or key order can vary.
        param["value"] = payload
        payloads.append(payload)
        manifests.append(manifest)

    row = {"plans": len(plans), "children_sha256": _digest(manifests)}
    if len(plans) > 1:
        matrix = render_matrix_execution_manifest(plans)
        annotations = matrix["metadata"]["annotations"]
        assert json.loads(annotations[RUN_PLANS_ANNOTATION]) == payloads, path
        annotations[RUN_PLANS_ANNOTATION] = payloads
        row["matrix_sha256"] = _digest(matrix)
    return row


@pytest.fixture(scope="module")
def catalog():
    return {
        "experiments": ProfileCatalog.load(),
        "studies": ProfileCatalog.load(ROOT / "studies/profiles"),
    }


def test_snapshot_covers_catalog():
    assert set(EXPECTED) == _examples() | OPTIONAL_EXAMPLES


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_experiment_renders_and_reloads(name, catalog):
    path = ROOT / name
    if name in OPTIONAL_EXAMPLES and not path.exists():
        pytest.skip("local experimental example")
    assert _snapshot(path, catalog[name.split("/")[0]]) == EXPECTED[name]


if __name__ == "__main__":
    if sys.argv[1:] != ["--update"]:
        raise SystemExit("Pass --update to regenerate the compatibility snapshot")
    profiles = {
        "experiments": ProfileCatalog.load(),
        "studies": ProfileCatalog.load(ROOT / "studies/profiles"),
    }
    snapshot = {}
    for name in sorted(_examples() | OPTIONAL_EXAMPLES):
        path = ROOT / name
        if name in OPTIONAL_EXAMPLES and not path.exists():
            snapshot[name] = EXPECTED[name]
        else:
            snapshot[name] = _snapshot(path, profiles[name.split("/")[0]])
    FIXTURE.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
