import json
from pathlib import Path

import pytest

from benchflow.bundle import import_results, load_bundle
from benchflow.contracts import ValidationError


def test_import_wraps_raw_directory_and_preserves_every_load(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for rate in (2, 8):
        (raw / f"benchmark_output_rate_{rate}.json").write_text('{"benchmarks": []}')
    (raw / "benchmark.log").write_text("completed")
    dest = tmp_path / "bundle"
    dest.mkdir()
    assert import_results(raw, dest, tool="guidellm", tp=2) == dest
    manifest = load_bundle(dest)
    assert (
        manifest.tool == "guidellm" and manifest.tp == 2 and manifest.gpu_count is None
    )
    assert manifest.evidence == {"benchmark": "benchmark"}
    for original in raw.iterdir():
        assert (
            dest / "benchmark" / original.name
        ).read_bytes() == original.read_bytes()


def test_import_accepts_custom_json_filename_and_rejects_reuse(tmp_path: Path):
    source = tmp_path / "my-run.json"
    source.write_text('{"benchmarks": []}')
    dest = tmp_path / "bundle"
    import_results(source, dest, tool="guidellm")
    assert (
        dest / "benchmark" / "benchmark_output.json"
    ).read_bytes() == source.read_bytes()
    with pytest.raises(ValidationError, match="new or empty"):
        import_results(source, dest, tool="guidellm")


def test_malformed_input_and_nested_destination_leave_raw_output_untouched(
    tmp_path: Path,
):
    source = tmp_path / "raw"
    source.mkdir()
    raw = source / "benchmarks.json"
    raw.write_text('{"unrelated": 1}')
    with pytest.raises(ValidationError, match="outside"):
        import_results(source, source / "bundle", tool="guidellm")
    output = tmp_path / "bundle"
    with pytest.raises(ValidationError, match="benchmarks array"):
        import_results(source, output, tool="guidellm")
    assert not output.exists()
    assert list(source.iterdir()) == [raw]


@pytest.mark.parametrize(
    "evidence", ["../private", "/tmp", ".", "publish.json", "absent", "link"]
)
def test_manifest_rejects_invalid_or_missing_evidence(tmp_path: Path, evidence: str):
    root = tmp_path / "bundle"
    root.mkdir()
    (root / "link").symlink_to(tmp_path)
    (root / "bundle.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "producer": "external",
                "tool": "guidellm",
                "evidence": {"benchmark": evidence},
            }
        )
    )
    with pytest.raises(ValidationError, match="evidence"):
        load_bundle(root)


def test_manifest_version_is_checked_before_interpreting_layout(tmp_path: Path):
    (tmp_path / "bundle.json").write_text('{"schema_version": 2}')
    with pytest.raises(ValidationError, match="schema_version"):
        load_bundle(tmp_path)


def test_manifest_cannot_point_outside_the_bundle(tmp_path: Path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    external = tmp_path / "external.json"
    external.write_text(
        '{"schema_version": 1, "producer": "x", "tool": "y", "evidence": {}}'
    )
    (bundle / "bundle.json").symlink_to(external)
    with pytest.raises(ValidationError, match="Invalid file"):
        load_bundle(bundle)


def test_malformed_legacy_plan_reports_the_section(tmp_path: Path):
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata" / "run-plan.json").write_text('{"deployment": []}')
    with pytest.raises(ValidationError, match="deployment"):
        load_bundle(tmp_path)


def test_legacy_bundle_preserves_tracking_metadata_and_unknown_topology(tmp_path: Path):
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata" / "run-plan.json").write_text(
        json.dumps(
            {
                "benchmark": {"tool": "agentx"},
                "model": {"name": "my-model"},
                "mlflow": {"tags": {"vllm_version": "test-version"}},
                "profiles": {"benchmark": "trace"},
            }
        )
    )
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            {
                "platform": "rhoai",
                "mode": "native",
                "tp": "2",
                "replicas": "unknown",
            }
        )
    )
    manifest = load_bundle(tmp_path)
    assert manifest.model == "my-model"
    assert manifest.tp == 2 and manifest.replicas is None
    assert manifest.tags == {
        "benchmark_profile": "trace",
        "deployment_type": "rhoai-native",
        "vllm_version": "test-version",
    }
    assert not (tmp_path / "bundle.json").exists()
