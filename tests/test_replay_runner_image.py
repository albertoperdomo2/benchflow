"""Verify exact runner manifests on heterogeneous hosts without a registry."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from benchflow.commands.inputs import single_plan
from benchflow.contracts import ValidationError
from benchflow.loaders import load_run_plan_data
from benchflow.replay import images, locking, oci, runner_image


def _blob(obj):
    raw = json.dumps(obj, indent=1).encode()
    return raw, {
        "size": len(raw),
        "digest": "sha256:" + hashlib.sha256(raw).hexdigest(),
    }


def _registry(monkeypatch, platforms, *, docker=False):
    repo = "registry.test/tools/runner"
    blobs, configs, entries = {}, {}, []
    image = (
        "application/vnd.docker.distribution.manifest.v2+json"
        if docker
        else "application/vnd.oci.image.manifest.v1+json"
    )
    for platform in platforms:
        os_name, arch, *variant = platform.split("/")
        config, desc = _blob(
            {
                "os": os_name,
                "architecture": arch,
                "rootfs": {"type": "layers", "diff_ids": []},
            }
        )
        desc["mediaType"] = (
            "application/vnd.docker.container.image.v1+json"
            if docker
            else "application/vnd.oci.image.config.v1+json"
        )
        manifest, entry = _blob(
            {"schemaVersion": 2, "mediaType": image, "config": desc, "layers": []}
        )
        blobs[entry["digest"]] = manifest
        configs[entry["digest"]] = config
        entries.append(
            {
                **entry,
                "mediaType": image,
                "platform": {
                    "os": os_name,
                    "architecture": arch,
                    **({"variant": variant[0]} if variant else {}),
                },
            }
        )
    media = (
        "application/vnd.docker.distribution.manifest.list.v2+json"
        if docker
        else "application/vnd.oci.image.index.v1+json"
    )
    index, descriptor = _blob(
        {"schemaVersion": 2, "mediaType": media, "manifests": entries}
    )
    blobs[descriptor["digest"]] = index
    tag = repo + ":stable"

    def inspect(*args):
        assert args[:2] == ("inspect", "--raw")
        requested = args[-1].removeprefix("docker://")
        digest = descriptor["digest"] if requested == tag else requested.split("@")[1]
        return (configs if "--config" in args else blobs)[digest]

    monkeypatch.setattr(images, "skopeo", inspect)
    return repo, tag, descriptor["digest"], entries, blobs, configs


@pytest.mark.parametrize("docker", [False, True])
def test_digest_index_archives_and_reloads_one_linux_child(monkeypatch, docker):
    repo, tag, index, entries, _, _ = _registry(
        monkeypatch,
        ["linux/arm64/v8", "windows/amd64", "linux/amd64", "unknown/unknown"],
        docker=docker,
    )
    plan = single_plan(Path("experiments/smoke/qwen3-06b-vllm-smoke.yaml"))
    plan = replace(
        plan, stages=replace(plan.stages, deploy=False, benchmark=False, download=False)
    )
    expected = entries[2]["digest"]
    for ref in (tag, repo + "@" + index):
        (sealed,) = locking.seal_plans([plan], benchflow_image=ref)
        assert sealed.replay.runner_platform == "linux/amd64"
        assert (
            sealed.replay.images[ref]
            == sealed.replay.runner_image
            == ref.split("@")[0] + "@" + expected
        )
        assert runner_image.verify_runner_selection(sealed.replay) == index
        assert (
            json.loads(sealed.replay.runner_index)["manifests"][2]["digest"] == expected
        )
    monkeypatch.setattr(
        images,
        "skopeo",
        lambda *_: pytest.fail("archived RunPlan consulted a registry"),
    )
    assert load_run_plan_data(sealed.to_dict()).replay == sealed.replay
    with pytest.raises(ValidationError, match="recorded index"):
        locking.validate_locked_plan(
            replace(
                sealed, replay=replace(sealed.replay, runner_platform="linux/arm64")
            )
        )
    with pytest.raises(ValidationError, match="does not match"):
        wrong = repo + "@sha256:" + "2" * 64
        locking.validate_locked_plan(
            replace(
                sealed,
                replay=replace(
                    sealed.replay, images={wrong: sealed.replay.runner_image}
                ),
            )
        )


def test_custom_linux_image_manifest_and_content_checks(monkeypatch):
    repo, tag, index, entries, blobs, configs = _registry(
        monkeypatch, ["linux/arm64/v8"]
    )
    child = entries[0]["digest"]
    pinned, platform, proof = runner_image.pin_runner_image(tag)
    assert pinned.endswith("@" + child) and platform == "linux/arm64/v8" and proof
    direct = repo + "@" + child
    assert runner_image.pin_runner_image(direct) == (direct, "linux/arm64", "")
    configs[child] += b" "
    with pytest.raises(ValidationError, match="OCI descriptor"):
        runner_image.pin_runner_image(direct)
    blobs[child] += b" "
    with pytest.raises(ValidationError, match="OCI descriptor"):
        runner_image.pin_runner_image(tag)
    blobs[index] += b" "
    with pytest.raises(ValidationError, match="requested digest"):
        runner_image.pin_runner_image(repo + "@" + index)


def test_rejects_nonlinux_and_ambiguous_alternatives(monkeypatch):
    repo, tag, _, entries, _, _ = _registry(
        monkeypatch, ["windows/amd64", "linux/arm64", "linux/s390x"]
    )
    with pytest.raises(ValidationError, match="unambiguous Linux"):
        runner_image.pin_runner_image(tag)
    with pytest.raises(ValidationError, match="requires a Linux"):
        runner_image.pin_runner_image(repo + "@" + entries[0]["digest"])


def test_packed_configuration_checks_actual_platform(replay_origins):
    _, layout, digest = replay_origins
    ref = "registry.test/tools/runner@" + digest
    oci.verify_layout(ref, layout, runner_platform="linux/amd64")
    with pytest.raises(ValidationError, match="packed runner configuration"):
        oci.verify_layout(ref, layout, runner_platform="linux/arm64")


@pytest.mark.skipif(not shutil.which("skopeo"), reason="skopeo is optional")
def test_skopeo_returns_verifiable_manifest_and_config_bytes_from_oci_layout(
    replay_origins, monkeypatch
):
    _, layout, digest = replay_origins
    ref = "registry.test/tools/runner@" + digest

    def local_inspect(*args):
        return subprocess.check_output(["skopeo", *args[:-1], f"oci:{layout}:replay"])

    monkeypatch.setattr(images, "skopeo", local_inspect)
    assert runner_image.pin_runner_image(ref) == (ref, "linux/amd64", "")
