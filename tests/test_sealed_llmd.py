"""Use a local Git recipe, packaged Helm chart and the production render path."""

from contextlib import nullcontext
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import tarfile
from types import SimpleNamespace

import pytest
import yaml

from benchflow.config.inputs import resolve_inputs
from benchflow.contracts import ValidationError
from benchflow.deploy import llmd
from benchflow.replay import llmd as sealed
from benchflow.replay.git import export_git
from benchflow.replay.images import image_fields
from benchflow.platforms import platform_for

ROOT = Path(__file__).resolve().parents[1]
MODEL = "registry.invalid/recipe-model:next"
ROUTER = "registry.invalid/recipe-router:latest"
INIT = "registry.invalid/init:from-chart"
PROXY = "registry.invalid/overlay-proxy:rolling"
OCI = "oci://example.invalid/charts/router"


def archive(path):
    templates = {
        "Chart.yaml": "apiVersion: v2\nname: router\nversion: 0.9.9\n",
        "values.yaml": yaml.safe_dump(
            {
                "router": {
                    "epp": {
                        "image": {
                            "registry": "registry.invalid",
                            "repository": "recipe-router",
                            "tag": "latest",
                        }
                    }
                }
            }
        ),
        "templates/router.yaml": yaml.safe_dump(
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {"name": "{{ .Release.Name }}"},
                "spec": {
                    "template": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "router",
                                    "image": "{{ .Values.router.epp.image.registry }}/{{ .Values.router.epp.image.repository }}:{{ .Values.router.epp.image.tag }}",
                                }
                            ],
                            "initContainers": [{"name": "init", "image": INIT}],
                        }
                    }
                },
            }
        ),
    }
    with tarfile.open(path, "w:gz") as chart:
        for name, content in templates.items():
            entry = tarfile.TarInfo("router/" + name)
            data = content.encode()
            entry.size = len(data)
            chart.addfile(entry, BytesIO(data))


def recipe(tmp_path):
    (plan,) = resolve_inputs(ROOT / "experiments/smoke/qwen3-06b-llm-d-smoke.yaml")
    repo = tmp_path / "recipe"
    plan = replace(
        plan,
        deployment=replace(
            plan.deployment,
            repo_url=repo.as_uri(),
            gateway="standalone",
            scheduler_image="",
            runtime=replace(plan.deployment.runtime, image=""),
        ),
    )
    guide = repo / "guides"
    router = guide / "recipes/router"
    (router / "features").mkdir(parents=True)
    (router / "features/monitoring.values.yaml").write_text("{}\n")
    (router / "base.values.yaml").write_text("{}\n")
    (guide / "env.sh").write_text(
        f"export ROUTER_STANDALONE_CHART={OCI}\nexport ROUTER_CHART_VERSION=v0.9.9\n"
    )
    values = llmd._llmd_recipe_scheduler_values_path(repo, plan)
    values.parent.mkdir(parents=True)
    values.write_text("{}\n")
    overlay = llmd._llmd_recipe_modelserver_overlay_dir(repo, plan)
    overlay.mkdir(parents=True)

    def write(name, data):
        (overlay / name).write_text(yaml.safe_dump(data))

    write(
        "kustomization.yaml",
        {
            "apiVersion": "kustomize.config.k8s.io/v1beta1",
            "kind": "Kustomization",
            "resources": ["patch-vllm.yaml"],
        },
    )
    write(
        "patch-vllm.yaml",
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "model"},
            "spec": {
                "selector": {"matchLabels": {"app": "model"}},
                "template": {
                    "metadata": {"labels": {"app": "model"}},
                    "spec": {
                        "containers": [
                            {"name": "modelserver", "image": MODEL},
                            {"name": "proxy", "image": PROXY},
                        ]
                    },
                },
            },
        },
    )

    def git(*args):
        return subprocess.run(
            [
                "git",
                "-c",
                "user.name=Local fixture",
                "-c",
                "user.email=local@example.invalid",
                "-c",
                "commit.gpgsign=false",
                *args,
            ],
            cwd=repo,
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "fixture")
    commit = git("rev-parse", "HEAD")
    return replace(plan, deployment=replace(plan.deployment, repo_ref=commit)), {
        "url": repo.as_uri(),
        "commit": commit,
    }


@pytest.mark.skipif(
    not all(shutil.which(x) for x in ("helm", "kustomize", "git")),
    reason="requires local Helm, Kustomize and Git",
)
@pytest.mark.parametrize(
    "scheduler",
    [
        "",
        "registry.invalid:5000/team/custom-epp:dev",
        "registry.invalid/team/epp@sha256:" + "e" * 64,
    ],
)
def test_chart_and_inherited_images_replay_from_offline_pack(
    tmp_path, monkeypatch, scheduler
):
    plan, git = recipe(tmp_path)
    plan = replace(plan, deployment=replace(plan.deployment, scheduler_image=scheduler))
    chart = tmp_path / "router.tgz"
    archive(chart)
    pulls = []

    def pull(command, **_):
        assert command[:5] == ["helm", "pull", OCI, "--version", "v0.9.9"]
        pulls.append(command)
        shutil.copyfile(chart, Path(command[-1]) / "router-0.9.9.tgz")

    monkeypatch.setattr(sealed, "run_command", pull)
    monkeypatch.setattr(
        "benchflow.kube.target_plan",
        lambda *_: pytest.fail("ordinary render contacted target"),
    )
    cache = tmp_path / "cache"
    charts = {}
    lock, refs = sealed.prepare_llmd(plan, git, cache, charts=charts)
    assert set(refs) == {MODEL, scheduler or ROUTER, INIT, PROXY}
    assert lock["chart"]["size"] == chart.stat().st_size
    assert (lock, refs) == sealed.prepare_llmd(plan, git, cache, charts=charts)
    assert len(pulls) == 1
    pack = tmp_path / "pack"
    sealed.export_chart(lock, pack, cache)
    sealed.verify_chart(lock, pack)
    export_git(lock, pack, cache_dir=cache)
    shutil.rmtree(tmp_path / "recipe")
    chart.unlink()
    monkeypatch.setenv("BENCHFLOW_REPLAY_CACHE", str(pack))
    monkeypatch.setenv("BENCHFLOW_REPLAY_OFFLINE", "1")
    monkeypatch.setenv(
        "ROUTER_STANDALONE_CHART", "oci://unexpected.invalid/should-never-run"
    )
    pins = {ref: ref if "@" in ref else ref + "@sha256:" + "a" * 64 for ref in refs}
    plan = replace(
        plan,
        deployment=replace(
            plan.deployment, scheduler_image=pins[scheduler] if scheduler else ""
        ),
        replay=SimpleNamespace(git=lock, images=pins),
    )
    docs = platform_for(plan).render(plan, tmp_path / "out")
    assert set(pins.values()) == {entry[k] for entry, k in image_fields(docs)}
    assert (tmp_path / "out/llm-d-revision.txt").read_text().strip() == git["commit"]
    del pins[PROXY]
    with pytest.raises(ValidationError, match="missing from"):
        platform_for(plan).render(plan, tmp_path / "reject")
    blob = sealed.chart_blob(lock)
    blob.unlink()
    blob.write_bytes(b"corrupt")
    with pytest.raises(ValidationError, match="SHA-256 mismatch"):
        sealed.verify_chart(lock, pack)
    blob.unlink()
    with pytest.raises(ValidationError, match="offline"):
        sealed.chart_blob(lock)
    assert len(pulls) == 1


def test_sealed_chart_rejects_swapped_downloads_and_invalid_manifest(
    tmp_path, monkeypatch
):
    from benchflow.replay.input_store import store_stream

    row = store_stream(BytesIO(b"first"), tmp_path / "first", "router-chart.tgz")
    lock = {"chart": {**row, "source": OCI, "version": "1.0"}}

    def pull(command, **_):
        (Path(command[-1]) / "router.tgz").write_bytes(b"second")

    monkeypatch.setattr(sealed, "require_command", lambda *_: None)
    monkeypatch.setattr(sealed, "run_command", pull)
    with pytest.raises(ValidationError, match="SHA-256 mismatch"):
        sealed.chart_blob(lock, tmp_path / "new")
    for value in ["../router-chart.tgz", "/tmp/file"]:
        with pytest.raises(ValidationError, match="Invalid"):
            sealed.validate_chart({"chart": {**lock["chart"], "path": value}})
    with pytest.raises(ValidationError, match="credentials"):
        sealed.validate_chart(
            {
                "chart": {
                    **lock["chart"],
                    "source": "https://name:secret@example.invalid/chart",
                }
            }
        )
    sealed.verify_chart({}, tmp_path / "missing")


def test_sealed_recipe_requires_local_kustomize_bases(tmp_path):
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "kustomization.yaml").write_text("resources: [../base]\n")
    base = tmp_path / "base"
    base.mkdir()
    (base / "kustomization.yaml").write_text(
        "resources: [https://example.invalid/unpinned.yaml]\n"
    )
    with pytest.raises(ValidationError, match="included in the recipe commit"):
        sealed.verify_local_overlays(tmp_path, [overlay])


def test_remote_file_cannot_enter_a_derived_configmap(tmp_path):
    (tmp_path / "kustomization.yaml").write_text("generators: [configuration.yaml]\n")
    (tmp_path / "configuration.yaml").write_text(
        "apiVersion: builtin\nkind: ConfigMapGenerator\nfiles: [config=https://example.invalid/config.ini]\n"
    )
    with pytest.raises(ValidationError, match="included in the recipe commit"):
        sealed.verify_local_overlays(tmp_path, [tmp_path])


@pytest.mark.parametrize("crds", [True, False])
def test_sealed_setup_preserves_ownership_and_requires_preinstalled_gateway(
    tmp_path, monkeypatch, crds
):
    from benchflow.cluster import CommandError
    from benchflow.setup import llmd as installer
    from benchflow.toolbox import platform
    from benchflow.contracts import ExecutionContext

    plan, git = recipe(tmp_path)
    plan = replace(plan, replay=SimpleNamespace(git=git))
    state = {
        "installed_key": "llm-d:v0.9.0:standalone",
        "setup_state": {
            "platform": "llm-d",
            "gateway": "standalone",
            "gateway_dependencies_managed": True,
            "gateway_crds_created": ["owned-crd"],
        },
    }
    before = dict(state)
    monkeypatch.setattr(platform, "require_any_command", lambda *_: "unused")
    monkeypatch.setattr(installer, "require_any_command", lambda *_: "unused")
    monkeypatch.setattr(installer, "_gateway_dependencies_present", lambda *_: crds)
    monkeypatch.setattr(
        platform, "platform_prepare_lock", lambda *a, **k: nullcontext()
    )
    monkeypatch.setattr(platform, "load_cluster_platform_state", lambda *_: state)
    monkeypatch.setattr(
        platform, "persist_cluster_platform_state", lambda *args: state.update(args[-1])
    )
    monkeypatch.setattr(
        platform,
        "_reset_platform_for_state",
        lambda *a, **k: pytest.fail(
            "sealed setup attempted to uninstall prerequisites"
        ),
    )
    monkeypatch.setattr(
        installer,
        "_clone_llmd_repo",
        lambda *a, **k: pytest.fail("sealed setup attempted a provider install"),
    )
    if not crds:
        with pytest.raises(CommandError, match="preinstalled"):
            platform.setup_platform(plan, context=ExecutionContext())
        assert state == before
    else:
        saved = platform.setup_platform(plan, context=ExecutionContext())
        assert saved["gateway_dependencies_managed"] and saved[
            "gateway_crds_created"
        ] == ["owned-crd"]
        assert saved["repo_head"] == git["commit"]
