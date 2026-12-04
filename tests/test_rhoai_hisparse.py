import json
from pathlib import Path

from benchflow.loaders import ProfileCatalog, load_experiment
from benchflow.matrix import resolve_experiment_matrix
from benchflow.renderers.deployment import render_rhoai_manifest


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_hisparse_matrix_renders_bounded_startup_and_shared_memory() -> None:
    plans = resolve_experiment_matrix(
        load_experiment(
            REPO_ROOT / "experiments/rhoai/hisparse/glm-53-hisparse-offload-matrix.yaml"
        ),
        ProfileCatalog.load(REPO_ROOT / "profiles"),
    )

    assert {plan.profiles.deployment for plan in plans} == {
        "rhoai-hisparse-on-nooffload",
        "rhoai-hisparse-on-cpu",
    }
    cpu_offload_cells = 0
    for plan in plans:
        runtime = plan.deployment.runtime
        assert runtime.replicas == 1
        assert runtime.tensor_parallelism == 8
        assert runtime.shared_memory_size == "80Gi"

        manifest = render_rhoai_manifest(plan)
        model_server = manifest["spec"]["template"]["containers"][0]
        assert model_server["startupProbe"] == {
            "failureThreshold": 540,
            "httpGet": {"path": "/health", "port": 8000, "scheme": "HTTPS"},
            "periodSeconds": 10,
            "timeoutSeconds": 10,
        }
        shared_memory = next(
            volume["emptyDir"]
            for volume in manifest["spec"]["template"]["volumes"]
            if volume["name"] == "dshm"
        )
        assert shared_memory == {"medium": "Memory", "sizeLimit": "80Gi"}

        transfer_arg = next(
            (
                arg
                for arg in model_server["args"]
                if arg.startswith("--kv-transfer-config=")
            ),
            None,
        )
        if transfer_arg and "cpu_bytes_to_use" in transfer_arg:
            cpu_offload_cells += 1
            transfer_config = json.loads(transfer_arg.split("=", 1)[1])
            assert "68719476736" in json.dumps(transfer_config)

    assert cpu_offload_cells == 1


def test_readiness_and_task_budgets_outlive_hisparse_startup(
    tmp_path, monkeypatch
) -> None:
    import yaml
    from click.testing import CliRunner
    from benchflow.cli import cli
    from benchflow.commands import deployment
    from benchflow.orchestration.service import render_execution_manifest
    from benchflow.orchestration.tekton import _duration_ns

    plan, *_ = resolve_experiment_matrix(
        load_experiment(
            REPO_ROOT / "experiments/rhoai/hisparse/glm-53-hisparse-offload-matrix.yaml"
        ),
        ProfileCatalog.load(REPO_ROOT / "profiles"),
    )
    pipeline = yaml.safe_load((REPO_ROOT / "tekton/pipelines/e2e.yaml").read_text())
    tasks = {task["name"]: task for task in pipeline["spec"]["tasks"]}
    run = render_execution_manifest(plan)
    budgets = run["spec"]["timeouts"]
    startup = render_rhoai_manifest(plan)["spec"]["template"]["containers"][0][
        "startupProbe"
    ]
    startup_seconds = startup["failureThreshold"] * startup["periodSeconds"]
    assert _duration_ns(tasks["deploy"]["timeout"]) >= _duration_ns("2h")
    assert (
        _duration_ns(budgets["tasks"])
        >= _duration_ns(tasks["wait"]["timeout"])
        > startup_seconds * 1_000_000_000
    )
    assert _duration_ns(budgets["finally"]) > 0
    reference = tmp_path / "deployment-ref.json"
    reference.write_text("{}")
    monkeypatch.setattr(
        deployment.lifecycle, "plan_for_reference", lambda *_, **kw: plan
    )

    monkeypatch.setattr(deployment.lifecycle, "confirm_ready", lambda *_, **kw: None)

    class Platform:
        def wait_ready(self, _, timeout):
            assert timeout > startup_seconds

    monkeypatch.setattr(deployment, "platform_for", lambda _: Platform())
    monkeypatch.setattr(deployment, "probe_endpoint", lambda *_, **__: "ready")
    wait_task = yaml.safe_load(
        (REPO_ROOT / "tekton/tasks/common/wait.yaml").read_text()
    )
    values = {
        "$(params.RUN_PLAN)": json.dumps(plan.to_dict()),
        "$(workspaces.bundle.path)": str(tmp_path),
    }
    result = CliRunner().invoke(
        cli,
        [values.get(a, a) for a in wait_task["spec"]["steps"][0]["args"]],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
