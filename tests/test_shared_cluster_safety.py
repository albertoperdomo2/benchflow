"""Changes to objects that several teams, or an earlier BenchFlow, share."""

import json
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace

import pytest

from benchflow import install, kueue
from benchflow.cluster import CommandError
from benchflow.contracts import ValidationError
from benchflow.deploy import rhoai as deploy_rhoai
from benchflow.kube import admission, executors
from benchflow.loaders import ProfileCatalog, load_experiment
from benchflow.matrix import resolve_experiment_matrix
from benchflow.orchestration.tekton import render_pipelinerun
from benchflow.orchestration.templates import packaged_pipeline_specs
from benchflow.plans import scope_execution_release, scope_matrix_child_release
from benchflow.setup import rhoai
from benchflow.toolbox import platform

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "experiments/smoke"
PROFILES = ROOT / "profiles"

CONFLICT = (
    "Error from server (AlreadyExists): error when creating "
    '"STDIN": clusterroles.rbac.authorization.k8s.io "shared" already exists'
)
TIMEOUT = (
    "Error from server (Timeout): the server was unable to return a response in "
    "the time allotted, but may still be processing the request"
)


def installer_with(monkeypatch, results, error):
    calls = []

    def run(command, **_):
        calls.append(command)
        code = results.pop(0)
        return CompletedProcess(command, code, "" if code else "{}", error)

    monkeypatch.setattr(install.subprocess, "run", run)
    monkeypatch.setattr(install.time, "sleep", lambda _: None)
    installer = object.__new__(install.BootstrapContext)
    installer.repo_root = "."
    installer.options = SimpleNamespace(target_kubeconfig=None)
    return installer, calls


def run_installer_command(monkeypatch, argv, results):
    installer, calls = installer_with(monkeypatch, results, CONFLICT)
    installer._run(argv, retry=True, description="applying")
    return calls


def test_apply_retries_when_another_onboarding_created_the_object_first(monkeypatch):
    assert len(run_installer_command(monkeypatch, ["oc", "apply"], [1, 0])) == 2


def test_create_still_reports_an_object_that_already_exists(monkeypatch):
    with pytest.raises(CommandError, match="already exists"):
        run_installer_command(monkeypatch, ["oc", "create"], [1, 0])


def test_bootstrap_reads_survive_a_slow_api_server(monkeypatch):
    installer, calls = installer_with(monkeypatch, [1, 0], TIMEOUT)
    assert installer._oc_json("get", "deployment", "controller") == {}
    assert len(calls) == 2


def test_a_slow_api_server_does_not_make_a_resource_look_missing(monkeypatch):
    installer, _ = installer_with(monkeypatch, [1, 0], TIMEOUT)
    assert installer._resource_exists("get", "crd", "shared")
    installer, _ = installer_with(monkeypatch, [1] * 5, TIMEOUT)
    with pytest.raises(CommandError, match="unreachable"):
        installer._resource_exists("get", "crd", "shared")


@pytest.mark.parametrize("managed", [False, True])
def test_rhoai_teardown_removes_only_an_operator_it_installed(monkeypatch, managed):
    commands = []
    monkeypatch.setattr(rhoai, "require_any_command", lambda *_: "oc")
    monkeypatch.setattr(rhoai, "run_command", lambda argv, **_: commands.append(argv))
    rhoai.teardown_rhoai(
        None,
        {
            "platform": "rhoai",
            "operator_csv_name": "rhods-operator.3.6.0",
            "operator_subscription_managed": managed,
        },
    )
    assert any("csv" in argv for argv in commands) is managed
    assert bool(commands) is managed


@pytest.mark.parametrize(("seconds", "fits"), [(20, False), (45, True)])
def test_a_py_spy_window_must_fit_in_the_load(seconds, fits):
    experiment = load_experiment(SMOKE / "qwen3-06b-vllm-py-spy-smoke.yaml")
    experiment.spec.overrides.benchmark.max_seconds = seconds
    if fits:
        assert resolve_experiment_matrix(experiment, ProfileCatalog.load(PROFILES))
        return
    with pytest.raises(ValidationError, match="ends 45s after.*lasts 20s"):
        resolve_experiment_matrix(experiment, ProfileCatalog.load(PROFILES))


@pytest.mark.parametrize("owned", [False, True])
def test_only_an_interrupted_setup_that_changed_something_blocks_llm_d(
    monkeypatch, owned
):
    plan = replace(
        resolve_experiment_matrix(
            load_experiment(SMOKE / "qwen3-06b-llm-d-smoke.yaml"),
            ProfileCatalog.load(PROFILES),
        )[0],
        replay=SimpleNamespace(),
    )
    interrupted = {
        "platform": "rhoai",
        "installing": "rhoai:RHOAI-3.5.0",
        "gateway_managed": False,
        "operator_csv_name": "",
        "operator_subscription_managed": owned,
    }
    prepared = []
    monkeypatch.setattr(platform, "require_any_command", lambda *_: "oc")
    monkeypatch.setattr(
        platform, "platform_prepare_lock", lambda *_a, **_k: nullcontext()
    )
    monkeypatch.setattr(
        platform,
        "load_cluster_platform_state",
        lambda *_: {"installed_key": "", "setup_state": interrupted},
    )
    monkeypatch.setattr(
        platform,
        "platform_for",
        lambda _: SimpleNamespace(
            manages_prerequisites=True, setup=lambda *_a, **_k: {"platform": "llm-d"}
        ),
    )
    monkeypatch.setattr(
        platform,
        "_prepare_shared_services",
        lambda _plan, _cmd, state, **_: prepared.append(state) or state,
    )
    if owned:
        with pytest.raises(ValidationError, match="Reconcile the existing platform"):
            platform.setup_platform(plan)
        return
    platform.setup_platform(plan)
    assert prepared == [{"platform": "llm-d"}]


@pytest.mark.parametrize(
    ("url", "where"),
    [
        ("http://model-predictor.models.svc.cluster.local", "target"),
        ("https://model.apps.example.com", "control"),
    ],
)
def test_a_published_address_decides_where_the_probe_runs(
    monkeypatch, tmp_path, url, where
):
    plan = resolve_experiment_matrix(
        load_experiment(SMOKE / "qwen3-06b-rhoai-isvc-smoke.yaml"),
        ProfileCatalog.load(PROFILES),
    )[0]
    kubeconfig = tmp_path / "target.kubeconfig"
    kubeconfig.touch()
    plan = replace(
        plan, target_cluster=replace(plan.target_cluster, kubeconfig=str(kubeconfig))
    )
    assert plan.deployment.target.base_url == ""
    monkeypatch.delenv("BENCHFLOW_TARGET_JOB", raising=False)
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "control-cluster")
    monkeypatch.setattr(executors, "resolve_target_base_url", lambda *_: url)
    ran = []
    for executor, place in (
        (executors.TargetJobExecutor, "target"),
        (executors.LocalExecutor, "control"),
    ):
        monkeypatch.setattr(
            executor, "run_step", lambda *_a, place=place, **_k: ran.append(place)
        )
    assert executors.probe_endpoint(plan, bundle=tmp_path) == url
    assert ran == [where]
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST")
    laptop = executors.select_endpoint_executor(plan)
    assert isinstance(laptop, executors.TargetJobExecutor) == (where == "target")


@pytest.mark.parametrize(
    "labels",
    [
        {"benchflow.io/release": "model"},
        {
            "app.kubernetes.io/name": "model",
            "app.kubernetes.io/part-of": "llminferenceservice",
        },
        {"serving.kserve.io/inferenceservice": "model"},
    ],
)
def test_a_running_release_is_counted_once(monkeypatch, labels):
    pod = {
        "metadata": {"name": "pod", "namespace": "models", "labels": labels},
        "spec": {"containers": [{"resources": {"requests": {"nvidia.com/gpu": "4"}}}]},
        "status": {"phase": "Running"},
    }

    def reservation(uid, release, gpus):
        return admission.Reservation(
            "control",
            "runs",
            uid,
            uid,
            "2026-12-30",
            "rhoai",
            gpus,
            False,
            release,
            "models",
        )

    held = reservation("held", "model", 4)
    ledger = {
        "metadata": {"resourceVersion": "1"},
        "data": {"ready.control": "v1", "held.held": json.dumps(asdict(held))},
    }
    target = admission.TargetAdmission("coordination", "control", None)
    monkeypatch.setattr(target, "_read", lambda: ledger)
    monkeypatch.setattr(target, "_patch", lambda *_: True)
    usage = admission.GpuUsage.from_pods([pod])
    assert target.reserve(reservation("new", "other", 4), 8, usage) == ""
    assert "4/8 GPU(s) free" in target.reserve(reservation("new", "other", 5), 8, usage)


@pytest.mark.parametrize("scope", [scope_execution_release, scope_matrix_child_release])
def test_an_inference_service_hostname_fits_in_a_long_namespace(scope):
    experiment = load_experiment(SMOKE / "qwen3-06b-rhoai-isvc-smoke.yaml")
    experiment.metadata.name = "a-long-experiment-name-that-fills-the-limit"
    plan = resolve_experiment_matrix(experiment, ProfileCatalog.load(PROFILES))[0]
    argument = (
        "execution_name"
        if scope is scope_execution_release
        else "matrix_execution_name"
    )

    def release(namespace):
        scoped = replace(plan, deployment=replace(plan.deployment, namespace=namespace))
        return scope(scoped, **{argument: "run"}).deployment.release_name

    assert len(release("benchflow")) == 42
    assert len(f"{release('team-models-staging')}-predictor-team-models-staging") <= 63
    with pytest.raises(ValidationError, match="too long for an RHOAI"):
        release("n" * 37)


def test_the_readiness_wait_shows_why_rhoai_refused_a_deployment():
    condition = {
        "type": "Ready",
        "status": "False",
        "reason": "ReconcileFailed",
        "message": "invalid domain name",
    }
    assert deploy_rhoai._status_snapshot({"status": {"conditions": [condition]}}) == (
        False,
        "",
        "ReconcileFailed: invalid domain name",
    )


def test_a_task_on_the_target_binds_one_claim_as_a_workspace():
    plan = resolve_experiment_matrix(
        load_experiment(SMOKE / "qwen3-06b-vllm-smoke.yaml"),
        ProfileCatalog.load(PROFILES),
    )[0]
    run = render_pipelinerun(plan, pipeline_name="benchflow-e2e")["spec"]
    # Tekton rejects a task with two claims while its affinity assistant is on.
    claims = [w["name"] for w in run["workspaces"] if "persistentVolumeClaim" in w]
    assert claims == ["results"]
    for task in run["taskRunSpecs"]:
        assert task["podTemplate"]["volumes"] == [
            {
                "name": "models-storage",
                "persistentVolumeClaim": {"claimName": "models-storage"},
            }
        ]
    tasks = {
        task["name"]: task["taskSpec"]["steps"][0]
        for task in packaged_pipeline_specs()["benchflow-e2e"]["tasks"]
    }
    for task in run["taskRunSpecs"]:
        mounts = tasks[task["pipelineTaskName"]]["volumeMounts"]
        assert [mount["name"] for mount in mounts] == ["models-storage"]


def test_status_explains_a_wait_for_gpus():
    workload = {
        "metadata": {"name": "run-reservation", "namespace": "team"},
        "status": {
            "conditions": [
                {"type": "QuotaReserved", "status": "False", "message": "4 more needed"}
            ],
            "admissionChecks": [{"state": "Pending", "message": ""}],
        },
    }
    assert kueue.summarize_reservation_workload(workload).message == "4 more needed"
    check = workload["status"]["admissionChecks"][0]
    check.update(state="Retry", message="another platform")
    assert kueue.summarize_reservation_workload(workload).message == "another platform"
