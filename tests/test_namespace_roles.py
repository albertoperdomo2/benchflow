import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import pytest

from benchflow.cluster import run_command, use_kubeconfig
from benchflow.contracts import ExecutionContext
from benchflow.kube import target_plan
from benchflow.kube.executors import LocalExecutor, TargetJobExecutor, select_executor
from benchflow.kube.namespaces import configure_plan
from benchflow.loaders import ProfileCatalog, load_experiment, load_run_plan_data
from benchflow.matrix import resolve_experiment_matrix
from benchflow.models import NamespaceResources
from benchflow.node_exclusive import lease_owner
from benchflow.orchestration.tekton import render_pipelinerun
from benchflow.remote_jobs import _create_remote_job, _results_volumes

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def plan():
    return resolve_experiment_matrix(
        load_experiment(
            ROOT / "experiments/smoke/qwen3-06b-rhoai-distributed-default-smoke.yaml"
        ),
        ProfileCatalog.load(ROOT / "profiles"),
    )[0]


@pytest.mark.parametrize(
    "execution,workload", [("exec-a", "models-a"), ("exec-b", "models-b")]
)
def test_local_cluster_namespaces_have_separate_run_and_target_claims(
    plan, execution, workload, tmp_path, monkeypatch
):
    from benchflow.toolbox.model import download_cached_model
    from benchflow.renderers.deployment import render_rhoai_manifest

    resources = NamespaceResources(
        results_pvc="run-data",
        target_results_pvc="job-data",
        target_service_account="job-runner",
        hf_secret="hf-auth",
    )
    plan = replace(
        plan,
        execution=replace(plan.execution, namespace=execution),
        deployment=replace(plan.deployment, namespace=workload),
    )
    registration = {
        "name": "local",
        "secret": "",
        "coordination_namespace": "shared-target",
        "deployment_namespace": workload,
    }
    plan = configure_plan(
        plan,
        config={
            "runner": "tekton-runner",
            "models-pvc": "weights",
            "resources": json.dumps(asdict(resources)),
            "target.local": json.dumps(registration),
        },
    )
    assert load_run_plan_data(plan.to_dict()).to_dict() == plan.to_dict()
    serving = render_rhoai_manifest(plan)
    assert serving["metadata"]["namespace"] == workload
    assert serving["spec"]["model"]["uri"].startswith("pvc://weights/")

    run = render_pipelinerun(plan, pipeline_name="benchflow-e2e")
    assert run["metadata"]["namespace"] == execution
    assert run["spec"]["taskRunTemplate"]["serviceAccountName"] == "tekton-runner"
    workspaces = {w["name"]: w for w in run["spec"]["workspaces"]}
    assert workspaces["results"]["persistentVolumeClaim"]["claimName"] == "run-data"
    assert "emptyDir" in workspaces["models-storage"]
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "test")
    monkeypatch.delenv("BENCHFLOW_TARGET_JOB", raising=False)

    def create(scoped, **kwargs):
        assert (
            scoped.deployment.namespace == workload
            and scoped.target_cluster.coordination_namespace == "shared-target"
        )
        assert kwargs["volumes"][0]["persistentVolumeClaim"]["claimName"] == "weights"
        assert "--models-storage-path" in kwargs["args"]

    with patch("benchflow.kube.executors.run_remote_job", side_effect=create) as remote:
        download_cached_model(
            plan, context=ExecutionContext(models_storage_path=tmp_path)
        )
        remote.assert_called_once()
    manifests = []
    with patch(
        "benchflow.remote_jobs._create_manifest_idempotently",
        side_effect=lambda raw, **kw: manifests.append(raw),
    ):
        import yaml

        _create_remote_job(
            plan,
            job_name="model",
            job_kind="model-download",
            args=["model", "download"],
            volumes=_results_volumes(plan),
        )
        job = yaml.safe_load(manifests[0])
    assert job["metadata"]["namespace"] == workload
    pod = job["spec"]["template"]["spec"]
    assert pod["serviceAccountName"] == "job-runner"
    assert pod["volumes"][0]["persistentVolumeClaim"]["claimName"] == "job-data"
    assert any(
        v.get("valueFrom", {}).get("secretKeyRef", {}).get("name") == "hf-auth"
        for v in pod["containers"][0]["env"]
    )


def test_laptop_internal_endpoint_uses_target_job_and_external_url_uses_caller(
    plan, monkeypatch
):
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.delenv("BENCHFLOW_TARGET_JOB", raising=False)
    target = plan.deployment.target
    monkeypatch.setattr(target, "endpoint_scope", "internal")
    assert isinstance(select_executor(plan, network=True), TargetJobExecutor)
    monkeypatch.setattr(target, "endpoint_scope", "external")
    assert isinstance(select_executor(plan, network=True), LocalExecutor)


def test_legacy_run_plan_recovers_its_original_namespaces_and_scoped_owners_differ(
    plan,
):
    raw = plan.to_dict()
    raw["deployment"]["namespace"] = "legacy-team"
    raw["execution"].pop("namespace")
    raw["target_cluster"].pop("coordination_namespace")
    raw.pop("resources")
    legacy = load_run_plan_data(raw)
    assert legacy.execution.namespace == "legacy-team"
    assert legacy.target_cluster.coordination_namespace == "legacy-team"
    for other in ("team-a", "team-b"):
        scoped = replace(
            plan,
            execution=replace(plan.execution, namespace=other),
            target_cluster=replace(
                plan.target_cluster, coordination_namespace="shared"
            ),
        )
        assert lease_owner(scoped) != lease_owner(legacy)
        if other == "team-a":
            first = lease_owner(scoped)
        else:
            assert first != lease_owner(scoped)


def test_kubeconfig_is_passed_only_to_child_process(tmp_path, monkeypatch):
    key = tmp_path / "target"
    key.write_text("test")
    monkeypatch.setenv("KUBECONFIG", "management")
    with patch("benchflow.cluster.subprocess.run") as child, use_kubeconfig(key):
        run_command(["oc", "get", "pods"])
        assert child.call_args.kwargs["env"]["KUBECONFIG"] == str(key)
        assert os.environ["KUBECONFIG"] == "management"


def test_relocated_saved_plan_recovers_target_credential(plan, tmp_path):
    plan = replace(
        plan,
        execution=replace(plan.execution, namespace="team-a"),
        target_cluster=replace(
            plan.target_cluster,
            kubeconfig=str(tmp_path / "gone"),
            kubeconfig_secret="gpu",
        ),
    )
    with patch(
        "benchflow.kube.KubeContext.json",
        return_value={"data": {"kubeconfig": "dGVzdA=="}},
    ):
        with target_plan(plan) as scoped:
            path = Path(scoped.target_cluster.kubeconfig)
            assert path.read_text() == "test" and path.stat().st_mode & 0o777 == 0o600
        assert not path.exists()


def test_registered_queue_uses_its_secret_over_an_unrelated_local_file(
    plan, tmp_path, monkeypatch
):
    from benchflow import kube

    unrelated = tmp_path / "different-cluster"
    unrelated.write_text("wrong target")
    plan = replace(
        plan,
        target_cluster=replace(
            plan.target_cluster,
            name="west",
            kubeconfig_secret="gpu-west",
            kubeconfig=str(unrelated),
        ),
    )
    with patch.object(
        kube.KubeContext, "json", return_value={"data": {"kubeconfig": "d2VzdA=="}}
    ) as secret:
        with target_plan(plan) as scoped:
            selected = Path(scoped.target_cluster.kubeconfig)
            assert selected.read_text() == "west"
            with target_plan(scoped) as nested:
                assert Path(nested.target_cluster.kubeconfig) == selected
        assert not selected.exists()
        secret.assert_called_once_with("get", "secret", "gpu-west")

    # Tekton mounts this exact Secret in its workspace; the pod can use that
    # binding directly without consulting management again.
    pod = tmp_path / "serviceaccount"
    pod.mkdir()
    (pod / "namespace").write_text(plan.execution.namespace)
    monkeypatch.setattr(kube, "_SERVICE_ACCOUNT", pod)
    monkeypatch.setattr(kube, "MOUNTED_TARGET_KUBECONFIG", str(unrelated))
    with patch.object(
        kube.KubeContext, "json", side_effect=AssertionError("unexpected Secret lookup")
    ):
        with target_plan(plan) as scoped:
            assert scoped is plan


def test_controller_issues_only_the_named_local_runner_token(
    plan, tmp_path, monkeypatch
):
    from subprocess import CompletedProcess
    from benchflow import kube

    plan = replace(
        plan,
        deployment=replace(plan.deployment, namespace="model-apps"),
        resources=replace(plan.resources, target_service_account="target-runner"),
    )
    (tmp_path / "ca.crt").write_bytes(b"test-ca")
    monkeypatch.setattr(kube, "_SERVICE_ACCOUNT", tmp_path)
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "test.cluster")
    monkeypatch.setattr(kube, "require_any_command", lambda *_: "oc")
    with patch.object(
        kube, "run_command", return_value=CompletedProcess([], 0, "scoped-token")
    ) as operation:
        with target_plan(plan, as_runner=True) as scoped:
            path = Path(scoped.target_cluster.kubeconfig)
            config = json.loads(path.read_text())
            assert config["users"] == [
                {"name": "runner", "user": {"token": "scoped-token"}}
            ]
            assert config["contexts"][0]["context"]["namespace"] == "model-apps"
            assert (
                config["clusters"][0]["cluster"]["server"] == "https://test.cluster:443"
            )
        assert not path.exists()
        assert operation.call_args.args[0] == [
            "oc",
            "create",
            "token",
            "target-runner",
            "-n",
            "model-apps",
            "--duration=4h",
        ]


def test_two_execution_namespaces_share_platform_wave_without_cross_tenant_admission(
    tmp_path, monkeypatch
):
    from benchflow import kueue
    from benchflow import deployment_lifecycle as lifecycle

    for ns in ("exec-a", "exec-b"):
        (tmp_path / ns).write_text("true")
    monkeypatch.setenv("BENCHFLOW_NAMESPACES_DIR", str(tmp_path))

    def reservation(ns, name, key, *, admitted=False):
        return {
            "metadata": {
                "name": name,
                "namespace": ns,
                "creationTimestamp": "2026-01-01T10:00:00Z",
                "annotations": {kueue.SETUP_KEY_ANNOTATION: key},
                "labels": {
                    "benchflow.io/cluster-name": "local",
                    "benchflow.io/requested-gpus": "1",
                },
            },
            "status": {
                "admission": {"clusterQueue": "local"},
                "conditions": [{"type": "Admitted", "status": "True"}]
                if admitted
                else [],
            },
        }

    active = reservation("exec-a", "active", "coordinated", admitted=True)
    permitted = reservation("exec-b", "eligible", "coordinated")
    blocked = reservation("exec-b", "incompatible", "different")
    calls = {}

    def patch_check(ns, workload, *, state, **kwargs):
        calls[workload["metadata"]["name"]] = (ns, state)

    def one_iteration(_):
        raise StopIteration()

    monkeypatch.setattr(
        kueue,
        "list_reservation_workloads",
        lambda ns: {"exec-a": [active], "exec-b": [permitted, blocked]}[ns],
    )
    monkeypatch.setattr(kueue, "_patch_admission_check_active", lambda *_: None)
    monkeypatch.setattr(kueue, "_patch_workload_check", patch_check)
    monkeypatch.setattr(kueue, "_reserve_node_exclusive_workload", lambda *_: None)
    monkeypatch.setattr(kueue, "discover_cluster_gpu_capacity", lambda _: 8)
    monkeypatch.setattr(kueue, "discover_live_gpu_usage", lambda _: 1)
    monkeypatch.setattr(kueue.time, "sleep", one_iteration)
    monkeypatch.setattr(lifecycle, "recover_platform_operations", lambda *_: None)
    with pytest.raises(StopIteration):
        kueue.run_remote_capacity_controller(namespace="control")
    assert calls == {
        "eligible": ("exec-b", "Ready"),
        "incompatible": ("exec-b", "Retry"),
    }


def test_bootstrap_registration_credentials_scoping_and_rotation(tmp_path, monkeypatch):
    import base64
    from subprocess import CompletedProcess
    import yaml
    from benchflow import bootstrap_roles as roles
    from benchflow.install import BootstrapContext, BootstrapOptions

    maps, documents, contexts = {}, {}, {}

    class Api(BootstrapContext):
        def __init__(self, namespace, kubeconfig="", **options):
            super().__init__(
                tmp_path,
                BootstrapOptions(
                    namespace=namespace, target_kubeconfig=kubeconfig, **options
                ),
            )
            self.cluster = "target" if kubeconfig else "control"

        def _resource_exists(self, op, kind, *args):
            if kind in {"clusterrole", "namespace"}:
                return kind == "clusterrole"
            return False

        def ensure_namespace(self, name):
            documents[self.cluster, "", "Namespace", name] = {}

        def default_storage_class(self):
            return "memory"

        def _apply_documents(self, docs, *, namespace, description):
            for doc in docs:
                meta = doc["metadata"]
                documents[
                    self.cluster,
                    meta.get("namespace", namespace or ""),
                    doc["kind"],
                    meta["name"],
                ] = doc

        def _oc_json(self, op, kind, name, *args, **kwargs):
            if kind == "namespace":
                return {
                    "metadata": {
                        "uid": self.cluster
                        if name == "kube-system"
                        else f"{self.cluster}-{name}"
                    }
                }
            if kind == "configmap":
                ns = args[args.index("-n") + 1]
                return documents.get((self.cluster, ns, "ConfigMap", name), {})
            if kind == "secret":
                return documents.get(
                    (self.cluster, self.options.namespace, "Secret", name), {}
                )
            raise AssertionError((op, kind, name, args))

        def _oc(self, op, *args, **kwargs):
            if op == "config":
                return CompletedProcess(
                    [], 0, Path(self.options.target_kubeconfig).read_text(), ""
                )
            if op == "create":
                doc = json.loads(kwargs["input_text"])
                meta = doc["metadata"]
                key = (self.cluster, meta["namespace"], doc["kind"], meta["name"])
                if key in documents:
                    return CompletedProcess([], 1, "", "AlreadyExists")
                meta["uid"] = f"{self.cluster}-{meta['name']}"
                documents[key] = doc
                return CompletedProcess([], 0, json.dumps(doc), "")
            if op == "apply":
                root = Path(args[args.index("-f") + 1])
                self._apply_documents(
                    list(yaml.safe_load_all(root.read_text())),
                    namespace=self.options.namespace,
                    description="",
                )
            elif op == "delete" and args[0] == "configmap":
                ns = args[args.index("-n") + 1]
                name = args[args.index("--field-selector") + 1].removeprefix(
                    "metadata.name="
                )
                marker = documents[self.cluster, ns, "ConfigMap", name]
                filters = dict(
                    part.split("=", 1) for part in args[args.index("-l") + 1].split(",")
                )
                assert filters == marker["metadata"]["labels"]
                assert "--cascade=foreground" in args
                for kind in ("RoleBinding", "Role", "ConfigMap"):
                    del documents[self.cluster, ns, kind, name]
            elif op == "delete":
                kinds = {
                    "localqueue": "LocalQueue",
                    "secret": "Secret",
                    "clusterqueue": "ClusterQueue",
                    "role,rolebinding": "Role",
                }
                documents.pop(
                    (self.cluster, self.options.namespace, kinds[args[0]], args[1]),
                    None,
                )
            else:
                raise AssertionError((op, args))
            return CompletedProcess([], 0, "", "")

    def ctx(namespace, *, kubeconfig="", **options):
        context = Api(namespace, kubeconfig, **options)
        contexts[context.cluster, namespace] = context
        return context

    def mapping(ctx, name):
        return maps.get((ctx.cluster, ctx.options.namespace, name))

    def patch_map(ctx, name, values):
        data = maps.setdefault((ctx.cluster, ctx.options.namespace, name), {})
        for key, value in values.items():
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value

    monkeypatch.setattr(roles, "_ctx", ctx)
    monkeypatch.setattr(roles, "_mapping", mapping)
    monkeypatch.setattr(roles, "_patch", patch_map)
    monkeypatch.setattr(roles, "discover_cluster_gpu_capacity", lambda _: 8)
    monkeypatch.setattr(roles, "ensure_cluster_queue_resources", lambda **kw: None)
    monkeypatch.setattr(roles, "list_reservation_workloads", lambda _: [])
    monkeypatch.setattr(
        roles.bootstrap_grafana,
        "discover_grafana_route_host",
        lambda _: "metrics.example",
    )
    tmp_config = tmp_path / "target.yaml"
    tmp_config.write_text("first")
    roles.register_target(
        "control", "gpu", coordination="shared", kubeconfig=tmp_config, install=False
    )
    roles.register_target(
        "control", "local", coordination="local-coord", kubeconfig=None, install=False
    )
    assert documents[
        "control", "local-coord", "Role", "benchflow-controller-node-leases"
    ]["rules"][0]["resources"] == ["leases"]
    marker = roles.TARGET_REGISTRATION_NAME
    ns = roles.TARGET_REGISTRATION_NAMESPACE
    assert documents["target", ns, "ConfigMap", marker]["data"] == {
        "target": "gpu",
        "control": "control",
        "control_uid": "control-control",
        "coordination": "shared",
    }
    assert documents["target", ns, "ConfigMap", marker]["immutable"]
    assert documents["target", ns, "Role", marker]["rules"] == [
        {
            "apiGroups": [""],
            "resources": ["configmaps"],
            "resourceNames": [marker],
            "verbs": ["get"],
        }
    ]
    assert (
        documents["target", ns, "RoleBinding", marker]["subjects"][0]["name"]
        == "system:authenticated"
    )
    assert (
        documents["target", ns, "RoleBinding", marker]["metadata"]["ownerReferences"][
            0
        ]["uid"]
        == documents["target", ns, "ConfigMap", marker]["metadata"]["uid"]
    )
    with pytest.raises(roles.ValidationError, match="already registered"):
        roles.register_target(
            "other-control",
            "alias",
            coordination="other-coord",
            kubeconfig=tmp_config,
            install=False,
        )
    for execution, workload in [("team-a", "models-a"), ("team-b", "models-b")]:
        resources = NamespaceResources(
            results_pvc="local-data",
            target_results_pvc="measurements",
            target_service_account="gpu-runner",
            mlflow_secret="tracking",
        )
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example")
        roles.onboard(
            "control",
            execution,
            target="gpu",
            deployment=workload,
            runner="run",
            models_pvc="weights",
            resources=resources,
        )
        assert (
            "control",
            execution,
            "PersistentVolumeClaim",
            "local-data",
        ) in documents
        assert ("control", execution, "Pipeline", "benchflow-e2e") in documents
        assert (
            "control",
            execution,
            "PersistentVolumeClaim",
            "weights",
        ) not in documents
        assert ("target", workload, "PersistentVolumeClaim", "weights") in documents
        assert (
            "target",
            workload,
            "PersistentVolumeClaim",
            "measurements",
        ) in documents
        assert ("target", workload, "ServiceAccount", "gpu-runner") in documents
        assert ("target", "", "Namespace", "istio-system") in documents
        istio = documents[
            "target",
            "istio-system",
            "RoleBinding",
            f"benchflow-runner-admin-{workload}",
        ]
        assert istio["subjects"] == [
            {"kind": "ServiceAccount", "name": "gpu-runner", "namespace": workload}
        ]
        assert any(
            rule.get("resources") == ["clusterqueues"] and rule.get("verbs") == ["get"]
            for rule in documents[
                "control", "", "ClusterRole", "benchflow-execution-admission"
            ]["rules"]
        )
        assert (
            documents[
                "control", execution, "RoleBinding", "benchflow-controller-execution"
            ]["subjects"][0]["namespace"]
            == "control"
        )
        assert (
            documents["control", execution, "Secret", "gpu"]["data"]["kubeconfig"]
            == "Zmlyc3Q="
        )
        assert (
            "tracking-uri"
            in documents["control", execution, "Secret", "tracking"]["data"]
        )
        assert ("target", workload, "Secret", "tracking") not in documents
    # The same control plane also runs local target workloads in distinct namespaces.
    roles.onboard(
        "control",
        "team-a",
        target="local",
        deployment="local-work",
        runner="run",
        models_pvc="local-weights",
        resources=resources,
    )
    rule = documents[
        "control", "local-work", "Role", "bflow-controller-token-gpu-runner"
    ]["rules"]
    assert rule == [
        {
            "apiGroups": [""],
            "resources": ["serviceaccounts/token"],
            "resourceNames": ["gpu-runner"],
            "verbs": ["create"],
        }
    ]
    assert documents[
        "control", "local-work", "RoleBinding", "benchflow-runner-admin-from-team-a"
    ]["subjects"] == [{"kind": "ServiceAccount", "name": "run", "namespace": "team-a"}]
    assert set(maps["control", "control", roles.NAMESPACES_NAME]) == {
        "team-a",
        "team-b",
    }
    with pytest.raises(roles.ValidationError, match="already registered"):
        roles.register_target(
            "control",
            "duplicate",
            coordination="shared",
            kubeconfig=tmp_config,
            install=False,
        )
    tmp_config.write_text("rotated")
    roles.register_target(
        "control", "gpu", coordination="shared", kubeconfig=tmp_config, install=False
    )
    for ns in ("control", "team-a", "team-b"):
        assert (
            base64.b64decode(
                documents["control", ns, "Secret", "gpu"]["data"]["kubeconfig"]
            )
            == b"rotated"
        )
    roles.remove_target("control", "gpu")
    for kind in ("ConfigMap", "Role", "RoleBinding"):
        assert (
            "target",
            roles.TARGET_REGISTRATION_NAMESPACE,
            kind,
            marker,
        ) not in documents
        assert (
            "control",
            roles.TARGET_REGISTRATION_NAMESPACE,
            kind,
            marker,
        ) in documents
    assert roles.inventory("control").keys() == {"local"}
    assert ("control", "team-b", "Secret", "gpu") not in documents
    assert ("target", "models-b", "PersistentVolumeClaim", "weights") in documents


def test_experiment_execution_and_workload_names_survive_public_model_path(
    tmp_path, monkeypatch
):
    from click.testing import CliRunner
    import yaml
    from benchflow.commands import model
    from benchflow.kube import namespaces

    original = ROOT / "experiments/smoke/qwen3-06b-rhoai-distributed-default-smoke.yaml"
    experiment = yaml.safe_load(original.read_text())
    experiment["spec"].setdefault("execution", {})["namespace"] = "run-team"
    experiment["spec"].pop("namespace", None)
    experiment["spec"].pop("target_cluster", None)
    source = tmp_path / "input.yaml"
    settings = {
        "default-target": "local",
        "target.local": json.dumps(
            {
                "coordination_namespace": "shared",
                "deployment_namespace": "models-team",
                "secret": "",
            }
        ),
    }
    touched = []

    def config(ns, name):
        assert name == "benchflow-config"
        touched.append(ns)
        return settings

    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "management"))
    monkeypatch.setattr(namespaces.shutil, "which", lambda _: "oc")
    monkeypatch.setattr(namespaces, "config_data", config)
    published = []

    def download(plan, **kwargs):
        published.append(
            (
                plan.execution.namespace,
                plan.deployment.namespace,
                plan.target_cluster.coordination_namespace,
            )
        )
        return Path("/mounted/model")

    monkeypatch.setattr(model, "download_cached_model", download)
    source.write_text(yaml.safe_dump(experiment))
    result = CliRunner().invoke(
        model.model_group, ["download", str(source)], catch_exceptions=False
    )
    assert result.exit_code == 0
    assert touched == ["run-team"]
    assert published == [("run-team", "models-team", "shared")]
    # Explicit benchflow is a workload choice; a namespace can onboard more than one workload.
    experiment["spec"]["namespace"] = "benchflow"
    settings["workload.local.benchflow"] = json.dumps(
        {
            "target_results_pvc": "results",
            "target_service_account": "worker",
            "models_pvc": "weights",
        }
    )
    source.write_text(yaml.safe_dump(experiment))
    result = CliRunner().invoke(
        model.model_group, ["download", str(source)], catch_exceptions=False
    )
    assert result.exit_code == 0
    assert published[-1] == ("run-team", "benchflow", "shared")


def test_controller_loads_registered_credential_only_from_control_namespace(
    plan, monkeypatch
):
    from benchflow import kube

    monkeypatch.setenv("BENCHFLOW_CONTROL_NAMESPACE", "control")
    plan = replace(
        plan,
        execution=replace(plan.execution, namespace="run-team"),
        target_cluster=replace(
            plan.target_cluster, name="gpu", kubeconfig_secret="gpu"
        ),
    )
    seen = []

    def secret(self, *args):
        seen.append((self.namespace, args))
        return {"data": {"kubeconfig": "dGVzdA=="}}

    monkeypatch.setattr(kube.KubeContext, "json", secret)
    for as_runner in (False, True):
        with target_plan(plan, as_runner=as_runner) as scoped:
            assert Path(scoped.target_cluster.kubeconfig).read_text() == "test"
    assert seen == [
        ("run-team", ("get", "secret", "gpu")),
        ("control", ("get", "secret", "gpu")),
    ]


def test_interrupted_model_and_probe_jobs_leave_recoverable_ids(
    plan, tmp_path, monkeypatch
):
    from benchflow.kube import executors
    from benchflow.toolbox.model import download_cached_model

    monkeypatch.delenv("BENCHFLOW_TARGET_JOB", raising=False)
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.setattr(plan.deployment.target, "endpoint_scope", "internal")
    monkeypatch.setattr(
        executors, "resolve_target_base_url", lambda *_: "http://model.test.svc"
    )

    class WorkerLost(BaseException):
        pass

    submitted = set()

    def lost(scoped, *, job_kind, job_name, **kwargs):
        record = json.loads((tmp_path / "metadata/target-jobs.json").read_text())[
            job_name
        ]
        assert record == {
            "job_kind": job_kind,
            "remote_path": None,
            "materialized": False,
            "evidence": [],
        }
        submitted.add(job_kind)
        raise WorkerLost()

    monkeypatch.setattr(executors, "run_remote_job", lost)
    with pytest.raises(WorkerLost):
        download_cached_model(plan, context=ExecutionContext(), bundle=tmp_path)
    with pytest.raises(WorkerLost):
        executors.probe_endpoint(plan, bundle=tmp_path)
    assert submitted == {"model-download", "endpoint-probe"}
    with (
        patch.object(executors, "stop_target_job") as stop,
        patch.object(executors, "copy_remote_results_directory") as copy,
    ):
        executors.recover_target_jobs(plan, tmp_path)
        executors.recover_target_jobs(plan, tmp_path)
        assert [c.kwargs["job_kind"] for c in stop.call_args_list] == [
            "endpoint-probe",
            "model-download",
        ]
        assert all(c.kwargs["cancel_running"] for c in stop.call_args_list)
        copy.assert_not_called()
    completed = tmp_path / "completed"
    with patch.object(executors, "run_remote_job"):
        download_cached_model(plan, context=ExecutionContext(), bundle=completed)
        executors.probe_endpoint(plan, bundle=completed)
    with patch.object(executors, "stop_target_job") as stop:
        executors.recover_target_jobs(plan, completed)
        stop.assert_not_called()
    entries = json.loads((completed / "metadata/target-jobs.json").read_text())
    assert len(entries) == 2 and all(r["materialized"] for r in entries.values())


def test_explicit_control_context_resets_nested_target_without_changing_parent(
    tmp_path, monkeypatch
):
    from subprocess import CompletedProcess
    from benchflow import kube

    remote = tmp_path / "gpu"
    remote.write_text("test")
    seen = []

    def child(command, *, env, **kwargs):
        seen.append((env if env is not None else os.environ)["KUBECONFIG"])
        return CompletedProcess(command, 0, stdout="{}", stderr="")

    monkeypatch.setenv("KUBECONFIG", "management")
    monkeypatch.setattr("benchflow.cluster.subprocess.run", child)
    monkeypatch.setattr(kube, "require_any_command", lambda *_: "oc")
    with use_kubeconfig(remote):
        kube.KubeContext("execution").json("get", "configmap", "owner")
        run_command(["oc", "get", "pods"])
    assert seen == ["management", str(remote)]


def test_external_url_and_metrics_release_stay_literal_through_submission(plan):
    from benchflow.plans import scope_execution_release

    release = plan.deployment.release_name
    target = replace(
        plan.deployment.target,
        discovery="static",
        base_url=f"https://example.org/{release}",
        metrics_release_name=release,
    )
    plan = replace(
        plan,
        deployment=replace(plan.deployment, target=target),
        stages=replace(plan.stages, deploy=False),
    )
    assert (
        scope_execution_release(
            plan, execution_name="a-real-execution"
        ).deployment.target
        == target
    )
