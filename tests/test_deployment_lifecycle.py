"""Local API doubles exercise ownership across command and controller restarts."""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from benchflow import deployment_lifecycle as life, kueue
from benchflow.commands.inputs import single_plan
from benchflow.contracts import ValidationError
from benchflow.models import RuntimePVCMountSpec


class Cluster:
    def __init__(self):
        self.objects = {}
        self.serial = 0
        self.fail_kind = ""
        self.fail_delete = False
        self.writes = []

    def object(self, kind, name, ns="benchflow"):
        return self.objects.get((kind.lower(), ns, name))

    def api(self, *args, document=None, check=True):
        ns = args[args.index("-n") + 1] if "-n" in args else ""
        cmd = args[0]
        if cmd in {"create", "replace"}:
            obj = deepcopy(document)
            meta = obj["metadata"]
            kind = obj["kind"]
            key = (kind.lower(), meta.get("namespace", ""), meta["name"])
            self.writes.append((cmd, key))
            if kind == self.fail_kind:
                raise life.CommandError("simulated failure applying resource")
            if cmd == "create":
                if key in self.objects:
                    return CompletedProcess(args, 1, "", "AlreadyExists")
                self.serial += 1
                meta.update(uid=f"uid-{self.serial}", resourceVersion="1")
            else:
                assert (
                    meta["resourceVersion"]
                    == self.objects[key]["metadata"]["resourceVersion"]
                )
                meta["resourceVersion"] = str(int(meta["resourceVersion"]) + 1)
            self.objects[key] = obj
            return CompletedProcess(args, 0, json.dumps(obj), "")
        kind = (
            args[1].lower().removesuffix("s")
            if args[1] == "configmaps"
            else args[1].lower()
        )
        if cmd == "get":
            if "-l" in args:
                key, value = args[args.index("-l") + 1].split("=")
                items = [
                    obj
                    for (k, n, _), obj in self.objects.items()
                    if k == kind
                    and n == ns
                    and obj["metadata"].get("labels", {}).get(key) == value
                ]
                return CompletedProcess(args, 0, json.dumps({"items": items}), "")
            obj = self.object(kind, args[2], ns)
            return CompletedProcess(args, 0, json.dumps(obj) if obj else "", "")
        if cmd == "patch":
            obj = self.object(kind, args[2], ns)
            attrs = json.loads(args[args.index("-p") + 1])["metadata"]
            obj["metadata"]["labels"].update(attrs.get("labels", {}))
            if "ownerReferences" in attrs:
                obj["metadata"]["ownerReferences"] = attrs["ownerReferences"]
            return CompletedProcess(args, 0, "", "")
        assert cmd == "delete", args
        if "--field-selector" in args:
            if self.fail_delete:
                raise life.CommandError("simulated deletion failure")
            name = args[args.index("--field-selector") + 1].removeprefix(
                "metadata.name="
            )
            label, value = args[args.index("-l") + 1].split("=")
            obj = self.object(kind, name, ns)
            if obj and obj["metadata"].get("labels", {}).get(label) != value:
                return CompletedProcess(args, 0, "", "")
        else:
            name = args[2]
        self.objects.pop((kind, ns, name), None)
        self.writes.append((cmd, (kind, ns, name)))
        return CompletedProcess(args, 0, "", "")


@pytest.fixture
def cluster(monkeypatch):
    state = Cluster()
    monkeypatch.setattr(life, "_api", state.api)
    monkeypatch.setattr(life, "_deployment_lock", lambda *_: nullcontext())
    monkeypatch.setattr(life, "target_plan", lambda plan, **kwargs: nullcontext(plan))

    def no_live(*args, **kwargs):
        pytest.fail("A lifecycle test attempted a real cluster operation")

    monkeypatch.setattr("benchflow.cluster.run_command", no_live)
    monkeypatch.setattr(life, "_registered", lambda plan: False)
    monkeypatch.setattr(
        "benchflow.platform_state.load_cluster_platform_state", lambda *a: {}
    )
    monkeypatch.setattr(life, "setup_platform", lambda *a, **k: {})
    monkeypatch.setattr(life, "require_any_command", lambda *a: "kubectl")
    monkeypatch.setattr("benchflow.platforms.require_any_command", lambda *a: "kubectl")
    return state


@pytest.fixture
def plan():
    plan = single_plan(Path("experiments/smoke/qwen3-06b-vllm-smoke.yaml"))
    pvcs = [
        RuntimePVCMountSpec(
            "scratch",
            "scratch",
            "/scratch",
            create=True,
            size="1Gi",
            access_modes=["ReadWriteOnce"],
        ),
        RuntimePVCMountSpec("existing", "provided", "/provided"),
    ]
    return replace(
        plan,
        deployment=replace(
            plan.deployment, runtime=replace(plan.deployment.runtime, pvc_mounts=pvcs)
        ),
    )


def test_separate_releases_and_verified_recovery(cluster, plan, tmp_path):
    a = tmp_path / "a" / "deployment-ref.json"
    b = tmp_path / "b" / "deployment-ref.json"
    first = life.apply_deployment(plan, reference=a)
    second = life.apply_deployment(plan, reference=b)
    assert first.release != second.release
    assert {r["name"] for r in first.resources}.isdisjoint(
        r["name"] for r in second.resources
    )
    assert not any(r["name"] == "provided" for r in first.resources)
    assert (
        life.plan_for_reference(first.release).deployment.release_name == first.release
    )
    assert life.apply_deployment(plan, reference=a).release == first.release
    owner = cluster.object("configmap", life._owner_name(first.release))
    original = owner["data"]["run-plan.json"]
    owner["data"]["run-plan.json"] = original.replace("Qwen", "Mistral")
    with pytest.raises(ValidationError, match="digest mismatch"):
        life.plan_for_reference(a)
    owner["data"]["run-plan.json"] = original
    life.delete_deployment(first.release)
    assert life.plan_for_reference(b).deployment.release_name == second.release


def test_partial_apply_retry_handles_owned_pvc_and_refuses_foreign_replacements(
    cluster, plan, tmp_path
):
    path = tmp_path / "deployment-ref.json"
    cluster.fail_kind = "Deployment"
    with pytest.raises(life.CommandError, match="applying resource"):
        life.apply_deployment(plan, reference=path)
    ref = json.loads(path.read_text())
    assert ref["phase"] == "Applying"
    claim = next(r for r in ref["resources"] if r["kind"] == "PersistentVolumeClaim")
    assert (
        cluster.object("persistentvolumeclaim", claim["name"])["metadata"]["uid"]
        == claim["uid"]
    )
    foreign = cluster.object("persistentvolumeclaim", claim["name"])
    foreign["metadata"]["labels"].pop(life.OBJECT)
    cluster.fail_kind = ""
    with pytest.raises(ValidationError, match="another deployment"):
        life.apply_deployment(plan, reference=path)
    life.delete_deployment(path)
    assert cluster.object("persistentvolumeclaim", claim["name"]) is foreign


@pytest.mark.parametrize("cleanup", [True, False])
def test_pipeline_cancellation_holds_until_deleted_or_transferred(
    cluster, plan, tmp_path, monkeypatch, cleanup
):
    plan = replace(plan, stages=replace(plan.stages, cleanup=cleanup))
    workload = {
        "apiVersion": kueue.KUEUE_API_VERSION,
        "kind": "Workload",
        "metadata": {
            "name": "original",
            "namespace": "benchflow",
            "labels": {kueue.EXECUTION_NAME_LABEL: "run"},
        },
        "status": {"conditions": [{"type": "Admitted", "status": "True"}]},
    }
    workload = life._create_or_get(workload)
    monkeypatch.setattr(life, "_registered", lambda plan: True)
    monkeypatch.setattr(
        kueue, "reservation_workload_by_execution_name", lambda ns, name: workload
    )
    path = tmp_path / "deployment-ref.json"
    ref = life.apply_deployment(plan, reference=path, execution_name="run")
    assert ref.reservation == "original"
    # Stop without running the finalizer. The controller reads the owner after cancellation.
    life._create_or_get(
        {
            "apiVersion": "tekton.dev/v1",
            "kind": "PipelineRun",
            "metadata": {"name": "run", "namespace": "benchflow"},
            "status": {"completionTime": "now"},
        }
    )
    if cleanup:
        cluster.fail_delete = True
        with pytest.raises(life.CommandError, match="deletion failure"):
            life.reconcile_owner_workload(
                "benchflow", cluster.object("workload", "original")
            )
        assert cluster.object("workload", "original")
        cluster.fail_delete = False
        assert (
            life.reconcile_owner_workload(
                "benchflow", cluster.object("workload", "original")
            )
            is False
        )
    else:
        assert life.reconcile_owner_workload(
            "benchflow", cluster.object("workload", "original")
        )
        held = cluster.object("workload", "original")
        assert (
            held["metadata"]["ownerReferences"][0]["uid"]
            == cluster.object("configmap", life._owner_name(ref.release))["metadata"][
                "uid"
            ]
        )
        assert life.list_deployments("benchflow")[0]["phase"] == "Retained"
        life.delete_deployment(path)
    assert not cluster.object("workload", "original")


def test_exclusive_teardown_blocks_same_key_and_restarts_from_its_owner(
    cluster, plan, monkeypatch
):
    def item(name, created, action="", admitted=False):
        return {
            "metadata": {
                "name": name,
                "namespace": "benchflow",
                "creationTimestamp": created,
                "labels": {life.ACTION: action},
            },
            "status": {"conditions": [{"type": "Admitted", "status": str(admitted)}]},
        }

    held = item("held", "1", admitted=True)
    tear = item("teardown", "2", "teardown")
    next_run = item("new", "3")
    assert kueue.exclusive_blocker(tear, [held, tear, next_run])
    assert kueue.exclusive_blocker(next_run, [held, tear, next_run])
    assert not kueue.exclusive_blocker(tear, [tear, next_run])
    monkeypatch.setattr(life, "_registered", lambda p: True)
    # Disconnect before admission/target changes. The controller must finish independently.
    monkeypatch.setattr(
        life.time, "sleep", lambda delay: (_ for _ in ()).throw(KeyboardInterrupt())
    )
    with pytest.raises(KeyboardInterrupt):
        life.platform_operation(plan, "teardown")
    job = next(o for (k, _, _), o in cluster.objects.items() if k == "workload")
    reservation = job["metadata"]["name"]
    assert (
        job["spec"]["podSets"][0]["template"]["spec"]["containers"][0]["resources"]
        == {}
    )
    job["status"] = {"conditions": [{"type": "Admitted", "status": "True"}]}
    actions = []
    monkeypatch.setattr(
        life, "_act_on_platform", lambda action, *a, **kwargs: actions.append(action)
    )
    life.recover_platform_operations("benchflow", lambda key, func, owner: func(owner))
    assert actions == ["teardown"]
    assert cluster.object("workload", reservation) is None
    assert life.platform_operation(plan, "teardown")["phase"] == "Completed"
    assert actions == ["teardown"]


def test_onboarded_preview_and_apply_use_the_same_reviewed_manifests(
    cluster, tmp_path, monkeypatch
):
    from click.testing import CliRunner
    from benchflow.commands.deployment import deploy_group
    from benchflow.platforms import VllmPlatform
    import yaml

    source = "experiments/smoke/qwen3-06b-vllm-smoke.yaml"

    def onboard(plan):
        return replace(
            plan,
            execution=replace(plan.execution, namespace="team-runs"),
            deployment=replace(plan.deployment, namespace="team-work"),
            target_cluster=replace(plan.target_cluster, coordination_namespace="coord"),
        )

    monkeypatch.setattr("benchflow.kube.namespaces.configure_plan", onboard)
    runner = CliRunner()
    result = runner.invoke(deploy_group, ["render", source, "-o", str(tmp_path)])
    assert result.exit_code == 0, result.exception
    preview = Path(result.output.strip().splitlines()[-1])
    assert not cluster.writes
    docs = list(yaml.safe_load_all(preview.read_text()))
    monkeypatch.setattr(
        VllmPlatform,
        "render",
        lambda *_: pytest.fail("Apply rerendered a reviewed release"),
    )
    applied = runner.invoke(deploy_group, ["apply", source, "--bundle", str(tmp_path)])
    assert applied.exit_code == 0, applied.exception
    ref = json.loads((tmp_path / "deployment-ref.json").read_text())
    assert ref["namespace"] == "team-runs"
    assert ref["deployment_namespace"] == "team-work"
    assert ref["coordination_namespace"] == "coord"
    for doc in docs:
        obj = deepcopy(
            cluster.object(doc["kind"], doc["metadata"]["name"], "team-work")
        )
        for key in ("uid", "resourceVersion"):
            obj["metadata"].pop(key)
        obj["metadata"]["labels"].pop(life.OBJECT)
        assert obj == doc


def test_offline_preview_requires_no_credentials_and_detects_local_edits(
    cluster, plan, tmp_path, monkeypatch
):
    import yaml

    def no_target(*args, **kwargs):
        pytest.fail("Local vLLM preview opened target credentials")

    monkeypatch.setattr(life, "target_plan", no_target)
    preview = life.render_deployment(plan, tmp_path)
    assert life.render_deployment(plan, tmp_path) == preview
    docs = list(yaml.safe_load_all(preview.read_text()))
    docs[-1]["metadata"]["annotations"] = {"unreviewed": "change"}
    preview.write_text(yaml.safe_dump_all(docs))
    with pytest.raises(ValidationError, match="digest mismatch"):
        life.apply_deployment(plan, reference=tmp_path / "deployment-ref.json")
    assert not cluster.writes


def test_standalone_exclusive_nodes_are_held_through_failed_cleanup(
    cluster, plan, tmp_path, monkeypatch
):
    from benchflow.models import RuntimePlacementSpec
    from benchflow.node_exclusive import (
        NODE_EXCLUSIVE_NODE_LABEL,
        NODE_EXCLUSIVE_RELEASE_LABEL,
        lease_owner,
    )
    from benchflow.platforms import VllmPlatform
    import yaml

    runtime = replace(
        plan.deployment.runtime,
        placement=RuntimePlacementSpec(mode="node-exclusive", spread_pool="gpu"),
    )
    plan = replace(
        plan,
        deployment=replace(plan.deployment, runtime=runtime, namespace="models"),
        target_cluster=replace(plan.target_cluster, coordination_namespace="coord"),
        execution=replace(plan.execution, namespace="pipeline"),
    )
    path = tmp_path / "deployment-ref.json"
    preview = life.render_deployment(plan, tmp_path)
    assert life._PLACEMENT_PLACEHOLDER in preview.read_text()
    monkeypatch.setattr(life, "_registered", lambda plan: True)

    def reserve(scoped):
        life._create_or_get(
            {
                "apiVersion": "coordination.k8s.io/v1",
                "kind": "Lease",
                "metadata": {
                    "name": "node-a",
                    "namespace": "coord",
                    "labels": {
                        NODE_EXCLUSIVE_NODE_LABEL: "gpu-a",
                        NODE_EXCLUSIVE_RELEASE_LABEL: lease_owner(scoped),
                    },
                },
            }
        )
        return scoped

    def admit(namespace, workload_name):
        workload = cluster.object("workload", workload_name, namespace)
        assert workload["metadata"]["ownerReferences"][0]["kind"] == "ConfigMap"
        assert workload["spec"]["podSets"][0]["template"]["spec"]["containers"][0][
            "resources"
        ]["requests"] == {kueue.REMOTE_GPU_RESOURCE: "1"}
        assert life.reserve_owner_nodes(namespace, workload)
        workload["status"] = {"conditions": [{"type": "Admitted", "status": "True"}]}

    monkeypatch.setattr(life, "reserve_nodes", reserve)
    monkeypatch.setattr(kueue, "wait_for_reservation", admit)
    monkeypatch.setattr(
        life,
        "release_nodes",
        lambda scoped: cluster.objects.pop(("lease", "coord", "node-a")),
    )
    monkeypatch.setattr(
        VllmPlatform,
        "render",
        lambda *_: pytest.fail(
            "Should bind saved manifests without touching the guide"
        ),
    )
    ref = life.apply_deployment(plan, reference=path)
    assert ref.node_leases == [
        {"name": "node-a", "node": "gpu-a", "namespace": "coord"}
    ]
    assert cluster.object("workload", ref.reservation, "pipeline")
    docs = list(
        yaml.safe_load_all(
            (tmp_path / "rendered-manifests" / "deployment.yaml").read_text()
        )
    )
    workload = next(d for d in docs if d["kind"] == "Deployment")
    terms = workload["spec"]["template"]["spec"]["affinity"]["nodeAffinity"][
        "requiredDuringSchedulingIgnoredDuringExecution"
    ]["nodeSelectorTerms"]
    assert any(
        e["values"] == ["gpu-a"] for term in terms for e in term["matchExpressions"]
    )
    cluster.fail_delete = True
    with pytest.raises(life.CommandError, match="deletion failure"):
        life.delete_deployment(path)
    assert cluster.object("workload", ref.reservation, "pipeline") and cluster.object(
        "lease", "node-a", "coord"
    )
    cluster.fail_delete = False
    life.delete_deployment(path)
    assert not cluster.object(
        "workload", ref.reservation, "pipeline"
    ) and not cluster.object("lease", "node-a", "coord")


def test_deletion_tracks_role_specific_resources_without_touching_a_foreign_release(
    cluster, plan, tmp_path, monkeypatch
):
    from benchflow.platforms import VllmPlatform

    original = VllmPlatform.documents

    def resources(self, scoped, output):
        release = scoped.deployment.release_name
        return [
            *original(self, scoped, output),
            {
                "apiVersion": "monitoring.coreos.com/v1",
                "kind": "PodMonitor",
                "metadata": {"name": release + "-mooncake", "namespace": "work"},
            },
            {
                "apiVersion": "networking.istio.io/v1alpha3",
                "kind": "EnvoyFilter",
                "metadata": {"name": release + "-log", "namespace": "ingress"},
            },
        ]

    monkeypatch.setattr(VllmPlatform, "documents", resources)
    first, second = [
        life.apply_deployment(plan, reference=tmp_path / n / "deployment-ref.json")
        for n in ("one", "two")
    ]
    life.delete_deployment(tmp_path / "one" / "deployment-ref.json")
    for kind, ns, suffix in [
        ("PodMonitor", "work", "-mooncake"),
        ("EnvoyFilter", "ingress", "-log"),
    ]:
        assert cluster.object(kind, first.release + suffix, ns) is None
        assert cluster.object(kind, second.release + suffix, ns)


@pytest.mark.parametrize(
    "opts,error",
    [
        ({"unknown_feature": 0}, "Unknown llm-d spec.options"),
        ({"storage_offloading": {"storage_events_port": 70000}}, "between 1 and 65535"),
        ({"storage_offloading": {"type": "remote-block"}}, "'pvc' or 'hostPath'"),
        ({"epp_node_name": "My invalid node"}, "Kubernetes node name"),
    ],
)
def test_saved_plans_validate_used_platform_features(plan, opts, error):
    from benchflow.loaders import load_run_plan_data

    raw = plan.to_dict()
    raw["deployment"].update(platform="llm-d", repo_ref="v0.9.0", options=opts)
    with pytest.raises(ValidationError, match=error):
        load_run_plan_data(raw)


def test_deploy_list_uses_control_registry_from_current_workload_context(
    cluster, plan, tmp_path, monkeypatch
):
    from benchflow.kube import namespaces

    for ns in ("team-a", "team-b"):
        scoped = replace(plan, execution=replace(plan.execution, namespace=ns))
        life.apply_deployment(scoped, reference=tmp_path / ns / "deployment-ref.json")
    monkeypatch.setattr(namespaces, "current_namespace", lambda: "team-a")

    def record(namespace, name):
        if (namespace, name) == ("team-a", namespaces.CONFIG_NAME):
            return {"control-namespace": "management"}
        assert (namespace, name) == ("management", namespaces.NAMESPACES_NAME)
        return {"team-a": "true", "team-b": "true"}

    monkeypatch.setattr(namespaces, "config_data", record)
    assert {item["namespace"] for item in life.list_deployments(None)} == {
        "team-a",
        "team-b",
    }
