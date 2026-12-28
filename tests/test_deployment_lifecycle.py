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
        self.resource_deletes = []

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
            self.resource_deletes.append(args)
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
    monkeypatch.setattr(life, "platform_prepare_lock", lambda *_, **kw: nullcontext())
    monkeypatch.setattr(life, "target_plan", lambda plan, **kwargs: nullcontext(plan))

    def no_live(*args, **kwargs):
        pytest.fail("A lifecycle test attempted a real cluster operation")

    monkeypatch.setattr("benchflow.cluster.run_command", no_live)
    monkeypatch.setattr(
        "benchflow.kube.namespaces.current_namespace", lambda: "benchflow"
    )
    monkeypatch.setattr("benchflow.kube.namespaces.config_data", lambda *_: None)
    monkeypatch.setattr(
        "benchflow.platforms.run_command", lambda cmd, **_: state.api(*cmd[1:])
    )
    monkeypatch.setattr("benchflow.llmd_epp.run_json_command", no_live)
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


@pytest.mark.parametrize("operation", ["wait", "delete"])
def test_deployment_cli_rejects_conflicting_owner_selectors(
    cluster, plan, tmp_path, operation, monkeypatch, capsys
):
    from benchflow.cli import main

    path = tmp_path / "deployment-ref.json"
    state = life.apply_deployment(plan, reference=path)
    owner_before = path.read_bytes()
    monkeypatch.setattr(
        life, "_get", lambda *args: pytest.fail("Contacted a conflicting owner")
    )
    arguments = ["deploy", operation, "--deployment-ref", str(path)]
    assert main([*arguments, "different-release"]) != 0
    assert "either a release name or --deployment-ref" in capsys.readouterr().err
    assert main([*arguments, "--namespace", "other-namespace"]) != 0
    error = capsys.readouterr().err
    assert state.namespace in error and "other-namespace" in error
    assert path.read_bytes() == owner_before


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


@pytest.mark.parametrize("damage", ["newer-field", "missing", "digest"])
def test_list_keeps_other_releases_when_one_record_is_unreadable(
    cluster, plan, tmp_path, damage
):
    damaged = life.apply_deployment(plan, reference=tmp_path / "a" / "ref.json")
    healthy = life.apply_deployment(plan, reference=tmp_path / "b" / "ref.json")
    data = cluster.object("configmap", life._owner_name(damaged.release))["data"]
    if damage == "newer-field":
        record = json.loads(data["deployment-ref.json"])
        data["deployment-ref.json"] = json.dumps({**record, "from_a_newer_cli": 1})
    elif damage == "missing":
        del data["deployment-ref.json"]
    else:
        data["run-plan.json"] = data["run-plan.json"].replace("Qwen", "Mistral")

    listed = {item["release"]: item for item in life.list_deployments("benchflow")}
    assert listed[healthy.release] == healthy.to_dict()
    assert listed[damaged.release]["phase"] == "Unreadable"
    assert listed[damaged.release]["namespace"] == "benchflow"
    assert damaged.release in listed[damaged.release]["error"]
    with pytest.raises(ValidationError, match=damaged.release):
        life.plan_for_reference(damaged.release)


def test_platform_recovery_continues_past_a_malformed_operation(cluster):
    def operation(name, **data):
        life._create_or_get(
            {
                "kind": "ConfigMap",
                "metadata": {
                    "name": name,
                    "namespace": "benchflow",
                    "labels": {life.ROLE: "platform-operation"},
                },
                "data": data,
            }
        )

    operation("a-no-reservation", phase="Requested")
    operation(
        "b-bad-plan",
        phase="Requested",
        reservation="b",
        action="setup",
        **{"run-plan.json": '{"kind": "Unknown"}'},
    )
    operation("c-finished", phase="Completed", reservation="c")
    life.recover_platform_operations("benchflow", lambda *_: pytest.fail("submitted"))
    assert ("delete", ("workload", "benchflow", "c")) in cluster.writes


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


def _admitted_workload(plan, metadata=None):
    from benchflow.orchestration.service import render_execution_manifest

    if metadata is None:
        metadata = render_execution_manifest(plan)["metadata"]
    workload = kueue._workload_json(
        namespace=metadata["namespace"],
        cluster_name=kueue.cluster_name_from_plan(plan),
        execution_prefix="run",
        execution_name="run",
        submission_configmap_name="run-submission",
        requested_gpu_count=kueue.requested_gpus(plan),
        priority=plan.execution.priority,
        execution_labels=metadata["labels"],
        execution_annotations=metadata["annotations"],
    )
    workload["metadata"]["name"] = "original"
    workload["status"] = {
        "conditions": [{"type": "Admitted", "status": "True"}],
        "admissionChecks": [
            {"name": kueue.REMOTE_CAPACITY_ADMISSION_CHECK, "state": "Ready"}
        ],
    }
    return life._create_or_get(workload)


def test_pipeline_stages_accept_the_materialized_reservation_for_a_historical_plan(
    cluster, plan, tmp_path, monkeypatch
):
    from benchflow.loaders import load_run_plan_data
    from benchflow.orchestration.service import (
        _materialize_execution_name,
        render_execution_manifest,
    )
    from benchflow.orchestration.tekton import pipeline_parameter

    original = plan.to_dict()
    original["deployment"]["platform"] = "rhaiis"
    original["target_cluster"].update(name="east", kubeconfig_secret="east-access")
    manifest = render_execution_manifest(load_run_plan_data(original))
    manifest["metadata"]["name"] = "run"
    manifest, name = _materialize_execution_name(manifest)
    scoped = load_run_plan_data(json.loads(pipeline_parameter(manifest, "RUN_PLAN")))
    hold = _admitted_workload(scoped, manifest["metadata"])
    monkeypatch.setattr(life, "_registered", lambda _: True)
    monkeypatch.setattr(
        kueue, "reservation_workload_by_execution_name", lambda *_: hold
    )
    monkeypatch.setattr(
        life, "_act_on_platform", lambda action, request, holder: holder
    )
    assert life.platform_operation(scoped, "setup", execution_name=name) == name
    ref = life.apply_deployment(
        scoped, reference=tmp_path / "ref.json", execution_name=name
    )
    assert ref.reservation == hold["metadata"]["name"]


@pytest.mark.parametrize("changed", ["queue", "secret", "setup"])
def test_pipeline_stages_reject_another_reservation_before_recording_or_mutating(
    cluster, plan, tmp_path, monkeypatch, changed
):
    plan.target_cluster.name = "east"
    plan.target_cluster.kubeconfig_secret = "east-access"
    hold = _admitted_workload(plan)
    if changed == "queue":
        plan.target_cluster.name = "west"
    elif changed == "secret":
        plan.target_cluster.kubeconfig_secret = "other-access"
    else:
        plan = single_plan(Path("experiments/smoke/qwen3-06b-llm-d-smoke.yaml"))
        plan.target_cluster.name = "east"
        plan.target_cluster.kubeconfig_secret = "east-access"
    monkeypatch.setattr(life, "_registered", lambda _: True)
    monkeypatch.setattr(
        kueue, "reservation_workload_by_execution_name", lambda *_: hold
    )
    monkeypatch.setattr(
        life, "target_plan", lambda *_: pytest.fail("opened target before admission")
    )
    existing_writes = list(cluster.writes)
    ref = tmp_path / "ref.json"
    with pytest.raises(ValidationError, match="was admitted for a different"):
        life.platform_operation(plan, "setup", execution_name="run")
    with pytest.raises(ValidationError, match="was admitted for a different"):
        life.apply_deployment(plan, reference=ref, execution_name="run")
    assert cluster.writes == existing_writes and not ref.exists()


@pytest.mark.parametrize("cleanup", [True, False])
def test_pipeline_cancellation_holds_until_deleted_or_transferred(
    cluster, plan, tmp_path, monkeypatch, cleanup
):
    plan = replace(plan, stages=replace(plan.stages, cleanup=cleanup))
    workload = _admitted_workload(plan)
    monkeypatch.setattr(life, "_registered", lambda plan: True)
    monkeypatch.setattr(
        kueue, "reservation_workload_by_execution_name", lambda ns, name: workload
    )
    path = tmp_path / "deployment-ref.json"
    ref = life.apply_deployment(plan, reference=path, execution_name="run")
    assert ref.reservation == "original"
    # The model started serving before cancellation, even though the wait task
    # did not get to journal the Serving phase.
    model = next(
        resource for resource in ref.resources if resource["kind"] == "Deployment"
    )
    cluster.object(model["kind"], model["name"])["status"] = {"readyReplicas": 1}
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
    assert actions == []
    job["status"]["admissionChecks"] = [
        {"name": kueue.REMOTE_CAPACITY_ADMISSION_CHECK, "state": "Ready"}
    ]
    life.recover_platform_operations("benchflow", lambda key, func, owner: func(owner))
    assert actions == ["teardown"]
    assert cluster.object("workload", reservation) is None
    # No CLI acknowledged the completed operation. A later request, e.g.
    # following a reinstall, must take a new exclusive hold and act again.
    holds = []

    def admit_and_reconcile(_):
        hold = next(o for (k, _, _), o in cluster.objects.items() if k == "workload")
        holds.append(hold["metadata"]["name"])
        hold["status"] = {
            "conditions": [{"type": "Admitted", "status": "True"}],
            "admissionChecks": [
                {"name": kueue.REMOTE_CAPACITY_ADMISSION_CHECK, "state": "Ready"}
            ],
        }
        life.recover_platform_operations(
            "benchflow", lambda key, func, owner: func(owner)
        )

    monkeypatch.setattr(life.time, "sleep", admit_and_reconcile)
    assert life.platform_operation(plan, "teardown")["phase"] == "Completed"
    assert actions == ["teardown", "teardown"]
    assert holds and holds[0] != reservation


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
    monkeypatch.setenv("BENCHFLOW_NAMESPACE", "team-b")
    assert [item["namespace"] for item in life.list_deployments(None)] == ["team-b"]
    reference = tmp_path / "team-a" / "deployment-ref.json"
    stored = life.plan_for_reference(reference)
    assert stored.execution.namespace == "team-a"
    release = life.list_deployments(None)[0]["release"]
    assert life.plan_for_reference(release).execution.namespace == "team-b"
    with pytest.raises(life.ValidationError, match="belongs to execution namespace"):
        life.plan_for_reference(reference, namespace="team-b")


@pytest.mark.parametrize("finalized_by", ["controller", "pipeline"])
@pytest.mark.parametrize("partial", [True, False])
def test_unready_or_partial_run_cleans_owned_objects_before_releasing_gpu(
    cluster, plan, tmp_path, monkeypatch, finalized_by, partial
):
    """Retaining a healthy model never transfers quota to an unfinished apply."""
    plan = replace(plan, stages=replace(plan.stages, cleanup=False))
    hold = _admitted_workload(plan)
    monkeypatch.setattr(life, "_registered", lambda _p: True)
    monkeypatch.setattr(
        kueue, "reservation_workload_by_execution_name", lambda *_: hold
    )
    path = tmp_path / "deployment-ref.json"
    if partial:
        cluster.fail_kind = "Deployment"
        with pytest.raises(life.CommandError, match="applying"):
            life.apply_deployment(plan, reference=path, execution_name="run")
    else:
        life.apply_deployment(plan, reference=path, execution_name="run")
    if finalized_by == "pipeline":
        life.finalize_deployment(plan, reference=path, execution_name="run")
    else:
        assert not life.reconcile_owner_workload(
            "benchflow", cluster.object("workload", "original")
        )
    assert not life.list_deployments("benchflow")
    assert not cluster.object("workload", "original")
    assert not any(
        kind in {"persistentvolumeclaim", "service", "deployment"}
        for kind, _, _ in cluster.objects
    )
    assert cluster.resource_deletes and all(
        "--cascade=foreground" in argv for argv in cluster.resource_deletes
    )
    assert next(
        i
        for i, (op, key) in enumerate(cluster.writes)
        if op == "delete" and key[0] == "persistentvolumeclaim"
    ) < next(
        i
        for i, (op, key) in enumerate(cluster.writes)
        if op == "delete" and key[0] == "workload"
    )


def test_rhoai_prerequisites_are_ready_before_model_creation(
    cluster, tmp_path, monkeypatch
):
    from benchflow.platforms import RhoaiPlatform
    from benchflow.rhoai_mooncake import mooncake_master_name

    plan = single_plan(
        Path("experiments/smoke/qwen3-06b-rhoai-distributed-default-smoke.yaml")
    )
    model = plan.deployment.target.resource_kind

    def rendered(self, plan, out):
        return [
            {
                "apiVersion": api,
                "kind": kind,
                "metadata": {"name": name, "namespace": ns},
            }
            for api, kind, name, ns in (
                (
                    "gateway.networking.k8s.io/v1",
                    "Gateway",
                    "route",
                    "openshift-ingress",
                ),
                (
                    "apps/v1",
                    "Deployment",
                    mooncake_master_name(plan),
                    plan.deployment.namespace,
                ),
                (
                    "serving.kserve.io/v1alpha1",
                    model,
                    plan.deployment.release_name,
                    plan.deployment.namespace,
                ),
            )
        ]

    monkeypatch.setattr(RhoaiPlatform, "documents", rendered)
    monkeypatch.setattr(RhoaiPlatform, "prepare_apply", lambda *_: None)
    events = []

    def wait_gateway(binary, *, name, namespace, timeout_seconds):
        assert cluster.object("gateway", name, namespace)
        events.append("gateway")

    monkeypatch.setattr(
        "benchflow.rhoai_gateway.wait_for_rhoai_gateway_ready", wait_gateway
    )

    def rollout(argv):
        assert argv[1:3] == ["rollout", "status"] and cluster.object(
            "deployment", argv[3].split("/")[1]
        )
        assert not any(k == model.lower() for k, _, _ in cluster.objects)
        events.append("master")
        if events == ["gateway", "master"]:
            raise life.CommandError("Mooncake rollout pending")

    monkeypatch.setattr("benchflow.platforms.run_command", rollout)
    path = tmp_path / "deployment-ref.json"
    with pytest.raises(life.CommandError, match="Mooncake"):
        life.apply_deployment(plan, reference=path)
    assert not any(k == model.lower() for k, _, _ in cluster.objects)
    ref = life.apply_deployment(plan, reference=path)
    assert cluster.object(model, ref.release)
    assert events == ["gateway", "master", "gateway", "master"]


def test_direct_target_owns_journal_and_relocated_reference_uses_verified_target(
    cluster, plan, tmp_path, monkeypatch
):
    from benchflow import cluster as commands
    from benchflow.kube import target_plan

    credentials = tmp_path / "target.kubeconfig"
    credentials.write_text("test target without any live server")
    target = str(credentials.resolve())
    plan = replace(
        plan,
        target_cluster=replace(plan.target_cluster, kubeconfig=target),
    )
    reference = tmp_path / "operator" / "deployment-ref.json"
    target_is_current = False

    def target_api(*args, **kwargs):
        selected = commands._selected_kubeconfig.get()
        assert selected == target or (target_is_current and selected is None), (
            "A direct target journal or workload was accessed through the unrelated management context",
            args,
        )
        return cluster.api(*args, **kwargs)

    monkeypatch.setattr(life, "_api", target_api)
    monkeypatch.setattr(life, "target_plan", target_plan)
    receipt = life.apply_deployment(plan, reference=reference)
    assert receipt.owner_kubeconfig == target
    assert "test target without" not in reference.read_text()
    assert life.plan_for_reference(reference).deployment.release_name == receipt.release
    assert commands._selected_kubeconfig.get() is None

    credentials.unlink()
    target_is_current = True
    assert life.plan_for_reference(reference).target_cluster.kubeconfig == ""
    life.delete_deployment(reference)
    assert json.loads(reference.read_text())["phase"] == "Deleted"
    assert not cluster.object("configmap", life._owner_name(receipt.release))


def test_profile_platform_commands_select_direct_target_and_journal_no_benchmark(
    cluster, tmp_path, monkeypatch
):
    from click.testing import CliRunner
    from benchflow import cluster as commands
    from benchflow.commands.deployment import platform_group
    from benchflow.kube import target_plan
    from benchflow.platform_state import setup_key_for_plan
    from benchflow.platforms.request import PlatformRequest

    credentials = tmp_path / "target"
    credentials.write_text("local test credential")
    target = str(credentials.resolve())
    calls = []

    def direct_api(*args, **kwargs):
        assert commands._selected_kubeconfig.get() == target
        return cluster.api(*args, **kwargs)

    def act(action, request, holder):
        assert commands._selected_kubeconfig.get() == target
        assert request.target_cluster.coordination_namespace == "platform-ns"
        assert request.metadata.name == "rhoai-distributed-default"
        calls.append((action, setup_key_for_plan(request)))

    def status(binary, ns):
        assert commands._selected_kubeconfig.get() == target
        return {"installed_key": calls[-1][1], "namespace": ns}

    monkeypatch.setattr(life, "_api", direct_api)
    monkeypatch.setattr(life, "target_plan", target_plan)
    monkeypatch.setattr(life, "_act_on_platform", act)
    monkeypatch.setattr("benchflow.platform_state.load_cluster_platform_state", status)
    runner = CliRunner()
    args = [
        "--deployment-profile",
        "rhoai-distributed-default",
        "--metrics-profile",
        "detailed-tracing",
        "--target-kubeconfig",
        target,
        "--namespace",
        "platform-ns",
    ]
    assert (
        runner.invoke(
            platform_group, ["setup", *args], catch_exceptions=False
        ).exit_code
        == 0
    )
    operation = next(iter(cluster.objects.values()))
    saved = json.loads(operation["data"]["run-plan.json"])
    assert "benchmark" not in saved and "stages" not in saved
    assert saved["kind"] == "PlatformRequest"
    assert PlatformRequest.from_dict(saved).to_dict() == saved
    result = runner.invoke(platform_group, ["status", *args], catch_exceptions=False)
    assert json.loads(result.output) == {
        "installed_key": "rhoai:RHOAI-3.5.0|tracing:otel-jaeger",
        "namespace": "platform-ns",
    }
    assert (
        runner.invoke(
            platform_group, ["teardown", *args], catch_exceptions=False
        ).exit_code
        == 0
    )
    assert [action for action, _ in calls] == ["setup", "teardown"]


def test_platform_setup_loads_only_selected_profile_and_optional_tracing(
    tmp_path, cluster
):
    from benchflow.platforms.request import PlatformRequest, request_for_profile

    (tmp_path / "unused.yaml").write_text(
        "kind: DeploymentProfile\nmetadata: {name: unrelated-invalid}\nspec: {platform: invalid}\n"
    )
    (tmp_path / "trace.yaml").write_text(
        "kind: MetricsProfile\nmetadata: {name: trace-only}\n"
        "spec: {tracing: {mode: detailed}, epp_pprof: not-used-by-platform}\n"
    )
    selected = request_for_profile(
        "rhoai-distributed-default",
        action="setup",
        namespace="coord",
        cluster=None,
        target_kubeconfig=None,
        model=None,
        metrics_profile="trace-only",
        profiles_dir=tmp_path,
    )
    saved = selected.to_dict()
    assert selected.metrics.tracing.mode == "detailed"
    assert "model" not in saved and "release_name" not in saved["deployment"]
    assert "prometheus_url" not in saved["metrics"]
    assert PlatformRequest.from_dict(saved).to_dict() == saved
    # Older operation owners always contain an empty model plus the profile name as release.
    saved["model"] = {"name": ""}
    saved["deployment"]["release_name"] = "rhoai-distributed-default"
    recovered = PlatformRequest.from_dict(saved)
    assert recovered.model is None and recovered.metrics.tracing.mode == "detailed"


def test_platform_status_and_teardown_need_only_the_target_and_owned_state(
    cluster, tmp_path, monkeypatch
):
    from click.testing import CliRunner
    from benchflow.commands.deployment import platform_group
    from benchflow.contracts.platform import PlatformTarget
    from benchflow.platforms import request as requests
    from benchflow.toolbox import platform

    monkeypatch.setattr(
        requests, "named_document", lambda *_: pytest.fail("opened a profile catalog")
    )
    credentials = tmp_path / "target-config"
    credentials.touch()
    flags = ["--namespace", "shared", "--target-kubeconfig", str(credentials)]
    state = {
        "installed_key": "rhoai:RHOAI-4.1",
        "setup_state": {"platform": "rhoai", "gateway_managed": True},
    }
    original = deepcopy(state)
    calls = []

    def load(_binary, namespace, *, include_uid=False):
        assert namespace == "shared"
        return {
            **deepcopy(state),
            **({"configmap_uid": "original-install"} if include_uid and state else {}),
        }

    def reset(plan, observed, **_):
        assert plan is None
        calls.append(observed)

    monkeypatch.setattr("benchflow.platform_state.load_cluster_platform_state", load)
    monkeypatch.setattr(platform, "load_cluster_platform_state", load)
    monkeypatch.setattr(platform, "require_any_command", lambda *_: "test-kubectl")
    monkeypatch.setattr(
        platform, "platform_prepare_lock", lambda *_, **__: nullcontext()
    )
    monkeypatch.setattr(platform, "persist_cluster_platform_state", lambda *a: None)
    monkeypatch.setattr(
        platform, "clear_cluster_platform_state", lambda *a: state.clear()
    )
    monkeypatch.setattr(
        "benchflow.platforms.RhoaiPlatform.reset",
        lambda self, *args, **kw: reset(*args, **kw),
    )
    runner = CliRunner()
    status = runner.invoke(platform_group, ["status", *flags], catch_exceptions=False)
    assert json.loads(status.output) == original
    for attempt in range(2):
        before = deepcopy(cluster.objects)
        result = runner.invoke(
            platform_group, ["teardown", *flags], catch_exceptions=False
        )
        assert result.exit_code == 0 and "Completed" in result.output
        if attempt:
            assert "No shared platform" in result.output and cluster.objects == before
    assert calls == [original["setup_state"]]
    owner = next(iter(cluster.objects.values()))
    document = json.loads(owner["data"]["run-plan.json"])
    restored = PlatformTarget.from_dict(document)
    assert restored.to_dict() == document and len(restored.expected_setup_digest) == 64
    assert (
        "model" not in document
        and "deployment" not in document
        and "metrics" not in document
    )
    state.update(installed_key="old", setup_state={"platform": "llm-d"})
    blocked = runner.invoke(platform_group, ["teardown", *flags])
    assert isinstance(blocked.exception, ValidationError) and "gateway" in str(
        blocked.exception
    )
    assert state["installed_key"] == "old"
    before = deepcopy(cluster.objects)
    state["setup_state"] = {"platform": "rhoai", "operator_namespace_created": "false"}
    malformed = runner.invoke(platform_group, ["teardown", *flags])
    assert isinstance(malformed.exception, ValidationError)
    assert "operator_namespace_created" in str(malformed.exception)
    assert cluster.objects == before and calls == [original["setup_state"]]


def test_target_teardown_admits_exclusively_and_preserves_a_replaced_installation(
    cluster, tmp_path, monkeypatch
):
    from click.testing import CliRunner
    from benchflow.commands.deployment import platform_group
    from benchflow.contracts.platform import PlatformTarget
    from benchflow.toolbox import platform

    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "offline"))
    monkeypatch.setattr("benchflow.kube.namespaces.shutil.which", lambda name: name)
    monkeypatch.setattr(
        "benchflow.kube.namespaces.config_data",
        lambda *_: {
            "target.east": json.dumps(
                {
                    "deployment_namespace": "target-jobs",
                    "coordination_namespace": "installed",
                    "secret": "east-access",
                }
            ),
            "workload.east.target-jobs": json.dumps(
                {"target_service_account": "ops-runner"}
            ),
        },
    )
    monkeypatch.setattr(life, "_registered", lambda _: True)
    record = {
        "configmap_uid": "first-install",
        "setup_state": {"platform": "rhoai", "gateway_managed": True},
    }
    monkeypatch.setattr(
        "benchflow.platform_state.load_cluster_platform_state",
        lambda *_, **__: deepcopy(record),
    )
    monkeypatch.setattr(
        platform, "load_cluster_platform_state", lambda *_, **__: deepcopy(record)
    )
    monkeypatch.setattr(platform, "require_any_command", lambda *_: "test-kubectl")
    monkeypatch.setattr(
        platform, "platform_prepare_lock", lambda *_, **__: nullcontext()
    )
    monkeypatch.setattr(
        platform,
        "_reset_platform_for_state",
        lambda *_a, **_kw: pytest.fail("removed a replacement"),
    )
    monkeypatch.setattr(
        platform,
        "clear_cluster_platform_state",
        lambda *_: pytest.fail("cleared a replacement"),
    )
    flags = ["--namespace", "execution", "--cluster", "east"]

    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(life.time, "sleep", interrupt)
    cancelled = CliRunner().invoke(platform_group, ["teardown", *flags])
    assert cancelled.exit_code == 1 and "Aborted" in cancelled.output
    owner = next(o for (k, _, _), o in cluster.objects.items() if k == "configmap")
    hold = next(o for (k, _, _), o in cluster.objects.items() if k == "workload")
    target = PlatformTarget.from_dict(json.loads(owner["data"]["run-plan.json"]))
    assert (
        target.runner_namespace == "target-jobs"
        and target.runner_service_account == "ops-runner"
    )
    assert (
        target.target_cluster.coordination_namespace == "installed"
        and target.target_cluster.kubeconfig_secret == "east-access"
    )
    assert (
        hold["metadata"]["labels"][life.ACTION] == "teardown"
        and hold["metadata"]["labels"][kueue.REQUESTED_GPUS_LABEL] == "0"
    )
    assert kueue.SETUP_KEY_ANNOTATION not in hold["metadata"]["annotations"]
    # Reinstallation can produce the same settings on a different ConfigMap.
    record["configmap_uid"] = "replacement-install"
    hold["status"] = {"conditions": [{"type": "Admitted", "status": "True"}]}
    life.recover_platform_operations(
        "execution", lambda *_: pytest.fail("skipped capacity check")
    )
    hold["status"]["admissionChecks"] = [
        {"name": kueue.REMOTE_CAPACITY_ADMISSION_CHECK, "state": "Ready"}
    ]
    life.recover_platform_operations("execution", lambda _, func, obj: func(obj))
    observed = cluster.object("configmap", owner["metadata"]["name"], "execution")
    assert (
        observed["data"]["phase"] == "Completed"
        and "preserved" in observed["data"]["message"]
    )
    assert not cluster.object("workload", hold["metadata"]["name"], "execution")


def test_profile_platform_recovery_uses_sealed_profile_after_disconnect(
    cluster, tmp_path, monkeypatch
):
    from click.testing import CliRunner
    from benchflow.commands.deployment import platform_group

    profile = tmp_path / "private.yaml"
    profile.write_text(
        "apiVersion: benchflow.io/v1alpha1\nkind: DeploymentProfile\nmetadata: {name: tenant-rhoai}\n"
        "spec: {platform: rhoai, mode: distributed-default, platform_version: RHOAI-4.1}\n"
    )
    monkeypatch.setattr(life, "_registered", lambda plan: True)
    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "offline"))
    monkeypatch.setattr("benchflow.kube.namespaces.shutil.which", lambda binary: binary)

    def registration(namespace, name):
        assert (namespace, name) == ("team-runs", "benchflow-config")
        return {
            "target.east": json.dumps(
                {
                    "secret": "east-access",
                    "coordination_namespace": "gpu-coord",
                    "deployment_namespace": "team-models",
                }
            ),
            "workload.east.team-models": json.dumps(
                {
                    "target_results_pvc": "target-archive",
                    "target_service_account": "gpu-runner",
                }
            ),
        }

    monkeypatch.setattr("benchflow.kube.namespaces.config_data", registration)

    def disconnect(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(life.time, "sleep", disconnect)
    result = CliRunner().invoke(
        platform_group,
        [
            "setup",
            "--deployment-profile",
            "tenant-rhoai",
            "--profiles-dir",
            str(tmp_path),
            "--namespace",
            "team-runs",
            "--cluster",
            "east",
        ],
    )
    assert result.exit_code == 1 and "Aborted" in result.output, result.exception
    profile.unlink()
    job = next(
        item for (kind, _, _), item in cluster.objects.items() if kind == "workload"
    )
    assert (
        job["spec"]["podSets"][0]["template"]["spec"]["containers"][0]["resources"]
        == {}
    )
    job["status"] = {"conditions": [{"type": "Admitted", "status": "True"}]}
    job["status"]["admissionChecks"] = [
        {"name": kueue.REMOTE_CAPACITY_ADMISSION_CHECK, "state": "Ready"}
    ]
    actions = []

    def recovered(action, request, holder):
        assert request.target_cluster.name == "east"
        assert request.target_cluster.kubeconfig_secret == "east-access"
        assert request.resources.target_service_account == "gpu-runner"
        assert request.execution.namespace == "team-runs"
        assert request.target_cluster.coordination_namespace == "gpu-coord"
        assert request.deployment.namespace == "team-models"
        actions.append((action, request.deployment.platform_version))

    monkeypatch.setattr(life, "_act_on_platform", recovered)
    owner = deepcopy(
        next(
            item
            for (kind, _, _), item in cluster.objects.items()
            if kind == "configmap"
        )
    )
    life.recover_platform_operations("team-runs", lambda key, func, owner: func(owner))
    # A worker queued before completion must re-read this generation under its lease.
    life._finish_platform_operation(owner)
    assert actions == [("setup", "RHOAI-4.1")]
    assert not cluster.object("workload", job["metadata"]["name"], "team-runs")


def test_platform_profile_rejects_ambiguous_targets_and_requires_model_only_for_setup(
    cluster, tmp_path
):
    from click.testing import CliRunner
    from benchflow.commands.deployment import platform_group

    runner = CliRunner()
    credentials = tmp_path / "target"
    credentials.touch()
    args = ["--deployment-profile", "rhoai-lmcache-smoke"]
    ambiguous = runner.invoke(
        platform_group,
        ["setup", *args, "--cluster", "east", "--target-kubeconfig", str(credentials)],
    )
    assert isinstance(ambiguous.exception, ValidationError)
    assert "Choose either --cluster or --target-kubeconfig" in str(ambiguous.exception)
    missing = runner.invoke(platform_group, ["setup", *args])
    assert isinstance(missing.exception, ValidationError)
    assert "requires --model" in str(missing.exception)
    assert (
        runner.invoke(
            platform_group, ["status", *args], catch_exceptions=False
        ).exit_code
        == 0
    )
    unknown = runner.invoke(platform_group, ["status", *args, "--cluster", "missing"])
    assert isinstance(unknown.exception, ValidationError)
    assert "not registered" in str(unknown.exception)


def test_standalone_lmcache_setup_preserves_cache_configuration_and_owner_isolation(
    cluster, plan, tmp_path, monkeypatch
):
    from click.testing import CliRunner
    from benchflow.commands.deployment import platform_group
    from benchflow.config.inputs import resolve_inputs
    from benchflow.lmcache import lmcache_documents
    from benchflow.platform_state import setup_key_for_plan

    (tmp_path / "cache.yaml").write_text(
        "apiVersion: benchflow.io/v1alpha1\nkind: DeploymentProfile\nmetadata: {name: tenant-cache}\n"
        "extends: rhoai-lmcache-smoke\nspec: {runtime: {image: registry.invalid/validated-lmcache:1}}\n"
    )
    model = "Qwen/Qwen3-0.6B"
    (full,) = resolve_inputs(
        profiles_dir=tmp_path,
        model=model,
        deployment_profile="tenant-cache",
        benchmark_profile=plan.profiles.benchmark,
    )
    desired = setup_key_for_plan(full)
    assert "|lmcache:" in desired
    actual = []
    monkeypatch.setattr(
        life,
        "setup_platform",
        lambda scoped, **kw: actual.append(scoped),
    )
    result = CliRunner().invoke(
        platform_group,
        [
            "setup",
            "--deployment-profile",
            "tenant-cache",
            "--profiles-dir",
            str(tmp_path),
            "--model",
            model,
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    (standalone,) = actual
    # LMCache intentionally starts a fresh cache when a different release takes
    # ownership. Its DaemonSet must otherwise match the selected experiment.
    assert setup_key_for_plan(standalone) != desired

    def managed_services(request):
        docs = lmcache_documents(request)
        ds = next(doc for doc in docs if doc["kind"] == "DaemonSet")
        owner = ds["spec"]["template"]["metadata"]["annotations"].pop(
            "benchflow.io/cache-owner"
        )
        assert owner == request.deployment.release_name
        return docs

    assert managed_services(standalone) == managed_services(full)


def test_registered_target_rejects_direct_mutations_and_preserves_owned_recovery(
    cluster, plan, tmp_path, monkeypatch
):
    from benchflow.kube.namespaces import (
        TARGET_REGISTRATION_NAME,
        TARGET_REGISTRATION_NAMESPACE,
    )

    credentials = tmp_path / "direct"
    credentials.write_text("test data")
    direct = replace(
        plan, target_cluster=replace(plan.target_cluster, kubeconfig=str(credentials))
    )
    existing = tmp_path / "existing" / "deployment-ref.json"
    life.apply_deployment(direct, reference=existing)
    life._create_or_get(
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {
                "name": TARGET_REGISTRATION_NAME,
                "namespace": TARGET_REGISTRATION_NAMESPACE,
            },
            "data": {
                "target": "west",
                "control": "experiment-control",
                "coordination": "actual-gpu-ns",
            },
        }
    )
    other_namespace = replace(
        direct,
        target_cluster=replace(
            direct.target_cluster, coordination_namespace="different"
        ),
    )
    new = tmp_path / "blocked" / "deployment-ref.json"
    before = len(cluster.writes)
    for request in (direct, other_namespace, plan):
        with pytest.raises(ValidationError, match="--cluster west"):
            life.apply_deployment(request, reference=new)
        for action in ("setup", "teardown"):
            with pytest.raises(ValidationError, match="--cluster west"):
                life.platform_operation(request, action)
    assert len(cluster.writes) == before
    assert not new.exists()
    assert life.platform_status(direct) == {}
    assert life.plan_for_reference(existing).deployment.release_name
    life.delete_deployment(existing)
    assert json.loads(existing.read_text())["phase"] == "Deleted"

    monkeypatch.setattr(
        life,
        "_get",
        lambda *args, **kw: (_ for _ in ()).throw(life.CommandError("Forbidden")),
    )
    with pytest.raises(
        life.CommandError,
        match="get on ConfigMap kube-public/benchflow-target-registration",
    ):
        life.platform_operation(direct, "setup")


def test_profile_deploy_review_reserves_capacity_and_recovers_without_catalog(
    cluster, tmp_path, monkeypatch
):
    """Review, admit, probe inside a remote cluster, and delete one profile-only release."""
    import yaml
    from click.testing import CliRunner
    from benchflow.commands.deployment import deploy_group
    from benchflow.commands.model import probe_command
    from benchflow.contracts.deployment import DeploymentRequest
    from benchflow.kube import executors, namespaces
    from benchflow.platforms import VllmPlatform

    profiles = tmp_path / "profiles"
    profiles.mkdir()
    profile = profiles / "custom.yaml"
    profile.write_text(
        "kind: DeploymentProfile\nmetadata: {name: tenant-vllm}\nextends: vllm\n"
        "spec: {runtime: {replicas: 2, tensor_parallelism: 3}}\n"
    )
    for kind in ("DeploymentProfile", "BenchmarkProfile", "MetricsProfile"):
        (profiles / f"unused-{kind}.yaml").write_text(
            f"kind: {kind}\nmetadata: {{name: unused}}\nextends: nonexistent\nspec: {{}}"
        )
    registration = {
        "target.east": json.dumps(
            {
                "secret": "east-access",
                "deployment_namespace": "gpu-models",
                "coordination_namespace": "gpu-platform",
            }
        ),
        "workload.east.gpu-models": json.dumps(
            {
                "models_pvc": "east-models",
                "target_results_pvc": "east-artifacts",
                "target_service_account": "east-runner",
            }
        ),
    }

    def config(namespace, name):
        assert (namespace, name) == ("team-runs", namespaces.CONFIG_NAME)
        return registration

    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "fake-management"))
    monkeypatch.setattr(namespaces.shutil, "which", lambda binary: binary)
    monkeypatch.setattr(namespaces, "config_data", config)
    cluster.objects["clusterqueue", "", "east"] = {"metadata": {"name": "east"}}
    queues = []
    monkeypatch.setattr(
        kueue, "ensure_queue_registration", lambda ns, name: queues.append((ns, name))
    )
    reservations = []

    def admit(*, namespace, workload_name):
        workload = cluster.object("workload", workload_name, namespace)
        assert (
            workload["metadata"]["labels"][kueue.TARGET_KUBECONFIG_SECRET_LABEL]
            == "east-access"
        )
        assert workload["spec"]["queueName"] == "east"
        assert (
            workload["spec"]["podSets"][0]["template"]["spec"]["containers"][0][
                "resources"
            ]["requests"][kueue.REMOTE_GPU_RESOURCE]
            == "6"
        )
        reservations.append(workload_name)

    monkeypatch.setattr(kueue, "wait_for_reservation", admit)
    runner = CliRunner()
    bundle = tmp_path / "run"
    options = [
        "--deployment-profile",
        "tenant-vllm",
        "--model",
        "My/Model_A",
        "--profiles-dir",
        str(profiles),
        "--cluster",
        "east",
        "--namespace",
        "team-runs",
    ]
    reviewed = runner.invoke(
        deploy_group, ["render", *options, "-o", str(bundle)], catch_exceptions=False
    )
    assert reviewed.exit_code == 0
    docs = list(
        yaml.safe_load_all(Path(reviewed.output.strip().splitlines()[-1]).read_text())
    )
    assert not cluster.writes
    assert all(
        "benchflow.io/experiment" not in doc["metadata"]["labels"] for doc in docs
    )
    monkeypatch.setattr(
        VllmPlatform,
        "render",
        lambda *_: pytest.fail("A reviewed deployment was rerendered"),
    )
    applied = runner.invoke(
        deploy_group,
        ["apply", *options, "--bundle", str(bundle)],
        catch_exceptions=False,
    )
    assert applied.exit_code == 0
    path = bundle / "deployment-ref.json"
    ref = json.loads(path.read_text())
    assert reservations == [ref["reservation"]] and queues == [("team-runs", "east")]
    assert (
        ref["deployment_namespace"] == "gpu-models"
        and ref["coordination_namespace"] == "gpu-platform"
    )
    owner = cluster.object("configmap", life._owner_name(ref["release"]), "team-runs")
    raw = json.loads(owner["data"]["run-plan.json"])
    assert raw["kind"] == "DeploymentRequest"
    assert raw["deployment_profile"] == "tenant-vllm" and raw["metrics_profile"] is None
    assert not {"profiles", "benchmark", "metrics", "stages", "mlflow"} & raw.keys()
    assert ref["phase"] == "Applied"
    profile.unlink()
    recovered = life.plan_for_reference(ref["release"], namespace="team-runs")
    assert isinstance(recovered, DeploymentRequest) and recovered.to_dict() == raw
    assert recovered.resources.target_service_account == "east-runner"
    assert recovered.deployment.model_storage.pvc_name == "east-models"
    assert (
        recovered.deployment.target.base_url
        == f"http://{ref['release']}.gpu-models.svc.cluster.local:8000"
    )

    monkeypatch.setattr(
        "benchflow.commands.deployment.target_plan", lambda plan: nullcontext(plan)
    )
    monkeypatch.setattr(VllmPlatform, "wait_ready", lambda self, plan, timeout: None)
    monkeypatch.setattr(executors, "target_plan", lambda plan: nullcontext(plan))
    monkeypatch.delenv("BENCHFLOW_TARGET_JOB", raising=False)
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    probe_calls = []

    def target_job(plan, *, job_kind, args, **kwargs):
        assert (
            job_kind == "endpoint-probe"
            and plan.target_cluster.kubeconfig_secret == "east-access"
        )
        assert args[:2] == ["internal", "probe"]
        payload = json.loads(args[args.index("--run-plan-json") + 1])
        assert payload["kind"] == "DeploymentRequest"
        assert (
            not payload["target_cluster"]["kubeconfig_secret"]
            and not payload["target_cluster"]["kubeconfig"]
        )
        with monkeypatch.context() as worker:
            worker.setenv("BENCHFLOW_TARGET_JOB", "1")
            worker.setattr(
                executors,
                "wait_for_endpoint",
                lambda **kw: probe_calls.append(kw["target_url"]),
            )
            worker.setattr(
                executors,
                "wait_for_completions",
                lambda **kw: probe_calls.append(kw["model_name"]),
            )
            assert (
                runner.invoke(probe_command, args[2:], catch_exceptions=False).exit_code
                == 0
            )

    monkeypatch.setattr(executors, "run_remote_job", target_job)
    assert (
        runner.invoke(
            deploy_group,
            ["wait", "--deployment-ref", str(path)],
            catch_exceptions=False,
        ).exit_code
        == 0
    )
    assert probe_calls == [recovered.deployment.target.base_url, "My/Model_A"]
    assert json.loads(path.read_text())["phase"] == "Serving"
    assert (
        runner.invoke(
            deploy_group,
            ["delete", ref["release"], "--namespace", "team-runs"],
            catch_exceptions=False,
        ).exit_code
        == 0
    )
    assert not cluster.object("workload", ref["reservation"], "team-runs")
    assert not cluster.object(
        "configmap", life._owner_name(ref["release"]), "team-runs"
    )


def test_profile_deploy_direct_target_uses_its_owner_and_registration_marker(
    cluster, tmp_path, monkeypatch
):
    from click.testing import CliRunner
    from benchflow import cluster as commands
    from benchflow.commands.deployment import deploy_group
    from benchflow.kube import target_plan

    credentials = tmp_path / "target"
    credentials.write_text("test data")
    target = str(credentials.resolve())

    def direct_api(*args, **kwargs):
        assert commands._selected_kubeconfig.get() == target
        return cluster.api(*args, **kwargs)

    monkeypatch.setattr(life, "_api", direct_api)
    monkeypatch.setattr(life, "target_plan", target_plan)
    flags = [
        "--model",
        "A/B",
        "--deployment-profile",
        "vllm",
        "--target-kubeconfig",
        target,
        "--namespace",
        "standalone",
    ]
    runner = CliRunner()
    bundle = tmp_path / "result"
    assert (
        runner.invoke(
            deploy_group,
            ["apply", *flags, "--bundle", str(bundle)],
            catch_exceptions=False,
        ).exit_code
        == 0
    )
    path = bundle / "deployment-ref.json"
    ref = json.loads(path.read_text())
    assert ref["owner_kubeconfig"] == target
    assert (
        not ref["reservation"]
        and ref["namespace"] == ref["deployment_namespace"] == "standalone"
    )
    cluster.objects[
        "configmap", life.TARGET_REGISTRATION_NAMESPACE, life.TARGET_REGISTRATION_NAME
    ] = {"data": {"target": "east", "control": "management"}}
    with pytest.raises(ValidationError, match="--cluster east"):
        runner.invoke(
            deploy_group,
            ["apply", *flags, "--bundle", str(tmp_path / "blocked")],
            catch_exceptions=False,
        )
    assert life.plan_for_reference(path).deployment_profile == "vllm"
    assert (
        runner.invoke(
            deploy_group,
            ["delete", "--deployment-ref", str(path)],
            catch_exceptions=False,
        ).exit_code
        == 0
    )
    assert json.loads(path.read_text())["phase"] == "Deleted"


def test_deployment_metrics_enable_only_serving_instrumentation(tmp_path, cluster):
    from benchflow.config.deployment import request_for_deployment
    from benchflow.loaders import load_deployment_source
    from benchflow.platform_state import setup_key_for_plan
    from benchflow.tracing import tracing_environment

    profile = request_for_deployment(
        "rhoai-distributed-default-tracing",
        model="Org/Model",
        metrics_profile="detailed-tracing",
    )
    assert (
        profile.metrics_profile == "detailed-tracing"
        and profile.metrics.tracing.enabled()
    )
    assert setup_key_for_plan(profile).endswith("|tracing:otel-jaeger")
    assert "prometheus_url" not in profile.to_dict()["instrumentation"]
    assert load_deployment_source(profile.to_dict()).to_dict() == profile.to_dict()
    assert (
        "benchflow.experiment="
        not in tracing_environment(profile, "vllm")["OTEL_RESOURCE_ATTRIBUTES"]
    )
    (tmp_path / "trace-only.yaml").write_text(
        "kind: MetricsProfile\nmetadata: {name: trace-only}\n"
        "spec: {tracing: {mode: detailed, sample_ratio: 0.7}}\n"
    )
    instrumented = request_for_deployment(
        "rhoai-distributed-default-tracing",
        model="Org/Model",
        profiles_dir=tmp_path,
        metrics_profile="trace-only",
    )
    assert instrumented.metrics.tracing.sample_ratio == 0.7
    assert (
        load_deployment_source(instrumented.to_dict()).to_dict()
        == instrumented.to_dict()
    )
    with pytest.raises(ValidationError, match="tracing is currently supported"):
        request_for_deployment(
            "vllm", model="Org/Model", metrics_profile="detailed-tracing"
        )
    with pytest.raises(ValidationError, match="--model"):
        request_for_deployment("vllm", model=" ")
    with pytest.raises(ValidationError, match="Choose either --cluster"):
        request_for_deployment(
            "vllm", model="Org/Model", cluster="east", target_kubeconfig=tmp_path
        )
    with pytest.raises(ValidationError, match="not registered"):
        request_for_deployment("vllm", model="Org/Model", cluster="absent")


def test_llmd_hostpath_renders_scc_ranges_only_from_the_selected_target(
    cluster, monkeypatch, tmp_path
):
    """Two clusters can assign different UIDs to the same namespace."""
    import yaml
    from benchflow import cluster as commands
    from benchflow.config.deployment import request_for_deployment
    from benchflow.deploy import llmd
    from benchflow.kube import target_plan
    from benchflow.platforms import LlmdPlatform

    credentials = [tmp_path / "east", tmp_path / "west"]
    uid_ranges = {str(path): 100000 + i * 10000 for i, path in enumerate(credentials)}
    calls = []

    def describe(argv):
        selected = commands._selected_kubeconfig.get()
        assert (
            selected in uid_ranges
        ), "A render inspected the control cluster's namespace"
        assert argv[1:] == ["get", "namespace", "work", "-o", "json"]
        calls.append(selected)
        return {
            "metadata": {
                "annotations": {
                    "openshift.io/sa.scc.uid-range": f"{uid_ranges[selected]}/10000",
                    "openshift.io/sa.scc.supplemental-groups": f"{uid_ranges[selected]}/10000",
                    "openshift.io/sa.scc.mcs": "s0:c10,c11",
                }
            }
        }

    def model_docs(self, request, output):
        container = {"name": "model"}
        pod = {"containers": [container]}
        llmd._apply_runtime_pod_customizations(container, pod, request)
        return [
            {
                "apiVersion": "v1",
                "kind": "Pod",
                "metadata": {"name": request.deployment.release_name},
                "spec": pod,
            }
        ]

    monkeypatch.setattr(life, "target_plan", target_plan)
    monkeypatch.setattr(llmd, "run_json_command", describe)
    monkeypatch.setattr(llmd, "require_any_command", lambda *_: "kubectl")
    monkeypatch.setattr(LlmdPlatform, "documents", model_docs)
    for path in credentials:
        path.touch()
        request = request_for_deployment(
            "llm-d-optimized-baseline-scalability-nvme-offload",
            model="Org/Model",
            namespace="work",
            target_kubeconfig=path,
        )
        manifest = life.render_deployment(request, tmp_path / f"bundle-{path.name}")
        rendered = yaml.safe_load(manifest.read_text())
        assert rendered["spec"]["serviceAccountName"] == "benchflow-hostpath-runtime"
        assert rendered["spec"]["securityContext"]["runAsUser"] == uid_ranges[str(path)]
    assert calls == list(uid_ranges)


@pytest.mark.parametrize("metrics", ["", "deployment-tracing"])
def test_reference_benchmark_without_a_collector_has_an_explicit_empty_url(
    plan, metrics
):
    from benchflow.loaders import load_run_plan_data

    raw = plan.to_dict()
    raw["profiles"]["metrics"] = metrics
    raw["metrics"]["prometheus_url"] = ""
    raw["stages"].update(
        download=False, deploy=False, benchmark=True, collect=False, cleanup=False
    )
    assert load_run_plan_data(raw).to_dict() == raw
    for stage in raw["stages"]:
        raw["stages"][stage] = not raw["stages"][stage]
        with pytest.raises(
            ValidationError, match="profiles.metrics|metrics.prometheus_url"
        ):
            load_run_plan_data(raw)
        raw["stages"][stage] = not raw["stages"][stage]
    del raw["metrics"]["prometheus_url"]
    with pytest.raises(ValidationError, match="metrics.prometheus_url"):
        load_run_plan_data(raw)
    del raw["profiles"]["metrics"]
    with pytest.raises(ValidationError, match="profiles.metrics"):
        load_run_plan_data(raw)


@pytest.fixture
def dra_target(monkeypatch):
    from benchflow import rhoai_gateway as gateway
    from benchflow.platforms import RhoaiPlatform, rhoai_dra

    seen = []

    def select(plan):
        seen.append((plan.deployment.namespace, plan.deployment.release_name))
        return [plan.deployment.options["gpu_claim"]["nodes"][-1]]

    monkeypatch.setattr(rhoai_dra, "wait_for_gpu_nodes", select)
    monkeypatch.setattr(
        gateway,
        "load_rhoai_gateway_configuration",
        lambda _: gateway.RhoaiGatewayConfiguration(
            "openshift-ingress", "test", {}, {"hostname": "test.example.net"}
        ),
    )
    monkeypatch.setattr(RhoaiPlatform, "after_create", lambda *args: None)
    monkeypatch.setattr(
        "benchflow.deploy.rhoai._require_rhoai_inference_pool_api", lambda _: None
    )
    monkeypatch.setattr(
        "benchflow.cleanup.rhoai.run_json_command", lambda argv: {"items": []}
    )
    return seen


def test_dra_preview_apply_retry_and_owned_cleanup(cluster, tmp_path, dra_target):
    import yaml
    from benchflow.config.deployment import request_for_deployment

    source = request_for_deployment(
        "rhoai-mooncake-cephfs-nemotron253-multinode",
        model="nvidia/model",
        namespace="benchflow",
    )
    source.deployment.runtime.replicas = 1
    claim = source.deployment.options["gpu_claim"]
    selected = claim["nodes"][1]
    seen = dra_target
    bundle = tmp_path / "retained"
    preview = life.render_deployment(source, bundle)
    serving = next(
        obj
        for obj in yaml.safe_load_all(preview.read_text())
        if obj["kind"] == "LLMInferenceService"
    )
    assert "benchflow.io/selected-gpu-nodes" not in serving["metadata"].get(
        "annotations", {}
    )
    assert not seen
    reference = bundle / "deployment-ref.json"
    cluster.fail_kind = "LLMInferenceService"
    with pytest.raises(life.CommandError, match="simulated"):
        life.apply_deployment(source, reference=reference)
    ref = json.loads(reference.read_text())
    assert ref["dra_nodes"] == [selected]
    assert seen == [(source.deployment.namespace, ref["release"])]
    pvc = next(r for r in ref["resources"] if r["kind"] == "PersistentVolumeClaim")
    assert pvc["name"] != source.deployment.runtime.pvc_mounts[0].claim_name
    # Recover the exact admitted placement and owned PVC after losing local rendered bytes.
    (bundle / "rendered-manifests/deployment.yaml").unlink()
    cluster.fail_kind = ""
    second = life.apply_deployment(source, reference=reference)
    assert second.dra_nodes == [selected] and len(seen) == 1
    actual = cluster.object("llminferenceservice", second.release)
    assert (
        actual["metadata"]["annotations"]["benchflow.io/selected-gpu-nodes"] == selected
    )
    assert (
        cluster.object("persistentvolumeclaim", pvc["name"])["metadata"]["uid"]
        == pvc["uid"]
    )
    recovered = life.plan_for_reference(reference)
    assert recovered.deployment.options["gpu_claim"] == claim
    life.delete_deployment(reference)
    assert cluster.object("persistentvolumeclaim", pvc["name"]) is None


def test_dra_scratch_cleanup_resumes_after_serving_pods_are_gone(
    cluster, tmp_path, dra_target, monkeypatch
):
    from benchflow.config.deployment import request_for_deployment

    source = request_for_deployment(
        "rhoai-native-nvme-nemotron253-multinode",
        model="nvidia/model",
        namespace="tenant-models",
    )
    reference = tmp_path / "retained/deployment-ref.json"
    ref = life.apply_deployment(source, reference=reference)
    waits = []

    def api(*args, **kwargs):
        if args[0] == "wait":
            assert args[1].startswith("job/bflow-clean-")
            job = cluster.object("job", args[1].split("/")[1], ref.deployment_namespace)
            waits.append(job["metadata"]["uid"])
            pod = job["spec"]["template"]["spec"]
            assert pod["nodeSelector"] == {"kubernetes.io/hostname": ref.dra_nodes[0]}
            assert (
                pod["serviceAccountName"]
                == source.deployment.runtime.service_account_name
            )
            assert pod["containers"][0]["image"] == source.deployment.runtime.image
            assert pod["containers"][0]["volumeMounts"][0]["subPath"] == ref.release
            assert (
                cluster.object(
                    "llminferenceservice", ref.release, ref.deployment_namespace
                )
                is None
            )
            if len(waits) == 1:
                raise life.CommandError("lost connection while cleaning")
            return CompletedProcess(args, 0, "", "")
        return cluster.api(*args, **kwargs)

    monkeypatch.setattr(life, "_api", api)
    with pytest.raises(life.CommandError, match="lost connection"):
        life.delete_deployment(reference)
    assert json.loads(reference.read_text())["dra_cleanup_pending"]
    life.delete_deployment(reference)
    assert len(waits) == 2 and waits[1] == waits[0]
    assert json.loads(reference.read_text())["phase"] == "Deleted"


def test_public_deploy_apply_and_delete_preserve_preloaded_model_claim(
    cluster, tmp_path
):
    from click.testing import CliRunner
    from benchflow.cli import cli

    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "existing.yaml").write_text(
        "kind: DeploymentProfile\nmetadata: {name: existing-model}\nextends: vllm\n"
        "spec: {model_storage: {pvc_name: research.weights, cache_dir: /, model_subpath: ., mount_path: /weights}}\n"
    )
    ctx = tmp_path / "direct.conf"
    ctx.write_text("local fake")
    claim = {
        "metadata": {
            "name": "research.weights",
            "namespace": "gpu-models",
            "uid": "pre-existing",
            "annotations": {"owner": "tenant"},
        }
    }
    cluster.objects["persistentvolumeclaim", "gpu-models", "research.weights"] = (
        deepcopy(claim)
    )
    bundle = tmp_path / "release"
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "deploy",
            "apply",
            "--model",
            "org/model",
            "--deployment-profile",
            "existing-model",
            "--profiles-dir",
            str(profiles),
            "--namespace",
            "gpu-models",
            "--target-kubeconfig",
            str(ctx),
            "--bundle",
            str(bundle),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    ref = bundle / "deployment-ref.json"
    record = json.loads(ref.read_text())
    resource = next(
        entry for entry in record["resources"] if entry["kind"] == "Deployment"
    )
    runtime = cluster.object("deployment", resource["name"], "gpu-models")["spec"][
        "template"
    ]["spec"]
    assert (
        runtime["volumes"][0]["persistentVolumeClaim"]["claimName"]
        == "research.weights"
    )
    assert "--model=/weights/" in runtime["containers"][0]["args"]
    assert all(
        entry["kind"] != "PersistentVolumeClaim" for entry in record["resources"]
    )
    result = runner.invoke(cli, ["deploy", "delete", str(ref)], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert (
        cluster.object("persistentvolumeclaim", "research.weights", "gpu-models")
        == claim
    )
