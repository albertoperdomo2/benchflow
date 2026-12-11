"""Exercise two independent Kueue control planes against one in-memory target API."""

import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from subprocess import CompletedProcess
from threading import Barrier, Lock

import pytest

from benchflow import cluster, kueue
from benchflow.kube import admission
from benchflow.kube.admission import GpuUsage, TargetAdmission


class Target:
    def __init__(self):
        self.data = {}
        self.version = 1
        self.lock = Lock()
        self.conflicts = 0
        self.credentials = set()
        self.race = None

    def get(self, argv):
        assert argv[1:] == [
            "get",
            "configmap",
            admission.ADMISSION_NAME,
            "-n",
            "gpu-system",
            "-o",
            "json",
        ]
        with self.lock:
            self.credentials.add(cluster._selected_kubeconfig.get())
            return {
                "metadata": {"resourceVersion": str(self.version)},
                "data": dict(self.data),
            }

    def patch(self, argv, **kwargs):
        assert argv[1:8] == [
            "patch",
            "configmap",
            admission.ADMISSION_NAME,
            "-n",
            "gpu-system",
            "--type=merge",
            "-p",
        ]
        patch = json.loads(argv[-1])
        if self.race and patch["metadata"]["resourceVersion"] == self.race[1]:
            self.race[0].wait(timeout=8)
        with self.lock:
            if patch["metadata"]["resourceVersion"] != str(self.version):
                self.conflicts += 1
                return CompletedProcess(argv, 1, "", "Error from server (Conflict)")
            for key, value in patch["data"].items():
                if value is None:
                    self.data.pop(key, None)
                else:
                    self.data[key] = value
            self.version += 1
        return CompletedProcess(argv, 0, "patched", "")

    def grants(self):
        return {
            key[5:]: json.loads(value)
            for key, value in self.data.items()
            if key.startswith("held.")
        }


@pytest.fixture
def target(monkeypatch, tmp_path):
    api = Target()
    monkeypatch.setattr(admission, "require_any_command", lambda *_: "oc")
    monkeypatch.setattr(admission, "run_json_command", api.get)
    monkeypatch.setattr(admission, "run_command", api.patch)

    def credential(namespace, secret):
        assert (namespace, secret) == ("management", "west-access")
        path = tmp_path / "west-access"
        path.write_text("test credential")
        return path

    monkeypatch.setattr(kueue, "_kubeconfig_path_for_secret", credential)
    monkeypatch.setattr(kueue, "_reserve_node_exclusive_workload", lambda *_: None)
    monkeypatch.setattr(kueue, "_protect_target_workload", lambda *_: None)
    monkeypatch.setattr(kueue, "discover_cluster_gpu_capacity", lambda _: 8)
    monkeypatch.setattr(kueue, "discover_live_gpu_usage", lambda _: GpuUsage())
    monkeypatch.setattr(kueue, "_workload_status", lambda *_: None)

    def status(ns, workload, *, state, **kwargs):
        assert ns == workload["metadata"]["namespace"]
        workload["status"]["admissionChecks"] = [
            {"name": kueue.REMOTE_CAPACITY_ADMISSION_CHECK, "state": state}
        ]

    monkeypatch.setattr(kueue, "_patch_workload_check", status)
    return api


def workload(
    uid,
    queue="local",
    *,
    gpus=4,
    setup="vllm",
    teardown=False,
    created="01",
    release="",
):
    labels = {kueue.CLUSTER_QUEUE_LABEL: queue, kueue.REQUESTED_GPUS_LABEL: str(gpus)}
    if queue != "local":
        labels[kueue.TARGET_KUBECONFIG_SECRET_LABEL] = "west-access"
    if release:
        labels.update(
            {
                admission.POD_RELEASE: release,
                admission.RELEASE_NAMESPACE: "shared-models",
            }
        )
    if teardown:
        labels["benchflow.io/action"] = "teardown"
    return {
        "metadata": {
            "name": "reservation-" + uid,
            "uid": uid,
            "namespace": "team",
            "labels": labels,
            "annotations": {kueue.SETUP_KEY_ANNOTATION: setup},
            "creationTimestamp": created,
        },
        "status": {"admission": {"clusterQueue": queue}},
    }


def reconcile(queue, workloads, retired=()):
    local = queue == "local"
    kueue._reconcile_target(
        "on-target" if local else "management",
        queue,
        {
            "coordination_namespace": "gpu-system",
            "authority_uid": "uid-" + queue,
            "secret": "" if local else "west-access",
        },
        workloads,
        set(retired),
    )


def test_two_controllers_admit_compatible_work_and_account_for_unstarted_pods(
    target, tmp_path, monkeypatch
):
    first = workload("first", "west", release="model-a")
    second = workload("second", release="model-b")
    excess = workload("third", gpus=1)
    reconcile("west", [first])
    reconcile("local", [second, excess])
    assert set(target.grants()) == {"first", "second"}
    assert kueue.remote_capacity_ready(first) and kueue.remote_capacity_ready(second)
    assert not kueue.remote_capacity_ready(excess)
    assert target.credentials == {None, str(tmp_path / "west-access")}
    assert not (tmp_path / "west-access").exists()
    assert {target.data["ready.uid-local"], target.data["ready.uid-west"]} == {"v1"}

    # Independent API snapshots can report pods from the remote grant and a
    # non-BenchFlow tenant while the local workload has not started yet.
    reconcile("local", [], ["second"])
    monkeypatch.setattr(
        kueue,
        "discover_live_gpu_usage",
        lambda _: GpuUsage(6, {("shared-models", "model-a"): 4}),
    )
    clash = workload("clash", gpus=1, release="model-a")
    small = workload("small", gpus=2, created="02")
    more = workload("more", gpus=1, created="03")
    reconcile("local", [clash, small, more])
    assert set(target.grants()) == {"first", "small"}
    assert not kueue.remote_capacity_ready(clash) and not kueue.remote_capacity_ready(
        more
    )


def test_atomic_claim_rechecks_competing_controller_after_conflict(target):
    a = TargetAdmission("gpu-system", "uid-local", None)
    b = TargetAdmission("gpu-system", "uid-west", None)
    for gate in (a, b):
        gate.sync({}, {}, {}, set(), lambda *_: None, lambda *_, **__: False)
    target.race = Barrier(2), str(target.version)

    def reserve(gate, name):
        request = kueue._physical_request(gate.authority, workload(name, gpus=8))
        return gate.reserve(request, 8, GpuUsage())

    with ThreadPoolExecutor(2) as threads:
        futures = [threads.submit(reserve, a, "a"), threads.submit(reserve, b, "b")]
        result = [future.result(timeout=12) for future in futures]
    assert target.conflicts == 1
    assert len(target.grants()) == 1 and result.count("") == 1
    assert "0/8 GPU(s) free" in next(reason for reason in result if reason)


def test_teardown_blocks_new_arrivals_across_planes_including_zero_gpu_and_retained_work(
    target,
):
    retained = workload("retained", "west", created="01")
    stop = workload("teardown", gpus=0, teardown=True, created="02", setup="")
    reader = workload("reader", "west", gpus=0, created="03")
    reconcile("west", [retained])
    reconcile("local", [stop])
    assert "waiting.teardown" in target.data
    reconcile("west", [retained, reader])
    assert set(target.grants()) == {"retained"}
    reconcile("west", [reader], ["retained"])
    reconcile("local", [stop])
    assert set(target.grants()) == {"teardown"}
    reconcile("west", [reader])
    assert not kueue.remote_capacity_ready(reader)
    reconcile("local", [], ["teardown"])
    reconcile("west", [reader])
    assert set(target.grants()) == {"reader"}
    incompatible = workload("incompatible", gpus=0, setup="llmd")
    reconcile("local", [incompatible])
    assert not kueue.remote_capacity_ready(incompatible)


def test_upgrade_adopts_ready_reservations_before_ack_and_preserves_unobserved_owner(
    target, monkeypatch
):
    legacy = workload("legacy", "west", gpus=8)
    legacy["status"]["conditions"] = [{"type": "Admitted", "status": "True"}]
    reconcile("west", [legacy])
    assert target.data["ready.uid-west"] == "v1" and "legacy" in target.grants()
    monkeypatch.setattr(kueue, "_workload_status", lambda ns, name: legacy)
    reconcile("west", [])
    reconcile("local", [workload("new")])
    assert set(target.grants()) == {"legacy"}
    replacement = deepcopy(legacy)
    replacement["metadata"]["uid"] = "replacement"
    monkeypatch.setattr(kueue, "_workload_status", lambda ns, name: replacement)
    reconcile("west", [])
    assert target.grants() == {}


def test_lost_ready_response_retries_same_grant_and_denied_placement_returns_it(
    target, monkeypatch
):
    job = workload("a")
    patch = kueue._patch_workload_check

    def lost(*args, **kwargs):
        raise cluster.CommandError("connection lost during status write")

    monkeypatch.setattr(kueue, "_patch_workload_check", lost)
    with pytest.raises(cluster.CommandError, match="connection lost"):
        reconcile("local", [job])
    assert set(target.grants()) == {"a"}
    monkeypatch.setattr(kueue, "_patch_workload_check", patch)
    reconcile("local", [job])
    assert set(target.grants()) == {"a"} and kueue.remote_capacity_ready(job)
    monkeypatch.setattr(kueue, "_reserve_node_exclusive_workload", lambda *_: False)
    reconcile("west", [workload("b", "west")])
    assert set(target.grants()) == {"a"}
    target.data["draining.uid-west"] = "v1"
    with pytest.raises(cluster.CommandError, match="being removed"):
        reconcile("west", [workload("b", "west")])
    assert set(target.grants()) == {"a"}


def test_status_update_is_bound_to_physical_workload_uid_and_resource_version(
    monkeypatch,
):
    item = workload("first")
    item["metadata"]["resourceVersion"] = "75"
    item["status"]["admissionChecks"] = [{"name": "other", "state": "Pending"}]
    recorded = []
    monkeypatch.setattr(kueue, "require_any_command", lambda *_: "oc")
    monkeypatch.setattr(
        kueue, "run_command", lambda argv, **_: recorded.append(json.loads(argv[-1]))
    )
    kueue._patch_workload_check("team", item, state="Ready", message="granted")
    assert recorded[0]["metadata"] == {"uid": "first", "resourceVersion": "75"}
    assert recorded[0]["status"]["admissionChecks"][0] == {
        "name": "other",
        "state": "Pending",
    }


def test_controller_adds_its_finalizer_once_and_uses_the_returned_version(monkeypatch):
    item = workload("first")
    meta = item["metadata"]
    meta.update(resourceVersion="12", finalizers=["another.controller/cleanup"])
    calls = []

    def patch(argv):
        body = json.loads(argv[argv.index("-p") + 1])
        calls.append(body["metadata"])
        return {"metadata": {**meta, **body["metadata"], "resourceVersion": "13"}}

    monkeypatch.setattr(kueue, "require_any_command", lambda *_: "oc")
    monkeypatch.setattr(kueue, "run_json_command", patch)
    kueue._protect_target_workload("team", item)
    kueue._protect_target_workload("team", item)
    assert calls == [
        {
            "uid": "first",
            "resourceVersion": "12",
            "finalizers": [
                "another.controller/cleanup",
                kueue.PHYSICAL_ADMISSION_FINALIZER,
            ],
        }
    ]
    assert item["metadata"]["resourceVersion"] == "13"


def test_equal_timestamp_teardowns_progress_in_kueue_order(target):
    a = workload("later-uid", gpus=0, teardown=True)
    b = workload("earlier-uid", gpus=0, teardown=True)
    a["metadata"]["name"] = "alpha"
    b["metadata"]["name"] = "bravo"
    reconcile("local", [b, a])
    assert set(target.grants()) == {"later-uid"}
    reconcile("local", [b], ["later-uid"])
    assert set(target.grants()) == {"earlier-uid"}


def test_gpu_inventory_counts_external_and_terminating_pods_and_unique_dra_devices():
    def pod(uid, count, release=None):
        return {
            "metadata": {
                "uid": uid,
                "namespace": "shared",
                "labels": {admission.POD_RELEASE: release} if release else {},
            },
            "spec": {
                "containers": [{"resources": {"limits": {"nvidia.com/gpu": count}}}]
            },
            "status": {"phase": "Running"},
        }

    ours, other = pod("ours", 2, "model"), pod("theirs", 1)
    other["metadata"]["deletionTimestamp"] = "now"
    other["spec"]["initContainers"] = [
        {"restartPolicy": "Always", "resources": {"requests": {"nvidia.com/gpu": 1}}},
        {"resources": {"requests": {"nvidia.com/gpu": 2}}},
    ]
    assert GpuUsage.from_pods([ours, other]) == GpuUsage(5, {("shared", "model"): 2})

    def claim(uid, *devices):
        return {
            "status": {
                "reservedFor": [{"uid": uid}],
                "allocation": {
                    "devices": {
                        "results": [
                            {"driver": "gpu.nvidia.com", "pool": "node", "device": dev}
                            for dev in devices
                        ]
                    }
                },
            }
        }

    assert GpuUsage.from_claims(
        [claim("ours", "a", "a", "b"), claim("theirs", "b"), claim("missing", "c")],
        [ours, other],
    ) == GpuUsage(3, {("shared", "model"): 1})


def _retained_owner(reservation_name):
    from pathlib import Path
    from benchflow import deployment_lifecycle as life
    from benchflow.contracts.deployment import DeploymentRef
    from benchflow.loaders import ProfileCatalog, load_experiment
    from benchflow.matrix import resolve_experiment_matrix

    repo = Path(__file__).resolve().parents[1]
    raw = resolve_experiment_matrix(
        load_experiment(
            repo / "experiments/smoke/qwen3-06b-rhoai-distributed-default-smoke.yaml"
        ),
        ProfileCatalog.load(repo / "profiles"),
    )[0].to_dict()
    digest = life._digest(raw)
    ref = DeploymentRef(
        release="serving",
        namespace="team",
        coordination_namespace="gpu-system",
        deployment_namespace="shared-models",
        platform=raw["deployment"]["platform"],
        target="west",
        setup_key="vllm",
        plan_digest=digest,
        input_digest=digest,
        scope="serving",
        reservation=reservation_name,
        execution="measurement",
        phase="Retained",
    )
    return ref, {
        "metadata": {"name": "retained-owner", "namespace": "team"},
        "data": {
            "run-plan.json": json.dumps(raw),
            "deployment-ref.json": json.dumps(ref.to_dict()),
        },
    }


def test_standalone_client_keeps_its_grant_while_preparing_weights(target, monkeypatch):
    from benchflow import deployment_lifecycle as life

    job = workload("serving", "west", gpus=8)
    job["metadata"]["labels"][life.OWNER] = "serving-owner"
    ref, owner = _retained_owner(job["metadata"]["name"])
    ref.phase = "Requested"
    ref.execution = ""
    owner["data"]["deployment-ref.json"] = json.dumps(ref.to_dict())
    monkeypatch.setattr(life, "_get", lambda *_: owner)
    quota = job.pop("status")
    reconcile("west", [job])
    assert not target.grants()
    job["status"] = quota
    reconcile("west", [job])
    assert kueue.remote_capacity_ready(job)
    job["status"] = {}
    reconcile("west", [job])
    reconcile("local", [workload("teardown", gpus=0, teardown=True)])
    assert set(target.grants()) == {"serving"}
    ref.phase = "Deleted"
    owner["data"]["deployment-ref.json"] = json.dumps(ref.to_dict())
    reconcile("west", [], ["serving"])
    assert not target.grants()


@pytest.mark.parametrize(
    "retained", [False, True], ids=["ordinary-pipeline", "retained-deployment"]
)
@pytest.mark.parametrize(
    "migration", [False, True], ids=["evicted-after-grant", "evicted-before-upgrade"]
)
def test_downstream_use_blocks_other_controller_after_kueue_eviction(
    target, monkeypatch, retained, migration
):
    from benchflow import deployment_lifecycle as life

    job = workload("serving", "west", gpus=8, release="serving")
    run_name = "measurement"
    job["metadata"]["labels"][kueue.EXECUTION_NAME_LABEL] = run_name
    run = {}
    owners = {}

    def pipeline(namespace, name):
        assert (namespace, name) == ("team", run_name)
        return run or None

    def owner(kind, name, namespace):
        assert (kind, namespace) == ("configmap", "team")
        return owners.get(name)

    monkeypatch.setattr(kueue, "_pipeline_run_payload", pipeline)
    monkeypatch.setattr(life, "_get", owner)
    if not migration:
        reconcile("west", [job])
        assert kueue.remote_capacity_ready(job)

    if retained:
        # The deployment can be handed to its owner after the original grant;
        # its PipelineRun may have already finished when quota disappears.
        run["status"] = {"completionTime": "2026-01-01T10:00:00Z"}
        ref, saved = _retained_owner(job["metadata"]["name"])
        owners["retained-owner"] = saved
        job["metadata"]["labels"][life.OWNER] = "retained-owner"
    else:
        run["status"] = {
            "conditions": [
                {"type": "Succeeded", "status": "Unknown", "reason": "Running"}
            ]
        }
    job["status"] = {
        "conditions": [
            {"type": "Evicted", "status": "True"},
            {"type": "Admitted", "status": "False"},
        ]
    }
    assert not kueue._workload_has_quota_reservation(job) and not kueue._capacity_held(
        job
    )
    reconcile("west", [job])
    assert (
        target.data["ready.uid-west"] == "v1"
        and target.grants()["serving"]["execution"] == run_name
    )
    if retained:
        assert target.grants()["serving"]["owner"] == "retained-owner"

    # Lose the owner Workload from the registry/API snapshot altogether. The
    # actual PipelineRun or deployment still keeps the target from being torn down.
    reconcile("west", [])
    stop = workload("teardown", gpus=0, teardown=True, created="02", setup="")
    reconcile("local", [stop])
    assert set(target.grants()) == {"serving"} and not kueue.remote_capacity_ready(stop)

    if retained:
        ref.phase = "Deleted"
        saved["data"]["deployment-ref.json"] = json.dumps(ref.to_dict())
    else:
        run["status"]["completionTime"] = "2026-01-01T11:00:00Z"
    reconcile("west", [])
    reconcile("local", [stop])
    assert set(target.grants()) == {"teardown"} and kueue.remote_capacity_ready(stop)


def test_deleting_ordinary_reservation_waits_for_cancelled_pipelinerun_cleanup(
    target, monkeypatch
):
    from benchflow import deployment_lifecycle as life
    from benchflow.orchestration import tekton

    job = workload("running", "west", gpus=8, release="serving")
    job["metadata"]["labels"][kueue.EXECUTION_NAME_LABEL] = "measurement"
    job["metadata"].update(
        resourceVersion="12",
        finalizers=["other.example/final", kueue.PHYSICAL_ADMISSION_FINALIZER],
    )
    run = {}

    def pipeline(namespace, name):
        assert (namespace, name) == ("team", "measurement")
        return run or None

    monkeypatch.setattr(kueue, "_pipeline_run_payload", pipeline)
    reconcile("west", [job])
    assert set(target.grants()) == {"running"}

    job["metadata"]["deletionTimestamp"] = "2026-01-01T10:00:00Z"
    job["status"] = {"conditions": [{"type": "Admitted", "status": "False"}]}
    run.update(
        metadata={"name": "measurement", "namespace": "team"},
        spec={},
        status={
            "conditions": [
                {"type": "Succeeded", "status": "Unknown", "reason": "Running"}
            ]
        },
    )
    cancels = []
    removed = []

    def cancel(args, **kwargs):
        assert args[1:6] == ["patch", "pipelinerun", "measurement", "-n", "team"]
        patch = json.loads(args[args.index("-p") + 1])
        cancels.append(patch["spec"]["status"])
        run["spec"].update(patch["spec"])
        return CompletedProcess(args, 0, "patched", "")

    def finalizer(args, **kwargs):
        assert args[1:6] == ["patch", "workload", job["metadata"]["name"], "-n", "team"]
        patch = json.loads(args[args.index("-p") + 1])
        assert patch["metadata"]["uid"] == job["metadata"]["uid"]
        assert (
            patch["metadata"]["resourceVersion"] == job["metadata"]["resourceVersion"]
        )
        removed.append(patch["metadata"]["finalizers"])
        job["metadata"].update(patch["metadata"])
        return CompletedProcess(args, 0, "patched", "")

    monkeypatch.setattr(tekton, "require_any_command", lambda *_: "oc")
    monkeypatch.setattr(tekton, "run_command", cancel)
    monkeypatch.setattr(kueue, "require_any_command", lambda *_: "oc")
    monkeypatch.setattr(kueue, "run_command", finalizer)
    monkeypatch.setattr(kueue, "_patch_admission_check_active", lambda *_: None)
    monkeypatch.setattr(
        kueue,
        "_controller_registry",
        lambda *_: (
            ["team"],
            {
                "west": {
                    "coordination_namespace": "gpu-system",
                    "authority_uid": "uid-west",
                    "secret": "west-access",
                }
            },
        ),
    )
    monkeypatch.setattr(kueue, "list_reservation_workloads", lambda _: [job])
    monkeypatch.setattr(
        life,
        "_api",
        lambda *args, **kwargs: CompletedProcess(args, 0, '{"items":[]}', ""),
    )

    class StopAfterPoll(Exception):
        pass

    def stop_after_poll(_):
        raise StopAfterPoll

    monkeypatch.setattr(kueue.time, "sleep", stop_after_poll)

    def poll():
        with pytest.raises(StopAfterPoll):
            kueue.run_remote_capacity_controller(namespace="management")

    poll()
    poll()
    assert cancels == ["CancelledRunFinally"] and not removed
    stop = workload("teardown", gpus=0, teardown=True, created="02", setup="")
    reconcile("local", [stop])
    assert set(target.grants()) == {"running"} and not kueue.remote_capacity_ready(stop)
    run["status"] = {
        "conditions": [{"type": "Succeeded", "status": "False", "reason": "Cancelled"}],
        "completionTime": "2026-01-01T11:00:00Z",
    }
    poll()
    assert removed == [["other.example/final"]]
    reconcile("local", [stop])
    assert set(target.grants()) == {"teardown"} and kueue.remote_capacity_ready(stop)
