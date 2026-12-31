from __future__ import annotations

import unittest
from unittest.mock import patch

from benchflow.assets import render_yaml_documents
from benchflow.kube.admission import GpuUsage

# Initialize the orchestration package before importing kueue, which is also
# imported by orchestration.service.
from benchflow.orchestration import tekton as _tekton  # noqa: F401
from benchflow.kueue import (
    NODE_EXCLUSIVE_FINALIZER,
    SETUP_KEY_ANNOTATION,
    _cluster_active_setup_key,
    _release_and_unfinalize_workload,
    _workload_json,
    _workload_has_quota_reservation,
    _workload_is_admitted,
    _workload_needs_capacity_check,
    _workload_status_summary,
    run_remote_capacity_controller,
)
from benchflow.models import ValidationError
from benchflow.node_exclusive import NODE_EXCLUSIVE_RELEASE_LABEL


def _workload(*, admitted: bool, setup_key: str = "rhoai:raw-vllm") -> dict:
    conditions = []
    if admitted:
        conditions.append({"type": "Admitted", "status": "True"})
    return {
        "metadata": {
            "name": "queued-run-reservation",
            "creationTimestamp": "2026-08-27T10:00:00Z",
            "annotations": {SETUP_KEY_ANNOTATION: setup_key},
            "labels": {
                "benchflow.io/cluster-name": "local",
                "benchflow.io/execution-name": "queued-run",
                "benchflow.io/requested-gpus": "4",
                "benchflow.io/submission-configmap": "queued-run-submission",
            },
        },
        "status": {
            "admission": {"clusterQueue": "local"},
            "conditions": conditions,
        },
    }


class StopController(RuntimeError):
    pass


class KueueRemoteCapacityTest(unittest.TestCase):
    def setUp(self):
        # These fixtures contain only ordinary PipelineRun Workloads.
        self.enterContext(
            patch("benchflow.deployment_lifecycle.recover_platform_operations")
        )
        self.enterContext(
            patch(
                "benchflow.kueue._controller_registry",
                return_value=(["benchflow"], {"local": {"secret": ""}}),
            )
        )

    def test_quota_reservation_is_not_admission(self) -> None:
        reserved = _workload(admitted=False)

        self.assertTrue(_workload_has_quota_reservation(reserved))
        self.assertFalse(_workload_is_admitted(reserved))
        self.assertTrue(_workload_needs_capacity_check(reserved))
        self.assertEqual(_workload_status_summary(reserved)[0], "Queued")

    def test_admitted_workload_no_longer_needs_capacity_check(self) -> None:
        admitted = _workload(admitted=True)

        self.assertTrue(_workload_has_quota_reservation(admitted))
        self.assertTrue(_workload_is_admitted(admitted))
        self.assertFalse(_workload_needs_capacity_check(admitted))
        self.assertEqual(_workload_status_summary(admitted)[0], "Starting")

    def test_only_admitted_workloads_lock_the_setup_key(self) -> None:
        reserved = _workload(admitted=False, setup_key="rhoai:raw-vllm")
        admitted = _workload(admitted=True, setup_key="llm-d:default")

        self.assertEqual(_cluster_active_setup_key([reserved]), (None, ""))
        self.assertEqual(
            _cluster_active_setup_key([reserved, admitted]),
            ("llm-d:default", ""),
        )

    def test_reserved_workload_is_checked_without_creating_pipelinerun(self) -> None:
        reserved = _workload(admitted=False)

        with (
            patch("benchflow.kueue._patch_admission_check_active"),
            patch(
                "benchflow.kueue.list_reservation_workloads", return_value=[reserved]
            ),
            patch("benchflow.kueue._pipeline_run_payload", return_value=None),
            patch(
                "benchflow.kueue._submission_configmap_payload",
                return_value={"data": {"manifest.json": "{}"}},
            ),
            patch("benchflow.kueue.discover_cluster_gpu_capacity", return_value=8),
            patch("benchflow.kueue.discover_live_gpu_usage", return_value=GpuUsage()),
            patch(
                "benchflow.kueue._reserve_node_exclusive_workload",
                return_value=None,
            ),
            patch("benchflow.kueue._patch_workload_check") as patch_check,
            patch("benchflow.kueue._create_execution_from_workload") as create,
            patch("benchflow.kueue.time.sleep", side_effect=StopController),
            self.assertRaises(StopController),
        ):
            run_remote_capacity_controller(namespace="benchflow")

        create.assert_not_called()
        self.assertEqual(patch_check.call_args.kwargs["state"], "Ready")

    def test_node_exclusive_workload_retries_until_whole_nodes_are_reserved(
        self,
    ) -> None:
        reserved = _workload(admitted=False)

        with (
            patch("benchflow.kueue._patch_admission_check_active"),
            patch(
                "benchflow.kueue.list_reservation_workloads", return_value=[reserved]
            ),
            patch("benchflow.kueue._pipeline_run_payload", return_value=None),
            patch(
                "benchflow.kueue._submission_configmap_payload",
                return_value={"data": {"manifest.json": "{}"}},
            ),
            patch("benchflow.kueue.discover_cluster_gpu_capacity", return_value=8),
            patch("benchflow.kueue.discover_live_gpu_usage", return_value=GpuUsage()),
            patch(
                "benchflow.kueue._reserve_node_exclusive_workload",
                return_value=False,
            ),
            patch("benchflow.kueue._patch_workload_check") as patch_check,
            patch("benchflow.kueue._create_execution_from_workload") as create,
            patch("benchflow.kueue.time.sleep", side_effect=StopController),
            self.assertRaises(StopController),
        ):
            run_remote_capacity_controller(namespace="benchflow")

        create.assert_not_called()
        self.assertEqual(patch_check.call_args.kwargs["state"], "Retry")
        self.assertIn("whole nodes", patch_check.call_args.kwargs["message"])

    def test_invalid_queued_run_retries_without_stopping_controller(self) -> None:
        reserved = _workload(admitted=False)

        with (
            patch("benchflow.kueue._patch_admission_check_active"),
            patch(
                "benchflow.kueue.list_reservation_workloads", return_value=[reserved]
            ),
            patch("benchflow.kueue._pipeline_run_payload", return_value=None),
            patch(
                "benchflow.kueue._submission_configmap_payload",
                return_value={"data": {"manifest.json": "{}"}},
            ),
            patch("benchflow.kueue.discover_cluster_gpu_capacity", return_value=8),
            patch("benchflow.kueue.discover_live_gpu_usage", return_value=GpuUsage()),
            patch(
                "benchflow.kueue._reserve_node_exclusive_workload",
                side_effect=ValidationError("bad placement"),
            ),
            patch("benchflow.kueue._patch_workload_check") as patch_check,
            patch("benchflow.kueue.time.sleep", side_effect=StopController),
            self.assertRaises(StopController),
        ):
            run_remote_capacity_controller(namespace="benchflow")

        self.assertEqual(patch_check.call_args.kwargs["state"], "Retry")
        self.assertIn("bad placement", patch_check.call_args.kwargs["message"])

    def test_node_exclusive_workload_carries_cleanup_finalizer(self) -> None:
        workload = _workload_json(
            namespace="benchflow",
            cluster_name="target-cluster",
            execution_prefix="exclusive-smoke",
            execution_name="exclusive-smoke-a1b2c3",
            submission_configmap_name="exclusive-smoke-a1b2c3-submission",
            requested_gpu_count=8,
            priority=100,
            execution_labels={NODE_EXCLUSIVE_RELEASE_LABEL: "exclusive-smoke-a1b2c3"},
        )

        self.assertEqual(
            workload["metadata"]["finalizers"],
            [NODE_EXCLUSIVE_FINALIZER],
        )

    def test_finalizer_is_kept_when_target_release_fails(self) -> None:
        workload = _workload(admitted=False)
        workload["metadata"]["finalizers"] = [NODE_EXCLUSIVE_FINALIZER]

        with (
            patch(
                "benchflow.kueue._release_node_exclusive_workload",
                side_effect=RuntimeError("target unavailable"),
            ),
            patch(
                "benchflow.kueue._remove_node_exclusive_finalizer"
            ) as remove_finalizer,
            self.assertRaisesRegex(RuntimeError, "target unavailable"),
        ):
            _release_and_unfinalize_workload("benchflow", workload)

        remove_finalizer.assert_not_called()

    def test_one_unreadable_reservation_blocks_only_its_own_target(self) -> None:
        broken = _workload(admitted=False)
        broken["metadata"]["name"] = "broken"
        broken["metadata"]["labels"]["benchflow.io/cluster-name"] = "east"
        healthy = _workload(admitted=False)
        healthy["metadata"]["name"] = "healthy"
        reconciled = []

        def owner(_, workload):
            if workload is broken:
                raise KeyError("reservation")

        with (
            patch(
                "benchflow.kueue._controller_registry",
                return_value=(["benchflow"], {"local": {}, "east": {}}),
            ),
            patch("benchflow.kueue._patch_admission_check_active"),
            patch(
                "benchflow.kueue.list_reservation_workloads",
                return_value=[broken, healthy],
            ),
            patch(
                "benchflow.deployment_lifecycle.reconcile_owner_workload",
                side_effect=owner,
            ),
            patch("benchflow.kueue._pipeline_run_payload", return_value=None),
            patch(
                "benchflow.kueue._submission_configmap_payload",
                return_value={"data": {"manifest.json": "{}"}},
            ),
            patch(
                "benchflow.kueue._reconcile_target",
                side_effect=lambda _, name, *__: reconciled.append(name),
            ),
            patch("benchflow.kueue.time.sleep", side_effect=StopController),
            self.assertRaises(StopController),
        ):
            run_remote_capacity_controller(namespace="benchflow")

        self.assertEqual(reconciled, ["local"])

    def test_unexpected_failures_leave_the_controller_polling(self) -> None:
        for error in (TypeError("new field"), ValidationError("bad plan")):
            with (
                self.subTest(error=error),
                patch("benchflow.kueue._patch_admission_check_active"),
                patch("benchflow.kueue._controller_registry", side_effect=error),
                patch(
                    "benchflow.kueue.time.sleep", side_effect=[None, StopController]
                ) as sleep,
                self.assertRaises(StopController),
            ):
                run_remote_capacity_controller(namespace="benchflow")
            self.assertEqual(sleep.call_count, 2)

    def test_admitted_workload_creates_pipelinerun(self) -> None:
        admitted = _workload(admitted=True)

        with (
            patch("benchflow.kueue._patch_admission_check_active"),
            patch(
                "benchflow.kueue.list_reservation_workloads", return_value=[admitted]
            ),
            patch("benchflow.kueue._pipeline_run_payload", return_value=None),
            patch(
                "benchflow.kueue._submission_configmap_payload",
                return_value={"data": {"manifest.json": "{}"}},
            ),
            patch("benchflow.kueue._create_execution_from_workload") as create,
            patch("benchflow.kueue.time.sleep", side_effect=StopController),
            self.assertRaises(StopController),
        ):
            run_remote_capacity_controller(namespace="benchflow")

        create.assert_called_once_with("benchflow", admitted)

    def test_controller_rbac_covers_capacity_discovery(self) -> None:
        documents = render_yaml_documents(
            "bootstrap/operators/kueue/controller.yaml",
            {
                "BENCHFLOW_NAMESPACE": "benchflow",
                "BENCHFLOW_IMAGE": "example.invalid/benchflow:test",
                "BENCHFLOW_CONTROLLER_HOST_ALIASES": [],
            },
        )
        roles = {
            doc["metadata"]["name"]: doc["rules"]
            for doc in documents
            if doc["kind"] == "ClusterRole"
        }
        rules = roles["benchflow-controller-target-inventory"]

        def verbs_for(api_group: str, resource: str) -> set[str]:
            return {
                verb
                for rule in rules
                if api_group in rule["apiGroups"] and resource in rule["resources"]
                for verb in rule["verbs"]
            }

        expected = {"get", "list", "watch"}
        self.assertGreaterEqual(verbs_for("", "nodes"), expected)
        self.assertGreaterEqual(verbs_for("", "pods"), expected)
        self.assertGreaterEqual(verbs_for("resource.k8s.io", "deviceclasses"), expected)
        self.assertGreaterEqual(
            verbs_for("resource.k8s.io", "resourceclaims"), expected
        )
        self.assertGreaterEqual(
            verbs_for("resource.k8s.io", "resourceslices"), expected
        )
        rules = roles["benchflow-controller-execution"]
        self.assertIn("update", verbs_for("", "configmaps"))
        self.assertIn("list", verbs_for("kueue.x-k8s.io", "workloads"))
        bound = {
            d["roleRef"]["name"] for d in documents if d["kind"] == "ClusterRoleBinding"
        }
        self.assertNotIn("benchflow-controller-execution", bound)
        for role in bound:
            rules = roles[role]
            self.assertFalse(verbs_for("kueue.x-k8s.io", "workloads"))
            self.assertFalse(verbs_for("", "secrets"))


if __name__ == "__main__":
    unittest.main()
