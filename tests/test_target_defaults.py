import json

from click.testing import CliRunner
import pytest
import yaml

from benchflow.cli import cli
from benchflow.commands import deployment, experiment, model
from benchflow.config.inputs import resolve_inputs
from benchflow.contracts import ValidationError
from benchflow.kube import namespaces


def command(*args):
    result = CliRunner().invoke(cli, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output.strip()


@pytest.fixture
def registered(monkeypatch, tmp_path):
    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "management"))
    monkeypatch.setenv("BENCHFLOW_NAMESPACE", "team")
    monkeypatch.setenv("BENCHFLOW_CLUSTER", "west")
    monkeypatch.setattr(namespaces.shutil, "which", lambda _: "kubectl")
    reads = []

    def registration(ns, name):
        assert name == namespaces.CONFIG_NAME
        reads.append(ns)
        return {
            "default-target": "east",
            **{
                f"target.{target}": json.dumps(
                    {
                        "name": target,
                        "secret": "" if target == "local" else target + "-creds",
                        "coordination_namespace": "shared-" + target,
                        "deployment_namespace": ns + "-" + target + "-models",
                    }
                )
                for target in ("east", "west", "local")
            },
        }

    monkeypatch.setattr(namespaces, "config_data", registration)
    return reads


def test_experiment_selection_preserves_yaml_flags_and_registration(
    registered, tmp_path
):
    flags = dict(
        model="org/model", deployment_profile="vllm", benchmark_profile="guidellm-smoke"
    )
    (plan,) = resolve_inputs(configure=True, **flags)
    assert (plan.execution.namespace, plan.deployment.namespace) == (
        "team",
        "team-west-models",
    )
    assert (plan.target_cluster.name, plan.target_cluster.kubeconfig_secret) == (
        "west",
        "west-creds",
    )
    assert registered == ["team"]

    source = tmp_path / "experiment.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "kind": "Experiment",
                "metadata": {"name": "priority"},
                "spec": {
                    **flags,
                    "model": {"name": "org/model"},
                    "namespace": "saved-workload",
                    "execution": {"namespace": "saved-runner"},
                    "target_cluster": {"kubeconfig": "/operator/chosen-target"},
                },
            }
        )
    )
    (saved,) = resolve_inputs(source, configure=True)
    assert (saved.execution.namespace, saved.deployment.namespace) == (
        "saved-runner",
        "saved-workload",
    )
    assert saved.target_cluster.kubeconfig == "/operator/chosen-target"
    assert not saved.target_cluster.kubeconfig_secret
    assert registered == ["team"]
    (explicit,) = resolve_inputs(
        source,
        namespace="one-workload",
        cluster="east",
        changes=("execution.namespace=one-team",),
    )
    assert (explicit.execution.namespace, explicit.deployment.namespace) == (
        "one-team",
        "one-workload",
    )
    assert explicit.target_cluster.kubeconfig_secret == "east"
    (same_cluster,) = resolve_inputs(cluster="local", **flags)
    assert same_cluster.target_cluster.name == "local"
    assert not same_cluster.target_cluster.enabled()
    (from_patch,) = resolve_inputs(
        changes=("target_cluster.kubeconfig_secret=chosen",), **flags
    )
    assert from_patch.target_cluster.kubeconfig_secret == "chosen"
    (literal_secret,) = resolve_inputs(
        changes=("target_cluster.kubeconfig_secret=local",), **flags
    )
    assert literal_secret.target_cluster.kubeconfig_secret == "local"
    with pytest.raises(ValidationError, match="Target registration controls"):
        resolve_inputs(changes=("target_cluster.name=forbidden",), **flags)


def test_public_platform_deploy_and_model_use_only_relevant_defaults(
    registered, tmp_path, monkeypatch
):
    selected = []

    def capture(plan, *args, **kwargs):
        selected.append(plan)
        return {}

    monkeypatch.setattr(deployment.lifecycle, "platform_status", capture)
    monkeypatch.setattr(deployment.lifecycle, "render_deployment", capture)
    monkeypatch.setattr(model, "download_cached_model", capture)
    command("platform", "status")
    command(
        "deploy",
        "render",
        "--model",
        "org/model",
        "--deployment-profile",
        "vllm",
        "-o",
        str(tmp_path),
    )
    command("model", "download", "--model", "org/model")
    assert len(selected) == 3
    assert all(
        p.execution.namespace == "team"
        and p.target_cluster.kubeconfig_secret == "west-creds"
        for p in selected
    )
    assert registered == ["team"] * 3
    command("platform", "status", "--namespace", "explicit", "--cluster", "local")
    assert selected[-1].execution.namespace == "explicit"
    assert selected[-1].target_cluster.name == "local"
    kubeconfig = tmp_path / "chosen-target"
    kubeconfig.touch()
    monkeypatch.setenv("BENCHFLOW_CLUSTER", "invalid/unused")
    command("platform", "status", "--target-kubeconfig", str(kubeconfig))
    assert selected[-1].target_cluster.kubeconfig == str(kubeconfig)
    assert registered == ["team"] * 3 + ["explicit"]
    monkeypatch.setenv("BENCHFLOW_NAMESPACE", "invalid/unused")
    monkeypatch.setattr(model, "download_local_model", lambda *args, **kw: tmp_path)
    assert command(
        "model",
        "download",
        "--model",
        "org/model",
        "--models-storage-path",
        str(tmp_path),
    ) == str(tmp_path)


def test_named_execution_lookup_and_saved_rerun(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCHFLOW_NAMESPACE", "shell-team")
    monkeypatch.setenv("BENCHFLOW_CLUSTER", "irrelevant/target")
    selected = []
    monkeypatch.setattr(
        experiment,
        "list_benchflow_executions",
        lambda ns, **kw: selected.append(ns) or [],
    )
    command("experiment", "list")
    command("experiment", "list", "--namespace", "explicit")
    assert selected == ["shell-team", "explicit"]
    monkeypatch.setenv("BENCHFLOW_NAMESPACE", "irrelevant/namespace")
    records = []
    saved = tmp_path / "manifest.json"
    saved.touch()
    monkeypatch.setattr(
        experiment,
        "render_rerun",
        lambda ns, *a, **kw: (
            records.append(ns) or {"metadata": {"namespace": "recorded"}}
        ),
    )
    monkeypatch.setattr(
        experiment,
        "submit_execution_manifest",
        lambda manifest, ns: records.append(ns) or "run",
    )
    command("experiment", "rerun", str(saved))
    assert records == ["", "recorded"]
    with pytest.raises(ValidationError, match="BENCHFLOW_NAMESPACE"):
        command("experiment", "list")


def test_direct_collection_uses_namespace_for_selectors_and_query_variables(
    tmp_path, monkeypatch
):
    from benchflow.toolbox import artifacts
    from benchflow.toolbox import metrics as collection

    monkeypatch.setenv("BENCHFLOW_NAMESPACE", "shell-team")
    monkeypatch.setenv("BENCHFLOW_CLUSTER", "irrelevant/target")
    captured = []
    monkeypatch.setattr(
        artifacts,
        "collect_workload_artifacts",
        lambda **kw: captured.append(kw) or tmp_path,
    )
    command(
        "collect", "artifacts", "--selector", "app=chosen", "--bundle", str(tmp_path)
    )
    assert captured[-1]["namespace"] == "shell-team"
    monkeypatch.setattr(
        collection,
        "collect_profile_metrics",
        lambda profile, **kw: captured.append(kw) or tmp_path,
    )
    flags = (
        "collect",
        "metrics",
        "--metrics-profile",
        "default",
        "--bundle",
        str(tmp_path),
    )
    command(*flags)
    assert captured[-1]["namespace"] == "shell-team"
    command(*flags, "--query-value", "namespace=exact-workload")
    assert (
        captured[-1]["namespace"] is None
        and captured[-1]["query_values"]["namespace"] == "exact-workload"
    )
    (tmp_path / "status.yaml").write_text(
        "kind: MetricsProfile\nmetadata: {name: service-health}\n"
        "spec: {prometheus_url: 'https://monitor.example', queries: {health: up}}\n"
    )
    monkeypatch.setenv("BENCHFLOW_NAMESPACE", "irrelevant/namespace")
    command(
        "collect",
        "metrics",
        "--metrics-profile",
        "service-health",
        "--profiles-dir",
        str(tmp_path),
        "--bundle",
        str(tmp_path),
    )
    assert captured[-1]["namespace"] is None


def test_laptop_benchmark_ignores_cluster_defaults(tmp_path, monkeypatch):
    from benchflow.contracts.benchmark import EndpointBenchmark
    from benchflow.toolbox import benchmark

    monkeypatch.setenv("BENCHFLOW_NAMESPACE", "irrelevant/namespace")
    monkeypatch.setenv("BENCHFLOW_CLUSTER", "irrelevant/target")
    selected = []
    monkeypatch.setattr(
        benchmark, "run_plan_benchmark", lambda plan, **kw: selected.append(plan)
    )
    command(
        "benchmark",
        "run",
        "--benchmark-profile",
        "guidellm-smoke",
        "--model",
        "org/model",
        "--target-url",
        "https://endpoint.example",
        "--bundle",
        str(tmp_path),
    )
    assert isinstance(selected[-1], EndpointBenchmark)
