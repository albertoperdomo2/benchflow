"""Install control, target and execution-namespace components."""

from __future__ import annotations

import base64
import json
import os
import yaml
from datetime import datetime, timezone
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from . import bootstrap_grafana, bootstrap_kueue, bootstrap_operators
from . import bootstrap_resources as assets
from .cluster import CommandError, TARGET_KUBECONFIG_HOST_ALIASES_ANNOTATION
from .install import BootstrapOptions, BootstrapContext
from .kube.namespaces import (
    CONFIG_NAME,
    NAMESPACES_NAME,
    TARGETS_NAME,
    TARGET_REGISTRATION_NAME,
    TARGET_REGISTRATION_NAMESPACE,
)
from .kueue import (
    KUEUE_API_VERSION,
    REMOTE_CAPACITY_CONTROLLER_DEPLOYMENT,
    discover_cluster_gpu_capacity,
    ensure_cluster_queue_resources,
    list_reservation_workloads,
    queue_name_from_labels,
)
from .contracts.models import NamespaceResources, ValidationError, resource_name
from .resources import tekton_assets

CONTROLLER = REMOTE_CAPACITY_CONTROLLER_DEPLOYMENT


@dataclass(frozen=True)
class Component:
    label: str
    install: Callable[[BootstrapContext], None]
    resource: str
    grafana_namespace: bool = False

    def ensure(self, ctx: BootstrapContext) -> None:
        self.install(ctx)

    def status(self, ctx: BootstrapContext) -> bool:
        namespace = (
            ctx.grafana_namespace if self.grafana_namespace else ctx.options.namespace
        )
        return ctx._resource_exists(
            "get", self.resource.format(**vars(ctx.options)), "-n", namespace
        )


def _tekton(ctx: BootstrapContext) -> None:
    bootstrap_operators.install_tekton_if_needed(ctx)
    bootstrap_operators.configure_tekton_scc(ctx)


def _grafana(ctx: BootstrapContext) -> None:
    ctx.ensure_namespace(ctx.grafana_namespace)
    bootstrap_grafana.apply_grafana_stack(ctx)


def _monitoring(ctx: BootstrapContext) -> None:
    assets.apply_cluster_monitoring_config(ctx)
    assets.apply_gpu_metrics_monitoring(ctx)
    assets.apply_rook_ceph_metrics_monitoring(ctx)


CONTROL = (
    Component("Tekton", _tekton, "crd/pipelineruns.tekton.dev"),
    Component(
        "Kueue", bootstrap_kueue.install_kueue_if_needed, "crd/workloads.kueue.x-k8s.io"
    ),
    Component(
        "BenchFlow admission",
        bootstrap_kueue.apply_kueue_support_resources,
        f"deployment/{CONTROLLER}",
    ),
    Component("Grafana", _grafana, "deployment/grafana", grafana_namespace=True),
)
TARGET = (
    Component(
        "Accelerators",
        bootstrap_operators.install_accelerator_prerequisites,
        "clusterpolicy/gpu-cluster-policy",
    ),
    Component("Monitoring", _monitoring, "namespace/openshift-monitoring"),
    Component(
        "Host path runtime",
        assets.apply_hostpath_runtime_security,
        "scc/benchflow-hostpath-runtime",
    ),
)


def _ctx(namespace: str, *, kubeconfig: str = "", **kwargs) -> BootstrapContext:
    return BootstrapContext(
        Path.cwd(),
        BootstrapOptions(
            namespace=resource_name(namespace, "namespace"),
            target_kubeconfig=kubeconfig or None,
            **kwargs,
        ),
    )


def _doc(kind: str, name: str, namespace: str, **fields) -> dict:
    version = (
        "rbac.authorization.k8s.io/v1"
        if kind in {"Role", "RoleBinding", "ClusterRoleBinding"}
        else (KUEUE_API_VERSION if kind == "LocalQueue" else "v1")
    )
    return {
        "apiVersion": version,
        "kind": kind,
        "metadata": {"name": name, **({"namespace": namespace} if namespace else {})},
        **fields,
    }


def _apply(ctx: BootstrapContext, *docs) -> None:
    ctx._apply_documents(
        list(docs), namespace=None, description="applying BenchFlow resources"
    )


def _mapping(ctx: BootstrapContext, name: str) -> dict[str, str] | None:
    payload = ctx._oc_json(
        "get", "configmap", name, "-n", ctx.options.namespace, "--ignore-not-found"
    )
    return payload.get("data", {}) if payload else None


def _patch(ctx: BootstrapContext, name: str, data: dict) -> None:
    # A merge patch updates just this member while concurrent onboardings keep theirs.
    if _mapping(ctx, name) is None:
        result = ctx._oc(
            "create", "configmap", name, "-n", ctx.options.namespace, check=False
        )
        if result.returncode and "AlreadyExists" not in (result.stderr or ""):
            raise CommandError(result.stderr or f"Could not create ConfigMap {name}")
    if data:
        ctx._oc(
            "patch",
            "configmap",
            name,
            "-n",
            ctx.options.namespace,
            "--type=merge",
            "-p",
            json.dumps({"data": data}),
        )


def control_plane(control: str, *, image: str) -> None:
    ctx = _ctx(control, benchflow_image=image)
    ctx.ensure_namespace(control)
    _patch(ctx, NAMESPACES_NAME, {})
    _patch(ctx, TARGETS_NAME, {})
    for component in CONTROL:
        component.ensure(ctx)


def _bind(
    name: str,
    role: str,
    namespace: str,
    account: str,
    account_ns: str,
    *,
    cluster: bool = False,
) -> dict:
    return _doc(
        "ClusterRoleBinding" if cluster else "RoleBinding",
        name,
        "" if cluster else namespace,
        roleRef={
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "ClusterRole",
            "name": role,
        },
        subjects=[{"kind": "ServiceAccount", "name": account, "namespace": account_ns}],
    )


def _target_credential(
    control: BootstrapContext, registration: dict, directory: str
) -> str:
    name = registration.get("secret")
    if not name:
        return ""
    payload = control._oc_json("get", "secret", name, "-n", control.options.namespace)
    path = Path(directory) / "kubeconfig"
    path.write_bytes(base64.b64decode(payload["data"]["kubeconfig"], validate=True))
    path.chmod(0o600)
    return str(path)


def _install_secret(ctx: BootstrapContext, name: str, values: dict[str, str]) -> None:
    _apply(ctx, _doc("Secret", name, ctx.options.namespace, type="Opaque", data=values))


def _install_credential(ctx, registration, encoded: str) -> None:
    name = registration["secret"]
    doc = _doc(
        "Secret",
        name,
        ctx.options.namespace,
        type="Opaque",
        data={"kubeconfig": encoded},
    )
    doc["metadata"]["labels"] = {
        "benchflow.io/secret-kind": "target-kubeconfig",
        "benchflow.io/cluster-name": registration["name"],
    }
    doc["metadata"]["annotations"] = {
        TARGET_KUBECONFIG_HOST_ALIASES_ANNOTATION: json.dumps(
            registration.get("host_aliases") or {}, sort_keys=True
        )
    }
    _apply(ctx, doc)


def _refresh_controller_aliases(ctx) -> None:
    if ctx._resource_exists(
        "get", "deployment", CONTROLLER, "-n", ctx.options.namespace
    ):
        ctx._oc(
            "patch",
            "deployment",
            CONTROLLER,
            "-n",
            ctx.options.namespace,
            "--type=merge",
            "-p",
            json.dumps(
                {
                    "spec": {
                        "template": {
                            "spec": {"hostAliases": ctx._controller_host_aliases()}
                        }
                    }
                }
            ),
        )


def _claim_target(control, target, name, coordination):
    """Claim this physical cluster for one admission authority before creating its queue."""
    ns = TARGET_REGISTRATION_NAMESPACE
    marker_name = TARGET_REGISTRATION_NAME
    control_namespace = control.options.namespace
    uid = control._oc_json("get", "namespace", control_namespace)["metadata"]["uid"]
    data = {
        "target": name,
        "control": control_namespace,
        "control_uid": uid,
        "coordination": coordination,
    }
    doc = _doc("ConfigMap", marker_name, ns, data=data, immutable=True)
    doc["metadata"]["labels"] = {
        "benchflow.io/registration-owner": uid,
        "benchflow.io/registered-target": name,
    }
    result = target._oc(
        "create", "-f", "-", "-o", "json", input_text=json.dumps(doc), check=False
    )
    if result.returncode:
        if (
            "alreadyexists" not in result.stderr.lower()
            and "already exists" not in result.stderr.lower()
        ):
            raise CommandError(result.stderr or result.stdout)
        marker = target._oc_json("get", "configmap", marker_name, "-n", ns)
        if marker.get("data") != data:
            existing = marker.get("data") or {}
            raise ValidationError(
                f"This cluster is already registered as {existing.get('target', '?')!r} "
                f"with control namespace {existing.get('control', '?')!r}. Remove that registration before changing it."
            )
    else:
        marker = json.loads(result.stdout)
    reader = _doc(
        "Role",
        marker_name,
        ns,
        rules=[
            {
                "apiGroups": [""],
                "resources": ["configmaps"],
                "resourceNames": [marker_name],
                "verbs": ["get"],
            }
        ],
    )
    binding = _doc(
        "RoleBinding",
        marker_name,
        ns,
        roleRef={
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "Role",
            "name": marker_name,
        },
        subjects=[
            {
                "apiGroup": "rbac.authorization.k8s.io",
                "kind": "Group",
                "name": "system:authenticated",
            }
        ],
    )
    for resource in (reader, binding):
        resource["metadata"]["ownerReferences"] = [
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "name": marker_name,
                "uid": marker["metadata"]["uid"],
            }
        ]
    _apply(target, reader, binding)


def _release_target(control, registration):
    # The immutable marker and reader binding belong to the registration. A
    # failed remote API call leaves the control credential intact for retry.
    uid = control._oc_json("get", "namespace", control.options.namespace)["metadata"][
        "uid"
    ]
    with TemporaryDirectory(prefix="bflow-unregister-") as work:
        credential = _target_credential(control, registration, work)
        target = _ctx(TARGET_REGISTRATION_NAMESPACE, kubeconfig=credential)
        target._oc(
            "delete",
            "configmap",
            "-n",
            TARGET_REGISTRATION_NAMESPACE,
            "-l",
            f"benchflow.io/registration-owner={uid},benchflow.io/registered-target={registration['name']}",
            "--field-selector",
            f"metadata.name={TARGET_REGISTRATION_NAME}",
            "--ignore-not-found",
            "--cascade=foreground",
            "--wait=true",
        )


def register_target(
    control: str,
    name: str,
    *,
    kubeconfig: Path | None,
    coordination: str,
    install: bool,
    host_aliases: dict[str, str] | None = None,
    grafana_url: str | None = None,
) -> None:
    name = resource_name(name, "target name")
    if (name == "local") != (kubeconfig is None):
        raise ValidationError(
            "Use 'local' for the control cluster and a named kubeconfig for a remote target"
        )
    ctx = _ctx(control)
    ctx.ensure_namespace(control)
    registry = {
        key: json.loads(value)
        for key, value in (_mapping(ctx, TARGETS_NAME) or {}).items()
    }
    saved = registry.get(name, {})
    if saved and saved["coordination_namespace"] != coordination:
        raise ValidationError(
            f"Target {name!r} already coordinates in {saved['coordination_namespace']!r}; remove its registration before changing that namespace"
        )
    target = _ctx(coordination, kubeconfig=str(kubeconfig or ""))
    cluster_uid = target._oc_json("get", "namespace", "kube-system")["metadata"]["uid"]
    if saved.get("cluster_uid") and saved["cluster_uid"] != cluster_uid:
        raise ValidationError(
            f"Target {name!r} belongs to another cluster; remove its old registration before reusing the name"
        )
    for registered, config in registry.items():
        if registered != name and config.get("cluster_uid") == cluster_uid:
            raise ValidationError(
                f"This cluster is already registered as {registered!r}"
            )
    _claim_target(ctx, target, name, coordination)
    target.ensure_namespace(coordination)
    if install:
        for component in TARGET:
            component.ensure(target)
    if not grafana_url and not kubeconfig:
        if host := bootstrap_grafana.discover_grafana_route_host(ctx):
            grafana_url = f"https://{host}"
    registration = {
        "cluster_uid": cluster_uid,
        "grafana_url": grafana_url or saved.get("grafana_url", ""),
        "name": name,
        "coordination_namespace": coordination,
        "secret": name if kubeconfig else "",
        "host_aliases": host_aliases
        if host_aliases is not None
        else saved.get("host_aliases", {}),
    }
    if kubeconfig:
        flat = target._oc(
            "config", "view", "--minify", "--flatten", "--raw", "-o", "yaml"
        ).stdout
        encoded = base64.b64encode(flat.encode()).decode()
        _install_credential(ctx, registration, encoded)
        _refresh_controller_aliases(ctx)
        role = _doc(
            "Role",
            f"bflow-target-{name}",
            control,
            rules=[
                {
                    "apiGroups": [""],
                    "resources": ["secrets"],
                    "resourceNames": [name],
                    "verbs": ["get"],
                }
            ],
        )
        binding = _bind(
            f"bflow-target-{name}",
            role["metadata"]["name"],
            control,
            CONTROLLER,
            control,
        )
        binding["roleRef"]["kind"] = "Role"
        _apply(ctx, role, binding)
    else:
        _apply(
            ctx,
            _bind(
                "benchflow-controller-local-inventory",
                "benchflow-controller-target-inventory",
                "",
                CONTROLLER,
                control,
                cluster=True,
            ),
        )
        lease_role = "benchflow-controller-node-leases"
        lease_access = _doc(
            "Role",
            lease_role,
            coordination,
            rules=[
                {
                    "apiGroups": ["coordination.k8s.io"],
                    "resources": ["leases"],
                    "verbs": ["get", "list", "create", "delete", "deletecollection"],
                }
            ],
        )
        lease_binding = _bind(lease_role, lease_role, coordination, CONTROLLER, control)
        lease_binding["roleRef"]["kind"] = "Role"
        _apply(target, lease_access, lease_binding)
    capacity = discover_cluster_gpu_capacity(kubeconfig)
    ensure_cluster_queue_resources(
        namespace=control,
        cluster_name=name,
        gpu_capacity=capacity,
        include_local_queue=False,
    )
    _patch(ctx, TARGETS_NAME, {name: json.dumps(registration)})
    for execution in _mapping(ctx, NAMESPACES_NAME) or {}:
        scoped = _ctx(execution)
        data = _mapping(scoped, CONFIG_NAME) or {}
        if key := data.get(f"target.{name}"):
            saved = dict(json.loads(key), **registration)
            if kubeconfig and execution != control:
                _install_credential(scoped, registration, encoded)
            _patch(scoped, CONFIG_NAME, {f"target.{name}": json.dumps(saved)})


def _service_account(ctx: BootstrapContext) -> None:
    ctx._apply_asset_documents(
        "rbac/runner-base.yaml",
        namespace=ctx.options.namespace,
        description="applying runner",
        variables=ctx._base_asset_variables(),
    )


def _execution_runner(ctx):
    _service_account(ctx)
    ctx._apply_asset_documents(
        "rbac/execution-runner.yaml",
        namespace=None,
        description="applying execution RBAC",
        variables=ctx._base_asset_variables(),
    )


def _runner(ctx):
    _service_account(ctx)
    assets.apply_runner_rbac(ctx)
    assets.apply_cluster_monitoring_rbac(ctx)


def _tekton_assets(ctx: BootstrapContext) -> None:
    for tree in ("tasks", "pipelines"):
        assets.apply_manifest_tree(ctx, tekton_assets() / tree, f"Tekton {tree}")


RUNNER = Component("Runner", _runner, "serviceaccount/{runner}")
CLAIMS = Component("Results PVC", assets.apply_workspace_pvcs, "pvc/{results_pvc}")
EXECUTION = (
    Component("Execution runner", _execution_runner, "sa/{runner}"),
    CLAIMS,
    Component("Tekton pipeline", _tekton_assets, "pipeline/benchflow-e2e"),
)
WORKLOAD = (
    RUNNER,
    CLAIMS,
    Component(
        "Runtime security",
        assets.apply_hostpath_runtime_security,
        "sa/benchflow-hostpath-runtime",
    ),
    Component(
        "Python profiler security",
        assets.apply_py_spy_security,
        "sa/benchflow-py-spy-runtime",
    ),
)


def _distribute_secrets(
    control, execution, workload, resources: NamespaceResources
) -> None:
    # Preserve the existing repository secret-file convention for local installations.
    from_files = {}
    for file in sorted((control.repo_root / "config/cluster/secrets").glob("*.yaml")):
        if not file.name.endswith(".example.yaml"):
            for doc in yaml.safe_load_all(file.read_text()):
                if doc and doc.get("kind") == "Secret":
                    data = dict(doc.get("data") or {})
                    data.update(
                        {
                            k: base64.b64encode(str(value).encode()).decode()
                            for k, value in (doc.get("stringData") or {}).items()
                        }
                    )
                    from_files[doc["metadata"]["name"]] = data
    for name, defaults, keys, targets in (
        (
            resources.hf_secret,
            "huggingface-token",
            {"HF_TOKEN": "HF_TOKEN"},
            (execution, workload),
        ),
        (
            resources.mlflow_secret,
            "mlflow-ui-auth",
            {
                "tracking-uri": "MLFLOW_TRACKING_URI",
                "username": "MLFLOW_TRACKING_USERNAME",
                "password": "MLFLOW_TRACKING_PASSWORD",
                "workspace": "MLFLOW_WORKSPACE",
            },
            (execution,),
        ),
        (
            resources.mlflow_s3_secret,
            "mlflow-s3-secret",
            {
                "access-key": "AWS_ACCESS_KEY_ID",
                "secret-key": "AWS_SECRET_ACCESS_KEY",
                "region": "AWS_DEFAULT_REGION",
                "bucket-name": "MLFLOW_S3_BUCKET_NAME",
            },
            (execution,),
        ),
    ):
        secret = control._oc_json(
            "get", "secret", name, "-n", control.options.namespace, "--ignore-not-found"
        )
        values = {
            **(secret.get("data") or {}),
            **from_files.get(name, from_files.get(defaults, {})),
        }
        values.update(
            {
                key: base64.b64encode(os.environ[env].encode()).decode()
                for key, env in keys.items()
                if os.environ.get(env)
            }
        )
        if values:
            for dest in targets:
                _install_secret(dest, name, values)


def onboard(
    control: str,
    execution: str,
    *,
    target: str,
    deployment: str,
    runner: str,
    models_pvc: str,
    resources: NamespaceResources,
    storage: dict[str, str] | None = None,
) -> None:
    storage = storage or {}
    management = _ctx(control)
    registrations = _mapping(management, TARGETS_NAME) or {}
    if target not in registrations:
        raise ValidationError(f"Target {target!r} is not registered in {control}")
    record = json.loads(registrations[target])
    local = not record.get("secret")
    if (
        local
        and execution == deployment
        and resources.results_pvc != resources.target_results_pvc
    ):
        raise ValidationError(
            "A shared execution and deployment namespace requires one results PVC"
        )
    job = _ctx(
        execution,
        runner=runner,
        results_pvc=resources.results_pvc,
        install_models_storage=False,
        **storage,
    )
    job.ensure_namespace(execution)
    for component in EXECUTION:
        component.ensure(job)
    if local and (
        execution != deployment or runner != resources.target_service_account
    ):
        # A same-cluster task may perform target platform setup directly.
        _runner(job)
    role = _bind(
        "benchflow-controller-execution",
        "benchflow-controller-execution",
        execution,
        CONTROLLER,
        control,
    )
    queue = _doc("LocalQueue", target, execution, spec={"clusterQueue": target})
    _apply(job, role, queue)
    with TemporaryDirectory(prefix="bflow-onboard-") as work:
        credential = _target_credential(management, record, work)
        workload = _ctx(
            deployment,
            kubeconfig=credential,
            runner=resources.target_service_account,
            models_pvc=models_pvc,
            results_pvc=resources.target_results_pvc,
            **storage,
        )
        workload.ensure_namespace(deployment)
        for component in WORKLOAD:
            component.ensure(workload)
        if local:
            runner_role = f"bflow-controller-token-{resources.target_service_account}"
            scoped_runner = _doc(
                "Role",
                runner_role,
                deployment,
                rules=[
                    {
                        "apiGroups": [""],
                        "resources": ["serviceaccounts/token"],
                        "resourceNames": [resources.target_service_account],
                        "verbs": ["create"],
                    }
                ],
            )
            grant = _bind(runner_role, runner_role, deployment, CONTROLLER, control)
            grant["roleRef"]["kind"] = "Role"
            _apply(workload, scoped_runner, grant)
        # A local execution identity needs target-side privileges where the pods run.
        if local and (
            runner != resources.target_service_account or execution != deployment
        ):
            base = workload._render_asset_documents(
                "rbac/runner-namespaced.yaml", workload._base_asset_variables()
            )
            for binding in base:
                if binding["kind"] == "RoleBinding":
                    binding["metadata"]["name"] = (
                        f"{binding['metadata']['name']}-from-{execution}"
                    )
                    binding["subjects"] = [
                        {
                            "kind": "ServiceAccount",
                            "name": runner,
                            "namespace": execution,
                        }
                    ]
                    _apply(workload, binding)
        for ctx, account, account_ns in (
            (workload, resources.target_service_account, deployment),
            (job, runner, execution),
        ):
            if (ctx is job and not local) or record[
                "coordination_namespace"
            ] == account_ns:
                continue
            coord = record["coordination_namespace"]
            workload._apply_asset_documents(
                "rbac/coordination.yaml",
                namespace=None,
                description="granting workload coordination",
                variables={
                    "COORDINATION_NAMESPACE": coord,
                    "BENCHFLOW_NAMESPACE": account_ns,
                    "BENCHFLOW_RUNNER": account,
                },
            )
        if credential:
            secret_role = f"bflow-read-target-{target}"
            grant = _bind(secret_role, secret_role, execution, runner, execution)
            grant["roleRef"]["kind"] = "Role"
            _apply(
                job,
                _doc(
                    "Role",
                    secret_role,
                    execution,
                    rules=[
                        {
                            "apiGroups": [""],
                            "resources": ["secrets"],
                            "resourceNames": [record["secret"]],
                            "verbs": ["get"],
                        }
                    ],
                ),
                grant,
            )
        if credential and execution != control:
            _install_credential(
                job, record, base64.b64encode(Path(credential).read_bytes()).decode()
            )
        _distribute_secrets(management, job, workload, resources)
    previous = _mapping(job, CONFIG_NAME) or {}
    existing_target = json.loads(previous.get(f"target.{target}") or "{}")
    _patch(
        job,
        CONFIG_NAME,
        {
            "runner": runner,
            "resources": json.dumps(asdict(resources)),
            "models-pvc": models_pvc,
            "control-namespace": control,
            "default-target": previous.get("default-target") or target,
            f"target.{target}": json.dumps(
                {
                    **record,
                    "deployment_namespace": existing_target.get("deployment_namespace")
                    or deployment,
                }
            ),
            f"workload.{target}.{deployment}": json.dumps(
                {
                    "target_results_pvc": resources.target_results_pvc,
                    "target_service_account": resources.target_service_account,
                    "models_pvc": models_pvc,
                }
            ),
        },
    )
    _patch(management, NAMESPACES_NAME, {execution: "true"})


def inventory(control: str) -> dict:
    ctx = _ctx(control)
    return {
        name: json.loads(value)
        for name, value in (_mapping(ctx, TARGETS_NAME) or {}).items()
    }


def reservations(control: str) -> list:
    ctx = _ctx(control)
    return [
        item
        for ns in (_mapping(ctx, NAMESPACES_NAME) or {})
        for item in list_reservation_workloads(ns)
    ]


def status(control: str) -> dict:
    ctx = _ctx(control)
    targets = inventory(control)
    for registration in targets.values():
        with TemporaryDirectory(prefix="bflow-status-") as directory:
            target = _ctx(
                registration["coordination_namespace"],
                kubeconfig=_target_credential(ctx, registration, directory),
            )
            registration["components"] = {c.label: c.status(target) for c in TARGET}
    now = datetime.now(timezone.utc)
    active = []
    for workload in reservations(control):
        meta = workload["metadata"]
        created = meta.get("creationTimestamp")
        labels = meta.get("labels") or {}
        active.append(
            {
                "name": meta["name"],
                "namespace": meta.get("namespace"),
                "queue": workload.get("spec", {}).get("queueName"),
                "owner": labels.get("benchflow.io/deployment-owner")
                or labels.get("benchflow.io/platform-operation")
                or labels.get("benchflow.io/execution-name")
                or next(
                    (ref.get("name") for ref in meta.get("ownerReferences", [])), None
                ),
                "created": created,
                "age_seconds": max(
                    0,
                    int(
                        (
                            now - datetime.fromisoformat(created.replace("Z", "+00:00"))
                        ).total_seconds()
                    ),
                )
                if created
                else None,
            }
        )
    return {
        "control": {c.label: c.status(ctx) for c in CONTROL},
        "targets": targets,
        "reservations": active,
    }


def remove_target(control: str, name: str) -> None:
    ctx = _ctx(control)
    registered = inventory(control)
    if name not in registered:
        raise ValidationError(f"Target {name!r} is not registered")
    if any(
        queue_name_from_labels(item["metadata"].get("labels", {})) == name
        for item in reservations(control)
    ):
        raise ValidationError(f"Target {name!r} still has active reservations")
    for execution in _mapping(ctx, NAMESPACES_NAME) or {}:
        scoped = _ctx(execution)
        cfg = _mapping(scoped, CONFIG_NAME) or {}
        if f"target.{name}" in cfg:
            if registered[name]["secret"]:
                scoped._oc(
                    "delete",
                    "role,rolebinding",
                    f"bflow-read-target-{name}",
                    "-n",
                    execution,
                    "--ignore-not-found",
                )
            else:
                for key, value in cfg.items():
                    if not key.startswith(f"workload.{name}."):
                        continue
                    workload = key.split(".", 2)[2]
                    account = json.loads(value)["target_service_account"]
                    scoped._oc(
                        "delete",
                        "role,rolebinding",
                        f"bflow-controller-token-{account}",
                        "-n",
                        workload,
                        "--ignore-not-found",
                    )
            changes = {
                key: None
                for key in cfg
                if key.startswith(f"workload.{name}.") or key == f"target.{name}"
            }
            if cfg.get("default-target") == name:
                changes["default-target"] = next(
                    (
                        k.split(".", 1)[1]
                        for k in sorted(cfg)
                        if k.startswith("target.") and k != f"target.{name}"
                    ),
                    None,
                )
            _patch(scoped, CONFIG_NAME, changes)
            scoped._oc(
                "delete", "localqueue", name, "-n", execution, "--ignore-not-found"
            )
            if registered[name]["secret"] and execution != control:
                scoped._oc(
                    "delete",
                    "secret",
                    registered[name]["secret"],
                    "-n",
                    execution,
                    "--ignore-not-found",
                )
    ctx._oc("delete", "clusterqueue", name, "--ignore-not-found")
    if not registered[name].get("marker_removed"):
        _release_target(ctx, registered[name])
        _patch(
            ctx,
            TARGETS_NAME,
            {name: json.dumps({**registered[name], "marker_removed": True})},
        )
    if registered[name]["secret"]:
        ctx._oc(
            "delete",
            "secret",
            registered[name]["secret"],
            "-n",
            control,
            "--ignore-not-found",
        )
        ctx._oc(
            "delete",
            "role,rolebinding",
            f"bflow-target-{name}",
            "-n",
            control,
            "--ignore-not-found",
        )
        _refresh_controller_aliases(ctx)
    else:
        ctx._oc(
            "delete",
            "clusterrolebinding",
            "benchflow-controller-local-inventory",
            "--ignore-not-found",
        )
        ctx._oc(
            "delete",
            "role,rolebinding",
            "benchflow-controller-node-leases",
            "-n",
            registered[name]["coordination_namespace"],
            "--ignore-not-found",
        )
    _patch(ctx, TARGETS_NAME, {name: None})
