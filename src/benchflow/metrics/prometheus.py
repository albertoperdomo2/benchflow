from __future__ import annotations

import json
import math
import os
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from http.client import HTTPException
from pathlib import Path

from ..cluster import CommandError, remaining_command_time, require_any_command
from ..llmd_epp import resolve_llmd_epp_identity
from ..llmd_layout import router_release_name
from ..lmcache import METRICS_SCRAPE_INTERVAL_SECONDS, lmcache_spec
from ..contracts.bundle import measurement_times
from ..contracts.deployment import DeploymentSource
from ..contracts.models import MetricsProfileSpec, ResolvedRunPlan, ValidationError
from ..ui import detail, step, success, warning
from .request import (
    PrometheusRequest,
    cluster_service,
    duration_seconds,
    render_query,
    variables,
)

_NO_POD_MATCH = "a^"
_HOST_PATH_FILESYSTEM_TYPES = "tmpfs|overlay|squashfs|proc|sysfs|devtmpfs|cgroup2"


def _promql_regex_escape(value: str) -> str:
    return re.escape(value).replace("\\", "\\\\")


def _timestamp_param(instant: datetime) -> float | int:
    value = instant.timestamp()
    return int(value) if value.is_integer() else value


def _summarize_series(result: list[dict[str, object]]) -> dict[str, object]:
    samples: list[float] = []
    latest_values: list[float] = []

    for series in result:
        values = series.get("values") or []
        if not isinstance(values, list):
            continue
        parsed_values: list[float] = []
        for pair in values:
            try:
                value = float(pair[1])
                if math.isfinite(value):
                    parsed_values.append(value)
            except (IndexError, TypeError, ValueError):
                continue
        if parsed_values:
            samples.extend(parsed_values)
            latest_values.append(parsed_values[-1])

    if not samples:
        return {
            "series_count": len(result),
            "sample_count": 0,
            "min": None,
            "max": None,
            "avg": None,
            "latest_avg": None,
        }

    return {
        "series_count": len(result),
        "sample_count": len(samples),
        "min": min(samples),
        "max": max(samples),
        "avg": sum(samples) / len(samples),
        "latest_avg": (sum(latest_values) / len(latest_values))
        if latest_values
        else None,
    }


def _series_name(metric_name: str, metric_labels: dict[str, object]) -> str:
    exported_pod = metric_labels.get("exported_pod")
    if exported_pod:
        parts = [str(exported_pod)]
        gpu = metric_labels.get("gpu")
        device = metric_labels.get("device")
        if gpu not in {None, ""}:
            parts.append(f"gpu={gpu}")
        elif device not in {None, ""}:
            parts.append(str(device))
        return " ".join(parts)

    preferred = (
        "pod",
        "exported_pod",
        "container",
        "instance",
        "device",
        "gpu",
        "model_name",
    )
    for key in preferred:
        value = metric_labels.get(key)
        if value:
            return str(value)
    if not metric_labels:
        return metric_name
    pairs = [
        f"{key}={value}"
        for key, value in sorted(metric_labels.items())
        if key != "__name__"
    ]
    return ", ".join(pairs) if pairs else metric_name


def _normalize_series(
    metric_name: str, result: list[dict[str, object]]
) -> list[dict[str, object]]:
    normalized: list[dict[str, object]] = []
    for series in result:
        metric_labels = series.get("metric") or {}
        if not isinstance(metric_labels, dict):
            metric_labels = {}
        series_name = _series_name(metric_name, metric_labels)
        values = series.get("values") or []
        if not isinstance(values, list):
            continue
        for pair in values:
            try:
                timestamp = float(pair[0])
                value = float(pair[1])
                if not math.isfinite(value):
                    continue
                instant = datetime.fromtimestamp(timestamp, tz=timezone.utc)
            except (IndexError, TypeError, ValueError, OverflowError, OSError):
                continue
            normalized.append(
                {
                    "time": instant.isoformat().replace("+00:00", "Z"),
                    "timestamp": timestamp,
                    "value": value,
                    "series": series_name,
                    "labels": metric_labels,
                }
            )
    return normalized


def _query_template_values(
    plan: DeploymentSource,
    metrics_release_name: str,
) -> dict[str, str]:
    platform = str(plan.deployment.platform or "").strip().lower()
    mode = str(plan.deployment.mode or "").strip().lower()
    modelserver_pod_regex = f".*{metrics_release_name}.*"
    scheduler_pod_regex = _NO_POD_MATCH
    scheduler_endpoint_regex = _NO_POD_MATCH

    if platform == "llm-d":
        modelserver_pod_regex = f"ms-{metrics_release_name}-.*"
        scheduler_pod_regex = f"{router_release_name(metrics_release_name)}-epp.*"
        scheduler_endpoint_regex = "(metrics|http-metrics)"
    elif platform == "rhoai":
        if mode != "isvc":
            scheduler_pod_regex = f".*{metrics_release_name}.*router-scheduler.*"
            scheduler_endpoint_regex = "metrics"

    return {
        "namespace": plan.deployment.namespace,
        "coordination_namespace": plan.target_cluster.coordination_namespace,
        "release": metrics_release_name,
        "modelserver_pod_regex": modelserver_pod_regex,
        "scheduler_pod_regex": scheduler_pod_regex,
        "scheduler_endpoint_regex": scheduler_endpoint_regex,
        "hostpath_mount_regex": _hostpath_mount_regex(plan),
        "hostpath_filesystem_exclude_regex": _HOST_PATH_FILESYSTEM_TYPES,
        "runtime_pvc_regex": _runtime_pvc_regex(plan),
        "ceph_pvc_regex": _ceph_pvc_regex(plan),
        "ceph_pool_regex": _ceph_pool_regex(plan),
    }


def _resolved_scheduler_pod_regex(
    namespace: str,
    metrics_release_name: str,
    gateway: str,
    require_observed: bool = False,
) -> str:
    identity = resolve_llmd_epp_identity(
        namespace,
        metrics_release_name,
        gateway,
        require_any_command("oc", "kubectl"),
    )
    if require_observed and not identity.observed:
        raise ValidationError(
            f"Could not observe the scheduler for {namespace}/{metrics_release_name}. "
            "Supply --query-value scheduler_pod_regex=VALUE."
        )
    return f"{_promql_regex_escape(identity.deployment_name)}.*"


def _runtime_pvc_regex(plan: DeploymentSource) -> str:
    claim_names = {
        str(pvc_mount.claim_name or "").strip()
        for pvc_mount in plan.deployment.runtime.pvc_mounts
    }
    claim_names.discard("")
    if not claim_names:
        return _NO_POD_MATCH
    escaped = [_promql_regex_escape(item) for item in sorted(claim_names)]
    return f"^({'|'.join(escaped)})$"


def _is_ceph_pvc_mount(pvc_mount: object) -> bool:
    storage_class = str(getattr(pvc_mount, "storage_class_name", "") or "").lower()
    return not storage_class or "ceph" in storage_class or "rook" in storage_class


def _ceph_pvc_regex(plan: DeploymentSource) -> str:
    claim_names = {
        str(pvc_mount.claim_name or "").strip()
        for pvc_mount in plan.deployment.runtime.pvc_mounts
        if _is_ceph_pvc_mount(pvc_mount)
    }
    claim_names.discard("")
    if not claim_names:
        return _NO_POD_MATCH
    escaped = [_promql_regex_escape(item) for item in sorted(claim_names)]
    return f"^({'|'.join(escaped)})$"


def _ceph_pool_regex(plan: DeploymentSource) -> str:
    pvc_mounts = [
        pvc_mount
        for pvc_mount in plan.deployment.runtime.pvc_mounts
        if _is_ceph_pvc_mount(pvc_mount)
    ]
    if not pvc_mounts:
        return _NO_POD_MATCH

    return ".*(cephfs|cephfilesystem|filesystem).*|.*[-_.]data[0-9]*.*"


def _hostpath_mount_regex(plan: DeploymentSource) -> str:
    mountpoints: set[str] = set()
    for host_path in plan.deployment.runtime.host_paths:
        raw_path = str(host_path.host_path or "").strip()
        if not raw_path.startswith("/"):
            continue
        path = Path(raw_path)
        candidates = [path]
        if path.parent != path and str(path.parent) != "/":
            candidates.append(path.parent)
        for candidate in candidates:
            value = str(candidate).rstrip("/") or "/"
            if value != "/":
                mountpoints.add(value)
    if not mountpoints:
        return _NO_POD_MATCH
    escaped = [
        _promql_regex_escape(item)
        for item in sorted(mountpoints, key=len, reverse=True)
    ]
    return f"^({'|'.join(escaped)})$"


def metrics_request(
    spec: MetricsProfileSpec,
    profile: str,
    *,
    deployment: DeploymentSource | None = None,
    prometheus_url: str | None = None,
    namespace: str | None = None,
    release: str | None = None,
    query_values: dict[str, str] | None = None,
) -> PrometheusRequest:
    """Resolve static query inputs. A scheduler lookup, if needed, runs on the target."""
    supplied = dict(query_values or {})
    needed = variables(spec.queries)
    context = {"hostpath_filesystem_exclude_regex": _HOST_PATH_FILESYSTEM_TYPES}
    scheduler_gateway = None
    if deployment is not None:
        serving_namespace = deployment.deployment.namespace
        serving_release = deployment.deployment.target.scoped_release_name(
            deployment.deployment.release_name
        )
        if (namespace and namespace != serving_namespace) or (
            release and release != serving_release
        ):
            raise ValidationError(
                "The metrics namespace and release must match the referenced deployment"
            )
        namespace, release = serving_namespace, serving_release
        context.update(_query_template_values(deployment, serving_release))
        if (
            deployment.deployment.platform == "llm-d"
            and "scheduler_pod_regex" in needed
            and "scheduler_pod_regex" not in supplied
        ):
            scheduler_gateway = deployment.deployment.gateway or ""
            context.pop("scheduler_pod_regex")
    for key, value in (("namespace", namespace), ("release", release)):
        if value is not None:
            if key in supplied and value != supplied[key]:
                raise ValidationError(
                    f"Conflicting values for Prometheus query input {key!r}"
                )
            context[key] = value
    unused = supplied.keys() - needed
    if unused:
        raise ValidationError(
            "The metrics profile has no query using: " + ", ".join(sorted(unused))
        )
    context.update(supplied)
    return PrometheusRequest(
        profile=profile,
        prometheus_url=(prometheus_url or spec.prometheus_url).rstrip("/"),
        query_step=spec.query_step,
        query_timeout=spec.query_timeout,
        verify_tls=spec.verify_tls,
        queries=dict(spec.queries),
        query_values={name: value for name, value in context.items() if name in needed},
        namespace=namespace or supplied.get("namespace"),
        release=release or supplied.get("release"),
        scheduler_gateway=scheduler_gateway,
        lmcache_final_scrapes=bool(
            deployment is not None and lmcache_spec(deployment.deployment) is not None
        ),
    )


def collect_metrics(
    plan: ResolvedRunPlan,
    *,
    benchmark_start_time: str,
    benchmark_end_time: str,
    artifacts_dir: Path,
) -> Path:
    return collect_prometheus(
        metrics_request(plan.metrics, plan.profiles.metrics, deployment=plan),
        start=benchmark_start_time,
        end=benchmark_end_time,
        artifacts_dir=artifacts_dir,
        target_credentials=True,
        require_observed_scheduler=False,
    )


def collect_prometheus(
    request: PrometheusRequest,
    *,
    start: str,
    end: str,
    artifacts_dir: Path,
    target_credentials: bool = False,
    require_observed_scheduler: bool = True,
) -> Path:
    start_time, end_time = measurement_times(start, end)
    metrics_dir = artifacts_dir / "metrics"
    raw_dir = metrics_dir / "raw"
    prometheus_dir = metrics_dir / "prometheus"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    prometheus_dir.mkdir(parents=True, exist_ok=True)
    step(f"Collecting Prometheus metrics from {start} to {end}")
    detail(f"Prometheus URL: {request.prometheus_url}")
    detail(
        f"Query step: {request.query_step}, timeout: {request.query_timeout}, "
        f"TLS verification: {'enabled' if request.verify_tls else 'disabled'}"
    )
    template_values = dict(request.query_values)
    if request.scheduler_gateway is not None:
        template_values["scheduler_pod_regex"] = _resolved_scheduler_pod_regex(
            request.namespace,
            request.release,
            request.scheduler_gateway,
            require_observed_scheduler,
        )
    queries = request.queries
    if not queries:
        (metrics_dir / "metrics_summary.json").write_text(
            json.dumps(
                {"status": "disabled", "reason": "no metrics queries configured"},
                indent=2,
            ),
            encoding="utf-8",
        )
        warning("No metrics queries configured; wrote disabled metrics summary")
        return metrics_dir

    service_account = Path("/var/run/secrets/kubernetes.io/serviceaccount")
    use_service_account = (
        target_credentials
        and request.prometheus_url.startswith("https://")
        and cluster_service(request.prometheus_url, validate_domain=True)
    )
    token = os.environ.get("PROMETHEUS_BEARER_TOKEN", "").strip()
    if not token and use_service_account and (service_account / "token").exists():
        token = (service_account / "token").read_text(encoding="utf-8").strip()
    if request.verify_tls:
        ca = service_account / "ca.crt"
        ssl_context = ssl.create_default_context(
            cafile=str(ca) if use_service_account and ca.is_file() else None
        )
    else:
        ssl_context = ssl._create_unverified_context()

    request_timeout = duration_seconds(request.query_timeout) + 15
    query_end_times = {name: end_time for name in queries}
    if request.lmcache_final_scrapes:
        # Transfer counters are created on first use. A short workload can finish
        # before their first scrape, so retain two scrape intervals afterwards.
        # Align the end to the query grid so its final evaluation is included.
        query_step_seconds = duration_seconds(request.query_step)
        cache_end_time = end_time + timedelta(
            seconds=2 * METRICS_SCRAPE_INTERVAL_SECONDS
        )
        cache_end_time = start_time + timedelta(
            seconds=math.ceil(
                (cache_end_time - start_time).total_seconds() / query_step_seconds
            )
            * query_step_seconds
        )
        for name, query in queries.items():
            if "lmcache_mp_" in query:
                query_end_times[name] = cache_end_time
    collection_end_time = max(query_end_times.values())
    failures: dict[str, str] = {}
    if collection_end_time > end_time:
        detail(
            "LMCache metrics include final scrapes through "
            f"{collection_end_time.isoformat().replace('+00:00', 'Z')}"
        )
        wait_seconds = collection_end_time.timestamp() - time.time()
        if wait_seconds > 0:
            try:
                available = remaining_command_time()
            except CommandError:
                available = 0
            if available is not None and wait_seconds >= available:
                observed = datetime.fromtimestamp(time.time(), timezone.utc)
                for name, requested in query_end_times.items():
                    if requested > observed:
                        query_end_times[name] = observed
                        failures[name] = (
                            "Final scrapes fall outside the evidence collection time budget"
                        )
                collection_end_time = max(query_end_times.values())
            else:
                detail(f"Waiting {wait_seconds:.1f}s for final LMCache scrapes")
                time.sleep(wait_seconds)

    query_metadata: dict[str, str] = {}
    source = {
        "benchmark_start_time": start_time.isoformat().replace("+00:00", "Z"),
        "benchmark_end_time": end_time.isoformat().replace("+00:00", "Z"),
        "collection_end_time": collection_end_time.isoformat().replace("+00:00", "Z"),
    }
    if request.namespace is not None:
        source["namespace"] = request.namespace
    if request.release is not None:
        source["release_name"] = request.release
    archive_index = {**source, "metrics": {}}
    summary: dict[str, object] = {
        **source,
        "metrics_profile": request.profile,
        "prometheus_url": request.prometheus_url,
        "verify_tls": request.verify_tls,
        "query_step": request.query_step,
        "query_timeout": request.query_timeout,
        "query_context": template_values,
        "queries": {},
        "failures": failures,
    }
    detail(
        f"Collecting {len(queries)} metrics quer{'y' if len(queries) == 1 else 'ies'}"
    )

    for metric_name, query_template in sorted(queries.items()):
        resolved_query = render_query(query_template, template_values)
        query_metadata[metric_name] = resolved_query
        try:
            client_timeout = remaining_command_time(request_timeout)
        except CommandError as exc:
            failures[metric_name] = str(exc)
            continue
        detail(f"Querying metric {metric_name}")
        params = urllib.parse.urlencode(
            {
                "query": resolved_query,
                "start": _timestamp_param(start_time),
                "end": _timestamp_param(query_end_times[metric_name]),
                "step": request.query_step,
                "timeout": (
                    f"{max(1, int(client_timeout * 1000))}ms"
                    if client_timeout < request_timeout - 15
                    else request.query_timeout
                ),
            }
        )
        url = f"{request.prometheus_url.rstrip('/')}/api/v1/query_range?{params}"
        http_request = urllib.request.Request(
            url, headers={"Accept": "application/json"}
        )
        if token:
            # urllib strips unredirected headers when following a redirect.
            http_request.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(
                http_request, timeout=client_timeout, context=ssl_context
            ) as response:
                payload = json.load(response)
            if (
                token
                and isinstance(payload, dict)
                and payload.get("status") != "success"
            ):
                # Error messages from a proxy can include a copy of the credentials.
                for field in ("error", "errorType"):
                    if isinstance(payload.get(field), str):
                        payload[field] = payload[field].replace(token, "[redacted]")
            (prometheus_dir / f"{metric_name}.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            if not isinstance(payload, dict) or payload.get("status") != "success":
                reason = (
                    payload.get("error", "query failed")
                    if isinstance(payload, dict)
                    else "invalid response"
                )
                raise ValueError(f"Prometheus returned {reason}")
            data = payload.get("data")
            if (
                not isinstance(data, dict)
                or data.get("resultType", "matrix") != "matrix"
            ):
                raise ValueError("Prometheus did not return a range-query matrix")
            result = data.get("result")
            if not isinstance(result, list) or not all(
                isinstance(item, dict)
                and isinstance(item.get("values"), list)
                and all(
                    isinstance(point, list) and len(point) == 2
                    for point in item["values"]
                )
                for item in result
            ):
                raise ValueError("Prometheus returned malformed series data")
        except urllib.error.HTTPError as exc:
            failures[metric_name] = f"Prometheus returned HTTP {exc.code}"
            warning(f"Metric query failed for {metric_name}: {failures[metric_name]}")
            continue
        except (ValueError, OSError, HTTPException) as exc:
            failures[metric_name] = (
                str(exc).replace(token, "[redacted]") if token else str(exc)
            )
            warning(f"Metric query failed for {metric_name}: {failures[metric_name]}")
            continue
        (raw_dir / f"{metric_name}.json").write_text(
            json.dumps(_normalize_series(metric_name, result), indent=2),
            encoding="utf-8",
        )
        metric_summary = _summarize_series(result)
        metric_summary["query"] = resolved_query
        metric_summary["query_end_time"] = (
            query_end_times[metric_name].isoformat().replace("+00:00", "Z")
        )
        summary["queries"][metric_name] = metric_summary
        archive_index["metrics"][metric_name] = {
            "query": resolved_query,
            "query_end_time": metric_summary["query_end_time"],
            "series_count": metric_summary["series_count"],
            "sample_count": metric_summary["sample_count"],
            "path": f"metrics/raw/{metric_name}.json",
            "prometheus_path": f"metrics/prometheus/{metric_name}.json",
        }
        detail(
            f"{metric_name}: {metric_summary['series_count']} series, "
            f"{metric_summary['sample_count']} samples"
        )

    (metrics_dir / "resolved_queries.json").write_text(
        json.dumps(query_metadata, indent=2), encoding="utf-8"
    )
    (metrics_dir / "archive_index.json").write_text(
        json.dumps(archive_index, indent=2), encoding="utf-8"
    )
    (metrics_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    if summary["failures"]:
        raise CommandError(json.dumps(summary["failures"], indent=2))
    success(
        f"Collected metrics into {metrics_dir} "
        f"({len(summary['queries'])} successful quer{'y' if len(summary['queries']) == 1 else 'ies'})"
    )
    return metrics_dir
