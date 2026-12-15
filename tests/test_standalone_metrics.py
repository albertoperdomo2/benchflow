import json
import shutil
import ssl
from contextlib import nullcontext
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from benchflow.bundle import load_bundle, write_manifest
from benchflow.cluster import CommandError
from benchflow.contracts.bundle import measurement_times
from benchflow.contracts import BundleManifest, ValidationError
from benchflow.contracts.models import Metadata, MetricsProfile, MetricsProfileSpec
from benchflow.metrics import prometheus
from benchflow.metrics.request import (
    PrometheusRequest,
    duration_seconds,
)
from benchflow.reporting.metrics import load_metrics_archive
from benchflow.toolbox.metrics import collect_profile_metrics, collect_worker_metrics


START = "2024-01-02T03:04:05.250Z"
END = "2024-01-02T03:04:07.250Z"
URL = "https://monitor.example/proxy/prometheus"
SUCCESS = {
    "status": "success",
    "data": {
        "resultType": "matrix",
        "result": [
            {
                "metric": {"pod": "server-1"},
                "values": [[1704164645.25, "3"], [1704164646.25, "NaN"]],
            }
        ],
    },
}


def profile(queries, url=URL):
    return MetricsProfile(
        "v1",
        "MetricsProfile",
        Metadata("telemetry"),
        MetricsProfileSpec(
            prometheus_url=url,
            query_step="250ms",
            query_timeout="2s",
            verify_tls=True,
            queries=queries,
        ),
    )


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.delenv("PROMETHEUS_BEARER_TOKEN", raising=False)
    monkeypatch.setattr(
        prometheus,
        "require_any_command",
        lambda *_: pytest.fail("unexpected Kubernetes lookup"),
    )
    monkeypatch.setattr(
        prometheus.urllib.request,
        "urlopen",
        lambda *_, **kw: pytest.fail("unexpected HTTP call"),
    )


def test_attach_to_endpoint_bundle_using_measured_window_and_portable_report(
    tmp_path, monkeypatch
):
    from benchflow.cli import main

    bundle = tmp_path / "endpoint"
    bundle.mkdir()
    (bundle / "benchmark").mkdir()
    (bundle / "benchmark/benchmarks.json").write_text('{"benchmarks":[]}')
    original = BundleManifest(
        producer="benchflow",
        tool="guidellm",
        model="served-model",
        outcome="succeeded",
        evidence={"benchmark": "benchmark"},
        steps={"benchmark": "succeeded"},
        measurement_window={"start": START, "end": END},
    )
    write_manifest(bundle, original)
    calls = []

    def fake(request, *, timeout, context):
        assert context.verify_mode == ssl.CERT_REQUIRED and timeout == 17
        assert request.get_header("Authorization") == "Bearer private-monitor-token"
        assert "Authorization" not in request.headers  # Never forwarded on redirects.
        parsed = urlsplit(request.full_url)
        assert parsed.path == "/proxy/prometheus/api/v1/query_range"
        params = parse_qs(parsed.query)
        calls.append(params["query"][0])
        assert params["start"] == ["1704164645.25"] and params["end"] == [
            "1704164647.25"
        ]
        return StringIO(json.dumps(SUCCESS))

    monkeypatch.setenv("PROMETHEUS_BEARER_TOKEN", "private-monitor-token")
    monkeypatch.setattr(prometheus.urllib.request, "urlopen", fake)
    p = profile({"queue": 'up{namespace="$namespace",instance=~"${server_re}"}'})
    options = dict(
        bundle=bundle, namespace="team-a", query_values={"server_re": "worker-[0-9]+"}
    )
    result = collect_profile_metrics(p, **options)
    assert collect_profile_metrics(p, **options) == result
    assert calls == ['up{namespace="team-a",instance=~"worker-[0-9]+"}']
    manifest = load_bundle(bundle)
    assert manifest.steps == {"benchmark": "succeeded", "collect-metrics": "succeeded"}
    assert (
        manifest.measurement_window == original.measurement_window
        and manifest.tool == original.tool
    )
    archive = load_metrics_archive("local", result, {}, {}, "#333333")
    assert archive.namespace == "team-a"
    assert archive.metrics_summary["queries"]["queue"]["sample_count"] == 1
    assert json.loads((result / "prometheus/queue.json").read_text()) == SUCCESS
    assert (
        json.loads((result / "raw/queue.json").read_text())[0]["timestamp"]
        == 1704164645.25
    )
    assert not any(
        b"private-monitor-token" in f.read_bytes()
        for f in bundle.rglob("*")
        if f.is_file()
    )
    assert (
        main(
            [
                "report",
                "metrics",
                str(bundle),
                "--output",
                str(tmp_path / "metrics.html"),
            ]
        )
        == 0
    )
    page = (tmp_path / "metrics.html").read_text()
    assert "<h3>queue</h3>" in page and "server-1" in page


def test_default_metrics_report_includes_matching_dashboard_and_custom_queries(
    tmp_path,
):
    from benchflow.cli import main

    root = tmp_path / "saved"
    metrics = root / "metrics"
    raw = metrics / "raw"
    raw.mkdir(parents=True)
    queries = {
        "tokens": '{__name__=~"(vllm|kserve_vllm):prompt_tokens_total", namespace="team", pod=~".*demo.*"}',
        "tenant_queue": "sum by(worker)(tenant_pending_total)",
    }
    (metrics / "archive_index.json").write_text(
        json.dumps({"namespace": "team", "release_name": "demo"})
    )
    (metrics / "metrics_summary.json").write_text(
        json.dumps(
            {
                "queries": {
                    name: {"query": expression} for name, expression in queries.items()
                }
            }
        )
    )
    for name in queries:
        (raw / f"{name}.json").write_text(
            json.dumps(
                [
                    {
                        "series": f"worker-{name}",
                        "labels": {"pod": f"pod-{name}"},
                        "timestamp": 1.0,
                        "time": "1970-01-01T00:00:01Z",
                        "value": 2.0,
                    }
                ]
            )
        )
    output = tmp_path / "mixed.html"
    assert main(["report", "metrics", str(root), "-o", str(output)]) == 0
    page = output.read_text()
    assert "<h3>Prompt Tokens Total</h3>" in page and "<h3>tokens</h3>" not in page
    assert "<h3>tenant_queue</h3>" in page and "worker-tenant_queue" in page


def test_queries_need_only_their_own_variables_and_preserve_promql_backreferences(
    tmp_path, monkeypatch
):
    captures = []

    def fake(req, **kw):
        assert not req.has_header("Authorization")
        captures.extend(parse_qs(urlsplit(req.full_url).query)["query"])
        return StringIO(json.dumps(SUCCESS))

    monkeypatch.setattr(prometheus.urllib.request, "urlopen", fake)
    p = profile(
        {
            "up": 'label_replace(up{job="$job",zone="$job_zone"}, "pod", "$1", "name", "(.*)")'
        }
    )
    with pytest.raises(ValidationError, match="--query-value job_zone=VALUE"):
        collect_profile_metrics(
            p,
            bundle=tmp_path / "missing",
            start=START,
            end=END,
            query_values={"job": "x"},
        )
    assert not (tmp_path / "missing").exists()
    result = collect_profile_metrics(
        p,
        bundle=tmp_path / "new",
        start=START,
        end=END,
        query_values={"job": "$job_zone", "job_zone": "east"},
    )
    assert captures == [
        'label_replace(up{job="$job_zone",zone="east"}, "pod", "$1", "name", "(.*)")'
    ]
    assert "namespace" not in json.loads((result / "archive_index.json").read_text())
    assert load_bundle(result.parent).tags["benchflow.bundle_kind"] == "collection"


@pytest.mark.parametrize(
    "queries,url,pattern",
    [
        ({"../outside": "up"}, URL, "filename"),
        ({"x": "up"}, "https://user:private@example.test", "without credentials"),
        ({"x": "up"}, "https://example.test?auth=private", "without credentials"),
        (
            {"x": 'm{namespace="$namespace",release="$release"}'},
            URL,
            "--namespace.*--release",
        ),
    ],
)
def test_reject_invalid_profile_before_http_or_file_write(
    queries, url, pattern, tmp_path
):
    with pytest.raises(ValidationError, match=pattern) as error:
        collect_profile_metrics(
            profile(queries, url), bundle=tmp_path / "new", start=START, end=END
        )
    assert "private" not in str(error.value)
    assert not (tmp_path / "new").exists()


def test_failed_queries_preserve_good_files_and_same_request_can_retry(
    tmp_path, monkeypatch
):
    calls = []

    def fake(request, **kw):
        query = parse_qs(urlsplit(request.full_url).query)["query"][0]
        calls.append(query)
        payload = (
            {"status": "success", "data": {"result": [{"values": 3}]}}
            if query == "broken" and calls.count("broken") == 1
            else SUCCESS
        )
        return StringIO(json.dumps(payload))

    monkeypatch.setattr(prometheus.urllib.request, "urlopen", fake)
    p = profile({"ok": "up", "other": "broken"})
    root = tmp_path / "collection"
    with pytest.raises(CommandError, match="malformed"):
        collect_profile_metrics(p, bundle=root, start=START, end=END)
    assert load_bundle(root).outcome == "failed"
    assert (root / "metrics/raw/ok.json").is_file() and (
        root / "metrics/prometheus/other.json"
    ).is_file()
    with pytest.raises(ValidationError, match="different request"):
        collect_profile_metrics(
            p,
            bundle=root,
            prometheus_url="https://another.example",
            start=START,
            end=END,
        )
    collect_profile_metrics(p, bundle=root, start=START, end=END)
    assert load_bundle(root).outcome == "succeeded"
    summary = json.loads((root / "metrics/metrics_summary.json").read_text())
    assert summary["failures"] == {} and set(summary["queries"]) == {"ok", "other"}
    assert set(
        json.loads((root / "metrics/archive_index.json").read_text())["metrics"]
    ) == {"ok", "other"}
    assert calls.count("up") == 1 and calls.count("broken") == 2


def test_cli_collects_custom_profile_with_url_override_and_no_cluster(
    tmp_path, monkeypatch
):
    from benchflow.cli import main

    directory = tmp_path / "profiles"
    directory.mkdir()
    (directory / "metrics.yaml").write_text(
        "apiVersion: benchflow.io/v1alpha1\nkind: MetricsProfile\nmetadata: {name: tenant}\n"
        'spec:\n  queries:\n    queue: up{zone="$zone"}\n'
    )
    root = tmp_path / "portable"
    calls = []

    def fake(req, **kw):
        calls.extend(parse_qs(urlsplit(req.full_url).query)["query"])
        return StringIO(json.dumps(SUCCESS))

    monkeypatch.setattr(prometheus.urllib.request, "urlopen", fake)
    assert (
        main(
            [
                "collect",
                "metrics",
                "--profiles-dir",
                str(directory),
                "--metrics-profile",
                "tenant",
                "--prometheus-url",
                URL,
                "--query-value",
                "zone=dev",
                "--bundle",
                str(root),
                "--start",
                START,
                "--end",
                END,
            ]
        )
        == 0
    )
    assert calls == ['up{zone="dev"}']
    assert load_bundle(root).steps == {"collect-metrics": "succeeded"}


def test_mounted_service_account_stays_with_its_cluster_service(monkeypatch, tmp_path):
    account = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
    exists, read = Path.exists, Path.read_text
    monkeypatch.setattr(Path, "exists", lambda p: p == account or exists(p))
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda p, **kw: "private-service-token" if p == account else read(p, **kw),
    )
    seen = []

    def fake(request, **kw):
        seen.append(request.get_header("Authorization"))
        return StringIO(json.dumps(SUCCESS))

    monkeypatch.setattr(prometheus.urllib.request, "urlopen", fake)
    for scheme in (
        "https://monitor.ns.svc:9091",
        "https://monitor.ns.svc.cluster.local",
        "https://monitor.ns.svc.external.example",
        "http://monitor.ns.svc",
    ):
        req = prometheus.metrics_request(profile({"x": "up"}, scheme).spec, "test")
        collect_worker_metrics(
            json.dumps(asdict(req)),
            bundle=tmp_path / scheme.split("/")[2],
            start=START,
            end=END,
        )
    assert seen == [
        "Bearer private-service-token",
        "Bearer private-service-token",
        None,
        None,
    ]


def test_windows_and_durations_are_unambiguous():
    assert duration_seconds("1m250ms") == 60.25
    for value in ("0", "-3s", "1x", "inf", "NaN", ""):
        with pytest.raises(ValidationError):
            duration_seconds(value)
    assert measurement_times(START, START)[0] == measurement_times(START, START)[1]
    for start, end in ((END, START), ("2024-01-02", END), ("not a time", END)):
        with pytest.raises(ValidationError):
            measurement_times(start, end)


@pytest.fixture
def release(monkeypatch):
    from benchflow.config import deployment

    monkeypatch.setattr(deployment, "configure_profile_target", lambda req: req)
    return deployment.request_for_deployment(
        "llm-d-optimized-baseline",
        model="served/model",
        namespace="workloads",
        cluster="lab",
    )


def test_missing_scheduler_identity_requires_explicit_value(
    release, tmp_path, monkeypatch
):
    from benchflow.llmd_epp import LlmdEppIdentity

    monkeypatch.setattr("benchflow.kube.target_plan", lambda plan: nullcontext(plan))
    monkeypatch.setattr(prometheus, "require_any_command", lambda *_: "offline")
    monkeypatch.setattr(
        prometheus,
        "resolve_llmd_epp_identity",
        lambda *_: LlmdEppIdentity("release", "assumed-epp", (), observed=False),
    )
    with pytest.raises(ValidationError, match="--query-value scheduler_pod_regex"):
        collect_profile_metrics(
            profile({"queue": 'up{pod=~"$scheduler_pod_regex"}'}),
            deployment=release,
            bundle=tmp_path / "metrics",
            start=START,
            end=END,
        )


def test_owned_deployment_uses_known_identity_with_reachable_http(
    release, tmp_path, monkeypatch
):
    from benchflow.kube import executors

    monkeypatch.setattr(
        executors,
        "select_executor",
        lambda *_, **kw: pytest.fail("unnecessary cluster execution"),
    )
    monkeypatch.setattr(
        "benchflow.kube.target_plan",
        lambda *_, **kw: pytest.fail("unnecessary credential lookup"),
    )
    calls = []

    def fake(req, **kw):
        calls.extend(parse_qs(urlsplit(req.full_url).query)["query"])
        return StringIO(json.dumps(SUCCESS))

    monkeypatch.setattr(prometheus.urllib.request, "urlopen", fake)
    p = profile(
        {
            "queue": 'up{namespace="$namespace",epp=~"$scheduler_pod_regex",pod=~"$modelserver_pod_regex"}'
        }
    )
    collect_profile_metrics(
        p,
        bundle=tmp_path / "portable",
        start=START,
        end=END,
        deployment=release,
        query_values={"scheduler_pod_regex": "custom-epp-.*"},
    )
    assert calls == [
        f'up{{namespace="workloads",epp=~"custom-epp-.*",pod=~"ms-{release.deployment.release_name}-.*"}}'
    ]
    provenance = json.loads(
        (tmp_path / "portable/collection/collect-metrics.json").read_text()
    )["request"]["inputs"]
    assert provenance["deployment"]["target"] == "lab"
    assert (
        "model" not in provenance
        and "benchmark" not in provenance
        and "mlflow" not in provenance
    )


def test_sealed_target_job_recovers_evidence_after_caller_exit(
    release, tmp_path, monkeypatch
):
    from benchflow.cli import main
    from benchflow.kube import executors

    class CallerExited(BaseException):
        pass

    root = tmp_path / "bundle"
    fake_pvc = tmp_path / "pvc"
    profile_url = "https://thanos.openshift-monitoring.svc:9091"
    p = profile({"queue": 'up{namespace="$namespace",release="$release"}'}, profile_url)
    queries, jobs, stops = [], [], []

    def fake_http(req, **kw):
        queries.extend(parse_qs(urlsplit(req.full_url).query)["query"])
        return StringIO(json.dumps(SUCCESS))

    def submit(plan, *, job_kind, job_name, args, **kw):
        assert plan is release and job_kind == "metrics"
        jobs.append(job_name)
        assert args[:3] == ["collect", "metrics", "--metrics-request-json"]
        sealed = PrometheusRequest.from_json(args[3])
        assert sealed.query_values == {
            "namespace": "workloads",
            "release": release.deployment.release_name,
        }
        assert "--run-plan-json" not in args and "benchmark" not in args[3]
        args[args.index("--bundle") + 1] = str(fake_pvc / job_name / "bundle")
        assert main(args) == 0
        raise CallerExited()

    def copy(plan, *, remote_path, local_dir, before_cleanup, **kw):
        source = fake_pvc / Path(remote_path).parent.name / "bundle"
        shutil.copytree(source, local_dir, dirs_exist_ok=True)
        before_cleanup()
        assert (root / "metrics/raw/queue.json").read_bytes() == (
            source / "metrics/raw/queue.json"
        ).read_bytes()
        shutil.rmtree(source)

    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "")
    monkeypatch.delenv("BENCHFLOW_TARGET_JOB", raising=False)
    monkeypatch.setattr(
        executors, "target_plan", lambda deployed: nullcontext(deployed)
    )
    monkeypatch.setattr(executors, "run_remote_job", submit)
    monkeypatch.setattr(
        executors, "stop_target_job", lambda _, **kw: stops.append(kw["job_name"])
    )
    monkeypatch.setattr(executors, "copy_remote_results_directory", copy)
    monkeypatch.setattr(prometheus.urllib.request, "urlopen", fake_http)
    options = dict(bundle=root, start=START, end=END, deployment=release)
    with pytest.raises(CallerExited):
        collect_profile_metrics(p, **options)
    journal = root / "collection/target-jobs.json"
    assert not json.loads(journal.read_text())[jobs[0]]["materialized"]
    assert not (root / "metrics/raw/queue.json").exists()
    restored = collect_profile_metrics(p, **options)
    assert len(queries) == len(jobs) == 1 and stops == jobs
    assert json.loads(journal.read_text())[jobs[0]]["materialized"]
    assert load_bundle(root).outcome == "succeeded"
    assert (restored / "raw/queue.json").exists()
