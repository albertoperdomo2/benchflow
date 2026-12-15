from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from benchflow.cli import cli
from benchflow.reporting.tracing import (
    _kernel_density,
    _workload_line,
    _workload_shape,
    collect_trace_metrics,
    generate_trace_distribution_report,
)


def _write_trace_artifacts(artifacts_dir: Path) -> Path:
    trace_dir = artifacts_dir / "traces"
    trace_dir.mkdir(parents=True)
    (trace_dir / "trace-summary.json").write_text(
        json.dumps(
            {
                "enabled": True,
                "status": "collected",
                "trace_count": 2,
                "span_count": 4,
                "complete_multi_service_traces": 2,
                "sample_ratio": 1.0,
                "benchmark_start_time": "2026-09-01T10:00:00Z",
                "benchmark_end_time": "2026-09-01T10:01:00Z",
                "services": ["release-epp", "release-vllm-modelserver"],
            }
        ),
        encoding="utf-8",
    )
    (artifacts_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_name": "Qwen/Qwen3-0.6B",
                "platform": "rhoai",
                "version": "RHOAI-3.5",
                "mode": "distributed-default",
                "accelerator": "H200",
                "tp": 1,
                "replicas": 1,
            }
        ),
        encoding="utf-8",
    )
    metadata_dir = artifacts_dir / "metadata"
    metadata_dir.mkdir()
    (metadata_dir / "run-plan.json").write_text(
        json.dumps(
            {
                "profiles": {
                    "deployment": "rhoai-distributed-default-tracing",
                    "benchmark": "aiperf-smoke",
                    "metrics": "detailed-tracing",
                },
                "deployment": {
                    "runtime": {
                        "replicas": 1,
                        "tensor_parallelism": 1,
                    }
                },
                "benchmark": {
                    "tool": "aiperf",
                    "aiperf": {
                        "args": {
                            "concurrency": 2,
                            "synthetic_input_tokens_mean": 64,
                            "synthetic_input_tokens_stddev": 0,
                            "output_tokens_mean": 16,
                            "output_tokens_stddev": 0,
                            "request_count": 10,
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    spans = [
        {
            "service_name": "release-vllm-modelserver",
            "operation_name": "llm_request",
            "duration_microseconds": 40_000,
            "tags": [
                {"key": "gen_ai.latency.e2e", "type": "float64", "value": 0.04},
                {"key": "gen_ai.usage.prompt_tokens", "type": "int64", "value": 64},
            ],
        },
        {
            "service_name": "release-vllm-modelserver",
            "operation_name": "llm_request",
            "duration_microseconds": 60_000,
            "tags": [
                {"key": "gen_ai.latency.e2e", "type": "float64", "value": 0.06},
                {"key": "gen_ai.usage.prompt_tokens", "type": "int64", "value": 72},
            ],
        },
        {
            "service_name": "release-epp",
            "operation_name": "pick_endpoints",
            "duration_microseconds": 8,
            "tags": [
                {
                    "key": "llm_d.epp.picker.top_scores",
                    "type": "string",
                    "value": "[5.9]",
                }
            ],
        },
        {
            "service_name": "release-epp",
            "operation_name": "pick_endpoints",
            "duration_microseconds": 12,
            "tags": [
                {
                    "key": "llm_d.epp.picker.top_scores",
                    "type": "string",
                    "value": "[6.1]",
                }
            ],
        },
    ]
    trace_path = trace_dir / "traces.jsonl.gz"
    with gzip.open(trace_path, "wt", encoding="utf-8") as stream:
        for span in spans:
            stream.write(json.dumps(span) + "\n")
    return trace_path


@pytest.mark.parametrize("manifest", [False, True])
def test_report_cli_plots_only_the_captured_traces(tmp_path, manifest):
    root = tmp_path / "restored"
    root.mkdir()
    location = "telemetry/jaeger" if manifest else "traces"
    traces = root / location
    traces.parent.mkdir(exist_ok=True)
    _write_trace_artifacts(tmp_path / "source").parent.rename(traces)
    if manifest:
        (root / "bundle.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "producer": "external",
                    "tool": "unknown",
                    "evidence": {"traces": location},
                }
            )
        )

    runner = CliRunner()
    validated = runner.invoke(
        cli, ["bundle", "validate", str(root)], catch_exceptions=False
    )
    assert validated.exit_code == 0
    assert json.loads(validated.output)["tool"] == "unknown"
    output = tmp_path / "rendered" / "traces.html"
    result = runner.invoke(
        cli,
        [
            "report",
            "run",
            str(root),
            "--title",
            "Captured request latencies",
            "-o",
            str(output),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert str(output) in result.stdout.splitlines()
    assert {output} == set(tmp_path.rglob("*.html"))
    page = output.read_text()
    assert (
        "<title>Captured request latencies</title>" in page
        and "End-to-end latency" in page
    )
    assert "Qwen/Qwen3-0.6B" not in page


def test_trace_only_report_explains_empty_capture(tmp_path):
    traces = tmp_path / "traces"
    traces.mkdir()
    (traces / "trace-summary.json").write_text('{"enabled":true,"status":"collected"}')
    (traces / "traces.jsonl.gz").write_bytes(gzip.compress(b""))
    result = CliRunner().invoke(cli, ["report", "run", str(tmp_path)])
    assert result.exit_code != 0
    assert "no collected numeric spans" in result.output
    assert not list(tmp_path.rglob("*.html"))


def test_collect_trace_metrics_discovers_tags_and_operation_durations(
    tmp_path: Path,
) -> None:
    trace_path = _write_trace_artifacts(tmp_path)

    metrics = {metric.key: metric for metric in collect_trace_metrics(trace_path)}

    assert metrics["gen_ai.latency.e2e"].values == [40.0, 60.0]
    assert metrics["gen_ai.latency.e2e"].unit == "ms"
    assert metrics["gen_ai.usage.prompt_tokens"].values == [64.0, 72.0]
    assert metrics["llm_d.epp.picker.top_scores"].values == [5.9, 6.1]
    assert metrics["span.duration.release-epp.pick_endpoints"].values == [
        0.008,
        0.012,
    ]


def test_generate_trace_distribution_report_is_standalone_html(
    tmp_path: Path,
) -> None:
    _write_trace_artifacts(tmp_path)

    report_path = generate_trace_distribution_report(artifacts_dir=tmp_path)

    assert report_path == tmp_path / "reports" / "trace_distribution_report.html"
    report = report_path.read_text(encoding="utf-8")
    assert "Bench Flow Tracing Distribution Report" in report
    assert "End-to-end latency" in report
    assert "EPP selected endpoint score" in report
    assert "Observed distribution" in report
    assert "Gaussian kernel density" in report
    assert "Empirical cumulative distribution" in report
    assert "P50" in report
    assert "P95" in report
    assert "P99" in report
    assert "RHOAI 3.5 | H200 | TP 1 | PP 1 | R 1" in report
    # Plotly can serialize Unicode literally or as JSON escape sequences.
    header = next(
        json.loads(value)
        for value in re.findall(r'"text"\s*:\s*("(?:[^"\\]|\\.)*")', report)
        if "Profiles:" in value
    )
    assert "\u2003\u2003• Deploy: rhoai-distributed-default-tracing" in header
    assert "\u2003\u2003• Benchmark: aiperf-smoke" in header
    assert "\u2003\u2003• Metrics: detailed-tracing" in header
    assert "Workload: ISL 64 ± 0 tokens · OSL 16 ± 0 tokens" in header
    assert "plotly.js" in report


def test_workload_shape_identifies_weka_dataset() -> None:
    run_plan = {
        "benchmark": {
            "tool": "aiperf",
            "aiperf": {
                "args": {
                    "public_dataset": "weka_hf",
                    "hf_weka_dataset": "semianalysisai/cc-traces-weka-062126",
                }
            },
        }
    }

    assert _workload_shape(run_plan, {}) == (
        "Weka traces · semianalysisai/cc-traces-weka-062126"
    )
    assert _workload_line(run_plan, {}) == (
        "Weka AIPerf: Weka traces · semianalysisai/cc-traces-weka-062126"
    )


def test_workload_shape_formats_guidellm_data_profile() -> None:
    run_plan = {"benchmark": {"tool": "guidellm"}}
    metadata = {
        "data_spec": json.dumps(
            {
                "kind": "synthetic_text",
                "prompt_tokens": 8000,
                "prompt_tokens_stdev": 8500,
                "output_tokens": 800,
                "output_tokens_stdev": 1500,
            }
        )
    }

    assert _workload_shape(run_plan, metadata) == (
        "prompt_tokens: 8000 · prompt_tokens_stdev: 8500"
        " · output_tokens: 800 · output_tokens_stdev: 1500"
    )


def test_kernel_density_skips_constant_series() -> None:
    assert _kernel_density(np.asarray([4.0, 4.0, 4.0])) is None


def test_kernel_density_returns_curve_for_variable_series() -> None:
    density = _kernel_density(np.asarray([1.0, 2.0, 3.0, 4.0]))

    assert density is not None
    x_values, y_values = density
    assert len(x_values) == len(y_values) == 240
    assert np.all(y_values >= 0)


def test_generate_trace_distribution_report_skips_missing_traces(
    tmp_path: Path,
) -> None:
    assert generate_trace_distribution_report(artifacts_dir=tmp_path) is None


def test_external_trace_header_does_not_attribute_the_sources_serving_topology(
    tmp_path,
):
    from benchflow.bundle import write_manifest
    from benchflow.contracts import BundleManifest

    _write_trace_artifacts(tmp_path)
    write_manifest(
        tmp_path,
        BundleManifest(
            producer="benchflow",
            tool="aiperf",
            evidence={"traces": "traces", "metadata": "metadata"},
            tags={"benchflow.target_source": "external"},
        ),
    )
    page = generate_trace_distribution_report(artifacts_dir=tmp_path).read_text()
    assert "End-to-end latency" in page
    assert (
        "RHOAI 3.5 | H200" not in page
        and "rhoai-distributed-default-tracing" not in page
    )


def test_trace_report_uses_declared_bundle_paths(tmp_path):
    from benchflow.bundle import BundleManifest, write_manifest

    _write_trace_artifacts(tmp_path)
    for old, new in (
        ("traces", "capture"),
        ("metadata.json", "metadata-copy.json"),
        ("metadata", "plan"),
    ):
        (tmp_path / old).rename(tmp_path / new)
    write_manifest(
        tmp_path,
        BundleManifest(
            producer="external",
            tool="aiperf",
            evidence={
                "traces": "capture",
                "metadata.json": "metadata-copy.json",
                "metadata": "plan",
            },
        ),
    )
    page = generate_trace_distribution_report(artifacts_dir=tmp_path).read_text()
    assert "End-to-end latency" in page and "Empirical cumulative distribution" in page
    assert "RHOAI 3.5 | H200 | TP 1 | PP 1 | R 1" in page
    assert "rhoai-distributed-default-tracing" in page
