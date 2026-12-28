"""The JSON answers to "how did this run go" and "which run is better"."""

import json

import pytest

from benchflow.bundle import BundleManifest, write_manifest
from benchflow.cli import main


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _guide(root, scale=1.0, *, loads=(1, 8), failed=0, tokens=40, **manifest):
    benchmarks = [
        {
            "config": {"strategy": {"type_": "concurrent", "streams": load}},
            "metrics": {
                "request_totals": {
                    "total": 100,
                    "successful": 100 - failed,
                    "errored": failed,
                },
                "output_tokens_per_second": {"total": {"mean": 50 * load * scale}},
                "time_to_first_token_ms": {
                    "total": {"mean": 20 / scale, "percentiles": {"p95": 40 / scale}}
                },
            },
        }
        for load in loads
    ]
    args = {"backend_kwargs": {"model": "m"}, "data": [f"prompt_tokens={tokens}"]}
    _write(root / "benchmark/benchmarks.json", {"args": args, "benchmarks": benchmarks})
    return _manifest(root, "guidellm", **manifest)


def _manifest(root, tool, **fields):
    write_manifest(
        root,
        BundleManifest(
            producer="benchflow",
            tool=tool,
            evidence={"benchmark": "benchmark"},
            **{"outcome": "succeeded", "gpu_count": 8, **fields},
        ),
    )
    return root


def _aiperf(root, throughput, **params):
    summary = {
        "request_throughput": {"avg": throughput},
        "time_to_first_token": {"avg": 12, "p95": 30},
        "request_count": {"avg": 50},
    }
    _write(root / "benchmark/profile_export_aiperf.json", summary)
    return _manifest(root, "aiperf", model="m", params=params)


def _compare(capsys, *arguments, code=0):
    arguments = [str(argument) for argument in arguments]
    assert main(["report", "compare", *arguments, "--format", "json"]) == code
    captured = capsys.readouterr()
    error = json.loads(captured.err.splitlines()[-1])["error"] if code else None
    return json.loads(captured.out), error


def _changes(result):
    return {
        (row["run"], *row["load"].values()): row["change_percent"]
        for row in result["points"]
        if "change_percent" in row
    }


def test_matching_runs_are_valid_and_state_their_change(tmp_path, capsys):
    a, b = _guide(tmp_path / "a"), _guide(tmp_path / "b", 1.25)
    result, _ = _compare(capsys, a, b)
    assert (result["verdict"], result["reasons"]) == ("valid", [])
    assert result["baseline"] == "a"
    expected = {
        "output_tokens_per_second": 25.0,
        "ttft_mean_ms": -20.0,
        "ttft_p95_ms": -20.0,
    }
    assert _changes(result) == {("b", 1): expected, ("b", 8): expected}
    reverse, _ = _compare(capsys, a, b, "--baseline", "b")
    assert set(_changes(reverse)) == {("a", 1), ("a", 8)}


def test_limits_on_the_conclusion_are_listed(tmp_path, capsys):
    a = _guide(tmp_path / "a", outcome=None)
    b = _guide(tmp_path / "b", loads=(8, 16), failed=5, gpu_count=16)
    result, _ = _compare(capsys, a, b)
    assert result["verdict"] == "conditional"
    assert set(_changes(result)) == {("b", 8)}
    reasons = "\n".join(result["reasons"])
    for reason in (
        "a: the run outcome was not recorded",
        "gpu_count differs and rates are not normalized: a 8, b 16",
        "b: 5 of 100 requests failed at concurrency=8",
        "Measured in b but not in a: concurrency=16",
        "Measured in a but not in b: concurrency=1",
    ):
        assert reason in reasons


@pytest.mark.parametrize(
    "other, reason",
    [
        ({"tokens": 80}, "Data profile mismatch"),
        ({"loads": (2, 4)}, "No load point"),
        ({"outcome": "failed"}, "b is not compared: the run failed"),
        ({"failed": 100}, "No load point"),
    ],
)
def test_an_invalid_comparison_states_no_change_and_fails(
    other, reason, tmp_path, capsys
):
    a, b = _guide(tmp_path / "a"), _guide(tmp_path / "b", 2, **other)
    html = tmp_path / "compare.html"
    result, error = _compare(capsys, a, b, "--output", html, code=1)
    assert result["verdict"] == "invalid" and reason in result["reasons"][0]
    assert len(result["points"]) == 4 and not _changes(result)
    assert error["code"] == "not_comparable"
    assert not html.exists()


def test_a_failed_baseline_is_invalid_but_another_failed_run_is_set_aside(
    tmp_path, capsys
):
    a = _guide(tmp_path / "a")
    b = _guide(tmp_path / "b", 1.5)
    c = _guide(tmp_path / "c", 3, outcome="failed")
    result, _ = _compare(capsys, a, b, c)
    assert result["verdict"] == "conditional"
    assert {run for run, _ in _changes(result)} == {"b"}
    assert any(reason.startswith("c is not compared") for reason in result["reasons"])
    result, _ = _compare(capsys, a, b, c, "--baseline", "c", code=1)
    assert result["verdict"] == "invalid"


def test_a_run_of_another_workload_does_not_hide_the_others(tmp_path, capsys):
    a, b = _guide(tmp_path / "a"), _guide(tmp_path / "b", 1.5)
    other = _guide(tmp_path / "long", 3, tokens=80, gpu_count=16)
    aiperf = _aiperf(tmp_path / "aiperf", 10, concurrency="8")
    result, _ = _compare(capsys, a, b, other, aiperf)
    assert result["verdict"] == "conditional"
    assert {run for run, _ in _changes(result)} == {"b"}
    mismatch, tool = result["reasons"][:2]
    assert mismatch.startswith("long is not compared") and "80 != 40" in mismatch
    assert tool == "aiperf is not compared: it used aiperf instead of guidellm"
    assert not any("gpu_count" in reason for reason in result["reasons"])
    assert result["runs"][2]["workload"] == {"model": "m", "prompt_tokens": 80}


def test_a_repeated_baseline_load_is_not_averaged_silently(tmp_path, capsys):
    a = _guide(tmp_path / "a", loads=(1, 8, 8))
    result, _ = _compare(capsys, a, _guide(tmp_path / "b", 2))
    assert set(_changes(result)) == {("b", 1)}
    assert any("measured 2 times at concurrency=8" in r for r in result["reasons"])


def test_aiperf_runs_match_by_their_configured_load(tmp_path, capsys):
    a = _aiperf(tmp_path / "a", 10, concurrency="8")
    b = _aiperf(tmp_path / "b", 11, concurrency="8")
    c = _aiperf(tmp_path / "c", 20, concurrency="16")
    result, _ = _compare(capsys, a, b)
    assert result["verdict"] == "valid"
    assert _changes(result)["b", 8]["requests_per_second"] == 10.0
    result, _ = _compare(capsys, a, c, code=1)
    assert result["reasons"][0].startswith("No load point")


def test_json_can_accompany_the_html_report(tmp_path, capsys):
    a, b = _guide(tmp_path / "a"), _guide(tmp_path / "b", 2)
    html = tmp_path / "compare.html"
    result, _ = _compare(capsys, a, b, "-o", html)
    assert result["report"] == str(html) and html.stat().st_size > 1000


def test_compare_needs_a_destination_or_a_data_format(tmp_path, capsys):
    a, b = str(_guide(tmp_path / "a")), str(_guide(tmp_path / "b"))
    assert main(["report", "compare", a, b]) == 2
    assert "--format json" in capsys.readouterr().err
    arguments = ["report", "compare", a, b, "--profile", "x", "--format", "json"]
    assert main(arguments) == 2
    assert "--profile requires --output" in capsys.readouterr().err


def test_show_summarizes_a_bundle_in_one_document(tmp_path, capsys):
    root = _guide(tmp_path / "a", model="m", version_label="v1")
    assert main(["bundle", "show", str(root), "--format", "json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["tool"], summary["outcome"]) == ("guidellm", "succeeded")
    assert summary["points"][1] == {
        "load": {"concurrency": 8},
        "metrics": {
            "output_tokens_per_second": 400,
            "requests_failed": 0,
            "requests_successful": 100,
            "ttft_mean_ms": 20,
            "ttft_p95_ms": 40,
        },
    }
    assert summary["evidence"][0]["files"] == 1
    assert summary["workload"] == {"model": "m", "prompt_tokens": 40}
    assert main(["bundle", "show", str(root)]) == 0
    text = capsys.readouterr().out
    assert "TTFT_P95_MS" in text and "succeeded" in text


def test_archived_and_native_results_agree(tmp_path, capsys):
    native = _guide(tmp_path / "native", loads=(8,))
    archived = tmp_path / "archived"
    rows = {
        "concurrency": 8,
        "throughput/throughput_output_tokens_per_sec": 400,
        "requests/successful_requests": 100,
        "e2e_latency/latency_p95_sec": 1.5,
    }
    _write(
        archived / "metadata/mlflow-metrics.json",
        [{"key": k, "value": v, "step": 8, "timestamp": 1} for k, v in rows.items()],
    )
    _write(archived / "benchmark/benchmarks.json", {"benchmarks": []})
    write_manifest(
        archived,
        BundleManifest(
            producer="benchflow",
            tool="guidellm",
            evidence={"benchmark": "benchmark", "metadata": "metadata"},
            outcome="succeeded",
        ),
    )
    assert main(["bundle", "show", str(archived), "--format=json"]) == 0
    (point,) = json.loads(capsys.readouterr().out)["points"]
    assert point["load"] == {"concurrency": 8}
    assert point["metrics"]["request_latency_p95_ms"] == 1500
    assert main(["bundle", "show", str(native), "--format=json"]) == 0
    (recorded,) = json.loads(capsys.readouterr().out)["points"]
    assert recorded["load"] == point["load"]
