import importlib.util
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

import pytest
from click.testing import CliRunner

from benchflow.bundle import import_results
from benchflow.cli import cli
from benchflow.contracts import ValidationError
from benchflow.reporting.run import report_run


def _bundle(tmp_path):
    source = tmp_path / "benchmarks.json"
    source.write_text(
        json.dumps(
            {
                "benchmarks": [
                    {
                        "config": {"strategy": {"rate": rate}},
                        "metrics": {
                            "requests_per_second": {"total": {"mean": rate}},
                            "output_tokens_per_second": {"total": {"mean": value}},
                        },
                    }
                    for rate, value in [(0.25, 30), (0.75, 120)]
                ]
            }
        )
    )
    return import_results(source, tmp_path / "bundle", tool="guidellm")


def test_missing_renderer_is_actionable_and_plain_html_works(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    monkeypatch.setitem(sys.modules, "kaleido", None)
    figures = tmp_path / "static"
    with pytest.raises(ValidationError, match=r"benchflow\[figures\].*Chrome"):
        report_run(bundle, tmp_path / "report.html", figures_dir=figures)
    assert not figures.exists()
    assert (
        "<script src="
        not in report_run(bundle, tmp_path / "html-only.html").read_text()
    )


@pytest.mark.skipif(
    not os.environ.get("BENCHFLOW_TEST_STATIC_FIGURES")
    or importlib.util.find_spec("kaleido") is None,
    reason="set BENCHFLOW_TEST_STATIC_FIGURES=1 with benchflow[figures] and local Chrome installed",
)
def test_cli_exports_real_offline_vector_and_raster_figures(tmp_path):
    bundle = _bundle(tmp_path)
    figures = bundle / "reports" / "figures"
    result = CliRunner().invoke(
        cli, ["report", "run", str(bundle), "--figures", str(figures)]
    )
    assert result.exit_code == 0, result.output
    assert str(figures / "figures.pdf") in result.stdout
    assert (bundle / "reports/run.html").is_file()
    svgs = sorted(figures.glob("*.svg"))
    assert {path.stem for path in svgs} >= {
        "request_throughput",
        "delivered_token_throughput",
    }
    for svg in svgs:
        assert ET.parse(svg).getroot().tag.endswith("svg")
        assert svg.with_suffix(".png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert svg.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
    labels = "".join(ET.parse(figures / "request_throughput.svg").getroot().itertext())
    assert "Request Throughput" in labels and "0.25" in labels
    book = (figures / "figures.pdf").read_bytes()
    assert book.startswith(b"%PDF-") and len(
        re.findall(rb"/Type\s*/Page\b", book)
    ) == len(svgs)
    assert (
        json.loads((bundle / "bundle.json").read_text())["evidence"]["reports"]
        == "reports"
    )
