#!/bin/sh
# CPU-only, offline checks run on each native architecture before tagging.
set -eu

case "$(uname -m)" in
  x86_64) actual_arch=amd64 ;;
  aarch64) actual_arch=arm64 ;;
  *) echo "Unsupported image architecture: $(uname -m)" >&2; exit 1 ;;
esac
test "$actual_arch" = "${1:-$actual_arch}"

# Exercise the installed package and its resources outside the source checkout.
cd /
skopeo --version
helm version --short
helmfile --version
kustomize version
oc version --client=true
kubectl version --client=true
test "$(py-spy --version)" = "py-spy 0.4.4"

bflow --help >/dev/null
bflow profiles show guidellm-smoke --kind benchmark >/dev/null
bflow profiles show vllm-py-spy-smoke --kind deployment >/dev/null
guidellm --help >/dev/null
aiperf profile --help >/dev/null
agentx profile --help >/dev/null
inference-perf --help >/dev/null

python3 - <<'PY'
from importlib.metadata import version
import benchflow.cli
import mlflow
from benchflow.profiling import py_spy_capture
from benchflow.resources import builtin_profiles, tekton_assets

assert (builtin_profiles() / "benchmark/smoke.yaml").is_file()
assert (tekton_assets() / "pipelines/e2e.yaml").is_file()

assert version("mlflow") == "3.12.0"
assert hasattr(mlflow, "set_workspace")
print("BenchFlow CLI, GuideLLM", version("guidellm"), "and MLflow imports passed")
PY

/opt/benchflow/venvs/aiperf/bin/python - <<'PY'
from importlib.metadata import version
from aiperf.config.flags import CLIConfig

assert version("aiperf") == "0.12.0"
assert {"hf_weka_dataset", "system_idle_gap_cap_seconds"} <= set(CLIConfig.model_fields)
print("AIPerf 0.12 WEKA flags passed")
PY

/opt/benchflow/venvs/agentx/bin/python - <<'PY'
from importlib.metadata import version
from aiperf.common.scenario.registry import get_scenario

assert version("agentx-harness") == "1.0.14"
assert get_scenario("agentx").default_benchmark_duration_seconds == 3600
print("AgentX 1.0.14 scenario passed")
PY

printf 'Image checks passed on linux/%s\n' "$actual_arch"
