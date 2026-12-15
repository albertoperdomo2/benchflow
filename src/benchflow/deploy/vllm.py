from ..cluster import run_command
from ..ui import step, success


def _verify_workload(
    namespace: str,
    workload_kind: str,
    workload_name: str,
    kubectl_cmd: str,
    timeout_seconds: int,
) -> None:
    step(
        f"Waiting for vLLM {workload_kind} {workload_name} in namespace {namespace} to become ready"
    )
    run_command(
        [
            kubectl_cmd,
            "rollout",
            "status",
            f"{workload_kind}/{workload_name}",
            "-n",
            namespace,
            f"--timeout={timeout_seconds}s",
        ]
    )
    success(f"vLLM {workload_kind} {workload_name} is ready")
