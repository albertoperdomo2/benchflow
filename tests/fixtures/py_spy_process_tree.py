"""CPU-only Python compatibility fixture; no model, GPU, torch or py-spy imports.

Run inside a native Linux container with the target Python interpreter. Process
names match vLLM so BenchFlow's real discovery/capture helper can inspect it.
This verifies interpreter/ptrace support, not vLLM serving performance.
"""

from __future__ import annotations

import argparse
import ctypes
import signal
import subprocess
import sys
import time


def worker_python_step() -> int:
    return sum(i * i for i in range(1000))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=["api", "engine", "worker"], default="api")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    names = {
        "api": "VLLM::APIServer",
        "engine": "VLLM::EngineCore",
        "worker": "VLLM::Worker_TP",
    }
    ctypes.CDLL(None).prctl(15, names[args.role].encode(), 0, 0, 0)
    children = []
    if args.role != "worker":
        role = "engine" if args.role == "api" else "worker"
        for _ in range(1 if args.role == "api" else args.workers):
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        __file__,
                        "--role",
                        role,
                        "--workers",
                        str(args.workers),
                    ]
                )
            )

    def stop(_signal, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    try:
        while True:
            if args.role == "worker":
                worker_python_step()
            else:
                time.sleep(0.01)
    finally:
        for child in children:
            child.terminate()
        for child in children:
            child.wait(timeout=10)


if __name__ == "__main__":
    main()
