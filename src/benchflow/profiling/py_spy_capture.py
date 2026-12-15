"""Standard-library-only helper copied into serving containers with py-spy.

This module must not import BenchFlow: the serving image only supplies Python.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


DATA = "/var/tmp/benchflow-py-spy"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def processes(proc: Path = Path("/proc")) -> list[dict]:
    found = []
    for path in proc.iterdir():
        if not path.name.isdigit() or int(path.name) == os.getpid():
            continue
        try:
            stat = (path / "stat").read_text()
            fields = stat[stat.rindex(")") + 2 :].split()
            argv = (path / "cmdline").read_bytes().decode(errors="replace").split("\0")
            exe = os.readlink(path / "exe")
            comm = (path / "comm").read_text().strip()
            title = argv[0] or comm
            names = (title, comm)
            if "python" not in Path(exe).name.lower():
                continue
            role = (
                "engine"
                if any(name.startswith("VLLM::Engine") for name in names)
                else "worker"
                if any(name.startswith("VLLM::Worker") for name in names)
                else "api"
                if any(name.startswith("VLLM::API") for name in names)
                or "vllm.entrypoints.openai.api_server" in argv
                or (Path(title).name == "vllm" and "serve" in argv)
                else "python"
            )
            found.append(
                {
                    "pid": int(path.name),
                    "ppid": int(fields[1]),
                    "start_ticks": int(fields[19]),
                    "role": role,
                    "title": title,
                    "executable": exe,
                }
            )
        except (OSError, ValueError, IndexError):
            continue  # Process exited while /proc was being read.
    return sorted(found, key=lambda p: p["pid"])


def inspect_tree(expected_workers: int) -> dict:
    found = processes()
    roots = [p for p in found if p["role"] == "api"]
    if len(roots) != 1:
        raise RuntimeError(f"expected one vLLM API process, discovered {len(roots)}")
    root = roots[0]
    descendants = {root["pid"]}
    while True:
        before = len(descendants)
        descendants.update(p["pid"] for p in found if p["ppid"] in descendants)
        if before == len(descendants):
            break
    tree = [p for p in found if p["pid"] in descendants]
    engines = [p for p in tree if p["role"] == "engine"]
    workers = [p for p in tree if p["role"] == "worker"]
    if len(engines) != 1 or len(workers) != expected_workers:
        raise RuntimeError(
            f"incomplete vLLM process tree: expected one engine and {expected_workers} "
            f"workers, found {len(engines)} engines and {len(workers)} workers"
        )
    try:
        status = Path("/proc/self/status").read_text().splitlines()
    except OSError:
        status = []
    return {
        "python_version": sys.version,
        "root_pid": root["pid"],
        "processes": tree,
        "required_pids": [p["pid"] for p in tree if p["role"] != "python"],
        "inspection_security": [
            line for line in status if line.startswith(("CapEff:", "Seccomp:"))
        ],
    }


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def record(args: argparse.Namespace) -> None:
    directory = Path(args.directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {"status": "failed", "started_at": now(), "stopped_at": None}
    process = None
    try:
        before = inspect_tree(args.workers)
        write_json(directory / "processes-before.json", before)
        metadata.update(before)
        if (directory / "stop").exists():
            raise RuntimeError("benchmark ended before capture started")
        command = [
            args.binary,
            "record",
            "--pid",
            str(before["root_pid"]),
            "--subprocesses",
            "--nonblocking",
            "--idle",
            "--threads",
            "--full-filenames",
            "--format",
            "speedscope",
            "--rate",
            str(args.rate),
            "--duration",
            str(args.duration),
            "--output",
            str(directory / "capture.speedscope.json"),
        ]
        metadata["command"] = command
        started = time.monotonic()
        with (directory / "record.log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                if (directory / "stop").exists():
                    raise RuntimeError("benchmark ended before capture completed")
                if time.monotonic() - started > args.duration + 30:
                    raise RuntimeError("py-spy did not exit after its capture window")
                time.sleep(0.2)
            metadata["elapsed_seconds"] = time.monotonic() - started
            if process.returncode:
                raise RuntimeError(
                    f"py-spy record failed (exit {process.returncode}); see record.log"
                )
        after = inspect_tree(args.workers)
        write_json(directory / "processes-after.json", after)

        def identity(snapshot):
            return {
                (p["pid"], p["start_ticks"])
                for p in snapshot["processes"]
                if p["role"] != "python"
            }

        if identity(before) != identity(after):
            raise RuntimeError(
                "vLLM API, engine or worker processes changed during capture"
            )
        if metadata["elapsed_seconds"] < args.duration - 0.1:
            raise RuntimeError("py-spy exited before the full capture window elapsed")
        metadata["status"] = "complete"
    except Exception as exc:
        metadata["error"] = str(exc)
    finally:
        # Stop only our profiler child; never signal any serving process.
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        metadata["stopped_at"] = now()
        write_json(directory / "capture.json", metadata)
    if metadata["status"] != "complete":
        raise RuntimeError(metadata.get("error", "incomplete capture"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["inspect", "record", "stop", "clean"])
    parser.add_argument("--directory", required=True)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--rate", type=int, default=100)
    parser.add_argument("--duration", type=int, default=30)
    args = parser.parse_args()
    if args.mode == "clean":
        directory = Path(args.directory)
        if directory.parent != Path(DATA) or not re.fullmatch(
            r"attempt-[0-9a-f]{32}", directory.name
        ):
            parser.error("clean requires the private py-spy attempt directory")
        if directory.exists():
            shutil.rmtree(directory)
    elif args.mode == "stop":
        directory = Path(args.directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "stop").touch()
    elif args.mode == "inspect":
        snapshot = inspect_tree(args.workers)
        # Exercise process inspection before spending time on the benchmark.
        for pid in snapshot["required_pids"]:
            result = subprocess.run(
                [args.binary, "dump", "--pid", str(pid), "--nonblocking", "--json"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if result.returncode:
                raise RuntimeError(
                    f"cannot inspect PID {pid}: {result.stderr.strip()[:2000]}"
                )
        print(json.dumps(snapshot))
    else:
        record(args)


if __name__ == "__main__":
    main()
