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


def sample_count(path: Path) -> int:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError("py-spy did not write a nonempty speedscope file")
    capture = json.loads(path.read_text())
    count = sum(
        bool(stack)
        for profile in capture.get("profiles", [])
        for stack in profile.get("samples", [])
    )
    if not count:
        raise RuntimeError("py-spy speedscope file contains no nonempty samples")
    return count


def record(args: argparse.Namespace) -> None:
    directory = Path(args.directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "capture.speedscope.json"
    metadata = {
        "status": "failed",
        "started_at": now(),
        "stopped_at": None,
        "requested_duration_seconds": args.duration,
        "elapsed_seconds": None,
        "sample_count": None,
        "returncode": None,
    }
    process = None
    started = None
    interrupted = False
    try:
        before = inspect_tree(args.workers)
        write_json(directory / "processes-before.json", before)
        metadata.update(before)
        if (directory / "stop").exists():
            raise RuntimeError("benchmark ended before capture started")
        output.unlink(missing_ok=True)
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
            "--output",
            str(output),
        ]
        metadata["command"] = command
        with (directory / "record.log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            started = time.monotonic()
            metadata["started_at"] = now()
            deadline = started + args.duration
            while True:
                if (directory / "stop").exists():
                    raise RuntimeError("benchmark ended before capture completed")
                if process.poll() is not None:
                    raise RuntimeError(
                        f"py-spy exited before capture window ended (exit {process.returncode}); see record.log"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.2, remaining))

            # py-spy's --duration counts randomly spaced sampling intervals.
            # Own the wall-clock window and let SIGINT flush the completed file.
            metadata["elapsed_seconds"] = time.monotonic() - started
            metadata["interrupt_sent_at"] = now()
            process.send_signal(signal.SIGINT)
            interrupted = True
            export_started = time.monotonic()
            try:
                returncode = process.wait(timeout=30)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    "py-spy did not exit within 30 seconds after SIGINT"
                ) from exc
            metadata["export_elapsed_seconds"] = time.monotonic() - export_started
            if returncode:
                raise RuntimeError(
                    f"py-spy record failed after SIGINT (exit {returncode}); see record.log"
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
        metadata["status"] = "complete"
    except Exception as exc:
        metadata["error"] = str(exc)
    finally:
        if started is not None and metadata["elapsed_seconds"] is None:
            metadata["elapsed_seconds"] = time.monotonic() - started
        # Stop only our profiler child; never signal any serving process.
        if process is not None and process.poll() is None:
            if not interrupted:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        if process is not None:
            metadata["returncode"] = process.returncode
        try:
            metadata["sample_count"] = sample_count(output)
        except Exception as exc:
            metadata["status"] = "failed"
            metadata.setdefault("error", str(exc))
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
