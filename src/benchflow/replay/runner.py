"""Run a laptop benchmark in the same OCI image as its sealed PipelineRun."""

from __future__ import annotations

import csv
import io
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from ..bundle import load_bundle
from ..bundle.manifest import locked_bundle
from ..contracts import ValidationError
from ..json_io import read_object
from .images import image_repository, skopeo
from .input_store import cache_root
from .oci import image_path, verify_layout

RUNNER_ENV = "BENCHFLOW_RUNNER_IMAGE"
_CLAIM = "BENCHFLOW_OCI_BENCHMARK_CLAIM"
_LOOPBACK = "BENCHFLOW_OCI_LOOPBACK"
_BUNDLE = "/workspace/bundle"
_PLAN = "/workspace/input/run-plan.json"
_CACHE = "/workspace/replay-cache"


def in_recorded_image(plan) -> bool:
    actual = os.environ.get(RUNNER_ENV)
    if actual and actual != plan.replay.runner_image:
        raise ValidationError(
            "The benchmark worker image differs from the sealed RunPlan runner"
        )
    if not actual and (
        os.environ.get("BENCHFLOW_TARGET_JOB") == "1"
        or os.environ.get("KUBERNETES_SERVICE_HOST")
    ):
        raise ValidationError(
            "This cluster benchmark worker did not identify its sealed runner image. Update the execution worker before replaying"
        )
    return actual == plan.replay.runner_image


def child_claim(plan) -> str:
    return os.environ.get(_CLAIM, "") if in_recorded_image(plan) else ""


def acknowledge_claim(plan, bundle: Path, claim: str, endpoint: str) -> None:
    # The supervisor already claimed this attempt using normal bundle rules.
    # Reuse only that exact running attempt and its original immutable inputs.
    with locked_bundle(bundle):
        manifest = load_bundle(bundle)
        if (
            not endpoint
            or manifest.steps.get("benchmark") != "running"
            or manifest.measurement_window != {"start": claim}
            or read_object(bundle / "metadata/run-plan.json") != plan.to_dict()
        ):
            raise ValidationError(
                "The local OCI worker does not own this benchmark attempt"
            )
    if challenge := os.environ.get(_LOOPBACK):
        host, port, nonce = json.loads(challenge)
        try:
            with socket.create_connection((host, port), timeout=4) as connection:
                payload = connection.makefile("rb").readline(128)
        except OSError:
            payload = b""
        if payload != (nonce + "\n").encode():
            raise ValidationError(
                "The sealed loopback endpoint requires the container engine to share this laptop's host network. Enable host networking or use an engine on the endpoint host"
            )


@contextmanager
def _loopback_challenge(endpoint):
    host = urlsplit(endpoint).hostname or ""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = (
            ipaddress.ip_address("127.0.0.1")
            if host.lower().rstrip(".") == "localhost"
            else None
        )
    if address is None or not address.is_loopback:
        yield None
        return
    nonce = secrets.token_hex(24)
    stopped = threading.Event()
    with socket.socket(
        socket.AF_INET6 if address.version == 6 else socket.AF_INET
    ) as listener:
        listener.bind((str(address), 0))
        listener.listen(1)
        listener.settimeout(0.2)

        def answer():
            while not stopped.is_set():
                try:
                    client, _ = listener.accept()
                except TimeoutError:
                    continue
                with client:
                    client.sendall((nonce + "\n").encode())
                return

        thread = threading.Thread(target=answer, daemon=True)
        thread.start()
        try:
            yield json.dumps([str(address), listener.getsockname()[1], nonce])
        finally:
            stopped.set()
            thread.join(timeout=1)


def _engine():
    for name in ("podman", "docker"):
        if shutil.which(name):
            try:
                status = subprocess.run(
                    [name, "info"], capture_output=True, timeout=12, check=False
                )
            except (OSError, subprocess.TimeoutExpired):
                continue
            if not status.returncode:
                return name
    raise ValidationError(
        "A running local Podman or Docker engine is required to benchmark with the sealed runner image"
    )


def _archive_runner(engine, plan, layout, temporary):
    ref = plan.replay.runner_image
    verify_layout(ref, layout)
    digest = ref.rsplit("@sha256:", 1)[1]
    manifest = json.loads((layout / "blobs/sha256" / digest).read_bytes())
    # New seals pin the platform's image manifest, independently of other
    # architectures an original registry tag may include.
    config = manifest.get("config", {}).get("digest", "")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", config):
        raise ValidationError(
            "The archived runner must contain the selected platform image manifest"
        )
    info = json.loads((layout / "blobs/sha256" / config[7:]).read_bytes())
    platform = plan.replay.runner_platform.split("/")
    if (
        info.get("os") != platform[0]
        or info.get("architecture") != platform[1]
        or (
            len(platform) > 2 and info.get("variant") and info["variant"] != platform[2]
        )
    ):
        raise ValidationError(
            "The archived runner configuration disagrees with the sealed platform"
        )

    def installed():
        result = subprocess.run(
            [engine, "image", "inspect", "--format", "{{.Id}}", config],
            capture_output=True,
            text=True,
            check=False,
        )
        return (
            not result.returncode
            and result.stdout.strip().removeprefix("sha256:") == config[7:]
        )

    if not installed():
        archive = temporary / "runner.tar"
        skopeo("copy", f"oci:{layout}:replay", f"docker-archive:{archive}")
        subprocess.run([engine, "load", "--input", str(archive)], check=True)
        if not installed():
            raise ValidationError(
                "The local engine imported a different runner configuration from the verified replay pack"
            )
    return config


def _mount(source, target, *, readonly=False):
    # Docker's --mount is CSV. Quote complete fields for bind paths with commas.
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="").writerow(
        [
            "type=bind",
            f"source={source}",
            f"target={target}",
            *(["readonly"] if readonly else []),
        ]
    )
    return buffer.getvalue()


def _stop_owned(engine, cidfile):
    if cidfile.is_file():
        cid = cidfile.read_text().strip()
        if re.fullmatch(r"[a-f0-9]{64}", cid):
            subprocess.run(
                [engine, "rm", "--force", cid],
                capture_output=True,
                timeout=30,
                check=False,
            )


def run_in_image(plan, *, bundle: Path, endpoint: str, claim: str, execution_name: str):
    engine = _engine()
    ref = plan.replay.runner_image
    stored = cache_root()
    stored.mkdir(parents=True, exist_ok=True)
    layout = image_path(ref, stored)
    with TemporaryDirectory(prefix="bflow-replay-") as name:
        work = Path(name)
        input_file = work / "run-plan.json"
        input_file.write_text(json.dumps(plan.to_dict()))
        cidfile = work / "container-id"
        offline = os.environ.get("BENCHFLOW_REPLAY_OFFLINE", "").lower() in {
            "1",
            "true",
            "yes",
        }
        runner = image_repository(ref) + "@" + ref.rsplit("@", 1)[1]
        cache = stored
        extra = []
        if layout.is_dir():
            runner = _archive_runner(engine, plan, layout, work)
            offline = True
        if (stored / "run-plan.json").is_file() and (stored / "images").is_dir():
            # Portable packs can live on read-only media. Build only required
            # benchmark snapshots in temporary writable storage.
            cache = work / "cache"
            cache.mkdir()
            extra = [
                "--mount",
                _mount(stored, "/workspace/replay-pack", readonly=True),
                "--env",
                "BENCHFLOW_REPLAY_INPUT_PACK=/workspace/replay-pack",
            ]
        command = [
            engine,
            "run",
            "--rm",
            "--cidfile",
            str(cidfile),
            "--network",
            "host",
            "--platform",
            plan.replay.runner_platform,
            "--pull",
            "never" if offline else "missing",
            "--mount",
            _mount(input_file, _PLAN, readonly=True),
            "--mount",
            _mount(bundle, _BUNDLE),
            "--mount",
            _mount(cache, _CACHE),
            "--env",
            f"{RUNNER_ENV}={ref}",
            "--env",
            f"{_CLAIM}={claim}",
            "--env",
            f"BENCHFLOW_REPLAY_CACHE={_CACHE}",
            *extra,
        ]
        if offline:
            command.extend(("--env", "BENCHFLOW_REPLAY_OFFLINE=1"))
        # Passing variable names keeps secrets out of the argv and artifacts.
        for key in ("HF_TOKEN", "OPENAI_API_KEY", "AIPERF_API_KEY"):
            if key in os.environ:
                command.extend(("--env", key))
        if hasattr(os, "getuid") and os.getuid():
            if engine == "podman":
                command.extend(("--userns", "keep-id"))
            command.extend(("--user", f"{os.getuid()}:{os.getgid()}"))
        with _loopback_challenge(endpoint) as challenge:
            if challenge:
                command.extend(("--env", f"{_LOOPBACK}={challenge}"))
            command.extend(
                (
                    "--entrypoint",
                    "bflow",
                    runner,
                    "benchmark",
                    "run",
                    _PLAN,
                    "--bundle",
                    _BUNDLE,
                    "--target-url",
                    endpoint,
                )
            )
            if execution_name:
                command.extend(("--execution-name", execution_name))
            try:
                result = subprocess.run(command, check=False)
            except BaseException as exc:
                try:
                    _stop_owned(engine, cidfile)
                except (OSError, subprocess.TimeoutExpired) as cleanup:
                    exc.add_note(
                        f"Could not stop the local runner container: {cleanup}"
                    )
                raise
            if result.returncode:
                _stop_owned(engine, cidfile)
        manifest = load_bundle(bundle)
        if result.returncode or manifest.steps.get("benchmark") != "succeeded":
            raise ValidationError(
                manifest.error_summary
                or f"The recorded OCI runner failed to complete the benchmark (engine exit {result.returncode})"
            )
        return manifest
