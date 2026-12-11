"""CPU-only validation of the connector and both Mooncake serving roles."""

from importlib import metadata
from importlib.util import find_spec
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


PROVENANCE_PATH = Path("/usr/local/share/benchflow/mooncake-image-build.json")
CUDA_DIRECTORY = Path("/usr/local")
FLAGS = {
    "mooncake_master": {
        "rpc_address",
        "rpc_port",
        "metrics_port",
        "default_kv_lease_ttl",
        "enable_offload",
        "offload_on_evict",
        "enable_disk_eviction",
        "eviction_high_watermark_ratio",
        "eviction_ratio",
    },
    "mooncake_client": {
        "host",
        "port",
        "master_server_address",
        "metadata_server",
        "protocol",
        "device_names",
        "global_segment_size",
        "local_buffer_size",
        "enable_offload",
    },
}


def check_flags(binary: str, environment: dict[str, str]) -> None:
    result = subprocess.run(
        [binary, "--help"], capture_output=True, text=True, env=environment, timeout=30
    )
    # gflags commonly exits 1 after printing help. Require the actual flags as
    # well, so loader failures and crashes can never pass as successful help.
    output = result.stdout + result.stderr
    found = set(re.findall(r"(?m)^\s*-{1,2}([a-z][a-z0-9_]*)\s+\(", output))
    missing = sorted(FLAGS[Path(binary).name] - found)
    if result.returncode not in {0, 1} or missing:
        raise RuntimeError(
            f"{Path(binary).name} failed its help check (exit {result.returncode}); "
            f"missing required flags: {missing}\n{output[-4000:]}"
        )


def check() -> dict:
    import torch
    from mooncake.engine import TransferEngine
    from mooncake.store import MooncakeDistributedStore
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    connector = KVConnectorFactory.get_connector_class(
        KVTransferConfig(kv_connector="MooncakeStoreConnector", kv_role="kv_both")
    )

    if not torch.version.cuda or any(
        symbol is None
        for symbol in (TransferEngine, MooncakeDistributedStore, connector)
    ):
        raise RuntimeError(
            "missing CUDA runtime, Mooncake bindings, or store connector"
        )
    provenance = json.loads(PROVENANCE_PATH.read_text())
    package = provenance["mooncake_distribution"]
    version = metadata.version(package)
    if version != provenance["requested_mooncake_version"]:
        raise RuntimeError(
            "installed Mooncake version differs from the requested version"
        )
    changed = [
        name
        for name, version in provenance["base_packages"].items()
        if metadata.version(name) != version
    ]
    if changed:
        raise RuntimeError(f"base packages changed: {', '.join(changed)}")
    spec = find_spec("mooncake")
    directory = Path(next(iter(spec.submodule_search_locations)))
    libraries = [
        directory,
        *sorted(directory.parent.glob("mooncake_transfer_engine*.libs")),
    ]
    environment = {
        **os.environ,
        "LD_LIBRARY_PATH": ":".join(str(path) for path in libraries)
        + ":"
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    hashes = {}
    with tempfile.TemporaryDirectory(prefix="benchflow-mooncake-check-") as temporary:
        for name in FLAGS:
            if not shutil.which(name):
                raise RuntimeError(f"missing Mooncake command: {name}")
            source = directory / name
            hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
            # Match the restricted-UID master launch: execute a writable copy
            # with explicit library paths, without relying on Python's version.
            binary = Path(temporary) / name
            shutil.copyfile(source, binary)
            binary.chmod(0o755)
            check_flags(str(binary), environment)
            if name == "mooncake_client":
                # The NVMe sidecar uses the wheel's console entry point.
                check_flags(shutil.which(name), dict(os.environ))
    return {
        "vllm": metadata.version("vllm"),
        "mooncake": version,
        "mooncake_distribution": package,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "native_sha256": hashes,
        "wheel_metadata": provenance["wheel_metadata"],
    }


def main() -> None:
    if sys.argv[1:] == ["--check"]:
        print(json.dumps(check()))
        return
    cuda = json.loads(PROVENANCE_PATH.read_text())["cuda"]
    stubs = sorted(
        (CUDA_DIRECTORY / f"cuda-{cuda}").glob("targets/*/lib/stubs/libcuda.so")
    )
    if not stubs:
        raise RuntimeError("missing CUDA driver stub for CPU-only image validation")
    with tempfile.TemporaryDirectory(
        prefix="benchflow-mooncake-driver-check-"
    ) as temporary:
        # The driver stub's SONAME is libcuda.so.1, but the toolkit installs it
        # as libcuda.so. Never register the stub globally or persist its path.
        shutil.copyfile(stubs[0], Path(temporary) / "libcuda.so.1")
        environment = {
            **os.environ,
            "LD_LIBRARY_PATH": temporary + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
        }
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--check"],
            env=environment,
            check=True,
            timeout=180,
        )


if __name__ == "__main__":
    main()
