"""Install the official CUDA-matched wheel without replacing the base stack."""

from __future__ import annotations

from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


PROVENANCE_PATH = Path("/usr/local/share/benchflow/mooncake-image-build.json")


def installed_versions() -> dict[str, str]:
    versions = {}
    for distribution in metadata.distributions():
        name = re.sub(r"[-_.]+", "-", distribution.metadata["Name"]).lower()
        versions.setdefault(name, distribution.version)
    return versions


def mooncake_package(cuda: str) -> str:
    major = cuda.split(".")[0]
    if major not in {"12", "13"}:
        raise RuntimeError(f"Mooncake image builds support CUDA 12 or 13, found {cuda}")
    return "mooncake-transfer-engine" + ("-cuda13" if major == "13" else "")


def check_requirements(package: str) -> None:
    from packaging.requirements import Requirement

    for value in metadata.requires(package) or []:
        requirement = Requirement(value)
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        try:
            found = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            found = None
        if found is None or not requirement.specifier.contains(found, prereleases=True):
            raise RuntimeError(
                f"base image does not satisfy Mooncake dependency {requirement}; "
                "choose a compatible base image (base dependencies are not replaced)"
            )


def install(version: str) -> None:
    import torch

    before = installed_versions()
    if "vllm" not in before or not torch.version.cuda or not shutil.which("uv"):
        raise RuntimeError("base image must contain vLLM, CUDA PyTorch, and uv")
    package = mooncake_package(torch.version.cuda)
    if not shutil.which("apt-get"):
        raise RuntimeError("Mooncake image builds require an Ubuntu vLLM base")
    environment = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
    subprocess.run(["apt-get", "update"], check=True, env=environment)
    subprocess.run(
        [
            "apt-get",
            "install",
            "-y",
            "--no-install-recommends",
            "ca-certificates",
            "curl",
            "libnuma1",
            "libibverbs1",
            "ibverbs-providers",
            "librdmacm1",
            "libgomp1",
            # Native Mooncake imports link libcuda even without CUDA calls.
            # Keep the stub outside runtime library paths; check.py uses it
            # only inside an isolated validation subprocess.
            "cuda-driver-dev-" + torch.version.cuda.replace(".", "-"),
        ],
        check=True,
        env=environment,
    )
    uv = ["uv", "pip"]
    # CUDA variants install the same Python namespace. Remove all old variants
    # before installing the selected wheel, including overlapping native files.
    variants = [name for name in before if name.startswith("mooncake-transfer-engine")]
    if variants:
        subprocess.run(
            [*uv, "uninstall", "--python", sys.executable, *sorted(variants)],
            check=True,
        )
    subprocess.run(
        [
            *uv,
            "install",
            "--python",
            sys.executable,
            "--no-deps",
            "--only-binary=:all:",
            f"{package}=={version}",
        ],
        check=True,
    )
    after = installed_versions()
    changed = [
        name
        for name, value in before.items()
        if name not in variants and after.get(name) != value
    ]
    if changed:
        raise RuntimeError(f"installation changed base packages: {', '.join(changed)}")
    if after.get(package) != version:
        raise RuntimeError(
            f"expected {package} {version}, installed {after.get(package)}"
        )
    check_requirements(package)
    distribution = metadata.distribution(package)
    for file in distribution.files or []:
        if str(file) in {"mooncake/mooncake_master", "mooncake/mooncake_client"}:
            path = Path(distribution.locate_file(file))
            path.chmod(path.stat().st_mode | 0o555)
    PROVENANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE_PATH.write_text(
        json.dumps(
            {
                "mooncake_distribution": package,
                "requested_mooncake_version": version,
                "cuda": torch.version.cuda,
                "base_packages": {
                    name: before[name] for name in before if name not in variants
                },
                "wheel_metadata": distribution.read_text("WHEEL"),
            },
            indent=2,
        )
        + "\n"
    )
    shutil.rmtree("/var/lib/apt/lists", ignore_errors=True)


if __name__ == "__main__":
    install(sys.argv[1])
