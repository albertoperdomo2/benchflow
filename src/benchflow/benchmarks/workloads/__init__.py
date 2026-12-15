"""Contract for selecting a benchmark's inputs and binding their verified local files."""

from pathlib import Path
from typing import Protocol

from ...contracts import ValidationError
from ...contracts.models import BenchmarkProfileSpec
from ...contracts.replay import InputRequest


class SealedWorkload(Protocol):
    def select(
        self, profile: BenchmarkProfileSpec, model: str
    ) -> tuple[dict[str, InputRequest], int]:
        """Describe required client inputs by role and return the reproducible seed."""

    def bind(
        self,
        profile: BenchmarkProfileSpec,
        *,
        paths: dict[str, Path],
        sources: dict,
        seed: int,
        cache: Path,
    ) -> None:
        """Point a copy of the native profile at verified local bytes before execution."""


def seed_value(value) -> int:
    if type(value) is not int or not 0 <= value <= 2**32 - 1:
        raise ValidationError(
            "Sealed workloads require an explicit nonnegative 32-bit integer seed"
        )
    return value


def validate_tokenizer_options(options) -> None:
    if (
        isinstance(options, dict)
        and isinstance(options.get("token"), str)
        and options["token"]
    ):
        raise ValidationError(
            "Configure tokenizer access in the runtime environment before sealing"
        )
    if not isinstance(options, dict) or any(
        key.endswith(("_file", "_path", "_dir", "_url"))
        or key in {"vocab_files_names", "force_download", "code_revision"}
        for key in options
        if key != "pretrained_model_name_or_path"
    ):
        raise ValidationError(
            "Sealed tokenizers cannot load independent files, code revisions or caches; use one self-contained tokenizer snapshot"
        )
    if options.get("subfolder"):
        from ...replay.input_store import safe_name

        safe_name(options["subfolder"])
