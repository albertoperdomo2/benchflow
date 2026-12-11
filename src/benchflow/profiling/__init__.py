"""Runtime profiling integrations owned by BenchFlow."""

from .epp_pprof import EppPprofCaptureError, EppPprofSession
from ..models import ValidationError


def reject_diagnostic_comparison(tags: dict) -> None:
    if tags.get("profiling_backend") == "py-spy":
        raise ValidationError(
            "py-spy runs are diagnostic only and cannot be used in performance comparisons"
        )


__all__ = ["EppPprofCaptureError", "EppPprofSession"]
