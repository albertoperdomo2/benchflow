"""Profiling sessions and offline capture processing."""

__all__ = ["EppPprofCaptureError", "EppPprofSession"]


def __getattr__(name: str):
    # Offline report readers can process captures without loading cluster clients.
    if name in __all__:
        from . import epp_pprof

        return getattr(epp_pprof, name)
    raise AttributeError(name)
