"""Collect cluster Prometheus samples for a local run bundle."""

from .prometheus import collect_metrics

__all__ = ["collect_metrics"]
