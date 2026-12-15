"""Shared services owned by platform setup in the target coordination namespace."""

from typing import Protocol

from .. import lmcache, lmcache_gpu, tracing
from ..contracts import ResolvedRunPlan


class SharedService(Protocol):
    name: str

    def identity(self, plan: ResolvedRunPlan) -> str: ...
    def ensure(self, plan: ResolvedRunPlan, kubectl: str) -> None: ...
    def remove(self, kubectl: str, namespace: str) -> None: ...


class LMCacheService:
    name = "lmcache"

    def identity(self, plan):
        return lmcache.lmcache_identity(plan)

    def ensure(self, plan, kubectl):
        lmcache.ensure_lmcache(plan, kubectl)

    def remove(self, kubectl, namespace):
        lmcache.remove_lmcache(kubectl, namespace)
        lmcache_gpu.release_lmcache_gpu_access(kubectl, namespace)


class TracingService:
    name = "tracing"

    def identity(self, plan):
        # The EPP control keeps the collector installed even when sampling is off.
        return (
            "otel-jaeger"
            if tracing.tracing_enabled(plan) or plan.metrics.tracing.scope == "epp"
            else ""
        )

    def ensure(self, plan, kubectl):
        tracing.ensure_tracing_plane(plan, kubectl)

    def remove(self, kubectl, namespace):
        tracing.remove_tracing_plane(kubectl, namespace)


LMCACHE = LMCacheService()
SERVICES: tuple[SharedService, ...] = (LMCACHE, TracingService())


def active_services(plan: ResolvedRunPlan) -> tuple[SharedService, ...]:
    return tuple(service for service in SERVICES if service.identity(plan))
