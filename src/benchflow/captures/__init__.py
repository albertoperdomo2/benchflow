"""Start and finish the diagnostic captures selected by a benchmark plan."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from ..cluster import require_any_command
from ..contracts import ResolvedRunPlan
from ..contracts.benchmark import NativeProcessWindow
from ..lmcache import lmcache_readback_snapshot, lmcache_spec, verify_lmcache_readback
from ..profiling import EppPprofSession
from ..profiling.py_spy import PySpySession, enabled as py_spy_enabled
from ..profiling.nsys import NsysSession, enabled as nsys_enabled
from ..serving_diagnostics import ServingDiagnosticsSession, diagnostics_enabled


class Phase(Enum):
    BEFORE_LOAD = "before-load"
    LOAD_LAUNCH = "load-launch"
    MEASUREMENT = "measurement"
    NATIVE_PROCESS = "native-process"


@dataclass(frozen=True)
class CaptureSession:
    phase: Phase
    start: Callable[[], None]
    finish: Callable[[str, bool], None]
    prepare: Callable[[], None] | None = None
    tags: dict[str, str] = field(default_factory=dict)
    process_exit: Callable[[], None] | None = None


def nsight(plan: ResolvedRunPlan, output: Path) -> CaptureSession:
    session = NsysSession(plan, output)
    return CaptureSession(
        Phase.MEASUREMENT,
        session.start,
        lambda end, _: session.finish(end),
        prepare=session.prepare,
        tags={
            "profiling_backend": "nsys",
            "profiling_diagnostic": "true",
            "nsys_duration_seconds": str(plan.execution.profiling.duration_seconds),
        },
    )


def py_spy(plan: ResolvedRunPlan, output: Path) -> CaptureSession:
    session = PySpySession(plan, output)
    spec = plan.execution.profiling
    return CaptureSession(
        Phase.NATIVE_PROCESS,
        session.start,
        lambda end, _: session.finish(end),
        prepare=session.prepare,
        process_exit=session.end,
        tags={
            "profiling_backend": "py-spy",
            "profiling_diagnostic": "true",
            "py_spy_start_delay_seconds": str(spec.start_delay_seconds),
            "py_spy_duration_seconds": str(spec.duration_seconds),
            "py_spy_rate": str(spec.rate),
        },
    )


def serving_diagnostics(plan: ResolvedRunPlan, output: Path) -> CaptureSession:
    session = ServingDiagnosticsSession(plan, output)
    return CaptureSession(
        Phase.LOAD_LAUNCH, session.start, lambda _end, _success: session.finish()
    )


def epp_pprof(plan: ResolvedRunPlan, output: Path) -> CaptureSession:
    spec = plan.metrics.epp_pprof
    session = EppPprofSession(plan, output, spec)
    return CaptureSession(
        Phase.LOAD_LAUNCH,
        session.start,
        lambda end, _: session.finish(end),
        tags={
            "epp_pprof": "true",
            "epp_pprof_start_delay_seconds": str(spec.start_delay_seconds),
            "epp_pprof_cpu_duration_seconds": str(spec.cpu_duration_seconds),
        },
    )


def _readback_enabled(plan: ResolvedRunPlan) -> bool:
    spec = lmcache_spec(plan.deployment)
    return spec is not None and spec.verify_readback


def lmcache_readback(plan: ResolvedRunPlan, output: Path) -> CaptureSession:
    before = None
    client = ""

    def start():
        nonlocal before, client
        client = require_any_command("oc", "kubectl")
        before = lmcache_readback_snapshot(plan, client)

    def finish(_end, succeeded):
        if succeeded and before is not None:
            verify_lmcache_readback(plan, client, before, output)

    return CaptureSession(Phase.BEFORE_LOAD, start, finish)


@dataclass(frozen=True)
class CaptureProvider:
    enabled: Callable[[ResolvedRunPlan], bool]
    open: Callable[[ResolvedRunPlan, Path], CaptureSession]


CAPTURES = (
    CaptureProvider(nsys_enabled, nsight),
    CaptureProvider(py_spy_enabled, py_spy),
    CaptureProvider(diagnostics_enabled, serving_diagnostics),
    CaptureProvider(lambda plan: plan.metrics.epp_pprof is not None, epp_pprof),
    CaptureProvider(_readback_enabled, lmcache_readback),
)


def enabled_captures(plan: ResolvedRunPlan) -> tuple[CaptureProvider, ...]:
    return tuple(provider for provider in CAPTURES if provider.enabled(plan))


class Captures:
    def __init__(self, plan: ResolvedRunPlan | None, output: Path):
        self.sessions = (
            tuple(provider.open(plan, output) for provider in enabled_captures(plan))
            if plan is not None
            else ()
        )

    @property
    def tags(self) -> dict[str, str]:
        return {
            key: value
            for session in self.sessions
            for key, value in session.tags.items()
        }

    def native_process_window(self) -> NativeProcessWindow | None:
        sessions = [s for s in self.sessions if s.phase is Phase.NATIVE_PROCESS]
        if not sessions:
            return None

        @contextmanager
        def window():
            try:
                for session in sessions:
                    session.start()
                yield
            finally:
                for session in sessions:
                    if session.process_exit:
                        session.process_exit()

        return window

    def load_launch_callback(self) -> Callable[[], None] | None:
        if any(session.phase is Phase.LOAD_LAUNCH for session in self.sessions):
            return lambda: self.start(Phase.LOAD_LAUNCH)
        return None

    def prepare(self) -> None:
        self.start(Phase.BEFORE_LOAD)
        for session in self.sessions:
            if session.prepare:
                session.prepare()

    def start(self, phase: Phase) -> None:
        for session in self.sessions:
            if session.phase is phase:
                session.start()

    def finish(self, end: str, *, succeeded: bool) -> list[str]:
        errors = []
        for session in self.sessions:
            try:
                session.finish(end, succeeded and not errors)
            except Exception as exc:
                errors.append(str(exc))
        return errors
