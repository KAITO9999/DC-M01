"""Process-local shared budget for concurrent CPU-bound worker threads."""
from __future__ import annotations

import os
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager


class CPUThreadBudget:
    """Limit active cooperative slots and optionally spread their thread affinity."""

    def __init__(
        self,
        max_threads: int | None = None,
        *,
        affinity_cpus: Sequence[int] | None = None,
    ) -> None:
        if max_threads is None:
            max_threads = min(256, os.cpu_count() or 1)
        self._validate_limit(max_threads)
        self._max_threads = max_threads
        self._active_slots = 0
        self._next_ticket = 0
        self._serving_ticket = 0
        self._affinity_cpus: tuple[int, ...] | None = None
        self._last_affinity_error: str | None = None
        self._condition = threading.Condition()
        if affinity_cpus is not None:
            self.set_affinity_cpus(affinity_cpus)

    @staticmethod
    def _validate_limit(value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 256:
            raise ValueError("max_threads must be an integer in [1, 256]")

    @staticmethod
    def _normalize_affinity(cpus: Sequence[int] | None) -> tuple[int, ...] | None:
        if cpus is None:
            return None
        if isinstance(cpus, (str, bytes)) or not isinstance(cpus, Sequence):
            raise TypeError("affinity_cpus must be a sequence of CPU IDs or None")
        normalized = tuple(sorted(set(cpus)))
        if not normalized:
            raise ValueError("affinity_cpus must not be empty")
        if any(isinstance(cpu, bool) or not isinstance(cpu, int) or cpu < 0 for cpu in normalized):
            raise ValueError("affinity_cpus must contain non-negative integer CPU IDs")
        return normalized

    @property
    def max_threads(self) -> int:
        with self._condition:
            return self._max_threads

    @property
    def active_slots(self) -> int:
        with self._condition:
            return self._active_slots

    @property
    def affinity_cpus(self) -> tuple[int, ...] | None:
        with self._condition:
            return self._affinity_cpus

    @property
    def last_affinity_error(self) -> str | None:
        with self._condition:
            return self._last_affinity_error

    def set_limit(self, max_threads: int) -> None:
        self._validate_limit(max_threads)
        with self._condition:
            if self._active_slots:
                raise RuntimeError("cannot change CPU thread budget while slots are active")
            self._max_threads = max_threads
            self._condition.notify_all()

    def set_admission_limit(self, max_threads: int) -> None:
        """Change future admission while active slots drain under the new cap."""
        self._validate_limit(max_threads)
        with self._condition:
            self._max_threads = max_threads
            self._condition.notify_all()

    def set_affinity_cpus(self, cpus: Sequence[int] | None) -> None:
        """Set the allowed CPU set for future slots; active slots keep their set."""
        normalized = self._normalize_affinity(cpus)
        if normalized is not None and hasattr(os, "sched_getaffinity"):
            try:
                allowed = set(os.sched_getaffinity(0))
            except OSError:
                allowed = None
            if allowed is not None and not set(normalized).issubset(allowed):
                raise ValueError("affinity_cpus must be a subset of the current allowed CPU set")
        with self._condition:
            self._affinity_cpus = normalized
            self._last_affinity_error = None
            self._condition.notify_all()

    @contextmanager
    def slot(self) -> Iterator[None]:
        with self._condition:
            ticket = self._next_ticket
            self._next_ticket += 1
            while ticket != self._serving_ticket or self._active_slots >= self._max_threads:
                self._condition.wait()
            self._serving_ticket += 1
            self._active_slots += 1
            affinity_cpus = self._affinity_cpus
            self._condition.notify_all()

        previous_affinity: set[int] | None = None
        if affinity_cpus is not None and hasattr(os, "sched_setaffinity"):
            try:
                previous_affinity = set(os.sched_getaffinity(0))
                os.sched_setaffinity(0, set(affinity_cpus))
            except OSError as exc:
                with self._condition:
                    self._last_affinity_error = f"{type(exc).__name__}: {exc}"[:300]
                previous_affinity = None
        try:
            yield
        finally:
            if previous_affinity is not None:
                try:
                    os.sched_setaffinity(0, previous_affinity)
                except OSError as exc:
                    with self._condition:
                        self._last_affinity_error = f"restore {type(exc).__name__}: {exc}"[:300]
            with self._condition:
                self._active_slots -= 1
                self._condition.notify_all()


_GLOBAL_BUDGET = CPUThreadBudget()
_GLOBAL_LOCK = threading.Lock()


def get_cpu_thread_budget() -> CPUThreadBudget:
    return _GLOBAL_BUDGET


def configure_cpu_thread_budget(max_threads: int) -> dict[str, int]:
    """Set the process-wide cap before worker jobs start; safe to call repeatedly."""
    with _GLOBAL_LOCK:
        _GLOBAL_BUDGET.set_limit(max_threads)
        os.environ["DCM_CPU_THREADS"] = str(max_threads)
        return {"max_threads": _GLOBAL_BUDGET.max_threads, "active_slots": _GLOBAL_BUDGET.active_slots}


def cpu_thread_environment(max_threads: int) -> dict[str, str]:
    """Return conservative limits for common native numerical thread pools."""
    CPUThreadBudget._validate_limit(max_threads)
    value = str(max_threads)
    return {
        "DCM_CPU_THREADS": value,
        "OMP_NUM_THREADS": value,
        "OMP_THREAD_LIMIT": value,
        "OMP_DYNAMIC": "TRUE",
        "MKL_NUM_THREADS": value,
        "MKL_DYNAMIC": "TRUE",
        "OPENBLAS_NUM_THREADS": value,
        "NUMEXPR_NUM_THREADS": value,
        "BLIS_NUM_THREADS": value,
        "VECLIB_MAXIMUM_THREADS": value,
        "TBB_NUM_THREADS": value,
    }


__all__ = ["CPUThreadBudget", "configure_cpu_thread_budget", "cpu_thread_environment", "get_cpu_thread_budget"]
