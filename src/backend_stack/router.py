"""Verified multi-adapter execution with cached parity qualification and safe CPU fallback."""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .catalog import BackendCandidate


@dataclass(frozen=True, slots=True)
class RouteMeasurement:
    backend_id: str
    workload_fingerprint: str
    p50_ms: float
    p95_ms: float
    success_rate: float = 1.0
    qualified: bool = True

    def __post_init__(self) -> None:
        if not self.backend_id or not self.workload_fingerprint:
            raise ValueError("measurement IDs and workload fingerprint must be non-empty")
        if (not math.isfinite(self.p50_ms) or self.p50_ms <= 0
                or not math.isfinite(self.p95_ms) or self.p95_ms < self.p50_ms):
            raise ValueError("measurement latency must be finite, positive and ordered")
        if not math.isfinite(self.success_rate) or not 0.0 <= self.success_rate <= 1.0:
            raise ValueError("success_rate must be within [0, 1]")


@dataclass(frozen=True, slots=True)
class BackendAttempt:
    backend_id: str
    status: str
    detail: str
    latency_ms: float | None = None


@dataclass(frozen=True, slots=True)
class BackendExecutionResult:
    backend_id: str
    output: Any
    attempts: tuple[BackendAttempt, ...]
    fallback: bool
    verified: bool
    reason: str
    parity_checked: bool


class BackendExecutionError(RuntimeError):
    def __init__(self, message: str, attempts: Iterable[BackendAttempt] = ()):
        super().__init__(message)
        self.attempts = tuple(attempts)


def _default_equivalent(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        a, b = float(actual), float(expected)
        return math.isfinite(a) and math.isfinite(b) and math.isclose(
            a, b, rel_tol=1e-5, abs_tol=1e-6
        )
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            _default_equivalent(a, b) for a, b in zip(actual, expected)
        )
    return actual == expected


class BackendExecutionRouter:
    """Qualify routes against a CPU oracle, then reuse them between audit calls.

    A workload fingerprint must bind model/operator/kernel versions, device and
    driver/runtime versions, dtype, shape, layout, precision, and relevant
    execution settings. Adapters are expected to use scratch state; callers
    commit only the returned result.
    """

    def __init__(self) -> None:
        self._qualified: set[tuple[str, str, str]] = set()
        self._quarantined: set[tuple[str, str, str]] = set()
        self._call_counts: dict[tuple[str, str, str], int] = {}

    @staticmethod
    def _order(
        candidates: Sequence[BackendCandidate],
        measurements: Sequence[RouteMeasurement],
        workload_fingerprint: str | None,
    ) -> list[BackendCandidate]:
        measured: dict[str, RouteMeasurement] = {}
        if workload_fingerprint:
            for item in measurements:
                if item.qualified and item.workload_fingerprint == workload_fingerprint:
                    measured[item.backend_id] = item
        measured_rows = [row for row in candidates if row.backend_id in measured]
        unmeasured_rows = [row for row in candidates if row.backend_id not in measured]
        # Reliability is considered before speed; p95 protects sustained/tail latency.
        measured_rows.sort(key=lambda row: (
            -measured[row.backend_id].success_rate,
            measured[row.backend_id].p95_ms,
            measured[row.backend_id].p50_ms,
            row.priority,
            row.backend_id,
        ))
        unmeasured_rows.sort(key=lambda row: (row.priority, row.backend_id))
        return measured_rows + unmeasured_rows

    @staticmethod
    def _qualification_key(
        candidate: BackendCandidate,
        operation: str,
        workload_fingerprint: str | None,
    ) -> tuple[str, str, str] | None:
        if not workload_fingerprint:
            return None
        return candidate.backend_id, operation, workload_fingerprint

    def clear_quarantine(self, backend_id: str, operation: str, workload_fingerprint: str) -> None:
        """Allow a fresh parity qualification after an external adapter re-probe."""
        key = (backend_id, operation, workload_fingerprint)
        self._quarantined.discard(key)
        self._qualified.discard(key)
        self._call_counts.pop(key, None)

    def execute(
        self,
        operation: str,
        payload: Any,
        candidates: Sequence[BackendCandidate],
        executors: Mapping[str, Callable[[Any], Any]],
        *,
        reference_executor: Callable[[Any], Any],
        measurements: Sequence[RouteMeasurement] = (),
        workload_fingerprint: str | None = None,
        equivalent: Callable[[Any, Any], bool] | None = None,
        audit_interval: int = 64,
        force_audit: bool = False,
    ) -> BackendExecutionResult:
        if not isinstance(operation, str) or not operation:
            raise ValueError("operation must be a non-empty string")
        if not callable(reference_executor):
            raise TypeError("reference_executor is required and must be callable")
        if isinstance(audit_interval, bool) or not isinstance(audit_interval, int) or audit_interval < 1:
            raise ValueError("audit_interval must be an integer >= 1")
        if len({row.backend_id for row in candidates}) != len(candidates):
            raise ValueError("candidate backend_id values must be unique")

        compare = equivalent or _default_equivalent
        eligible = [
            row for row in candidates
            if row.ready and row.supports(operation) and row.backend_id in executors
        ]
        ordered = self._order(eligible, measurements, workload_fingerprint)
        ordered = [
            row for row in ordered
            if (self._qualification_key(row, operation, workload_fingerprint)
                not in self._quarantined)
        ]
        attempts: list[BackendAttempt] = []

        # Reuse an already qualified route without a CPU shadow run on every call.
        # The same workload fingerprint is a strict compatibility boundary.
        cached = [
            row for row in ordered
            if self._qualification_key(row, operation, workload_fingerprint)
            in self._qualified
        ]
        if cached and workload_fingerprint:
            candidate = cached[0]
            key = self._qualification_key(candidate, operation, workload_fingerprint)
            assert key is not None
            self._call_counts[key] = self._call_counts.get(key, 0) + 1
            audit_due = force_audit or self._call_counts[key] % audit_interval == 0
            if not audit_due:
                started = time.perf_counter()
                try:
                    output = executors[candidate.backend_id](payload)
                except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                    latency = (time.perf_counter() - started) * 1000.0
                    self._qualified.discard(key)
                    attempts.append(BackendAttempt(
                        candidate.backend_id,
                        "execution_error",
                        f"{type(exc).__name__}: {str(exc)[:300]}",
                        latency,
                    ))
                    try:
                        reference_output = reference_executor(payload)
                    except Exception as reference_exc:
                        raise BackendExecutionError(
                            "trusted reference execution failed after a qualified backend "
                            f"failed: {type(reference_exc).__name__}: {reference_exc}",
                            attempts,
                        ) from reference_exc
                    remaining = [
                        row for row in ordered
                        if row.backend_id != candidate.backend_id
                    ]
                    return self._try_unqualified(
                        operation, payload, remaining, executors, reference_output,
                        compare, attempts, workload_fingerprint,
                    )
                latency = (time.perf_counter() - started) * 1000.0
                attempts.append(BackendAttempt(
                    candidate.backend_id,
                    "qualified_execution",
                    "reused_prior_parity_qualification; no live reference run",
                    latency,
                ))
                return BackendExecutionResult(
                    candidate.backend_id, output, tuple(attempts), False, True,
                    "cached_parity_qualification", False,
                )

            # Audit only the cached best route. A mismatch removes its qualification,
            # quarantines it for this workload and proceeds to a fresh candidate trial.
            try:
                reference_output = reference_executor(payload)
            except Exception as exc:
                raise BackendExecutionError(
                    f"trusted reference execution failed: {type(exc).__name__}: {exc}",
                    attempts,
                ) from exc
            started = time.perf_counter()
            try:
                output = executors[candidate.backend_id](payload)
                latency = (time.perf_counter() - started) * 1000.0
                matches = bool(compare(output, reference_output))
            except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                latency = (time.perf_counter() - started) * 1000.0
                matches = False
                detail = f"audit_error:{type(exc).__name__}:{str(exc)[:240]}"
            else:
                detail = "periodic_audit_matches_reference" if matches else "periodic_audit_mismatch"

            if matches:
                attempts.append(BackendAttempt(candidate.backend_id, "audit_success", detail, latency))
                return BackendExecutionResult(
                    candidate.backend_id, output, tuple(attempts), False, True,
                    "periodic_parity_audit_passed", True,
                )
            self._qualified.discard(key)
            self._quarantined.add(key)
            attempts.append(BackendAttempt(candidate.backend_id, "parity_mismatch", detail, latency))
            ordered = [row for row in ordered if row.backend_id != candidate.backend_id]
            return self._try_unqualified(
                operation, payload, ordered, executors, reference_output,
                compare, attempts, workload_fingerprint,
            )

        # First use, workload change, or explicit invalidation: compare with trusted CPU.
        try:
            reference_output = reference_executor(payload)
        except Exception as exc:
            raise BackendExecutionError(
                f"trusted reference execution failed: {type(exc).__name__}: {exc}"
            ) from exc
        return self._try_unqualified(
            operation, payload, ordered, executors, reference_output,
            compare, attempts, workload_fingerprint,
        )

    def _try_unqualified(
        self,
        operation: str,
        payload: Any,
        candidates: Sequence[BackendCandidate],
        executors: Mapping[str, Callable[[Any], Any]],
        reference_output: Any,
        compare: Callable[[Any, Any], bool],
        attempts: list[BackendAttempt],
        workload_fingerprint: str | None,
    ) -> BackendExecutionResult:
        for candidate in candidates:
            key = self._qualification_key(candidate, operation, workload_fingerprint)
            if key in self._qualified:
                continue
            started = time.perf_counter()
            try:
                output = executors[candidate.backend_id](payload)
                latency = (time.perf_counter() - started) * 1000.0
            except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                latency = (time.perf_counter() - started) * 1000.0
                attempts.append(BackendAttempt(
                    candidate.backend_id, "execution_error",
                    f"{type(exc).__name__}: {str(exc)[:300]}", latency,
                ))
                continue
            try:
                matches = bool(compare(output, reference_output))
            except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                matches = False
                detail = f"comparison_error:{type(exc).__name__}:{str(exc)[:240]}"
            else:
                detail = "matches_reference" if matches else "output_differs_from_reference"

            if not matches:
                attempts.append(BackendAttempt(candidate.backend_id, "parity_mismatch", detail, latency))
                if key is not None:
                    self._quarantined.add(key)
                continue

            attempts.append(BackendAttempt(candidate.backend_id, "success", detail, latency))
            if key is not None:
                self._qualified.add(key)
                self._call_counts[key] = 0
            return BackendExecutionResult(
                candidate.backend_id, output, tuple(attempts), False, True,
                "parity_verified_and_qualified", True,
            )

        return BackendExecutionResult(
            "CPU_REFERENCE", reference_output, tuple(attempts), True, True,
            "all_accelerators_failed_or_ineligible", True,
        )

    @staticmethod
    def _reference_fallback(
        payload: Any,
        reference_executor: Callable[[Any], Any],
        attempts: Sequence[BackendAttempt],
        *,
        reason: str,
    ) -> BackendExecutionResult:
        try:
            output = reference_executor(payload)
        except Exception as exc:
            raise BackendExecutionError(
                f"trusted reference fallback failed: {type(exc).__name__}: {exc}",
                attempts,
            ) from exc
        return BackendExecutionResult(
            "CPU_REFERENCE", output, tuple(attempts), True, True, reason, True,
        )
