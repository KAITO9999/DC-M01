"""Platform-aware backend catalog and verified execution fallback."""
from .benchmark import benchmark_executors
from .catalog import BackendCandidate, backend_candidates
from .environment import EnvironmentInfo, detect_environment
from .probes import probe_backend_stack
from .router import (
    BackendAttempt,
    BackendExecutionError,
    BackendExecutionResult,
    BackendExecutionRouter,
    RouteMeasurement,
)

__all__ = [
    "BackendAttempt",
    "BackendCandidate",
    "BackendExecutionError",
    "BackendExecutionResult",
    "BackendExecutionRouter",
    "EnvironmentInfo",
    "RouteMeasurement",
    "backend_candidates",
    "benchmark_executors",
    "detect_environment",
    "probe_backend_stack",
]
