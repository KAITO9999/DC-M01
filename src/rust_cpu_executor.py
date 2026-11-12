"""Rust-native CPU vector executor with the Python CPU implementation as fallback."""
from __future__ import annotations

import math
from collections.abc import Iterable

from src.rust_core import RustControlCore


class RustCPUExecutor:
    """Stable Python-facing adapter over the compiled Rust CPU vector kernel."""

    name = "CPU"

    def __init__(self, *, core: RustControlCore | None = None, reference=None):
        # Import lazily to keep compute_executor -> this module free of an import cycle.
        if reference is None:
            from src.foundations.compute.executor import CPUExecutor
            reference = CPUExecutor()
        self.reference = reference
        self.core = core or RustControlCore()

    @property
    def implementation(self) -> str:
        return "rust_native" if self.core.vector_available else "python_reference"

    def vector_binary(
        self,
        operation: str,
        left: Iterable[float],
        right: Iterable[float],
    ) -> list[float]:
        result = self.core.vector_binary(operation, left, right)
        if result is None:
            result = self.reference.vector_binary(operation, left, right)
        if any(not math.isfinite(value) for value in result):
            raise ArithmeticError("CPU executor produced a non-finite result")
        return result

    def vector_binary_into(self, operation: str, left, right, output):
        """Use native memory buffers in-place, avoiding list/ctypes array copies."""
        if len(left) != len(right) or len(left) != len(output):
            raise ValueError("vector operands and output must have equal lengths")
        if self.core.vector_binary_into_buffer(operation, left, right, output):
            return output
        result = self.vector_binary(operation, left, right)
        for index, value in enumerate(result):
            output[index] = value
        return output

    def binary_op(self, operation: str, left: float, right: float) -> float:
        return self.vector_binary(operation, [left], [right])[0]

    def close(self) -> None:
        """No persistent native resources are held by the current vector ABI."""
        return
