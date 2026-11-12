"""Optional Rust FFI for control-plane decisions and native CPU vector operations."""
from __future__ import annotations

import ctypes
import math
import sys
from array import array
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _default_library_path() -> Path:
    if sys.platform.startswith("win"):
        filename = "dc_m01_core.dll"
    elif sys.platform == "darwin":
        filename = "libdc_m01_core.dylib"
    else:
        filename = "libdc_m01_core.so"
    return ROOT / "native" / "dc_m01_core" / "target" / "release" / filename


LIBRARY_PATH = _default_library_path()

_VECTOR_OPERATION_CODES = {
    "add": 0,
    "sub": 1,
    "mul": 2,
    "div": 3,
    "min": 4,
    "max": 5,
}
_VECTOR_ERROR_CODES = {
    -1: "invalid_native_buffer",
    -2: "vector_length_exceeds_native_limit",
    -3: "unsupported_vector_operation",
    -4: "vector_length_mismatch",
    -5: "non_finite_vector_operand",
    -6: "division_by_zero",
    -7: "non_finite_vector_result",
}


class RouteCandidate(ctypes.Structure):
    _fields_ = [
        ("backend_code", ctypes.c_int32),
        ("eligible", ctypes.c_int32),
        ("samples", ctypes.c_uint32),
        ("median_ms", ctypes.c_double),
        ("reward", ctypes.c_double),
    ]


class RustControlCore:
    def __init__(self, library_path: str | Path = LIBRARY_PATH):
        self.library_path = Path(library_path)
        self._library = None
        self._vector_function = None
        if self.library_path.is_file():
            try:
                lib = ctypes.CDLL(str(self.library_path))
                lib.dc_snapshot_count_valid.argtypes = [ctypes.c_uint32]
                lib.dc_snapshot_count_valid.restype = ctypes.c_uint8
                lib.dc_speed_reward.argtypes = [
                    ctypes.c_double, ctypes.c_double, ctypes.c_int32
                ]
                lib.dc_speed_reward.restype = ctypes.c_double
                lib.dc_choose_route.argtypes = [
                    ctypes.POINTER(RouteCandidate), ctypes.c_size_t
                ]
                lib.dc_choose_route.restype = ctypes.c_int32
                vector_function = getattr(lib, "dc_vector_binary", None)
                if vector_function is not None:
                    double_pointer = ctypes.POINTER(ctypes.c_double)
                    vector_function.argtypes = [
                        ctypes.c_int32,
                        double_pointer,
                        double_pointer,
                        double_pointer,
                        ctypes.c_size_t,
                    ]
                    vector_function.restype = ctypes.c_int32
                    self._vector_function = vector_function
                self._library = lib
            except (OSError, AttributeError):
                self._library = None
                self._vector_function = None

    @property
    def implementation(self) -> str:
        return "rust_ffi" if self._library is not None else "python_fallback"

    @property
    def vector_available(self) -> bool:
        return self._vector_function is not None

    def snapshot_count_valid(self, count: int) -> bool:
        if self._library is not None:
            return bool(self._library.dc_snapshot_count_valid(int(count)))
        return not isinstance(count, bool) and isinstance(count, int) and 12 <= count <= 120

    def speed_reward(self, latency_ms: float, fastest_ms: float, verified: bool) -> float:
        if self._library is not None:
            return float(self._library.dc_speed_reward(
                float(latency_ms), float(fastest_ms), int(bool(verified))
            ))
        if (not verified or not math.isfinite(float(latency_ms))
                or not math.isfinite(float(fastest_ms))
                or latency_ms <= 0 or fastest_ms <= 0):
            return -1.0
        return max(0.0, min(1.0, float(fastest_ms) / float(latency_ms)))

    def choose_route(self, candidates: Iterable[RouteCandidate]) -> int:
        candidates = list(candidates)
        if not candidates:
            return -1
        array = (RouteCandidate * len(candidates))(*candidates)
        if self._library is not None:
            return int(self._library.dc_choose_route(array, len(candidates)))
        viable = [
            item for item in candidates
            if item.eligible and item.samples > 0
            and math.isfinite(item.median_ms) and item.median_ms > 0
            and math.isfinite(item.reward)
        ]
        if not viable:
            return -1
        return int(max(
            viable,
            key=lambda item: (item.reward, -item.median_ms, -item.backend_code),
        ).backend_code)

    def vector_binary_into_buffer(
        self,
        operation: str,
        left: object,
        right: object,
        output: object,
    ) -> bool:
        """Execute directly on caller-owned contiguous native f64 buffers.

        Returns False only when this shared library lacks the native vector
        symbol. The buffers must be writable, one-dimensional array('d')-like
        objects and must not overlap.
        """
        if self._vector_function is None:
            return False
        if operation not in _VECTOR_OPERATION_CODES:
            raise ValueError(f"unsupported binary operation: {operation}")

        views = [memoryview(value) for value in (left, right, output)]
        if any(
            view.format != "d" or view.itemsize != ctypes.sizeof(ctypes.c_double)
            or view.ndim != 1 or not view.c_contiguous or view.readonly
            for view in views
        ):
            raise TypeError(
                "native buffers must be writable, contiguous, one-dimensional native f64 buffers"
            )
        lhs_view, rhs_view, output_view = views
        if len(lhs_view) != len(rhs_view) or len(lhs_view) != len(output_view):
            raise ValueError("vector operands and output must have equal lengths")
        count = len(lhs_view)
        if count > 1_048_576:
            raise ValueError("vector length exceeds native limit")
        if count == 0:
            return True

        double_pointer = ctypes.POINTER(ctypes.c_double)
        pointers = []
        ranges = []
        for view in views:
            address = ctypes.addressof(ctypes.c_double.from_buffer(view))
            pointers.append(ctypes.cast(ctypes.c_void_p(address), double_pointer))
            ranges.append((address, address + view.nbytes))
        # The native contract forbids overlapping input/output memory.
        for index, (start, end) in enumerate(ranges):
            for other_start, other_end in ranges[index + 1:]:
                if start < other_end and other_start < end:
                    raise ValueError("input and output buffers must not overlap")

        status = int(self._vector_function(
            _VECTOR_OPERATION_CODES[operation],
            pointers[0],
            pointers[1],
            pointers[2],
            count,
        ))
        if status != 0:
            message = _VECTOR_ERROR_CODES.get(status, f"native_vector_error_{status}")
            if status == -6:
                raise ZeroDivisionError(message)
            if status in {-3, -4, -5}:
                raise ValueError(message)
            raise RuntimeError(message)
        return True

    def vector_binary(
        self,
        operation: str,
        left: Iterable[float],
        right: Iterable[float],
    ) -> list[float] | None:
        """Run the native vector primitive, or return None when the library is old."""
        if self._vector_function is None:
            return None
        if operation not in _VECTOR_OPERATION_CODES:
            raise ValueError(f"unsupported binary operation: {operation}")
        if operation not in _VECTOR_OPERATION_CODES:
            raise ValueError(f"unsupported binary operation: {operation}")
        lhs = array("d", (float(value) for value in left))
        rhs = array("d", (float(value) for value in right))
        if len(lhs) != len(rhs):
            raise ValueError("vector operands must have equal lengths")
        if not lhs:
            return []
        if lhs.itemsize != ctypes.sizeof(ctypes.c_double):
            raise RuntimeError("array('d') does not match the native f64 ABI")

        count = len(lhs)
        output_array = array("d", [0.0]) * count
        native_buffer = ctypes.c_double * count
        left_pointer = native_buffer.from_buffer(lhs)
        right_pointer = native_buffer.from_buffer(rhs)
        output_pointer = native_buffer.from_buffer(output_array)
        status = int(self._vector_function(
            _VECTOR_OPERATION_CODES[operation],
            left_pointer,
            right_pointer,
            output_pointer,
            count,
        ))
        if status != 0:
            message = _VECTOR_ERROR_CODES.get(status, f"native_vector_error_{status}")
            if status == -6:
                raise ZeroDivisionError(message)
            if status in {-3, -4, -5}:
                raise ValueError(message)
            raise RuntimeError(message)
        result = output_array.tolist()
        if any(not math.isfinite(value) for value in result):
            raise ArithmeticError("native vector operation produced a non-finite result")
        return result
