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


class NeuronPropagationStats(ctypes.Structure):
    _fields_ = [
        ("edge_visits", ctypes.c_uint64),
        ("candidate_count", ctypes.c_uint64),
        ("partial_count", ctypes.c_uint64),
        ("next_count", ctypes.c_uint64),
    ]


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
        self._effective_neuron_function = None
        self._bpe_train_function = None
        self._bpe_encode_function = None
        self._gru_step_function = None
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
                effective_function = getattr(lib, "dc_effective_neuron_propagate", None)
                if effective_function is not None:
                    effective_function.argtypes = [
                        ctypes.c_void_p, ctypes.c_size_t,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_size_t, ctypes.c_size_t,
                        ctypes.POINTER(NeuronPropagationStats),
                    ]
                    effective_function.restype = ctypes.c_int32
                    self._effective_neuron_function = effective_function
                bpe_train_function = getattr(lib, "dc_bpe_train", None)
                if bpe_train_function is not None:
                    bpe_train_function.argtypes = [
                        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ]
                    bpe_train_function.restype = ctypes.c_int32
                    self._bpe_train_function = bpe_train_function
                bpe_encode_function = getattr(lib, "dc_bpe_encode", None)
                if bpe_encode_function is not None:
                    bpe_encode_function.argtypes = [
                        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                    ]
                    bpe_encode_function.restype = ctypes.c_int32
                    self._bpe_encode_function = bpe_encode_function
                gru_step_function = getattr(lib, "dc_gru_step", None)
                if gru_step_function is not None:
                    gru_step_function.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                    ]
                    gru_step_function.restype = ctypes.c_int32
                    self._gru_step_function = gru_step_function
                self._library = lib
            except (OSError, AttributeError):
                self._library = None
                self._vector_function = None
                self._effective_neuron_function = None
                self._bpe_train_function = None
                self._bpe_encode_function = None
                self._gru_step_function = None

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

    @property
    def gru_step_available(self) -> bool:
        return self._gru_step_function is not None

    def gru_step_into(self, gate_input, weight_hh, bias_hh, state, output) -> bool:
        if self._gru_step_function is None:
            return False
        arrays = (
            (gate_input, "f", False), (weight_hh, "f", False),
            (bias_hh, "f", False), (state, "f", False), (output, "f", True),
        )
        pointers = []
        keepalive = []
        buffer_ranges = []
        for value, expected_format, writable in arrays:
            view = memoryview(value)
            dtype = getattr(value, "dtype", None)
            if (getattr(dtype, "kind", None) != "f" or view.itemsize != 4
                    or view.ndim != 1 or not view.c_contiguous
                    or not bool(getattr(dtype, "isnative", False))
                    or (writable and view.readonly)):
                raise TypeError(
                    "GRU buffers must be one-dimensional, native-endian contiguous float32 arrays"
                )
            if (not hasattr(value, "ctypes") or not hasattr(value, "flags")
                    or not value.flags.c_contiguous or not value.flags.aligned):
                raise TypeError("GRU buffers must expose aligned contiguous NumPy data pointers")
            if writable and not value.flags.writeable:
                raise TypeError("GRU output buffer must be writable")
            address = int(value.ctypes.data)
            buffer_ranges.append((address, address + int(value.nbytes), writable))
            pointers.append(ctypes.c_void_p(address))
            keepalive.append(view)
        hidden = len(state)
        if len(output) != hidden or len(gate_input) != 3 * hidden:
            raise ValueError("GRU step buffers have inconsistent dimensions")
        if len(weight_hh) != 3 * hidden * hidden or len(bias_hh) != 3 * hidden:
            raise ValueError("GRU recurrent weight/bias shapes are invalid")
        output_start, output_end, _ = buffer_ranges[-1]
        for input_start, input_end, _ in buffer_ranges[:-1]:
            if output_start < input_end and input_start < output_end:
                raise ValueError("GRU output and input buffers must not overlap")
        status = int(self._gru_step_function(
            pointers[0], pointers[1], pointers[2], pointers[3], pointers[4], hidden
        ))
        if status != 0:
            if status == -5:
                raise ValueError("GRU step inputs must be finite")
            if status == -7:
                raise ArithmeticError("GRU step produced a non-finite result")
            raise RuntimeError(f"native GRU step failed: {status}")
        return True

    @property
    def bpe_available(self) -> bool:
        return self._bpe_train_function is not None and self._bpe_encode_function is not None

    def bpe_train_merges(
        self, rows: Iterable[bytes], *, max_merges: int,
        min_frequency: int, max_piece_bytes: int,
    ) -> list[tuple[int, int]] | None:
        if self._bpe_train_function is None:
            return None
        rows = list(rows)
        if not rows or max_merges < 0:
            raise ValueError("BPE training requires non-empty rows and a non-negative merge budget")
        if max_merges > 65_536:
            return None
        if max_merges == 0:
            return []
        corpus = b"".join(rows)
        offsets = array("Q", [0])
        for row in rows:
            offsets.append(offsets[-1] + len(row))
        if offsets.itemsize != ctypes.sizeof(ctypes.c_uint64):
            raise RuntimeError("array('Q') does not match the native u64 ABI")
        left = array("I", [0]) * max_merges
        right = array("I", [0]) * max_merges
        if left.itemsize != ctypes.sizeof(ctypes.c_uint32):
            raise RuntimeError("array('I') does not match the native u32 ABI")
        corpus_buffer = ctypes.create_string_buffer(corpus)
        offsets_buffer = (ctypes.c_uint64 * len(offsets)).from_buffer(offsets)
        left_buffer = (ctypes.c_uint32 * max_merges).from_buffer(left)
        right_buffer = (ctypes.c_uint32 * max_merges).from_buffer(right)
        output_count = ctypes.c_size_t()
        status = int(self._bpe_train_function(
            ctypes.cast(corpus_buffer, ctypes.c_void_p), len(corpus),
            ctypes.cast(offsets_buffer, ctypes.c_void_p), len(rows),
            min_frequency, max_piece_bytes, max_merges,
            ctypes.cast(left_buffer, ctypes.c_void_p),
            ctypes.cast(right_buffer, ctypes.c_void_p),
            ctypes.byref(output_count),
        ))
        if status != 0:
            raise RuntimeError(f"native BPE training failed: {status}")
        return list(zip(left[:output_count.value], right[:output_count.value]))

    def bpe_encode_segment(
        self, data: bytes, merge_pairs: Iterable[tuple[int, int]],
    ) -> list[int] | None:
        if self._bpe_encode_function is None:
            return None
        if not data:
            return []
        pairs = list(merge_pairs)
        if len(pairs) > 65_536:
            return None
        left = array("I", (pair[0] for pair in pairs))
        right = array("I", (pair[1] for pair in pairs))
        output = array("I", [0]) * len(data)
        if output.itemsize != ctypes.sizeof(ctypes.c_uint32):
            raise RuntimeError("array('I') does not match the native u32 ABI")
        data_buffer = ctypes.create_string_buffer(data)
        left_buffer = ((ctypes.c_uint32 * len(left)).from_buffer(left)
                       if left else None)
        right_buffer = ((ctypes.c_uint32 * len(right)).from_buffer(right)
                        if right else None)
        output_buffer = (ctypes.c_uint32 * len(output)).from_buffer(output)
        output_count = ctypes.c_size_t()
        status = int(self._bpe_encode_function(
            ctypes.cast(data_buffer, ctypes.c_void_p), len(data),
            ctypes.cast(left_buffer, ctypes.c_void_p) if left_buffer is not None else None,
            ctypes.cast(right_buffer, ctypes.c_void_p) if right_buffer is not None else None,
            len(pairs), ctypes.cast(output_buffer, ctypes.c_void_p),
            len(output), ctypes.byref(output_count),
        ))
        if status != 0:
            raise RuntimeError(f"native BPE encoding failed: {status}")
        return list(output[:output_count.value])

    @property
    def effective_neuron_available(self) -> bool:
        return self._effective_neuron_function is not None

    def effective_neuron_propagate_into(
        self, *, active_ids, edge_offsets, edge_targets, edge_weights,
        activations, potentials, bias, thresholds, suppressed, states,
        state_counts, next_active,
    ) -> dict[str, int] | None:
        """Run CSR propagation over caller-owned contiguous NumPy buffers."""
        if self._effective_neuron_function is None:
            return None
        neuron_count = len(activations)
        edge_count = len(edge_targets)
        if (
            neuron_count < 1
            or len(potentials) != neuron_count
            or len(bias) != neuron_count
            or len(thresholds) != neuron_count
            or len(suppressed) != neuron_count
            or len(states) != neuron_count
            or len(edge_offsets) != neuron_count + 1
            or len(edge_weights) != edge_count
            or len(state_counts) != 4
            or len(active_ids) > neuron_count
            or len(next_active) < neuron_count
        ):
            raise ValueError("effective-neuron buffer lengths do not match the CSR/neuron dimensions")
        arrays = (
            (active_ids, "i", 4, False),
            (edge_offsets, "i", 8, False),
            (edge_targets, "i", 4, False),
            (edge_weights, "f", 4, False),
            (activations, "f", 4, True),
            (potentials, "f", 4, True),
            (bias, "f", 4, False),
            (thresholds, "f", 4, False),
            (suppressed, "bu", 1, False),
            (states, "u", 1, True),
            (state_counts, "i", 8, True),
            (next_active, "i", 4, True),
        )
        keepalive = []
        pointers = []
        buffer_ranges = []
        for value, expected_kind, expected_size, writable in arrays:
            view = memoryview(value)
            dtype = getattr(value, "dtype", None)
            kind = getattr(dtype, "kind", None)
            valid_kind = isinstance(kind, str) and kind in expected_kind
            if (view.ndim != 1 or not view.c_contiguous or view.itemsize != expected_size
                    or not valid_kind or not bool(getattr(dtype, "isnative", False))
                    or (writable and view.readonly)):
                raise TypeError(
                    "effective-neuron buffers must be one-dimensional, native-endian arrays with the expected dtypes"
                )
            if not hasattr(value, "ctypes") or not hasattr(value, "flags"):
                raise TypeError("effective-neuron buffers must expose NumPy-compatible data pointers")
            if (not value.flags.c_contiguous or not value.flags.aligned
                    or (writable and not value.flags.writeable)):
                raise TypeError("effective-neuron buffers must be contiguous and writable where required")
            address = int(value.ctypes.data)
            buffer_ranges.append((address, address + int(value.nbytes), writable))
            keepalive.append(view)
            pointers.append(ctypes.c_void_p(address))
        for index, (start, end, writable) in enumerate(buffer_ranges):
            if end == start:
                continue
            for other_start, other_end, other_writable in buffer_ranges[index + 1:]:
                if (writable or other_writable) and start < other_end and other_start < end:
                    raise ValueError("effective-neuron input/output buffers must not overlap")
        active_count = len(active_ids)
        stats = NeuronPropagationStats()
        status = int(self._effective_neuron_function(
            pointers[0], active_count,
            pointers[1], pointers[2], pointers[3], edge_count,
            pointers[4], pointers[5], pointers[6], pointers[7], pointers[8],
            pointers[9], pointers[10], pointers[11], len(next_active), neuron_count,
            ctypes.byref(stats),
        ))
        if status != 0:
            if status == -5:
                raise ValueError("effective-neuron input contains non-finite values")
            if status == -7:
                raise ArithmeticError("effective-neuron propagation produced a non-finite value")
            raise RuntimeError(f"effective-neuron native kernel failed: {status}")
        return {
            "edge_visits": int(stats.edge_visits),
            "candidate_count": int(stats.candidate_count),
            "partial_count": int(stats.partial_count),
            "next_count": int(stats.next_count),
        }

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
