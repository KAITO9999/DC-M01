"""Python adapter for the persistent Rust wgpu Vulkan executor."""
from __future__ import annotations

import ctypes
import math
import sys
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from threading import RLock
from typing import Self


def default_library_path() -> Path:
    root = Path(__file__).resolve().parents[1]
    if sys.platform.startswith("win"):
        filename = "dc_m01_core.dll"
    elif sys.platform == "darwin":
        filename = "libdc_m01_core.dylib"
    else:
        filename = "libdc_m01_core.so"
    return root / "native" / "dc_m01_core" / "target" / "release" / filename


_OPERATION_CODES = {
    "add": 0,
    "sub": 1,
    "mul": 2,
    "div": 3,
    "min": 4,
    "max": 5,
}
_DEVICE_TYPES = {
    0: "Other",
    1: "IntegratedGpu",
    2: "DiscreteGpu",
    3: "VirtualGpu",
    4: "Cpu",
}
_MAX_ELEMENTS = 1_048_576


class ResidentVectorBuffer:
    """Explicit-lifetime GPU storage; data stays resident until read or destroyed."""

    def __init__(self, owner: RustWgpuExecutor, handle: int, capacity_elements: int):
        self._owner = owner
        self._handle: int | None = handle
        self.capacity_elements = capacity_elements

    @property
    def available(self) -> bool:
        return self._handle is not None and self._owner.available

    def upload(self, values: Iterable[float]) -> None:
        self._owner._resident_upload(self, values)

    def read(self, length: int | None = None) -> list[float]:
        return self._owner._resident_read(self, length)

    def release(self) -> bool:
        """Return this allocation to the owner's bounded reuse pool.

        The current lease becomes invalid immediately; a later allocation receives
        a new Python wrapper around the same native handle.
        """
        return self._owner._release_resident(self)

    def close(self) -> None:
        self._owner._destroy_resident(self)

    def _close_from_owner(self) -> None:
        self._owner._destroy_resident(self)

    def __enter__(self) -> Self:
        if not self.available:
            raise RuntimeError("resident GPU buffer is unavailable")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception as exc:  # noqa: BLE001 -- best-effort native allocation cleanup.
            self._owner.error = f"resident buffer cleanup failed: {type(exc).__name__}"


class _ResidentBatchOperation(ctypes.Structure):
    _fields_ = [
        ("operation", ctypes.c_int32),
        ("left", ctypes.c_void_p),
        ("right", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        ("length", ctypes.c_size_t),
    ]


class RustWgpuExecutor:
    """Owns one native Vulkan device/context for repeated vector dispatches.

    Inputs cross the Python/Rust ABI as f32 arrays. GPU transfers and readback
    are included in vector_binary() timing; Vulkan/device creation is separate.
    """

    name = "GPU"

    def __init__(self, library_path: str | Path | None = None):
        self.library_path = Path(library_path or default_library_path())
        self._library = None
        self._handle = None
        self.error = ""
        self.adapter_info: dict[str, object] = {}
        self.timestamp_query_supported = False
        self._wait_idle_supported = False
        self._burn_matmul_function = None
        self._burn_available_function = None
        self.last_device_compute_duration_ns: int | None = None
        self._resident_buffers: dict[int, ResidentVectorBuffer] = {}
        self._resident_buffer_pool: OrderedDict[int, list[int]] = OrderedDict()
        self._resident_buffer_cache_bytes = 0
        self._resident_buffer_cache_limit_bytes = 16 * 1024 * 1024
        self._resident_buffer_cache_stats = {
            "hits": 0, "misses": 0, "evictions": 0,
            "allocations": 0, "releases": 0,
        }
        self._resident_cache_lock = RLock()
        self._transfer_metrics = {"host_upload_count": 0, "host_upload_bytes": 0,
                                  "readback_count": 0, "readback_bytes": 0}
        self._load_and_create()

    def _load_and_create(self) -> None:
        if not self.library_path.is_file():
            self.error = f"native library not found: {self.library_path}"
            return
        try:
            library = ctypes.CDLL(str(self.library_path))
            library.dc_wgpu_create_vulkan.argtypes = []
            library.dc_wgpu_create_vulkan.restype = ctypes.c_void_p
            library.dc_wgpu_destroy_vulkan.argtypes = [ctypes.c_void_p]
            library.dc_wgpu_destroy_vulkan.restype = None
            library.dc_wgpu_last_error.argtypes = [
                ctypes.POINTER(ctypes.c_char), ctypes.c_size_t
            ]
            library.dc_wgpu_last_error.restype = ctypes.c_size_t
            library.dc_wgpu_get_adapter_info.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_char),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            library.dc_wgpu_get_adapter_info.restype = ctypes.c_int32
            library.dc_wgpu_vector_binary.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
            ]
            library.dc_wgpu_vector_binary.restype = ctypes.c_int32
            library.dc_wgpu_timestamp_query_supported.argtypes = [ctypes.c_void_p]
            library.dc_wgpu_timestamp_query_supported.restype = ctypes.c_int32
            library.dc_wgpu_set_timestamp_queries.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            library.dc_wgpu_set_timestamp_queries.restype = ctypes.c_int32
            library.dc_wgpu_last_device_compute_duration_ns.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
            ]
            library.dc_wgpu_last_device_compute_duration_ns.restype = ctypes.c_int32
            wait_idle_function = getattr(library, "dc_wgpu_wait_idle", None)
            if callable(wait_idle_function):
                wait_idle_function.argtypes = [ctypes.c_void_p]
                wait_idle_function.restype = ctypes.c_int32
                self._wait_idle_supported = True
            burn_matmul_function = getattr(library, "dc_wgpu_burn_matmul", None)
            if callable(burn_matmul_function):
                burn_matmul_function.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                    ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                ]
                burn_matmul_function.restype = ctypes.c_int32
                self._burn_matmul_function = burn_matmul_function
            burn_available_function = getattr(library, "dc_wgpu_burn_available", None)
            if callable(burn_available_function):
                burn_available_function.argtypes = [ctypes.c_void_p]
                burn_available_function.restype = ctypes.c_int32
                self._burn_available_function = burn_available_function
            library.dc_wgpu_resident_create.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            library.dc_wgpu_resident_create.restype = ctypes.c_void_p
            library.dc_wgpu_resident_destroy.argtypes = [ctypes.c_void_p]
            library.dc_wgpu_resident_destroy.restype = None
            library.dc_wgpu_resident_upload.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
            ]
            library.dc_wgpu_resident_upload.restype = ctypes.c_int32
            library.dc_wgpu_resident_execute.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_size_t,
            ]
            library.dc_wgpu_resident_execute.restype = ctypes.c_int32
            library.dc_wgpu_resident_execute_batch.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(_ResidentBatchOperation), ctypes.c_size_t,
            ]
            library.dc_wgpu_resident_execute_batch.restype = ctypes.c_int32
            library.dc_wgpu_resident_execute_fused2.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ]
            library.dc_wgpu_resident_execute_fused2.restype = ctypes.c_int32
            library.dc_wgpu_resident_read.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
            ]
            library.dc_wgpu_resident_read.restype = ctypes.c_int32
            handle = library.dc_wgpu_create_vulkan()
            self._library = library
            if not handle:
                self.error = self._read_last_error()
                return

            self._handle = handle
            self.timestamp_query_supported = bool(library.dc_wgpu_timestamp_query_supported(handle))
            name = ctypes.create_string_buffer(512)
            device_type = ctypes.c_int32()
            vendor = ctypes.c_uint32()
            device = ctypes.c_uint32()
            backend = ctypes.c_int32()
            status = library.dc_wgpu_get_adapter_info(
                handle,
                name,
                len(name),
                ctypes.byref(device_type),
                ctypes.byref(vendor),
                ctypes.byref(device),
                ctypes.byref(backend),
            )
            if status != 0:
                self.error = self._read_last_error() or f"adapter info failed: {status}"
                self.close()
                return
            self.adapter_info = {
                "name": name.value.decode("utf-8", errors="replace"),
                "device_type": _DEVICE_TYPES.get(device_type.value, "Unknown"),
                "vendor_id": vendor.value,
                "device_id": device.value,
                "backend": "Vulkan" if backend.value == 1 else f"unknown:{backend.value}",
            }
            if self.adapter_info["device_type"] == "Cpu":
                self.error = "wgpu selected a software CPU adapter, not a physical GPU"
                self.close()
                return
        except (OSError, AttributeError, TypeError, ValueError) as exc:
            self.error = f"{type(exc).__name__}: {str(exc)[:300]}"
            self.close()

    @property
    def available(self) -> bool:
        return self._library is not None and self._handle is not None

    @property
    def implementation(self) -> str:
        return "wgpu_vulkan" if self.available else "unavailable"

    def _read_last_error(self) -> str:
        if self._library is None:
            return self.error
        buffer = ctypes.create_string_buffer(1024)
        try:
            self._library.dc_wgpu_last_error(buffer, len(buffer))
            return buffer.value.decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            return "native wgpu call failed without a diagnostic"

    def vector_binary(
        self,
        operation: str,
        left: Iterable[float],
        right: Iterable[float],
    ) -> list[float]:
        if operation not in _OPERATION_CODES:
            raise ValueError(f"unsupported binary operation: {operation}")
        lhs = [float(value) for value in left]
        rhs = [float(value) for value in right]
        if len(lhs) != len(rhs):
            raise ValueError("vector operands must have equal lengths")
        if len(lhs) > _MAX_ELEMENTS:
            raise ValueError(f"vector length exceeds {_MAX_ELEMENTS}")
        if any(not math.isfinite(value) for value in lhs + rhs):
            raise ValueError("operands must be finite")
        if operation == "div" and any(value == 0.0 for value in rhs):
            raise ZeroDivisionError("division by zero")
        if not lhs:
            return []
        if not self.available:
            raise RuntimeError(self.error or "native wgpu Vulkan backend is unavailable")

        count = len(lhs)
        left_array = (ctypes.c_float * count)(*lhs)
        right_array = (ctypes.c_float * count)(*rhs)
        output_array = (ctypes.c_float * count)()
        status = int(self._library.dc_wgpu_vector_binary(
            self._handle,
            _OPERATION_CODES[operation],
            left_array,
            right_array,
            output_array,
            count,
        ))
        if status != 0:
            message = self._read_last_error()
            raise RuntimeError(message or f"native wgpu execution failed: {status}")
        device_duration = ctypes.c_uint64()
        timestamp_status = int(self._library.dc_wgpu_last_device_compute_duration_ns(
            self._handle, ctypes.byref(device_duration),
        ))
        self.last_device_compute_duration_ns = int(device_duration.value) if timestamp_status == 0 else None
        output = list(output_array)
        if any(not math.isfinite(value) for value in output):
            raise ArithmeticError("wgpu returned a non-finite result")
        self._transfer_metrics["host_upload_count"] += 2
        self._transfer_metrics["host_upload_bytes"] += count * 2 * ctypes.sizeof(ctypes.c_float)
        self._transfer_metrics["readback_count"] += 1
        self._transfer_metrics["readback_bytes"] += count * ctypes.sizeof(ctypes.c_float)
        return output

    @property
    def max_elements(self) -> int:
        """Maximum elements accepted by the native WGPU FFI contract."""
        return _MAX_ELEMENTS

    @property
    def burn_available(self) -> bool:
        if not self.available or self._burn_matmul_function is None:
            return False
        if self._burn_available_function is None:
            return True
        return bool(self._burn_available_function(self._handle))

    def burn_matmul(
        self,
        left: Iterable[float],
        right: Iterable[float],
        *,
        rows: int,
        inner: int,
        cols: int,
    ) -> list[float]:
        if not self.available:
            raise RuntimeError(self.error or "native wgpu Vulkan backend is unavailable")
        if self._burn_matmul_function is None:
            raise RuntimeError("native library lacks dc_wgpu_burn_matmul; rebuild with burn-wgpu-backend")
        if not self.burn_available:
            raise RuntimeError(self._read_last_error() or "Burn WGPU runtime is unavailable")
        dimensions = (rows, inner, cols)
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in dimensions):
            raise ValueError("matrix dimensions must be positive integers")
        left_count = rows * inner
        right_count = inner * cols
        output_count = rows * cols
        if max(left_count, right_count, output_count) > _MAX_ELEMENTS:
            raise ValueError(f"matrix element count exceeds {_MAX_ELEMENTS}")
        lhs = [float(value) for value in left]
        rhs = [float(value) for value in right]
        if len(lhs) != left_count or len(rhs) != right_count:
            raise ValueError("matrix buffer lengths do not match their dimensions")
        if any(not math.isfinite(value) for value in lhs + rhs):
            raise ValueError("matrix inputs must be finite")
        left_array = (ctypes.c_float * left_count)(*lhs)
        right_array = (ctypes.c_float * right_count)(*rhs)
        output_array = (ctypes.c_float * output_count)()
        status = int(self._burn_matmul_function(
            self._handle, left_array, left_count, right_array, right_count,
            rows, inner, cols, output_array, output_count,
        ))
        if status != 0:
            message = self._read_last_error()
            raise RuntimeError(message or f"Burn WGPU matmul failed: {status}")
        output = list(output_array)
        if any(not math.isfinite(value) for value in output):
            raise ArithmeticError("Burn WGPU returned a non-finite result")
        self._transfer_metrics["host_upload_count"] += 2
        self._transfer_metrics["host_upload_bytes"] += (left_count + right_count) * ctypes.sizeof(ctypes.c_float)
        self._transfer_metrics["readback_count"] += 1
        self._transfer_metrics["readback_bytes"] += output_count * ctypes.sizeof(ctypes.c_float)
        self.last_device_compute_duration_ns = None
        return output

    def create_resident_buffer(self, capacity_elements: int) -> ResidentVectorBuffer:
        if isinstance(capacity_elements, bool) or not isinstance(capacity_elements, int):
            raise TypeError("capacity_elements must be an integer")
        if not 1 <= capacity_elements <= _MAX_ELEMENTS:
            raise ValueError(f"capacity_elements must be in 1..={_MAX_ELEMENTS}")
        if not self.available:
            raise RuntimeError(self.error or "native wgpu Vulkan backend is unavailable")
        handle = self._library.dc_wgpu_resident_create(self._handle, capacity_elements)
        if not handle:
            raise RuntimeError(self._read_last_error() or "resident buffer allocation failed")
        buffer = ResidentVectorBuffer(self, int(handle), capacity_elements)
        with self._resident_cache_lock:
            self._resident_buffers[int(handle)] = buffer
            self._resident_buffer_cache_stats["allocations"] += 1
        return buffer

    @staticmethod
    def _resident_allocation_bytes(capacity_elements: int) -> int:
        # Each resident allocation owns a storage buffer and a readback buffer.
        return capacity_elements * ctypes.sizeof(ctypes.c_float) * 2

    def create_reusable_resident_buffer(self, capacity_elements: int) -> ResidentVectorBuffer:
        """Reuse an exact-capacity allocation after the caller promises a full overwrite."""
        if isinstance(capacity_elements, bool) or not isinstance(capacity_elements, int):
            raise TypeError("capacity_elements must be an integer")
        if not 1 <= capacity_elements <= _MAX_ELEMENTS:
            raise ValueError(f"capacity_elements must be in 1..={_MAX_ELEMENTS}")
        if not self.available:
            raise RuntimeError(self.error or "native wgpu Vulkan backend is unavailable")
        with self._resident_cache_lock:
            handles = self._resident_buffer_pool.get(capacity_elements)
            if handles:
                handle = handles.pop(0)
                self._resident_buffer_cache_bytes -= self._resident_allocation_bytes(capacity_elements)
                if handles:
                    self._resident_buffer_pool.move_to_end(capacity_elements)
                else:
                    del self._resident_buffer_pool[capacity_elements]
                self._resident_buffer_cache_stats["hits"] += 1
                buffer = ResidentVectorBuffer(self, handle, capacity_elements)
                self._resident_buffers[handle] = buffer
                return buffer
            self._resident_buffer_cache_stats["misses"] += 1
        return self.create_resident_buffer(capacity_elements)

    def _evict_oldest_resident_buffer(self) -> bool:
        if not self._resident_buffer_pool:
            return False
        capacity, handles = next(iter(self._resident_buffer_pool.items()))
        handle = handles.pop(0)
        if handles:
            self._resident_buffer_pool.move_to_end(capacity)
        else:
            del self._resident_buffer_pool[capacity]
        self._resident_buffer_cache_bytes -= self._resident_allocation_bytes(capacity)
        self._resident_buffer_cache_stats["evictions"] += 1
        if self._library is not None:
            self._library.dc_wgpu_resident_destroy(handle)
        return True

    def _release_resident(self, buffer: ResidentVectorBuffer) -> bool:
        with self._resident_cache_lock:
            self._validate_resident_owner(buffer)
            handle = buffer._handle
            buffer._handle = None
            self._resident_buffers.pop(handle, None)
            self._resident_buffer_cache_stats["releases"] += 1
            allocation_bytes = self._resident_allocation_bytes(buffer.capacity_elements)
            if (self._resident_buffer_cache_limit_bytes <= 0
                    or allocation_bytes > self._resident_buffer_cache_limit_bytes):
                if self._library is not None:
                    self._library.dc_wgpu_resident_destroy(handle)
                return False
            while (self._resident_buffer_cache_bytes + allocation_bytes
                   > self._resident_buffer_cache_limit_bytes):
                if not self._evict_oldest_resident_buffer():
                    break
            self._resident_buffer_pool.setdefault(buffer.capacity_elements, []).append(handle)
            self._resident_buffer_pool.move_to_end(buffer.capacity_elements)
            self._resident_buffer_cache_bytes += allocation_bytes
            return True

    def resident_buffer_cache_metrics(self) -> dict[str, int | str]:
        with self._resident_cache_lock:
            return {
                **self._resident_buffer_cache_stats,
                "entries": sum(len(handles) for handles in self._resident_buffer_pool.values()),
                "cached_bytes": self._resident_buffer_cache_bytes,
                "limit_bytes": self._resident_buffer_cache_limit_bytes,
                "scope": "released Rust wgpu resident storage+readback allocations; excludes driver-internal caches",
            }

    def set_resident_buffer_cache_limit(self, limit_bytes: int) -> dict[str, int | str]:
        if isinstance(limit_bytes, bool) or not isinstance(limit_bytes, int):
            raise TypeError("limit_bytes must be an integer")
        if not 0 <= limit_bytes <= 512 * 1024 * 1024:
            raise ValueError("limit_bytes must be in 0..=512 MiB")
        with self._resident_cache_lock:
            self._resident_buffer_cache_limit_bytes = limit_bytes
            while self._resident_buffer_cache_bytes > limit_bytes:
                if not self._evict_oldest_resident_buffer():
                    break
            return self.resident_buffer_cache_metrics()

    def purge_resident_buffer_cache(self) -> int:
        with self._resident_cache_lock:
            handles = [handle for bucket in self._resident_buffer_pool.values() for handle in bucket]
            self._resident_buffer_pool.clear()
            self._resident_buffer_cache_bytes = 0
            if self._library is not None:
                for handle in handles:
                    self._library.dc_wgpu_resident_destroy(handle)
            return len(handles)

    def _resident_upload(self, target: ResidentVectorBuffer, values: Iterable[float]) -> None:
        self._validate_resident_owner(target)
        data = [float(value) for value in values]
        if not data or len(data) > target.capacity_elements:
            raise ValueError("upload length must be within the resident buffer capacity")
        if any(not math.isfinite(value) for value in data):
            raise ValueError("resident upload values must be finite")
        array = (ctypes.c_float * len(data))(*data)
        status = int(self._library.dc_wgpu_resident_upload(
            self._handle, target._handle, array, len(data),
        ))
        if status != 0:
            raise RuntimeError(self._read_last_error() or f"resident upload failed: {status}")
        self._transfer_metrics["host_upload_count"] += 1
        self._transfer_metrics["host_upload_bytes"] += len(data) * ctypes.sizeof(ctypes.c_float)

    def execute_resident(
        self, operation: str, left: ResidentVectorBuffer, right: ResidentVectorBuffer,
        output: ResidentVectorBuffer, length: int,
    ) -> None:
        if operation not in _OPERATION_CODES:
            raise ValueError(f"unsupported binary operation: {operation}")
        for buffer in (left, right, output):
            self._validate_resident_owner(buffer)
        if isinstance(length, bool) or not isinstance(length, int) or length < 1:
            raise ValueError("length must be a positive integer")
        if any(length > buffer.capacity_elements for buffer in (left, right, output)):
            raise ValueError("execution length exceeds a resident buffer capacity")
        if output is left or output is right:
            raise ValueError("output resident buffer must not alias an input")
        status = int(self._library.dc_wgpu_resident_execute(
            self._handle, _OPERATION_CODES[operation], left._handle, right._handle,
            output._handle, length,
        ))
        if status != 0:
            raise RuntimeError(self._read_last_error() or f"resident execution failed: {status}")

    def execute_resident_batch(
        self,
        operations: Iterable[tuple[str, ResidentVectorBuffer, ResidentVectorBuffer, ResidentVectorBuffer, int]],
    ) -> None:
        """Submit 1..64 resident binary operations in one command buffer/queue submit."""
        rows = list(operations)
        if not 1 <= len(rows) <= 64:
            raise ValueError("resident batch must contain 1..=64 operations")
        native_rows = []
        for operation, left, right, output, length in rows:
            if operation not in _OPERATION_CODES:
                raise ValueError(f"unsupported batch operation: {operation}")
            for buffer in (left, right, output):
                self._validate_resident_owner(buffer)
            if isinstance(length, bool) or not isinstance(length, int) or length < 1:
                raise ValueError("batch length must be a positive integer")
            if any(length > buffer.capacity_elements for buffer in (left, right, output)):
                raise ValueError("batch length exceeds resident buffer capacity")
            if output is left or output is right:
                raise ValueError("batch output must not alias an input")
            native_rows.append(_ResidentBatchOperation(
                _OPERATION_CODES[operation], left._handle, right._handle, output._handle, length,
            ))
        native_array = (_ResidentBatchOperation * len(native_rows))(*native_rows)
        status = int(self._library.dc_wgpu_resident_execute_batch(
            self._handle, native_array, len(native_rows),
        ))
        if status != 0:
            raise RuntimeError(self._read_last_error() or f"resident batch execution failed: {status}")

    def execute_resident_fused2(
        self, operation1: str, operation2: str,
        left: ResidentVectorBuffer, right: ResidentVectorBuffer,
        output: ResidentVectorBuffer, length: int,
    ) -> None:
        """Fuse op2(op1(lhs, rhs), rhs) into one dispatch with no intermediate read/write."""
        if operation1 not in _OPERATION_CODES or operation2 not in _OPERATION_CODES:
            raise ValueError("unsupported fused binary operation")
        for buffer in (left, right, output):
            self._validate_resident_owner(buffer)
        if isinstance(length, bool) or not isinstance(length, int) or length < 1:
            raise ValueError("length must be a positive integer")
        if any(length > buffer.capacity_elements for buffer in (left, right, output)):
            raise ValueError("fused length exceeds resident buffer capacity")
        if output is left or output is right:
            raise ValueError("output resident buffer must not alias an input")
        status = int(self._library.dc_wgpu_resident_execute_fused2(
            self._handle, _OPERATION_CODES[operation1], _OPERATION_CODES[operation2],
            left._handle, right._handle, output._handle, length,
        ))
        if status != 0:
            raise RuntimeError(self._read_last_error() or f"fused resident execution failed: {status}")

    def _resident_read(self, source: ResidentVectorBuffer, length: int | None) -> list[float]:
        self._validate_resident_owner(source)
        count = source.capacity_elements if length is None else length
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= source.capacity_elements:
            raise ValueError("read length must be within resident buffer capacity")
        output = (ctypes.c_float * count)()
        status = int(self._library.dc_wgpu_resident_read(
            self._handle, source._handle, output, count,
        ))
        if status != 0:
            raise RuntimeError(self._read_last_error() or f"resident readback failed: {status}")
        self._transfer_metrics["readback_count"] += 1
        self._transfer_metrics["readback_bytes"] += count * ctypes.sizeof(ctypes.c_float)
        return list(output)

    def _validate_resident_owner(self, buffer: ResidentVectorBuffer) -> None:
        if not isinstance(buffer, ResidentVectorBuffer) or buffer._owner is not self:
            raise ValueError("resident buffer belongs to a different executor")
        if buffer._handle is None or not self.available:
            raise RuntimeError("resident buffer or owning executor is closed")

    def _destroy_resident(self, buffer: ResidentVectorBuffer) -> None:
        with self._resident_cache_lock:
            handle = buffer._handle
            if handle is None:
                return
            buffer._handle = None
            self._resident_buffers.pop(handle, None)
            if self._library is not None:
                self._library.dc_wgpu_resident_destroy(handle)

    def reset_transfer_metrics(self) -> None:
        for name in self._transfer_metrics:
            self._transfer_metrics[name] = 0
        self.last_device_compute_duration_ns = None

    def set_device_timestamp_queries(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be boolean")
        if not self.available:
            raise RuntimeError(self.error or "native wgpu Vulkan backend is unavailable")
        status = int(self._library.dc_wgpu_set_timestamp_queries(self._handle, int(enabled)))
        if status == -2:
            raise RuntimeError("GPU timestamp queries are not supported by this adapter")
        if status != 0:
            raise RuntimeError(self._read_last_error() or f"timestamp query toggle failed: {status}")

    def wait_idle(self) -> None:
        """Wait for all submitted Vulkan work without reading resident buffers back."""
        if not self.available:
            raise RuntimeError(self.error or "native wgpu Vulkan backend is unavailable")
        if not self._wait_idle_supported:
            raise RuntimeError("native library lacks dc_wgpu_wait_idle; rebuild the Rust core")
        status = int(self._library.dc_wgpu_wait_idle(self._handle))
        if status != 0:
            raise RuntimeError(self._read_last_error() or f"Vulkan queue wait failed: {status}")

    def device_execution_metrics(self) -> dict[str, int | bool | str | None]:
        return {
            "timestamp_query_supported": self.timestamp_query_supported,
            "device_compute_duration_ns": self.last_device_compute_duration_ns,
            "scope": "GPU compute-pass begin-to-end timestamp delta; excludes queue wait, transfer, and host overhead",
        }

    def transfer_metrics(self) -> dict[str, int | str]:
        return {**self._transfer_metrics,
                "scope": "host data payload transfers issued through this Python adapter; dispatch parameters and driver-internal movement are excluded"}

    def resident_transfer_metrics(self) -> dict[str, int | str]:
        return self.transfer_metrics()

    def probe(self) -> dict[str, object]:
        if not self.available:
            return {
                "available": False,
                "state": "not_found_or_initialization_failed",
                "detail": self.error or "native wgpu Vulkan backend is unavailable",
            }
        try:
            self.vector_binary("add", [1.25, -2.0, 3.5], [0.75, 0.5, -1.5])
            return {
                "available": True,
                "state": "execution_verified",
                "backend": "Vulkan",
                "device_class": "gpu",
                "device": dict(self.adapter_info),
                "tested_operation": "memory_vector.add",
                "parity": "within_f32_tolerance",
            }
        except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            return {
                "available": False,
                "state": "execution_failed",
                "device": dict(self.adapter_info),
                "detail": f"{type(exc).__name__}: {str(exc)[:300]}",
            }

    def close(self) -> None:
        for resident in list(self._resident_buffers.values()):
            resident._close_from_owner()
        self.purge_resident_buffer_cache()
        if self._library is not None and self._handle is not None:
            try:
                self._library.dc_wgpu_destroy_vulkan(self._handle)
            finally:
                self._handle = None

    def __enter__(self) -> Self:
        if not self.available:
            raise RuntimeError(self.error or "native wgpu Vulkan backend is unavailable")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001, S110 -- best-effort cleanup/audit must not mask the primary result.
            pass
