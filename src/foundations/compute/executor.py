"""Backend-neutral arithmetic executors for memory-resident reasoning programs.

OpenCL is optional and discovered at runtime through the system ICD loader.
No Python binding, SDK download, model download, or driver installation is needed.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import math
import os
from array import array
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_BINARY_OPS = {"add": 0, "sub": 1, "mul": 2, "div": 3, "min": 4, "max": 5}
_OPENCL_KERNEL = r"""
__kernel void dc_m01_binary(
    __global const float *left,
    __global const float *right,
    __global float *output,
    const uint operation)
{
    const size_t i = get_global_id(0);
    const float a = left[i];
    const float b = right[i];
    if (operation == 0) output[i] = a + b;
    else if (operation == 1) output[i] = a - b;
    else if (operation == 2) output[i] = a * b;
    else if (operation == 3) output[i] = a / b;
    else if (operation == 4) output[i] = fmin(a, b);
    else if (operation == 5) output[i] = fmax(a, b);
    else output[i] = NAN;
}
"""


class CPUExecutor:
    """Trusted reference executor; deliberately small and deterministic."""

    name = "CPU"

    @staticmethod
    def binary_op(operation: str, left: float, right: float) -> float:
        if operation not in _BINARY_OPS:
            raise ValueError(f"unsupported binary operation: {operation}")
        a, b = float(left), float(right)
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("operands must be finite")
        if operation == "add":
            value = a + b
        elif operation == "sub":
            value = a - b
        elif operation == "mul":
            value = a * b
        elif operation == "div":
            if b == 0:
                raise ZeroDivisionError("division by zero")
            value = a / b
        elif operation == "min":
            value = min(a, b)
        else:
            value = max(a, b)
        if not math.isfinite(value):
            raise ArithmeticError("operation produced a non-finite result")
        return float(value)

    def vector_binary(self, operation: str, left: Iterable[float],
                      right: Iterable[float]) -> list[float]:
        lhs, rhs = list(left), list(right)
        if len(lhs) != len(rhs):
            raise ValueError("vector operands must have equal lengths")
        return [self.binary_op(operation, a, b) for a, b in zip(lhs, rhs)]


class OpenCLUnavailable(RuntimeError):
    """OpenCL loader or a usable OpenCL device is not available."""


class OpenCLExecutor:
    """Small OpenCL 1.2 executor using ctypes and the installed ICD loader."""

    name = "OPENCL"

    CL_SUCCESS = 0
    CL_DEVICE_TYPE_CPU = 1 << 1
    CL_DEVICE_TYPE_GPU = 1 << 2
    CL_DEVICE_TYPE_ACCELERATOR = 1 << 3
    CL_DEVICE_TYPE_ALL = 0xFFFFFFFF
    CL_DEVICE_NAME = 0x102B
    CL_DEVICE_VENDOR = 0x102C
    CL_DEVICE_VERSION = 0x102F
    CL_MEM_READ_WRITE = 1
    CL_MEM_WRITE_ONLY = 2
    CL_MEM_READ_ONLY = 4
    CL_MEM_COPY_HOST_PTR = 32
    CL_TRUE = 1

    def __init__(self, library_path: str | None = None,
                 device_preference: str = "AUTO") -> None:
        self.library_path = library_path
        self.device_preference = str(device_preference).upper()
        if self.device_preference not in {"AUTO", "GPU", "CPU", "ACCELERATOR"}:
            raise ValueError("device_preference must be AUTO, GPU, CPU, or ACCELERATOR")
        self._lib = None
        self._device = None
        self._context = None
        self._queue = None
        self._program = None
        self._kernel = None
        self._device_details: dict[str, str] = {}
        self._transfer_metrics = {"host_upload_count": 0, "host_upload_bytes": 0,
                                 "readback_count": 0, "readback_bytes": 0}

    def _load_library(self):
        if self._lib is not None:
            return self._lib
        candidates = []
        if self.library_path:
            candidates.append(self.library_path)
        env_path = os.environ.get("DC_M01_OPENCL_LIBRARY")
        if env_path:
            candidates.append(env_path)
        discovered = ctypes.util.find_library("OpenCL")
        if discovered:
            candidates.append(discovered)
        prefix = os.environ.get("PREFIX")
        if prefix:
            candidates.append(str(Path(prefix) / "lib" / "libOpenCL.so"))
        errors = []
        for candidate in dict.fromkeys(candidates):
            try:
                lib = ctypes.CDLL(candidate)
                self._bind(lib)
                self._lib = lib
                self.library_path = candidate
                return lib
            except (OSError, AttributeError) as exc:
                errors.append(f"{candidate}:{type(exc).__name__}")
        raise OpenCLUnavailable("opencl_loader_not_found" +
                                (":" + ",".join(errors) if errors else ""))

    @staticmethod
    def _bind(lib) -> None:
        vp = ctypes.c_void_p
        ui = ctypes.c_uint
        sz = ctypes.c_size_t
        lib.clGetPlatformIDs.argtypes = [ui, ctypes.POINTER(vp), ctypes.POINTER(ui)]
        lib.clGetPlatformIDs.restype = ctypes.c_int
        lib.clGetDeviceIDs.argtypes = [vp, ctypes.c_ulong, ui, ctypes.POINTER(vp), ctypes.POINTER(ui)]
        lib.clGetDeviceIDs.restype = ctypes.c_int
        lib.clGetDeviceInfo.argtypes = [vp, ui, sz, vp, ctypes.POINTER(sz)]
        lib.clGetDeviceInfo.restype = ctypes.c_int
        lib.clCreateContext.argtypes = [vp, ui, ctypes.POINTER(vp), vp, vp, ctypes.POINTER(ctypes.c_int)]
        lib.clCreateContext.restype = vp
        lib.clCreateCommandQueue.argtypes = [vp, vp, ctypes.c_ulong, ctypes.POINTER(ctypes.c_int)]
        lib.clCreateCommandQueue.restype = vp
        lib.clCreateProgramWithSource.argtypes = [vp, ui, ctypes.POINTER(ctypes.c_char_p),
                                                   ctypes.POINTER(sz), ctypes.POINTER(ctypes.c_int)]
        lib.clCreateProgramWithSource.restype = vp
        lib.clBuildProgram.argtypes = [vp, ui, ctypes.POINTER(vp), ctypes.c_char_p, vp, vp]
        lib.clBuildProgram.restype = ctypes.c_int
        lib.clGetProgramBuildInfo.argtypes = [vp, vp, ui, sz, vp, ctypes.POINTER(sz)]
        lib.clGetProgramBuildInfo.restype = ctypes.c_int
        lib.clCreateKernel.argtypes = [vp, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
        lib.clCreateKernel.restype = vp
        lib.clCreateBuffer.argtypes = [vp, ctypes.c_ulong, sz, vp, ctypes.POINTER(ctypes.c_int)]
        lib.clCreateBuffer.restype = vp
        lib.clSetKernelArg.argtypes = [vp, ui, sz, vp]
        lib.clSetKernelArg.restype = ctypes.c_int
        lib.clEnqueueNDRangeKernel.argtypes = [vp, vp, ui, vp, ctypes.POINTER(sz),
                                                ctypes.POINTER(sz), ui, vp, vp]
        lib.clEnqueueNDRangeKernel.restype = ctypes.c_int
        lib.clEnqueueReadBuffer.argtypes = [vp, vp, ui, sz, sz, vp, ui, vp, vp]
        lib.clEnqueueReadBuffer.restype = ctypes.c_int
        for name in ("clReleaseMemObject", "clReleaseKernel", "clReleaseProgram",
                     "clReleaseCommandQueue", "clReleaseContext"):
            getattr(lib, name).argtypes = [vp]
            getattr(lib, name).restype = ctypes.c_int

    @staticmethod
    def _check(code: int, action: str) -> None:
        if code != 0:
            raise OpenCLUnavailable(f"{action}_failed:cl_error_{code}")

    def _device_info(self, device, field: int) -> str:
        size = ctypes.c_size_t()
        self._check(self._lib.clGetDeviceInfo(device, field, 0, None,
                                               ctypes.byref(size)), "device_info_size")
        buffer = ctypes.create_string_buffer(size.value)
        self._check(self._lib.clGetDeviceInfo(device, field, size.value, buffer, None),
                    "device_info")
        return buffer.value.decode("utf-8", "replace").strip()

    def _enumerate(self) -> tuple[list[tuple[Any, int]], int]:
        lib = self._load_library()
        count = ctypes.c_uint()
        code = lib.clGetPlatformIDs(0, None, ctypes.byref(count))
        if code == -1001 or count.value == 0:
            return [], 0
        self._check(code, "platform_enumeration")
        platforms = (ctypes.c_void_p * count.value)()
        self._check(lib.clGetPlatformIDs(count.value, platforms, None), "platform_enumeration")
        found = []
        for platform in platforms:
            for device_type in (self.CL_DEVICE_TYPE_GPU, self.CL_DEVICE_TYPE_ACCELERATOR,
                                self.CL_DEVICE_TYPE_CPU):
                device_count = ctypes.c_uint()
                result = lib.clGetDeviceIDs(platform, device_type, 0, None,
                                            ctypes.byref(device_count))
                if result != self.CL_SUCCESS or not device_count.value:
                    continue
                devices = (ctypes.c_void_p * device_count.value)()
                self._check(lib.clGetDeviceIDs(platform, device_type, device_count.value,
                                                devices, None), "device_enumeration")
                found.extend((device, device_type) for device in devices)
        return found, count.value

    def probe(self) -> dict[str, Any]:
        try:
            devices, platform_count = self._enumerate()
            if not devices:
                return {"available": False, "platform_count": platform_count,
                        "device_count": 0, "reason": "no_platform" if not platform_count
                        else "no_usable_device", "library": self.library_path}
            return {"available": True, "platform_count": platform_count,
                    "device_count": len(devices), "reason": "device_ready",
                    "devices": [{"name": self._device_info(d, self.CL_DEVICE_NAME),
                                 "vendor": self._device_info(d, self.CL_DEVICE_VENDOR),
                                 "version": self._device_info(d, self.CL_DEVICE_VERSION),
                                 "type": self._type_name(t)} for d, t in devices],
                    "library": self.library_path}
        except OpenCLUnavailable as exc:
            reason = str(exc)
            return {"available": False, "platform_count": 0, "device_count": 0,
                    "reason": reason, "library": self.library_path}

    @staticmethod
    def _type_name(device_type: int) -> str:
        return {2: "CPU", 4: "GPU", 8: "ACCELERATOR"}.get(device_type, "UNKNOWN")

    def _choose_device(self, devices):
        preferred = {"GPU": [4, 8, 2], "CPU": [2, 4, 8],
                     "ACCELERATOR": [8, 4, 2], "AUTO": [4, 2, 8]}[self.device_preference]
        for device_type in preferred:
            for device, actual_type in devices:
                if actual_type == device_type:
                    return device, actual_type
        raise OpenCLUnavailable("no_usable_device")

    def _ensure_ready(self) -> None:
        if self._kernel:
            return
        devices, _ = self._enumerate()
        self._device, device_type = self._choose_device(devices)
        self._device_details = {
            "name": self._device_info(self._device, self.CL_DEVICE_NAME),
            "vendor": self._device_info(self._device, self.CL_DEVICE_VENDOR),
            "version": self._device_info(self._device, self.CL_DEVICE_VERSION),
            "type": self._type_name(device_type),
        }
        err = ctypes.c_int()
        device_array = (ctypes.c_void_p * 1)(self._device)
        self._context = self._lib.clCreateContext(None, 1, device_array, None, None,
                                                  ctypes.byref(err))
        self._check(err.value, "create_context")
        self._queue = self._lib.clCreateCommandQueue(self._context, self._device, 0,
                                                     ctypes.byref(err))
        self._check(err.value, "create_queue")
        source = _OPENCL_KERNEL.encode("utf-8")
        sources = (ctypes.c_char_p * 1)(source)
        lengths = (ctypes.c_size_t * 1)(len(source))
        self._program = self._lib.clCreateProgramWithSource(self._context, 1, sources,
                                                            lengths, ctypes.byref(err))
        self._check(err.value, "create_program")
        build_result = self._lib.clBuildProgram(self._program, 1, device_array,
                                                None, None, None)
        if build_result != self.CL_SUCCESS:
            size = ctypes.c_size_t()
            self._lib.clGetProgramBuildInfo(self._program, self._device, 0x1183, 0,
                                            None, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value or 1)
            self._lib.clGetProgramBuildInfo(self._program, self._device, 0x1183,
                                            len(log), log, None)
            raise OpenCLUnavailable("kernel_build_failed:" + log.value.decode("utf-8", "replace")[:1200])
        self._kernel = self._lib.clCreateKernel(self._program, b"dc_m01_binary",
                                                ctypes.byref(err))
        self._check(err.value, "create_kernel")

    def vector_binary(self, operation: str, left: Iterable[float],
                      right: Iterable[float]) -> list[float]:
        if operation not in _BINARY_OPS:
            raise ValueError(f"unsupported binary operation: {operation}")
        lhs, rhs = list(left), list(right)
        if len(lhs) != len(rhs):
            raise ValueError("vector operands must have equal lengths")
        if not lhs:
            return []
        if operation == "div" and any(float(value) == 0.0 for value in rhs):
            raise ZeroDivisionError("division by zero")
        if any(not math.isfinite(float(v)) for v in lhs + rhs):
            raise ValueError("operands must be finite")
        self._ensure_ready()
        left_buffer, right_buffer = array("f", map(float, lhs)), array("f", map(float, rhs))
        output_buffer = array("f", [0.0]) * len(lhs)
        err = ctypes.c_int()
        size = len(lhs) * left_buffer.itemsize
        cl_mem = ctypes.c_void_p
        left_mem = right_mem = output_mem = None
        try:
            left_mem = self._lib.clCreateBuffer(self._context, self.CL_MEM_READ_ONLY | self.CL_MEM_COPY_HOST_PTR,
                                                size, ctypes.c_void_p(left_buffer.buffer_info()[0]), ctypes.byref(err))
            self._check(err.value, "create_left_buffer")
            if not left_mem:
                raise OpenCLUnavailable("create_left_buffer_returned_null")
            right_mem = self._lib.clCreateBuffer(self._context, self.CL_MEM_READ_ONLY | self.CL_MEM_COPY_HOST_PTR,
                                                 size, ctypes.c_void_p(right_buffer.buffer_info()[0]), ctypes.byref(err))
            self._check(err.value, "create_right_buffer")
            if not right_mem:
                raise OpenCLUnavailable("create_right_buffer_returned_null")
            output_mem = self._lib.clCreateBuffer(self._context, self.CL_MEM_WRITE_ONLY,
                                                  size, None, ctypes.byref(err))
            self._check(err.value, "create_output_buffer")
            if not output_mem:
                raise OpenCLUnavailable("create_output_buffer_returned_null")
            for index, mem in enumerate((left_mem, right_mem, output_mem)):
                self._check(self._lib.clSetKernelArg(self._kernel, index, ctypes.sizeof(cl_mem),
                                                     ctypes.byref(mem)), "set_buffer_arg")
            op_code = ctypes.c_uint(_BINARY_OPS[operation])
            self._check(self._lib.clSetKernelArg(self._kernel, 3, ctypes.sizeof(op_code),
                                                 ctypes.byref(op_code)), "set_operation_arg")
            global_size = ctypes.c_size_t(len(lhs))
            self._check(self._lib.clEnqueueNDRangeKernel(self._queue, self._kernel, 1, None,
                                                         ctypes.byref(global_size), None, 0, None, None),
                        "enqueue_kernel")
            self._check(self._lib.clEnqueueReadBuffer(self._queue, output_mem, self.CL_TRUE,
                                                      0, size,
                                                      ctypes.c_void_p(output_buffer.buffer_info()[0]),
                                                      0, None, None), "read_output")
            result = list(map(float, output_buffer))
            if any(not math.isfinite(value) for value in result):
                raise ArithmeticError("OpenCL produced a non-finite result")
            self._transfer_metrics["host_upload_count"] += 2
            self._transfer_metrics["host_upload_bytes"] += size * 2
            self._transfer_metrics["readback_count"] += 1
            self._transfer_metrics["readback_bytes"] += size
            return result
        finally:
            for mem in (left_mem, right_mem, output_mem):
                if mem:
                    self._lib.clReleaseMemObject(mem)

    def reset_transfer_metrics(self) -> None:
        for name in self._transfer_metrics:
            self._transfer_metrics[name] = 0

    def transfer_metrics(self) -> dict[str, int | str]:
        return {**self._transfer_metrics,
                "scope": "host payload copied through OpenCL Python adapter; driver-internal movement excluded"}

    def binary_op(self, operation: str, left: float, right: float) -> float:
        return self.vector_binary(operation, [left], [right])[0]

    def describe(self) -> dict[str, Any]:
        report = self.probe()
        if self._device_details:
            report["selected_device"] = dict(self._device_details)
        return report

    def close(self) -> None:
        if not self._lib:
            return
        for name, value in (("clReleaseKernel", self._kernel),
                            ("clReleaseProgram", self._program),
                            ("clReleaseCommandQueue", self._queue),
                            ("clReleaseContext", self._context)):
            if value:
                getattr(self._lib, name)(value)
        self._kernel = self._program = self._queue = self._context = self._device = None


class VerifiedFallbackExecutor:
    """Use a verified accelerator, periodically audit it, and fail closed to CPU."""

    def __init__(self, primary: Any, reference: Any | None = None, *, audit_interval: int = 64):
        if isinstance(audit_interval, bool) or not isinstance(audit_interval, int) or audit_interval < 1:
            raise ValueError("audit_interval must be an integer >= 1")
        self.primary = primary
        self.reference = reference or CPUExecutor()
        self.audit_interval = audit_interval
        self.fallback_reason: str | None = None
        self._qualified_workloads: set[tuple[str, int]] = set()
        self._call_counts: dict[tuple[str, int], int] = {}

    @property
    def name(self) -> str:
        if self.fallback_reason:
            return "CPU_FALLBACK"
        return str(getattr(self.primary, "name", "ACCELERATOR"))

    @staticmethod
    def _equivalent(left: list[float], right: list[float]) -> bool:
        return len(left) == len(right) and all(
            math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-6)
            for a, b in zip(left, right)
        )

    def vector_binary(self, operation: str, left: Iterable[float],
                      right: Iterable[float]) -> list[float]:
        lhs, rhs = list(left), list(right)
        if len(lhs) != len(rhs):
            raise ValueError("vector operands must have equal lengths")
        if self.fallback_reason:
            return self.reference.vector_binary(operation, lhs, rhs)

        workload_key = (operation, len(lhs))
        call_number = self._call_counts.get(workload_key, 0) + 1
        self._call_counts[workload_key] = call_number
        should_audit = (
            workload_key not in self._qualified_workloads
            or call_number % self.audit_interval == 0
        )
        try:
            result = self.primary.vector_binary(operation, lhs, rhs)
            if should_audit:
                expected = self.reference.vector_binary(operation, lhs, rhs)
                if not self._equivalent(result, expected):
                    raise ArithmeticError("accelerator output differs from CPU reference")
                self._qualified_workloads.add(workload_key)
            return result
        except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            self.fallback_reason = f"{type(exc).__name__}:{exc}"
            close = getattr(self.primary, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001, S110 -- best-effort cleanup/audit must not mask the primary result.
                    pass
            return self.reference.vector_binary(operation, lhs, rhs)

    def binary_op(self, operation: str, left: float, right: float) -> float:
        return self.vector_binary(operation, [left], [right])[0]

    def close(self) -> None:
        close = getattr(self.primary, "close", None)
        if callable(close):
            close()




# Native CPU/GPU adapters are intentionally separate from the Python reference.
from src.rust_cpu_executor import RustCPUExecutor
from src.rust_wgpu_executor import RustWgpuExecutor


def _verified_opencl_gpu(opencl_factory):
    try:
        try:
            candidate = opencl_factory(device_preference="GPU")
        except TypeError:
            candidate = opencl_factory()
        report = candidate.probe()
        devices = report.get("devices", [])
        gpu_devices = [item for item in devices if item.get("type") == "GPU"]
        if not report.get("available") or not gpu_devices:
            close = getattr(candidate, "close", None)
            if callable(close):
                close()
            return None, {
                "state": "not_ready",
                "reason": report.get("reason", "no_opencl_gpu_device"),
                "probe": report,
            }
        test_left = [1.25, -2.0, 3.5]
        test_right = [0.75, 0.5, -1.5]
        actual = candidate.vector_binary("add", test_left, test_right)
        expected = CPUExecutor().vector_binary("add", test_left, test_right)
        parity = len(actual) == len(expected) and all(
            math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-6)
            for a, b in zip(actual, expected)
        )
        if not parity:
            close = getattr(candidate, "close", None)
            if callable(close):
                close()
            return None, {"state": "parity_mismatch", "probe": report}
        return candidate, {
            "state": "execution_verified",
            "device_class": "gpu",
            "devices": gpu_devices,
        }
    except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
        return None, {
            "state": "probe_failed",
            "reason": f"{type(exc).__name__}:{str(exc)[:240]}",
        }


def create_memory_executor(
    preference: str = "AUTO",
    *,
    opencl_factory=OpenCLExecutor,
    wgpu_factory=RustWgpuExecutor,
) -> tuple[Any, dict[str, Any]]:
    """Select a memory-vector adapter without assuming one backend is always fastest.

    AUTO remains on the trusted CPU reference until a workload-specific qualified
    measurement profile is connected to the runtime. Hardware routes can be
    selected explicitly and must pass a real operation plus CPU parity check.
    """
    selected = str(preference).upper()
    allowed = {"AUTO", "CPU", "RUST", "OPENCL", "WGPU"}
    if selected not in allowed:
        raise ValueError(f"memory executor preference must be one of {sorted(allowed)}")

    if selected in {"AUTO", "CPU"}:
        return CPUExecutor(), {
            "configured": selected,
            "backend": "CPU",
            "implementation": "python_reference",
            "fallback": selected == "AUTO",
            "reason": (
                "no_workload_specific_qualified_profile_conservative_reference"
                if selected == "AUTO" else "explicit_cpu_reference"
            ),
        }

    if selected == "RUST":
        executor = RustCPUExecutor()
        return executor, {
            "configured": selected,
            "backend": "RUST_CPU" if executor.implementation == "rust_native" else "CPU",
            "implementation": executor.implementation,
            "fallback": executor.implementation != "rust_native",
            "reason": (
                "native_rust_cpu_vector_ready"
                if executor.implementation == "rust_native"
                else "rust_library_unavailable_python_reference"
            ),
        }

    if selected == "OPENCL":
        candidate, probe = _verified_opencl_gpu(opencl_factory)
        if candidate is not None:
            return VerifiedFallbackExecutor(candidate, reference=CPUExecutor()), {
                "configured": selected,
                "backend": "OPENCL_GPU",
                "fallback": False,
                "reason": "opencl_gpu_execution_and_parity_verified",
                "probe": probe,
            }
        return CPUExecutor(), {
            "configured": selected,
            "backend": "CPU",
            "implementation": "python_reference",
            "fallback": True,
            "reason": "opencl_gpu_unavailable_or_unverified",
            "opencl": probe,
        }

    candidate = wgpu_factory()
    probe = candidate.probe()
    device_type = candidate.adapter_info.get("device_type")
    if (probe.get("available")
            and device_type in {"IntegratedGpu", "DiscreteGpu", "VirtualGpu"}):
        return VerifiedFallbackExecutor(candidate, reference=CPUExecutor()), {
            "configured": selected,
            "backend": "WGPU_VULKAN_GPU",
            "fallback": False,
            "reason": "wgpu_vulkan_execution_and_parity_verified",
            "probe": probe,
            "adapter": dict(candidate.adapter_info),
        }
    error = probe.get("detail", getattr(candidate, "error", "wgpu_not_ready"))
    close = getattr(candidate, "close", None)
    if callable(close):
        close()
    return CPUExecutor(), {
        "configured": selected,
        "backend": "CPU",
        "implementation": "python_reference",
        "fallback": True,
        "reason": "wgpu_gpu_unavailable_or_unverified",
        "wgpu": {"probe": probe, "detail": error},
    }
