"""Task-level probes for installed CPU/GPU/NPU routes.

Detection is deliberately conservative: a library or device appearing in an
enumeration is never enough to mark a backend ready.
"""
from __future__ import annotations

import ctypes.util
import os
import shutil
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.foundations.compute.executor import CPUExecutor, OpenCLExecutor
from src.rust_cpu_executor import RustCPUExecutor
from src.rust_wgpu_executor import RustWgpuExecutor

from .catalog import backend_candidates
from .environment import EnvironmentInfo, detect_environment


def _probe_rust_cpu(factory: Callable[[], Any]) -> tuple[bool, dict[str, Any]]:
    try:
        executor = factory()
        output = executor.vector_binary("add", [1.25, -2.0], [3.5, 0.5])
        expected = CPUExecutor().vector_binary("add", [1.25, -2.0], [3.5, 0.5])
        ready = output == expected and executor.implementation == "rust_native"
        return ready, {
            "state": "execution_verified" if ready else "reference_fallback_only",
            "implementation": executor.implementation,
            "device_class": "cpu",
            "tested_operation": "memory_vector.add",
            "parity": output == expected,
            "detail": "Rust FFI loaded and vector output matched the Python reference"
            if ready else "Rust native vector symbol or compatible library not available",
        }
    except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
        return False, {
            "state": "probe_failed",
            "device_class": "cpu",
            "detail": f"{type(exc).__name__}: {str(exc)[:240]}",
        }


def _probe_opencl_gpu(factory: Callable[..., Any]) -> tuple[bool, dict[str, Any]]:
    executor = None
    try:
        executor = factory(device_preference="GPU")
        discovery = executor.probe()
        devices = discovery.get("devices", [])
        gpu_devices = [row for row in devices if row.get("type") == "GPU"]
        if not discovery.get("available") or not gpu_devices:
            return False, {
                "state": "not_found" if not discovery.get("available") else "no_gpu_device",
                "device_class": "gpu",
                "discovery": discovery,
                "detail": "OpenCL did not enumerate an actual GPU device",
            }
        actual = executor.vector_binary("add", [1.25, -2.0], [3.5, 0.5])
        expected = CPUExecutor().vector_binary("add", [1.25, -2.0], [3.5, 0.5])
        parity = len(actual) == len(expected) and all(
            abs(a - b) <= 1e-6 for a, b in zip(actual, expected)
        )
        return parity, {
            "state": "execution_verified" if parity else "parity_mismatch",
            "device_class": "gpu",
            "devices": gpu_devices,
            "tested_operation": "memory_vector.add",
            "parity": parity,
            "detail": "OpenCL GPU kernel ran and matched CPU"
            if parity else "OpenCL GPU output differed from CPU",
        }
    except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
        return False, {
            "state": "execution_failed",
            "device_class": "gpu",
            "detail": f"{type(exc).__name__}: {str(exc)[:240]}",
        }
    finally:
        if executor is not None:
            try:
                executor.close()
            except Exception:  # noqa: BLE001, S110 -- best-effort cleanup/audit must not mask the primary result.
                pass


def _probe_qnn_components() -> dict[str, Any]:
    """Inspect SDK/runtime presence without mistaking vendor stubs for an executor."""
    library_names = ("libQnnSystem.so", "libQnnHtp.so", "libQnnHtpPrepare.so", "libQnnCpu.so")
    discovered = {
        name: ctypes.util.find_library(name.removeprefix("lib").removesuffix(".so"))
        for name in library_names
    }
    discovered = {name: path for name, path in discovered.items() if path}

    sdk_root_value = os.environ.get("QNN_SDK_ROOT")
    sdk_root = Path(sdk_root_value).expanduser() if sdk_root_value else None
    sdk_libraries: list[str] = []
    sdk_binary: str | None = None
    sdk_root_valid = bool(sdk_root and sdk_root.is_dir())
    if sdk_root_valid and sdk_root is not None:
        for relative in (
            "lib/aarch64-android",
            "lib/arm64-v8a",
            "lib/x86_64-linux-clang",
            "lib",
        ):
            directory = sdk_root / relative
            if directory.is_dir():
                for filename in library_names:
                    candidate = directory / filename
                    if candidate.is_file():
                        sdk_libraries.append(str(candidate))
        for relative in (
            "bin/aarch64-android/qnn-net-run",
            "bin/x86_64-linux-clang/qnn-net-run",
            "bin/qnn-net-run",
        ):
            candidate = sdk_root / relative
            if candidate.is_file() and candidate.stat().st_mode & 0o111:
                sdk_binary = str(candidate)
                break

    executable = shutil.which("qnn-net-run") or sdk_binary
    stub_paths = [
        Path("/vendor/lib64/libSnpeHtpV81Stub.so"),
        Path("/vendor/lib/libSnpeHtpV81Stub.so"),
        Path("/vendor/lib64/libQnnHtpV81Stub.so"),
    ]
    stubs = [str(path) for path in stub_paths if path.is_file()]

    runtime_paths = list(discovered.values()) + sdk_libraries
    runtime_names = {Path(path).name for path in runtime_paths}
    runtime_available = {
        "libQnnSystem.so", "libQnnHtp.so"
    }.issubset(runtime_names)
    sdk_components_found = bool(sdk_libraries or executable)
    if runtime_available:
        state = "qnn_runtime_detected_execution_unverified"
        detail = (
            "QNN runtime libraries exist, but model conversion/compile, HTP context creation, "
            "execution and parity have not been implemented in this project"
        )
    elif sdk_root_valid or sdk_components_found:
        state = "qnn_sdk_partial_execution_unverified"
        detail = (
            "Some QNN SDK components were found, but the required runtime library set and "
            "task-level HTP execution/parity are not verified"
        )
    elif stubs:
        state = "vendor_stub_only"
        detail = (
            "Only a vendor HTP stub library is visible; this is not proof that an application "
            "can load and execute a QNN HTP graph"
        )
    else:
        state = "not_found"
        detail = "No QNN SDK/runtime components or known vendor HTP stub were visible"

    return {
        "state": state,
        "sdk_root": str(sdk_root) if sdk_root_valid else None,
        "sdk_libraries": sdk_libraries,
        "libraries": discovered,
        "qnn_net_run": executable,
        "vendor_stubs": stubs,
        "executor_ready": False,
        "detail": detail,
    }


def probe_backend_stack(
    environment: EnvironmentInfo | None = None,
    *,
    rust_executor_factory: Callable[[], Any] = RustCPUExecutor,
    opencl_factory: Callable[..., Any] = OpenCLExecutor,
    vulkan_probe: Callable[[], tuple[bool, str]] | None = None,
    wgpu_executor_factory: Callable[[], Any] = RustWgpuExecutor,
) -> dict[str, Any]:
    """Probe available execution paths and return readiness suitable for the catalog.

    This performs small correctness probes. It does not run full model benchmarks
    or mark a vendor NPU ready based only on shared-library discovery.
    """
    environment = environment or detect_environment()
    readiness: dict[str, bool] = {}
    reports: dict[str, Any] = {}

    rust_id = (
        "android.cpu.rust_neon" if environment.platform_id == "android"
        else "pc.cpu.rust_native"
    )
    rust_ready, reports[rust_id] = _probe_rust_cpu(rust_executor_factory)
    readiness[rust_id] = rust_ready

    python_id = (
        "android.cpu.python_reference" if environment.platform_id == "android"
        else "pc.cpu.python_reference" if environment.platform_id in {"windows", "linux", "macos"}
        else "generic.cpu.python_reference"
    )
    readiness[python_id] = True
    reports[python_id] = {
        "state": "execution_verified",
        "device_class": "cpu",
        "tested_operation": "memory_vector.add",
        "detail": "Trusted Python CPU reference",
    }

    if environment.platform_id == "android":
        opencl_id = "android.gpu.opencl"
        opencl_ready, reports[opencl_id] = _probe_opencl_gpu(opencl_factory)
        readiness[opencl_id] = opencl_ready

        if vulkan_probe is None:
            try:
                from src.vulkan_gru_backend import probe_inference
                vulkan_probe = probe_inference
            except Exception:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                vulkan_probe = None
        if vulkan_probe is not None:
            try:
                ready, detail = vulkan_probe()
            except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                ready, detail = False, f"{type(exc).__name__}: {str(exc)[:240]}"
        else:
            ready, detail = False, "TinyCharGRU Vulkan probe is unavailable"
        readiness["android.gpu.vulkan_tiny_gru"] = bool(ready)
        reports["android.gpu.vulkan_tiny_gru"] = {
            "state": "execution_verified" if ready else "not_ready",
            "device_class": "gpu",
            "scope": "tiny_char_gru_generation_only",
            "detail": str(detail),
        }
        reports["android.npu.qualcomm_qnn_htp"] = _probe_qnn_components()
        reports["android.npu.vendor_runtime"] = {
            "state": "not_probed",
            "executor_ready": False,
            "detail": "No authorized SoC-specific vendor adapter is integrated",
        }
        try:
            wgpu_executor = wgpu_executor_factory()
            try:
                wgpu_report = wgpu_executor.probe()
                wgpu_ready = bool(wgpu_report.get("available")) and (
                    wgpu_report.get("device", {}).get("device_type") != "Cpu"
                )
                readiness["android.gpu.wgpu_vulkan"] = wgpu_ready
                reports["android.gpu.wgpu_vulkan"] = {
                    **wgpu_report,
                    "state": wgpu_report.get("state", "not_ready"),
                    "scope": "f32_memory_vector_compute_only",
                }
            finally:
                close = getattr(wgpu_executor, "close", None)
                if callable(close):
                    close()
        except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            readiness["android.gpu.wgpu_vulkan"] = False
            reports["android.gpu.wgpu_vulkan"] = {
                "state": "probe_failed",
                "detail": f"{type(exc).__name__}: {str(exc)[:240]}",
            }
        reports["android.gpu.jetpack_webgpu_kotlin"] = {
            "state": "not_integrated",
            "detail": "Official AndroidX WebGPU Kotlin bindings are documented, but this project has no Android application/Gradle host to execute them",
            "artifact": "androidx.webgpu:webgpu:1.0.0-alpha06",
        }
        reports["android.gpu.gles31_kotlin"] = {
            "state": "not_integrated",
            "detail": "Kotlin GLES 3.1 adapter requires an Android application host",
        }

    elif environment.platform_id in {"windows", "linux", "macos"}:
        reports["pc.gpu"] = {
            "state": "not_probed",
            "detail": "PC vendor GPU adapters have not yet been integrated/probed here",
        }
        reports["pc.npu.openvino"] = {
            "state": "not_probed",
            "detail": "OpenVINO NPU model compile and execution adapter is not integrated",
        }
        reports["pc.npu.qualcomm_qnn"] = _probe_qnn_components()

    candidates = backend_candidates(environment, readiness=readiness)
    return {
        "environment": asdict(environment),
        "candidates": [asdict(candidate) for candidate in candidates],
        "readiness": readiness,
        "reports": reports,
        "qualification_note": (
            "ready means this specific adapter passed its small task-level execution/parity "
            "probe; it does not mean full Qwen3.5 support"
        ),
    }
