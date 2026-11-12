"""Platform-specific backend inventory. Presence is not the same as readiness."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .environment import EnvironmentInfo


@dataclass(frozen=True, slots=True)
class BackendCandidate:
    backend_id: str
    device_class: str
    platform_id: str
    runtime: str
    language: str
    priority: int
    operations: tuple[str, ...]
    integration_status: str
    ready: bool = False
    notes: str = ""

    def supports(self, operation: str) -> bool:
        return operation in self.operations or "*" in self.operations


def _candidate(
    backend_id: str,
    device_class: str,
    platform_id: str,
    runtime: str,
    language: str,
    priority: int,
    operations: tuple[str, ...] = ("*",),
    integration_status: str = "planned",
    ready: bool = False,
    notes: str = "",
) -> BackendCandidate:
    return BackendCandidate(
        backend_id=backend_id,
        device_class=device_class,
        platform_id=platform_id,
        runtime=runtime,
        language=language,
        priority=priority,
        operations=operations,
        integration_status=integration_status,
        ready=ready,
        notes=notes,
    )


def backend_candidates(
    environment: EnvironmentInfo,
    *,
    readiness: Mapping[str, bool] | None = None,
) -> list[BackendCandidate]:
    """Return candidates for one host family.

    readiness must only contain results from a completed adapter probe and
    task-level execution check. Library/device discovery alone is insufficient.
    """
    readiness = dict(readiness or {})
    if environment.platform_id == "android":
        rows = [
            _candidate("android.cpu.rust_neon", "cpu", "android", "rust_ndk_neon",
                       "rust", 0, ("memory_vector",), "partial", False,
                       notes="Preferred native CPU path; must pass native-op and parity probes."),
            _candidate("android.cpu.kotlin", "cpu", "android", "android_runtime",
                       "kotlin", 20, integration_status="planned",
                       notes="Android integration/CPU alternative; benchmark against Rust."),
            _candidate("android.cpu.python_reference", "cpu", "android", "python",
                       "python", 90, ("memory_vector", "reference"), "implemented", True,
                       "Trusted reference and last-resort CPU route."),
            _candidate("android.gpu.wgpu_vulkan", "gpu", "android", "wgpu_vulkan",
                       "rust", 10, ("memory_vector",), "partial", False,
                       "Native wgpu on Vulkan; not browser WebGPU."),
            _candidate("android.gpu.jetpack_webgpu_kotlin", "gpu", "android", "jetpack_webgpu",
                       "kotlin", 12, integration_status="planned",
                       notes="Official AndroidX WebGPU Kotlin bindings; alpha channel, requires Android app host."),
            _candidate("android.gpu.vulkan_ndk", "gpu", "android", "vulkan_ndk",
                       "rust_ndk", 15, integration_status="planned"),
            _candidate("android.gpu.opencl", "gpu", "android", "opencl_icd",
                       "rust_or_python_ffi", 25, ("memory_vector",), "partial", False,
                       "Current OpenCL executor only implements small vector arithmetic."),
            _candidate("android.gpu.gles31_kotlin", "gpu", "android", "opengles_31",
                       "kotlin", 30, integration_status="planned",
                       notes="Kotlin/Java SDK compute path; separate from Vulkan."),
            _candidate("android.gpu.tflite_delegate", "gpu", "android", "tflite_gpu_delegate",
                       "kotlin_jni", 40, integration_status="planned",
                       notes="Model/operator coverage and context-sharing constraints apply."),
            _candidate("android.gpu.vulkan_tiny_gru", "gpu", "android", "custom_vulkan_gru",
                       "native_ffi", 50, ("tiny_char_gru_generation",), "partial", False,
                       "Existing TinyCharGRU-only path; not a Qwen/general tensor backend."),
            _candidate("android.npu.qualcomm_qnn_htp", "npu", "android", "qnn_htp",
                       "rust_or_kotlin_jni", 5, integration_status="planned",
                       notes="Requires a compatible Qualcomm/Hexagon target and QNN runtime."),
            _candidate("android.npu.vendor_runtime", "npu", "android", "vendor_sdk",
                       "vendor_bridge", 15, integration_status="planned",
                       notes="Only register after a public/authorized SoC-specific runtime is verified."),
            _candidate("android.npu.nnapi_legacy", "npu", "android", "nnapi",
                       "kotlin_jni", 80, integration_status="legacy",
                       notes="Deprecated from Android 15; compatibility path only."),
        ]
    elif environment.platform_id in {"windows", "linux", "macos"}:
        rows = [
            _candidate("pc.cpu.rust_native", "cpu", environment.platform_id, "rust_native",
                       "rust", 0, ("memory_vector",), "planned", False,
                       "Preferred native CPU implementation with runtime ISA dispatch."),
            _candidate("pc.cpu.python_reference", "cpu", environment.platform_id, "python",
                       "python", 90, ("memory_vector", "reference"), "implemented", True,
                       "Trusted reference and last-resort CPU route."),
            _candidate("pc.gpu.cuda", "gpu", environment.platform_id, "cuda",
                       "rust_or_native_ffi", 10),
            _candidate("pc.gpu.tensorrt", "gpu", environment.platform_id, "tensorrt",
                       "native_ffi", 12),
            _candidate("pc.gpu.rocm_hip", "gpu", environment.platform_id, "rocm_hip",
                       "rust_or_native_ffi", 10),
            _candidate("pc.gpu.sycl_level_zero", "gpu", environment.platform_id, "sycl_level_zero",
                       "rust_or_native_ffi", 12),
            _candidate("pc.gpu.vulkan", "gpu", environment.platform_id, "vulkan",
                       "rust", 20),
            _candidate("pc.gpu.opencl", "gpu", environment.platform_id, "opencl",
                       "rust_or_python_ffi", 30),
            _candidate("pc.gpu.wgpu_native", "gpu", environment.platform_id, "wgpu_native",
                       "rust", 25, notes="Underlying Vulkan/Metal/D3D12/OpenGL backends are measured separately."),
            _candidate("pc.npu.openvino", "npu", environment.platform_id, "openvino_npu",
                       "rust_or_native_ffi", 15,
                       notes="Requires supported Intel NPU, driver and OpenVINO plugin."),
            _candidate("pc.npu.qualcomm_qnn", "npu", environment.platform_id, "qnn",
                       "native_ffi", 20),
        ]
        if environment.platform_id == "windows":
            rows.extend([
                _candidate("pc.gpu.directml", "gpu", "windows", "directml",
                           "rust_or_native_ffi", 18),
            ])
        if environment.platform_id == "macos":
            rows.extend([
                _candidate("pc.gpu.metal", "gpu", "macos", "metal",
                           "rust", 10),
                _candidate("pc.npu.apple_neural_engine", "npu", "macos", "coreml_ane",
                           "swift_or_objc_bridge", 15),
            ])
    else:
        rows = [
            _candidate("generic.cpu.python_reference", "cpu", "unknown", "python",
                       "python", 90, ("memory_vector", "reference"), "implemented", True),
        ]

    return [
        BackendCandidate(
            backend_id=row.backend_id,
            device_class=row.device_class,
            platform_id=row.platform_id,
            runtime=row.runtime,
            language=row.language,
            priority=row.priority,
            operations=row.operations,
            integration_status=row.integration_status,
            ready=bool(readiness.get(row.backend_id, row.ready)),
            notes=row.notes,
        )
        for row in rows
    ]
