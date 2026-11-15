# DC-M01 Local Accelerator Sidecar

The Android APK is a restricted, user-started compute companion for Termux. It exposes two abstract Unix-domain sockets; it opens no TCP listener and accepts connections only from the installed `com.termux` application UID.

## Endpoints

### OpenCL GPU

- Socket: `@dcm01-opencl-sidecar-v1`
- Native implementation: `app/src/main/cpp/opencl_sidecar.cpp`
- Operations: hardware probe, bounded vector-add, bounded matrix multiplication
- Uses the vendor `libOpenCL.so` from the Android app process
- No CPU fallback: startup fails for this endpoint if an OpenCL GPU device is not exposed

Termux client:

```python
from src.foundations.compute.opencl_sidecar import OpenCLSidecarClient

gpu = OpenCLSidecarClient()
print(gpu.probe())
print(gpu.vector_add([1.0, 2.0], [3.0, 4.0]))
print(gpu.matmul([[1.0, 2.0]], [[3.0], [4.0]]))
```

### LiteRT NPU

- Socket: `@dcm01-litert-npu-v1`
- Kotlin implementation: `LiteRTNpuSidecar.kt`
- Runtime: standalone LiteRT 2.3.2 `CompiledModel`
- Requests `Accelerator.NPU` only; it does not silently fall back to CPU or GPU
- Supports one float32 input tensor and the first float32 output tensor per request
- Model bytes are transferred over the local socket, capped at 8 MiB; input/output tensors are capped at 1,048,576 float32 values
- Model bytes are hashed and written only to the APK's private cache directory; caller-supplied file paths and arbitrary file operations are not accepted

Termux client:

```python
from src.foundations.compute.litert_npu_sidecar import LiteRTNpuSidecarClient

npu = LiteRTNpuSidecarClient()
print(npu.probe())
# The input length and dtype must match the TFLite model's first input tensor.
output = npu.infer("model.tflite", [0.0, 0.5, 1.0, 0.25])
```

The NPU endpoint reports whether LiteRT exposes an NPU accelerator. A successful model compile/run is evidence that the NPU-only execution path was accepted, but the current API does not prove that every model operator ran on the NPU; therefore the probe does not claim fully confirmed hardware execution.

**Vendor runtime caveat:** the device model exposed in this environment is SCG38, which Samsung's device certification identifies as Galaxy S26+ with Qualcomm Snapdragon 8 Elite Gen 5 (SM8850). LiteRT documents SM8850 support and provides Qualcomm runtime feature modules including qualcomm_runtime_v81; the exact module-to-SoC compatibility must be checked against the released runtime package before bundling. The APK currently includes the standalone LiteRT runtime and NPU provider, but does not yet bundle the LiteRT Qualcomm dispatch/compiler libraries or Qualcomm QAIRT runtime libraries. The endpoint reports npu_device_supported and npu_library_ready separately, and reports NPU unavailable until those libraries are packaged. The official LiteRT JIT runtime bundle and Qualcomm QAIRT SDK are required; Qualcomm's SDK terms and redistribution constraints must be checked before putting those binaries into the APK/CI artifact. The current GitHub Actions workflow builds the base debug APK with assembleDebug; it does not yet include the qualcomm_runtime_v81 dynamic feature. Once the licensed runtime module is available, the CI path must build an AAB and use bundletool to produce a universal APK containing that feature for direct sideloading.

### Android thermal telemetry

The NPU socket also exposes the Android `PowerManager` Thermal API:

```python
thermal = npu.thermal_snapshot()
print(thermal)
```

It returns Android thermal status and a 30-second thermal-headroom forecast. The APK caches this sample for at least 10 seconds to respect platform API sampling limitations. The headroom is an OS-level thermal-envelope estimate, not a CPU/GPU junction temperature or a measured exterior-surface temperature.

## Security boundary

- Both endpoints use abstract local Unix-domain sockets; no TCP listener is opened.
- Both verify peer UID against the installed Termux package UID using peer credentials.
- OpenCL accepts only compiled-in probe, vector-add and matrix-multiply operations.
- LiteRT accepts only a bounded TFLite model blob and one bounded float32 tensor.
- No arbitrary OpenCL source, shell command, network fetch, caller-selected filesystem path or general file API is exposed.
- GPU/NPU operations fail explicitly when their requested hardware backend is unavailable; no silent CPU substitution is reported.

## Build

The project targets arm64-v8a, Android API 31+, compile SDK 36, NDK 27.2 and CMake 3.22.1. The repository workflow `.github/workflows/opencl-sidecar-android.yml` builds a debug APK on GitHub Actions and uploads it as an artifact.

The Termux environment does not have the complete local Gradle/NDK Android build toolchain configured. Perform Python/protocol/static checks locally first, then use the repository GitHub Actions workflow for the APK build. A successful CI build does not prove that the OpenCL GPU or NPU is exposed on the handset; install and probe each backend separately.
