# DC-M01 GPU feasibility audit — 2026-10-29

## Executive result

**GPU access from this Termux environment is feasible through Vulkan at a basic compute level, but the current DC-M01 TinyCharGRU cannot be moved to the existing PyTorch Vulkan backend as-is.** OpenCL currently reports zero platforms. Termux:API is not a GPU-compute API; it exposes Android device services such as battery, sensors, location, and clipboard.

Do not replace the CPU baseline yet. Keep CPU inference as the known-good path and treat Vulkan, OpenCL, MNN, and ExecuTorch as separate backend experiments.

## Environment observations

Collected from the connected Termux shell on 2026-10-29:

- Android kernel: Linux `6.12.69-android16`, `aarch64`.
- GPU sysfs reports: `Adreno840`.
- `/system/lib64/libvulkan.so` exists.
- `/vendor/lib64/libOpenCL.so` and `/system/vendor/lib64/libOpenCL.so` exist.
- `/dev/kgsl-3d0` exists and is visible to the Termux process.
- Installed packages include `vulkan-loader`, `vulkan-loader-android`, `vulkan-tools`, `clinfo`, `mesa`, `python-torch 2.14.1-3`, and `termux-api 0.60.0`.
- Termux:API command `termux-battery-status` successfully returned battery data.
- Android `getprop` calls were blocked with `Operation not permitted`; device identification here relies on Vulkan enumeration and GPU sysfs, not `getprop`.

## Tests and outcomes

| Test | Result | Meaning |
|---|---|---|
| `vulkaninfo --summary` | PASS | Enumerated integrated GPU `Adreno (TM) 840`, Qualcomm proprietary Vulkan driver, API 1.4.295 |
| `torch.is_vulkan_available()` | PASS | Current PyTorch build reports Vulkan available |
| Vulkan tensor addition | PASS | `torch.ones((4,4)).to('vulkan') + ...` returned a CPU tensor containing 2s |
| `torch.nn.Linear(...)` on Vulkan | FAIL | RuntimeError: Vulkan Linear not available / unsupported parameters |
| Integer tensor transfer to Vulkan | FAIL | RuntimeError: Not a supported Vulkan ScalarType |
| `nn.Embedding` using Vulkan integer input | FAIL | Same unsupported scalar-type issue |
| `nn.GRU` on Vulkan | FAIL | PyTorch dispatcher internal assertion for `aten::gru.input` |
| `clinfo -l` | NO PLATFORM | OpenCL ICD loader reports 0 platforms, despite the Android vendor library file existing |
| Termux:API battery command | PASS | Confirms the Android service bridge works, not GPU compute |

The tensor-add test is evidence that the Vulkan backend can execute at least a supported operation. It is **not** a benchmark and does not establish that the current GRU model is GPU-compatible or faster than CPU.

## Implications for DC-M01

The current model in `src/model.py` uses:

- `nn.Embedding`
- `nn.GRU`
- `nn.Linear`
- integer token IDs, `argmax`, and autoregressive token-by-token generation

The observed failures hit core model operations and integer token handling. Simply adding `.to('vulkan')` to the existing model is not a valid implementation path.

## Web research

1. **Termux:API** — F-Droid describes it as an add-on exposing Android functionality to shell scripts (SMS, GPS, sensors, clipboard, text-to-speech, etc.). It does not provide a general GPU compute interface.
   - https://f-droid.org/en/packages/com.termux.api/

2. **PyTorch Vulkan backend** — Official PyTorch documentation explicitly says this backend is no longer maintained and points users to ExecuTorch's Vulkan Delegate. The older backend requires Vulkan-enabled build support, and not all operators are available.
   - https://docs.pytorch.org/tutorials/unstable/vulkan_workflow.html

3. **ExecuTorch on Android** — Official documentation provides Android app integration through an AAR and describes native C++ integration. This is a plausible maintained inference-runtime route, but it is an Android app/native-runtime integration rather than a drop-in Python backend for the current Termux PyTorch model.
   - https://github.com/pytorch/executorch/blob/main/docs/source/using-executorch-android.md

4. **llama.cpp OpenCL backend** — The upstream backend documents Android support on Snapdragon 8 Gen 3 / Snapdragon 8 Elite-class devices, but the current local OpenCL probe found zero platforms. A supported hardware family does not prove this specific Termux OpenCL loader/driver combination is usable.
   - https://android.googlesource.com/platform/external/ggml-org/llama.cpp/+/refs/tags/studio-2026.1.1/docs/backend/OPENCL.md

5. **Community Termux Vulkan report** — A 2026 report on a different Snapdragon phone found that a Vulkan-enabled llama.cpp build could not enumerate a usable GPU, despite Vulkan libraries being present; the author then explored MNN. This is a useful cautionary example, not evidence about this S26+ specifically.
   - https://note.com/hellohazime/n/nec2bf64ce8e5

## Recommended next steps

1. Preserve the existing CPU baseline and checkpoint.
2. Build a small standalone Vulkan compute benchmark and verify GPU work through measured output, not library presence alone.
3. Evaluate an inference runtime whose supported operators match the model:
   - **MNN**: investigate GPU backend support and whether its runtime can be used from Termux/native code.
   - **ExecuTorch Vulkan Delegate**: potentially viable, but likely requires exporting/reworking the model and building/integrating the Android/native runtime.
   - **Custom Vulkan compute**: possible for a deliberately simplified model, but would mean implementing or rewriting the required operations.
4. Only after a backend completes a real model inference should we compare latency, throughput, memory, temperature, and output equivalence against CPU.

## Conclusion

**Status: GPU access is partly proven; DC-M01 GPU inference is not yet proven.** Vulkan device discovery and a Vulkan tensor operation succeed. The existing PyTorch GRU path fails on unsupported operations. OpenCL is currently unavailable to the tested runtime. Termux:API is useful for telemetry (for example, battery and sensor state), but it is not the GPU compute layer.