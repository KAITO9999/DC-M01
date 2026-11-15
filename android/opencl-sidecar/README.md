# DC-M01 Local Accelerators

Android sidecar for DC-M01, exposing user-controlled OpenCL and LiteRT inference to the installed Termux application through UID-restricted Android local sockets.

## Runtime targets

- Android API 31+, `arm64-v8a`.
- LiteRT `2.3.2`.
- LiteRT GPU accelerator plugin `2.3.2`.
- LiteRT Qualcomm NPU dispatch/compiler plugin `2.3.2`.
- Qualcomm target for the current Galaxy S26+ variant: `SM8850` / Hexagon `v81`.
- CPU inference is always available.
- The APK does not contain Qualcomm's proprietary QAIRT runtime. The user imports the compatible runtime archive after reviewing and accepting Qualcomm's applicable SDK terms.

## Build

GitHub Actions workflow: `.github/workflows/opencl-sidecar-android.yml`

The workflow runs:
- Python protocol / runtime-bundle tests.
- Android unit tests.
- `lintDebug`.
- `assembleDebug`.

The APK contains the LiteRT core, GPU plugin and Qualcomm NPU plugin. It does **not** contain the five QAIRT runtime libraries; those remain user-supplied and are not committed to Git. The same CI artifact also contains `litert-smoke-add.tflite`, a synthetic one-input float32 ADD model (`output = input + input`) for checking explicit NPU/GPU/CPU execution without using trained weights.

## Qualcomm NPU runtime import

The Qualcomm plugin and the Qualcomm runtime are separate components:

1. The APK bundles Google's LiteRT Qualcomm dispatch/compiler plugin.
2. The user obtains [QAIRT `2.50.0.260828`](https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.50.0.260828/v2.50.0.260828.zip) from Qualcomm's software distribution portal and accepts the applicable terms themselves.
3. The full SDK ZIP can be reduced to the five required SM8850 / Hexagon-v81 files with the Termux helper.
4. The app imports the resulting small ZIP through its document picker.

From the DC-M01 repository root in Termux:

```bash
python scripts/prepare_qualcomm_npu_runtime.py \
  --qairt-archive "$HOME/storage/downloads/v2.50.0.260828.zip" \
  --output "$HOME/storage/downloads/dcm01-qairt-v81-runtime.zip" \
  --accept-qualcomm-license
```

The example writes the minimal ZIP to shared Downloads so the Android document picker can select it. Run `termux-setup-storage` and grant storage permission first if `~/storage/downloads` is not available. The `--accept-qualcomm-license` flag is an explicit user confirmation; it does not accept terms or download the SDK.

The minimal on-device bundle contains:
- `libQnnHtp.so`
- `libQnnSystem.so`
- `libQnnHtpV81Stub.so`
- `libQnnHtpPrepare.so` (JIT)
- `libQnnHtpV81Skel.so` (Hexagon v81 DSP)

The helper:
- Reads only the five required ZIP entries; it does not unpack the whole SDK.
- Validates AArch64 ELF64 and Hexagon DSP ELF32 headers, little-endian encoding, and the expected machine IDs. This is structural validation, not a Qualcomm cryptographic signature check; use only the original SDK archive downloaded from Qualcomm.
- Pins QAIRT `2.50.0.260828` for LiteRT `2.3.2`.
- Writes a minimal archive containing only the required runtime libraries.
- Never downloads the SDK, accepts terms, or writes proprietary binaries into the repository.

Open **DC-M01 Local Accelerators**, choose **Import Qualcomm QAIRT v81 runtime ZIP**, and select `dcm01-qairt-v81-runtime.zip`. The importer accepts only this five-entry minimal bundle (not the full SDK ZIP) and validates the archive again, extracts the five libraries into this app's private storage, and writes a SHA-256 manifest. It does not upload or share the archive.

The sidecar then copies the APK-bundled Qualcomm dispatch/compiler plugin into the same private runtime directory, configures `ADSP_LIBRARY_PATH`, and creates the LiteRT environment with explicit `DispatchLibraryDir` and `CompilerPluginLibraryDir` paths. The QNN host libraries and Hexagon skeleton are therefore resolved from one controlled directory. If replacing an already imported runtime, force-stop the app before importing the replacement so no old native runtime remains loaded in the process.

## Termux diagnostics

Start the foreground service from the app, then run from the repository root:

```bash
python scripts/accelerator_probe.py
```

The probe reports:
- Android SoC / hardware / ABI.
- Qualcomm NPU device support and plugin readiness.
- QAIRT runtime-file readiness and missing libraries.
- LiteRT's NPU accelerator listing.
- GPU plugin packaging and CPU availability.
- Last inference result, initialization time and inference time.
- Android Thermal API status and 30-second thermal headroom.

A packaged GPU plugin is a runtime candidate, not proof that every model is supported by the device GPU. The first explicit GPU inference is the runtime check.

## NPU / GPU / CPU inference

The Python client accepts a TFLite model (maximum 8 MiB) and one flattened float32 input tensor (maximum 1,048,576 elements). The model must have exactly one float32 input; the sidecar returns the first output tensor.

For the first physical smoke test, download `litert-smoke-add.tflite` from the GitHub Actions artifact alongside the APK. It has one `[1, 2]` float32 input/output and computes `output = input + input`. After importing QAIRT and starting the sidecar service, run:

```bash
python scripts/accelerator_probe.py
python scripts/accelerator_benchmark.py \
  --model "$HOME/storage/downloads/litert-smoke-add.tflite" \
  --input-elements 2 --iterations 30 --warmup 5
```

The benchmark requests each backend explicitly and compares outputs; it does not fall back from NPU/GPU to CPU. This verifies the transport and one-op accelerator path, not DC-M01 model quality or sustained performance. Use `--profile-npu` for an additional Qualcomm OPTRACE run.

```python
from src.foundations.compute.litert_npu_sidecar import LiteRTNpuSidecarClient

client = LiteRTNpuSidecarClient(timeout=120)
print(client.probe())

# Backend selection is explicit. A failed NPU request is not retried on GPU/CPU.
npu_output = client.infer("model.tflite", input_values, accelerator="NPU")
gpu_output = client.infer("model.tflite", input_values, accelerator="GPU")
cpu_output = client.infer("model.tflite", input_values, accelerator="CPU")

# Qualcomm OPTRACE profiling (adds overhead):
profiled_npu_output = client.infer(
    "model.tflite",
    input_values,
    accelerator="NPU",
    profile=True,
)
```

The device gate uses `Build.SOC_MODEL` (`SM8850` → Hexagon v81), not `BuiltinNpuAcceleratorProvider.isDeviceSupported()` as a hard requirement: that generic provider heuristic checks the OEM manufacturer and can reject a Samsung handset carrying a Qualcomm SoC. Its result is retained as diagnostic metadata. The NPU request passes only `Accelerator.NPU` to `CompiledModel.Options`; CPU and GPU are not included in that compiled-model accelerator set. If the model cannot compile or execute on NPU, the request fails instead of silently falling back. GPU requests likewise pass only `Accelerator.GPU`; CPU and NPU are not included in that compiled-model accelerator set. CPU is a separate explicit operation.

After a successful NPU-only run, the probe reports `npu_execution_confirmed` and `hardware_execution_fully_confirmed`. This confirms the LiteRT NPU-only execution path returned successfully; OPTRACE is available for deeper Qualcomm-side profiling. It does not certify that an arbitrary model is accurate or performant.

## Backend comparison

```bash
python scripts/accelerator_benchmark.py --model /path/to/model.tflite --input-elements 150528 --iterations 10 --warmup 3
```

The benchmark creates deterministic synthetic input values. Set `--input-elements` to the exact flattened input tensor size and adjust `--input-min` / `--input-max` for the model's expected normalization. It reports median / p95 wall latency, LiteRT's last inference duration, and numerical differences against CPU output.

For NPU profiling:

```bash
python scripts/accelerator_benchmark.py --model /path/to/model.tflite --input-elements 150528 --iterations 10 --warmup 3 --profile-npu
```

Profiling adds overhead; use the non-profiled run for ordinary latency comparisons.

## Protocol and safety

- Local abstract Unix sockets only; no TCP listener.
- Both endpoints verify the peer UID against the installed Termux package UID.
- Operations are allowlisted: probe, NPU inference, GPU inference, CPU inference, NPU OPTRACE inference, and thermal snapshot.
- Model and tensor sizes are bounded; non-finite float inputs / outputs are rejected.
- The caller cannot supply arbitrary file paths, shell commands, native libraries, or OpenCL source through the IPC protocol.
- QAIRT import is a separate user-initiated document-picker action; only the five expected library entries are extracted.
- Model sessions are cached per backend and model hash (maximum three sessions) and closed when the service stops.

## Thermal telemetry

Thermal telemetry comes from Android `PowerManager`:
- Current thermal status.
- 30-second thermal headroom when supported.
- Ten-second sample cache.

It is a system thermal signal, not a direct exterior-surface thermometer. It does not independently guarantee a 42°C device-shell limit.

## Verification boundary

CI build and Android unit tests prove that the APK compiles and the policy / archive code passes tests. They do not prove the NPU or GPU executes on a physical handset.

Physical validation requires:
1. Install the newly built APK.
2. Import the matching QAIRT v81 runtime.
3. Start the foreground service.
4. Run the accelerator probe.
5. Run a compatible TFLite model on NPU, GPU and CPU.
6. Compare outputs and timings; use NPU OPTRACE for Qualcomm-side profiling.

A DC-M01 PyTorch training checkpoint is not automatically a LiteRT model. The current `TinyCharGRU` exposes `forward_step` and has a separate NumPy export path, so a fixed-shape TFLite step exporter is plausible for attention-disabled, non-MoE checkpoints. That exporter is not part of this change and has not been validated against Qualcomm HTP; model export / quantization and operator compatibility remain a separate phase.

## Compatibility references

- [LiteRT v2.3.2 vendor configuration](https://github.com/google-ai-edge/LiteRT/blob/v2.3.2/litert/vendors/CMakeLists.txt) pins the QAIRT headers/runtime version to `2.50.0.260828`.
- [LiteRT v2.3.2 Kotlin Model API](https://github.com/google-ai-edge/LiteRT/blob/v2.3.2/litert/kotlin/src/main/kotlin/com/google/ai/edge/litert/Model.kt) defines the `CompiledModel.Options` accelerator set and Qualcomm profiling options.
- [LiteRT v2.3.2 Environment API](https://github.com/google-ai-edge/LiteRT/blob/v2.3.2/litert/kotlin/src/main/kotlin/com/google/ai/edge/litert/Environment.kt) defines the dispatch/compiler-plugin library directory options.
- [LiteRT Qualcomm runtime placement guide](https://github.com/google-ai-edge/LiteRT/blob/ee2d1defa34d0b689ab37f47aee1d099bf30e1ad/litert/cc_sdk/skills/litert-cc-sdk-prebuilt-onboarding/SKILL.md) documents the single shared runtime directory and QNN host / DSP skeleton lookup order.
- [LiteRT Qualcomm QAIRT SDK guide](https://github.com/google-ai-edge/LiteRT/blob/ee2d1defa34d0b689ab37f47aee1d099bf30e1ad/litert/vendors/qualcomm/doc/QAIRT_SDK.md) identifies SM8850 as Hexagon v81 and lists the five required Android HTP runtime libraries.
