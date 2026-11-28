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

The legacy `LiteRTNpuSidecarClient.infer()` convenience method accepts one TFLite model (maximum 8 MiB) and one flattened float32 input tensor (maximum 1,048,576 elements). It returns the first output tensor. Existing callers remain supported.

### Named multi-tensor graph API

For model graphs with recurrent state, latent blocks, multiple inputs, or multiple outputs, use `infer_tensors()`. This is the generic LiteRT graph contract used by the DC-M NPU adapter.

- Up to 64 named inputs and 64 named outputs.
- Up to 1,048,576 elements across all input tensors and, separately, all output tensors.
- Rank up to eight dimensions; all dimensions must be concrete and positive.
- Exact tensor names, dtype and shape are validated against the compiled model before execution.
- Supported LiteRT tensor types: `float32`, `int32`, `int8`, `bool`, and `int64`.
- The request carries tensor values and names only. It cannot submit arbitrary operators, kernels, libraries, file paths, shell commands, or code.
- Input and output buffers are retained in the sidecar's bounded model-session cache and reused for matching model/graph signatures.

Example:

```python
from src.foundations.compute.litert_npu_sidecar import (
    LiteRTTensorGraphExecutor,
    TensorInput,
)

executor = LiteRTTensorGraphExecutor("NPU")
print(executor.probe())

outputs = executor.execute(
    "ncm-block.tflite",
    [
        TensorInput("latent", "float32", (1, 128), latent_values),
        TensorInput("recurrent_state", "float32", (1, 256), previous_state),
        TensorInput("token_ids", "int32", (1, 16), token_ids),
    ],
    ["latent_next", "recurrent_state_next", "token_logits"],
    signature="decode_step",
)
```

For a concrete workload, `build_tensor_graph_executor_map()` probes the running sidecar and creates only the explicit CPU/GPU/NPU callables it reports ready. It shares one client across the candidates so their model-SHA upload cache is shared:

```python
from src.foundations.compute.litert_npu_sidecar import (
    build_tensor_graph_executor_map,
    tensor_outputs_equivalent,
)

executors = build_tensor_graph_executor_map(
    "ncm-block.tflite",
    input_tensors,
    ["latent_next", "recurrent_state_next"],
    accelerator_candidates=("CPU", "NPU"),
    signature="decode_step",
)
```

Use `tensor_outputs_equivalent(actual, expected, atol=..., rtol=...)` for a named output comparison: integer/boolean outputs are exact, while float32 uses explicit absolute/relative tolerance. The scheduler still requires its configured number of successful parity-verified measurements before it selects an accelerator; mere NPU enumeration does not produce a speed reward.

To seed the existing ledger for a newly exported graph, run paired CPU-reference and accelerator samples through `WorkloadAwareScheduler.execute_and_observe()`. Keep the inputs, signature, model hash and workload descriptor fixed across each pair:

```python
for _ in range(3):
    cpu = scheduler.execute_and_observe(
        workload,
        "CPU",
        executors["CPU"],
        output_equivalent=lambda _output: True,
    )
    npu = scheduler.execute_and_observe(
        workload,
        "NPU",
        executors["NPU"],
        output_equivalent=lambda output: tensor_outputs_equivalent(
            output, cpu["output"], atol=1e-5, rtol=1e-4,
        ),
    )
```

Only the paired NPU measurements whose outputs match the CPU run are eligible for the existing scheduler's three-sample qualification. Failed executions and mismatches remain in the ledger as failures; they do not receive speed reward. After qualification, `ComputePlacementPlanner.dispatch_workload()` can use the same executor map and existing commit/rollback hooks.


The same adapter can provide a zero-argument callable for DC-M's existing `WorkloadAwareScheduler` / `ComputePlacementPlanner.dispatch_workload()` path:

```python
run_npu_graph = executor.as_callable(
    "ncm-block.tflite",
    input_tensors,
    ["latent_next", "recurrent_state_next"],
)
# Supply {"NPU": run_npu_graph, ...} to the existing workload dispatcher.
```

The NPU adapter is registered under the separate `compiled_tensor_graph` task family. It does **not** make NPU available for the legacy TinyCharGRU/Qwen `model_inference` route. DC-M's model/export pipeline must produce a compatible TFLite graph first. This API is suitable for NCM/H-Net graph exports that fit the supported LiteRT operators, tensor types, static shape contracts and Qualcomm compiler support; it does not execute PyTorch checkpoints, GGUF models, arbitrary custom operators, or a raw model architecture directly. Dynamic dimensions must be represented by separate fixed-shape graph variants; dynamic resizing is not implemented. Use `signature` to address separate prefill/decode or fixed-shape graph signatures within one model; include model/checkpoint fingerprint plus signature in the workload's `subgraph_id` so measurements are not mixed across graph variants.

### Physical accelerator smoke test

For the first physical smoke test, download `litert-smoke-add.tflite` from the GitHub Actions artifact alongside the APK. It has one `[1, 2]` float32 input/output and computes `output = input + input`. After importing QAIRT and starting the sidecar service, run:

```bash
python scripts/accelerator_probe.py
python scripts/accelerator_benchmark.py \\
  --model "$HOME/storage/downloads/litert-smoke-add.tflite" \\
  --input-elements 2 --iterations 30 --warmup 5
```

The benchmark requests each backend explicitly and compares outputs; a failed request is not retried on another backend. This verifies the transport and one-op accelerator path, not DC-M01 model quality or sustained performance. Use `--profile-npu` for a Qualcomm OPTRACE run.


### Model upload cache

The first successful tensor-graph request uploads the TFLite model bytes and identifies the model by SHA-256. Later requests from the same Termux client send the 32-byte digest plus the selected signature and tensor values, not the model file again.

- The APK stores models only in its private `cacheDir/dcm01-models` directory, under a filename derived from the verified SHA-256. Callers cannot submit cache paths.
- Model bytes are checked against the supplied digest before the cache file is committed. A referenced cache entry is checked again after APK process restart.
- At most three cached model files are retained; active compiled sessions are not evicted from their backing file cache.
- If the APK restarts, Android clears its cache, or an entry is evicted, the sidecar returns a dedicated cache-miss status. The client retries that request once with the full model bytes.
- Older APK builds that do not recognize the cached-reference opcodes return the normal unknown-operation status; the client then keeps using the original inline request path for that client instance.

This optimization removes repeated model-file IPC for recurrent/decode calls. Tensor values still traverse the local socket on every inference; this is not zero-copy shared memory or an NPU-resident recurrent-state handle.

### Accelerator request versus actual placement

The Qualcomm device gate uses `Build.SOC_MODEL` (`SM8850` → Hexagon v81), not `BuiltinNpuAcceleratorProvider.isDeviceSupported()` as a hard requirement: that generic provider heuristic checks the OEM manufacturer and can reject a Samsung handset carrying a Qualcomm SoC.

**Important LiteRT 2.3.2 behavior:** when the only requested accelerator is `Accelerator.NPU`, LiteRT internally adds `Accelerator.CPU` to support partially compiled models. The caller's explicit NPU request therefore does not guarantee that every graph operator executes on HTP. Unsupported subgraphs may be handled by CPU. The sidecar does not automatically retry a failed NPU request as a separate GPU or CPU request, but partial CPU compilation inside LiteRT is permitted by the pinned API.

The compiled model's named input/output `TensorBuffer` objects are retained in the APK's bounded session cache, but input values and output values still cross the local socket on each call. There is not yet an opaque NPU-resident state-handle API or a direct `ResidentMemoryStore` / `PlacementLedger` mirror implementation for these graph buffers. The adapter therefore measures workload end-to-end behavior only; it does not claim directional CPU↔HTP transfer latency or physical DMA byte counts.
 
The probe distinguishes:
- `npu_available`: QNN runtime is ready and LiteRT enumerates an NPU accelerator.
- `npu_request_succeeded`: the last explicitly requested NPU graph completed.
- `npu_execution_confirmed`: remains false unless per-operator hardware placement is independently proven.
- `hardware_execution_fully_confirmed`: remains false until a hardware-placement evidence path is integrated.

OPTRACE can collect deeper Qualcomm-side diagnostics, but this APK version does not yet parse per-operator OPTRACE records into a verified placement map. A successful `CompiledModel.run()` alone is not proof that the entire graph ran on NPU or that the model is accurate or fast.

GPU and CPU requests remain explicit. A packaged GPU plugin is not physical-device enumeration; a completed compiled-model call is recorded separately from NPU placement. CPU is a separate explicit request.

```python
from src.foundations.compute.litert_npu_sidecar import LiteRTNpuSidecarClient

client = LiteRTNpuSidecarClient(timeout=120)
print(client.probe())

npu_output = client.infer("model.tflite", input_values, accelerator="NPU")
gpu_output = client.infer("model.tflite", input_values, accelerator="GPU")
cpu_output = client.infer("model.tflite", input_values, accelerator="CPU")

profiled_npu_output = client.infer(
    "model.tflite", input_values, accelerator="NPU", profile=True,
)
```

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
