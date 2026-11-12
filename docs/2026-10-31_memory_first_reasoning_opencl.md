# DC-M01 memory-first reasoning and OpenCL executor (2026-10-31)

## Implemented

- Added `src/memory_reasoning.py` (`MemoryReasoningCore`). Each DC_MEMORY turn builds a typed `MemoryComputeSpace` graph containing immutable prompt/context facts, importance and overlap values, weighted intermediate values, score cells, selected-context relations, an assembled-prompt cell, and an answer cell.
- Integrated the core into `MemoryRegionReasoner`. Existing history retrieval and tokenizer/OOV checks remain upstream; context score arithmetic now executes as three vector operations in the memory program (`importance * 0.55`, `overlap * 0.45`, sum). A memory-interpreter `topk` instruction applies the threshold and chooses the best contexts; selected facts are then retrieved through graph links. A bounded concat operation assembles selected context and prompt inside the memory graph before language-model inference. The current weights and host-side token-overlap calculation remain deterministic policy, not learned weights.
- Answer output is committed to the graph and read back before the turn is accepted.
- Added `calculate`, `calculate_batch`, `topk`, and `concat` to the bounded, atomic `MemoryComputeSpace` interpreter. The memory graph owns state; executors only receive numeric operands and return values.
- Added `src/compute_executor.py`: CPU reference executor; OpenCL 1.2 ctypes backend with an in-memory OpenCL C vector kernel; runtime device enumeration; CPU fallback when no OpenCL platform/device exists; and per-operation CPU parity checking with persistent fallback after an OpenCL error or mismatch.
- Added `memory_executor` runtime setting (`AUTO`, `CPU`, `OPENCL`) and CLI settings item 7. This setting is independent of the neural model inference backend (CPU/Vulkan/NPU).
- Added `OpenCL_Compute` capability reporting. Generic OpenCL availability does not establish NPU support; `OpenCL_NPU` remains separately gated.

## Runtime boundaries

- TinyCharGRU still generates language tokens. It does not yet generate memory programs or independently choose operations. The active planner is a trusted runtime policy.
- CPU/OpenCL currently execute memory arithmetic primitives. Vulkan remains the separate TinyCharGRU GRU executor. NPU execution is not integrated.
- Memory graph cells and `MemoryWorkspace` are software-managed logical memory, not physical compute-in-memory hardware, OS RAM page migration, or shared physical memory between devices.
- The OpenCL backend is implemented without PyOpenCL or SDK downloads. Actual OpenCL execution requires a visible platform and device at runtime.

## Device check on the current Termux environment

- OpenCL ICD loader and `clinfo` are already installed.
- `clinfo` reports zero platforms. The Adreno vendor OpenCL library exists under Android's vendor/system library locations but is not loadable from the Termux process namespace.
- Therefore CPU memory execution and fallback are testable here; OpenCL loader discovery and no-platform handling are testable; Adreno kernel compilation/execution and GPU-vs-CPU parity are not testable in this environment without changing the Android driver/library access path.
- No package, SDK, model, or driver download was performed.

## Verification

- Unit tests cover CPU arithmetic, vector dispatch, OpenCL no-platform handling, persistent fallback after an injected OpenCL error, memory-program permissions, atomic rollback, context scoring, graph relation retrieval, answer commit, runtime integration, and CLI settings.
- `python -m compileall -q src tests` passed; `node --check cli/dc-m.js` passed; the full suite passed **290 tests with 1 skipped**.
- Direct checkpoint-backed runtime smoke returned `7`; graph phases were `ingest → score → retrieve → compose → commit`, the selected context relation was committed, and the answer cell readback matched the emitted answer.
- The smoke selected CPU because the OpenCL probe returned `no_platform` (`platform_count=0`). This verifies the fallback path, not OpenCL kernel execution.
- Do not interpret these tests as proof of autonomous model-generated reasoning or hardware OpenCL execution.
