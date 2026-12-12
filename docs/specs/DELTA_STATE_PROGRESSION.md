# Delta-State Progression: research index and implementation contract

Status (2026-11-08): evidence ledger, SelfImprovementManager evidence hook, first-pass compute penalty model, and condition-aware delta identity safeguards implemented; Qwen3.5 text inference is connected through llama.cpp with a DC-M01-owned episodic-memory adapter. Direct Qwen layer execution and learned state-transition policy are not yet implemented.

## Goal and semantic distinction

The intended model treats a reasoning step as a transition between explicit memory states. CPU, Vulkan, and OpenCL are execution resources for operations on those states. The optimizer should assign zero *penalty* to a logical state transition and penalize compute based on measured latency, throughput, contention/load, and energy when available. This is an optimization objective—not a claim that physical memory reads/writes have zero latency or bandwidth cost.

Two kinds of state must remain distinct:

1. **Inference state**: Qwen3.5 Gated DeltaNet recurrent matrices, short-convolution history, full-attention KV state, and the model's intermediate/working state. These evolve during generation.
2. **Learned parameter delta**: a sparse or structured patch to model weights or a learned transition policy. It must be validated against a fixed base fingerprint and evaluator set before promotion.

The system must not mistake an inference-state update for learning, or a successful response for proof that a weight patch is generally correct.

## Evidence and promotion contract

Each observation records:
- delta identity and exact base/target fingerprints;
- a condition fingerprint, covering relevant task/input family, execution backend, state schema, precision, and evaluator revision;
- success/failure plus measured metrics;
- a stable evidence ID for idempotency.

A candidate is eligible for a compression/quantization *trial* only when it clears configured minimum successful observations, distinct successful conditions, and failure-rate limits. The current conservative defaults are 3 successes, 2 distinct conditions, and at most 20% failures. Eligibility is not promotion. Compression or quantization must be tested as a separate candidate, compared against an uncompressed reference, and rolled back on regression. Raw evidence remains append-only.

The implementation in `src/delta_progression.py` is an append-only JSONL ledger and a deterministic gate. A `delta_id` is bound to exactly one base/target fingerprint pair; conflicting writes and conflicting persisted records are rejected. `SelfImprovementManager` derives stable delta identity from the base/target fingerprints. Its new `condition_metadata` accepts task/input family, backend, state schema, precision, and evaluator revision and hashes the canonical metadata. When those dimensions are omitted, the generated condition is explicitly marked `incomplete:` and cannot count toward cross-condition trial eligibility. A caller-supplied `condition_fingerprint` remains a caller assertion and must encode the required dimensions. This safeguards evidence identity; it does not modify model weights, compress a delta, quantize a checkpoint, or autonomously create evaluator evidence.

## Qwen3.5 integration boundary (2026-11-08)

- `src/ai/external/model_profile.py` verifies the immutable IQ4_XS inference GGUF and separately verifies the BF16 safetensors source master SHA-256. The BF16 master is preserved as the precision parent; current llama.cpp execution still consumes IQ4_XS. The profile rejects model-metadata routes into episodic history, latent-MoE routing, adaptive transforms, or weight mutation.
- `src/ai/model_contract.py` exposes the shared DC-M host route separately from model-owned state, training, and backend capabilities. TinyCharGRU and Qwen now report their integration contract through provider status. Shared host capabilities are not training/state/backend parity; Qwen remains external CPU + opaque llama.cpp state, with Qwen-native fine-tuning and DC-M-native representation conversion unconnected.
- The verified BF16 source master is propagated into the DC-M immutable model identity as source provenance only (`direct_execution=false`, `dc_m_native_conversion=not_connected`); it is never injected into episodic interaction history.
- `src/ai/external/dcm_memory_runtime.py` owns DC-M01's system policy, relevant interaction retrieval, persistent turn history, safe calculator context, and answer commit. Model identity is stored separately from user/assistant interaction records.
- `src/ai/external/llama_server.py` retains the llama.cpp execution and opaque slot-state boundary while adding a bounded chat-completions API and explicit reasoning-mode control.
- `src/qwen35_state.py` remains a state-layout/reference primitive. This provider does not bypass llama.cpp to directly execute Gated DeltaNet/attention layers or claim parity with a native Qwen executor.
- The current external inference artifact is IQ4_NL with a separate F16 mmproj and MTP draft path. Actual DC-M01 vision, memory recall and arithmetic smoke tests passed. Direct BF16 inference or transfer into DC-M01-native weights has not been implemented; full Qwen-native KV/GDN ownership and NPU dispatch remain separate terminal goals.
- Device-side reasoning-mode comparison: `reasoning=on` did not complete a final answer within the ~180-second request window (roughly 1.9k tokens generated); a short capped sample returned a faulty algebra setup and contradictory check. `reasoning=off` on the same sample hit its 256-token cap with an incomplete derivation. Keep `off` as the operational default for latency/reliability; this does not establish general reasoning failure. The DC-M01 safe calculator remains the verified path for supported arithmetic.

## Existing DC-M01 components

- `src/weight_delta.py`: exact-base sparse tensor patching with integrity fingerprints.
- `src/memory_precision.py`: FP32/FP16/FP8 memory payloads. Existing entropy-based precision selection is a heuristic and must not serve as the promotion authority.
- `src/self_improvement.py`: candidate edit/evaluate/snapshot/rollback transaction manager.
- `src/memory_reasoning.py`, `src/memory_compute.py`: bounded logical graph and declarative memory operations; not tensor-level Qwen3.5 inference.
- `src/capability_routing.py`: backend selection based on observed measurements; not yet a unified state-transition cost planner.
- `src/state_transition_cost.py`: first-pass cost model gives logical state transitions zero optimizer penalty and normalizes measured CPU/Vulkan/OpenCL latency against the fastest observation, multiplied by a load penalty. This is a model interface, not yet connected to Qwen execution or an autonomous planner.
- `src/vulkan_gru_backend.py`: TinyCharGRU-specific GPU path; not a Qwen3.5 kernel.

## Research and implementation index

### Recursive correction / self-improvement
- **RISE — Recursive Introspection: Teaching Language Model Agents How to Self-Improve** (NeurIPS 2024). Iterative attempts are modeled as a multi-turn decision process and trained using feedback from prior unsuccessful attempts. Relevant for the failure-history and revision policy; does not directly prove self-modifying inference weights are safe.
  - Paper: https://arxiv.org/abs/2407.18219
  - Proceedings: https://papers.neurips.cc/paper_files/paper/2024/file/639d992f819c2b40387d4d5170b8ffd7-Paper-Conference.pdf
- **Self-Refine — Iterative Refinement with Self-Feedback** (NeurIPS 2023). Generate → critique → revise without additional model training. Useful as an inference-time correction baseline, not weight-level self-learning.
  - Paper: https://arxiv.org/abs/2303.17651
- **Memento — Teaching LLMs to Manage Their Own Context** (Microsoft Research, 2026). Model-generated compact state summaries are evaluated by a separate judge and refined iteratively; the project releases data/pipeline and a vLLM fork. Useful for exactness-aware state compression, but it compresses reasoning context/KV usage rather than arbitrary model weight deltas.
  - Research overview: https://www.microsoft.com/en-us/research/articles/memento-teaching-llms-to-manage-their-own-context/

### State / memory compression
- **Dynamic Memory Compression (DMC)** (ICML 2024). Learns layer/head-specific KV-cache compression and reports up to 4× cache compression with continued pretraining. Relevant to state-aware compression and evaluation.
  - Paper: https://proceedings.mlr.press/v235/nawrot24a.html
  - Code: https://github.com/NVIDIA/Megatron-LM/tree/DMC
- **GradMem — Learning to Write Context into Memory with Test-Time Gradient Descent** (ICML 2026). Optimizes a small memory representation with iterative reconstruction/error correction while keeping base weights frozen. Relevant to memory writes and correction loops, not general weight self-modification.
  - Paper: https://proceedings.mlr.press/v306/kuratov26a.html
- **delta-Mem — Efficient Online Memory for LLMs**. Online associative state updated through a delta-rule memory write, alongside a frozen backbone. Relevant to online state updates; evaluate the public implementation before adapting.
  - Repository: https://github.com/MindLab-Research/delta-Mem

### Qwen3.5 execution substrate
- Hugging Face Transformers Qwen3.5 implementation includes chunked and recurrent Gated Delta Rule paths and exposes recurrent state updates. This is the architectural reference to preserve for parity.
  - Source: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py
- A from-scratch Qwen3.5 implementation documents the Gated DeltaNet, short convolution, recurrent/chunked split, and model cache components. Treat it as a secondary implementation reference; verify parity against the official implementation.
  - Repository: https://github.com/v4run3/qwen35-from-scratch

## Implementation sequence

1. **Evidence ledger and promotion gate** — implemented in this initial increment.
2. **First-pass cost function** — implemented; still needs real device telemetry and planner integration.
3. **Condition-aware delta identity** — implemented first-pass: base/target fingerprint binding, canonical condition metadata, and incomplete-condition gating. Remaining: have the actual evaluator/runtime automatically supply model revision, task family, backend, state schema, precision, and evaluator revision rather than relying on caller-provided metadata.
4. **Reference/candidate transition executor** — execute state transition from a snapshot, verify state fingerprints and task metrics, and preserve a rollback point.
5. **Measured cost model integration** — logical transition penalty = 0 in the optimizer; CPU/Vulkan/OpenCL operation cost estimated from measured latency, load/queue pressure, transfer costs, and confidence intervals. Keep actual memory traffic as measured physical telemetry.
6. **Qwen3.5 adapter** — explicitly represent GDN recurrent/conv state and full-attention KV state, preserving official semantics. Build CPU reference first, then compare Vulkan/OpenCL.
7. **Differential progression** — retain raw training/evaluation records; derive immutable deltas with provenance. Detect overlap by parameter/tensor ranges and conditions; propose merge/compression only for compatible deltas.
8. **Compression and quantization trial** — use error bounds plus held-out behavioral/next-state parity checks; preserve full precision parent and evidence. Promote only after repeated independent success.
9. **Recursive failure repair** — retain failed candidates, failure signatures, evaluator feedback, and prior self-version; generate a repair candidate, then run the same gates. Do not allow the candidate to rewrite its own evaluator or evidence ledger.

## Acceptance criteria for the actual Qwen3.5 path

- State transition trace identifies before/after state, operation, memory region, backend, measured cost, and validation outcome.
- CPU reference and accelerator outputs/state are compared within declared tolerances; mismatches trigger fallback and are logged as failures.
- A memory transition's optimizer penalty is zero, while measured bandwidth/latency remain visible in telemetry.
- A delta is not compacted/quantized merely because it is old, small, or once successful.
- Compression candidates have a reproducible parent fingerprint, exact codec/quantizer metadata, measured reconstruction error, and behavioral regression results.
- The original learning history is retained; derived delta history supplements it rather than replacing it.
