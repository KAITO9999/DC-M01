# DC-M01 · 360M Inference Console and Memory Reasoning Verification

Date: 2026-11-04
Workspace: `~/DC-M01`

## Model and runtime identity

- Model: `SmolLM2-360M-Instruct-iq4_nl.gguf`
- Located at: `/storage/emulated/0/Download/AI_models/SmolLM2-360M-Instruct-iq4_nl.gguf`
- Size: 229,119,360 bytes
- SHA-256: `1d26867b87c32c334f7b9568fde0d169d6ee7120ade6e3d0a7226d902deafe78`
- Runner: Termux `llama-cli` (llama.cpp CLI)
- Default runtime configuration: CPU, 4 threads, deterministic temperature 0
- The model is an external GGUF model. It is not the TinyCharGRU checkpoint and does not expose its private model state as DC-M01 memory.

## Actual device-route test

The test route invokes the same short prompt and GGUF model, reports execution separately from answer exactness, and never silently relabels CPU fallback as GPU/NPU.

| Route | Observed result | Interpretation |
|---|---|---|
| CPU | Executed GGUF inference; answer `12 + 7 = 19`; semantic check passed | Verified on this device |
| GPU | `llama-cli --list-devices` returned `Available devices: (none)`; route refused | Not available in this llama.cpp build/runtime; no GPU execution claimed |
| NPU | No QNN/HTP model executor or model-conversion path is integrated | Not executable; no fake NPU success and no implicit CPU fallback |

Measured CPU probe (two short smoke samples; not a statistically complete benchmark):
- Sample 1: 2,663.105 ms end-to-end; prompt 55.8 tokens/s; generation 49.0 tokens/s
- Sample 2: 3,535.163 ms end-to-end; prompt 78.4 tokens/s; generation 50.5 tokens/s
- Both samples returned `12 + 7 = 19` and passed the semantic check.

The throughput values are extracted from llama.cpp's own CLI timing output. End-to-end latency includes model load and process startup; do not compare it directly with a warm persistent-server latency. Variation is expected from process startup and device state.

## Memory-augmented inference

The new `memory_reasoning_test` path runs:

1. Seed the prompt and candidate context into `MemoryReasoningCore`.
2. Score/select context through the memory graph.
3. Follow graph links to retrieve selected text.
4. Compose the actual GGUF model prompt from retrieved memory + query.
5. Invoke the 360M model.
6. Commit the generated response to the graph and verify read-back.

Actual test:
- Context: `The remembered value is 19.`
- Query: `What is the remembered value?`
- Assembled prompt: `The remembered value is 19. What is the remembered value?`
- Model answer: `The remembered value is 19.`
- Memory graph commit/read-back: verified
- End-to-end latency: approximately 2,799 ms in this run

**Scope:** this proves the explicit external-memory selection/composition/inference/commit path works. It does not prove that the 360M model has learned an internal memory mechanism, nor that this graph is persistent across turns. The current test context is supplied to the run.

## AI-to-AI dialogue route

The UI exposes a bounded dialogue action:
- 1–4 pairs of turns
- Configurable CPU/GPU request
- Bounded tokens per turn
- Role A: proposer; Role B: critic
- Full transcript is returned and appended to the model event stream

The initial implementation uses the same SmolLM2-360M weights with different role prompts. It is a role-conditioned self-dialogue, not two independently loaded models. A real two-model conversation can be added once another model/runtime is selected.

A one-pair live run completed (two actual model generations). Output quality was modest and partially repetitive at the 32-token cap; this validates the pathway, not robust debate quality.

## UI and event stream

`dashboard/index.html` is now an inference-focused local console:
- Model inference prompt/context input
- CPU/GPU/NPU execution test buttons
- Memory graph → model inference → commit test
- AI ↔ AI dialogue
- Model/runtime diagnostics
- Unified latency graph and event table

The `/api/trial-stream` route merges the legacy benchmark event stream with regular model inference, memory-reasoning, backend-probe, and dialogue events. The graph is no longer restricted to benchmark runs.

The model output adapter now uses llama.cpp's `--output` transcript file and extracts the assistant response, instead of returning the CLI banner/prompt/timing text. UTF-8 decode errors are replaced safely. Prompt/generation throughput is parsed from CLI output. Model SHA-256 is cached by path, mtime and size so dashboard polling does not re-hash the 219 MiB model every refresh. Pre-fix parser diagnostic entries in the event stream are labeled as such in the UI.

## Ruff and validation

- `ruff check .`: **All checks passed**
- `python -m compileall -q src tests`: passed
- Dashboard inline JavaScript `node --check`: passed
- Full suite: **517 tests passed, 1 skipped**
- Skip: hardware-specific CUDA invariant test on this CPU-only runtime

Some pre-existing input-validation functions intentionally retain their established `ValueError` contract despite Ruff TRY004's type-error preference; those are narrowly annotated. Root `ruff.toml` excludes archived `backups/` and one-off `build/` patch scripts from live lint scope; active `src/`, `tests/`, and `scripts/` are checked. No rule was globally disabled.

## Remaining limitations

- GPU: no llama.cpp offload device enumerated; this is a runtime/backend availability issue, not a completed GPU benchmark.
- NPU: QNN/HTP model execution, conversion, and parity validation are not implemented.
- Dialogue: currently same-model role play; not separate agents/models.
- Memory: graph verifies external context routing and answer commit; persistent cross-turn memory integration and learning from this 360M model are not claimed.
- Benchmark: the recorded CPU throughput is two short smoke samples, not a warmup/repeated/interleaved benchmark. A formal benchmark should be run after GPU/NPU executors become available.
