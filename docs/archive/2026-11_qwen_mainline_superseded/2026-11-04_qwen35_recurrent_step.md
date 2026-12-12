# Qwen3.5 state execution — implementation increments

Date: 2026-11-04

## Verified artifact

- GGUF: `/storage/emulated/0/Download/AI_models/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distill-IQ4_XS.gguf` (2,437,607,968 bytes)
- Termux llama.cpp 0.8.0 loaded the model and completed a short CPU inference.
- GGUF metadata identifies architecture `qwen35`, 32 blocks, context metadata 262,144, 4.21B parameters, 426 tensors. This validates llama.cpp recognition only, not DC-M01 model execution or accelerator support.

## Reference state operations

`src/qwen35_state.py` contains float32 CPU operations:

- Gated Delta Rule one-token update: decay, value prediction, beta correction, query readout. State `[heads, key_dim, value_dim]`; Q/K are normalized by caller.
- Depthwise causal convolution step with rolling history and activation; history `[channels, kernel_width-1]`.
- Full-attention KV append in `[..., sequence, heads, head_dim]`, optionally window-bounded.

`tests/test_qwen35_state.py`: 9 tests cover recurrence math, decay, independent heads, validation, immutability, conv history, kernel-width-one, KV append/window and invalid layout.

## State lifecycle implementation

`src/qwen35_cache.py` owns hybrid per-layer session state:

- Uses explicit model `layer_types`, not an assumed layer-index pattern.
- Linear-attention layers allocate recurrent + convolution state; full-attention layers allocate KV state only.
- Deep snapshot/restore, layout validation, SHA-256 state fingerprint, transaction rollback on failure.

`tests/test_qwen35_cache.py`: 6 tests cover allocation by layer kind, snapshots, fingerprints, kind/dimension validation, rollback and commit.

## Verification

- Focused state tests: 9 passed.
- Focused cache tests: 6 passed.
- Full project suite: **472 tests passed, 1 skipped**.
- Ruff on the new state/cache modules and tests: passed.

## Not complete

This remains state math + lifecycle, not a full Qwen3.5 executor. Still missing: model-specific projections/head mapping; upstream conv tensor-layout integration; Q/K normalization and RoPE; full-attention scores/softmax/value aggregation; MLP; layer scheduling; GGUF tensor loading in DC-M01; persisted session serialization; upstream differential parity.

Kotlin/Jetpack WebGPU, Kotlin GLES, DC-M01 Vulkan NDK, QNN/HTP and PC backend execution remain unfinished. Qwen3.5's architecture is hybrid, with per-layer `layer_types` explicitly distinguishing linear and full attention.

## Reference

https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py
