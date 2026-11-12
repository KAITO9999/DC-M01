> **Historical conversion-track note:** the Qwen3.5 recurrent-state conversion described here is now an optional external-model research/teacher path. It is not the main native-model conversion route and does not gate development of the single shared-GRU multimodal model selected in `docs/2026-11-11_gru-native-multimodal-rebuild-plan.md`. Qwen state-port work should be resumed only when a concrete comparison or teacher requirement justifies it.
> For the current priority relationship between native model, shared memory foundations, external providers, and execution backends, see `docs/2026-11-13_design-implementation-reconciliation.md`.

# Qwen3.5 → DC-M01 recurrent conversion track

**Goal:** Convert the *behavior* of the custom Qwen3.5-0.8B weight-space-programming model into a DC-M01-owned recurrent model whose working state is directly inspectable and editable, GRU-style. This is not a BF16 runtime switch and not a claim that Qwen's tensors are GRU tensors.

## Fixed constraints

- Preserve the BF16 source checkpoint as the immutable teacher/master and preserve the currently selected IQ4_XS runtime until the student passes quality gates.
- No direct copy of Qwen's projection, attention, or MLP weights into `nn.GRU` is considered valid without a proven mapping and equivalence test.
- The target must expose its recurrent state through DC-M01's model contract; opaque llama.cpp slots are not the target state interface.
- The conversion artifact must be reproducible and tied to source hash, tokenizer, dataset split, student architecture/config, and evaluation revision.
- Keep host memory/tool policy independent from the student model. Tool calls are not enabled autonomously merely because the model can represent their tokens.

## What the source actually contains

The read-only safetensors inventory for the configured source reports:

- 1,746,943,032 bytes, 488 tensors, 452 BF16 tensors and 36 F32 tensors.
- 24 language layers: 18 linear-attention/recurrent layers and 6 full-attention layers.
- The source has 1024-wide embeddings, a 248,320-token vocabulary, and dense 3584-wide feed-forward projections. The checkpoint also includes vision/MTP material, which the active text runner does not use.
- SHA-256: `fd1e42acdd118ac1b300d37500fd2885e75f5a09de3a33010d802bf7f737b553`.

This is a hybrid sequence model, not a vanilla GRU. Its recurrent linear-attention state includes a per-head matrix state and causal-convolution history; the full-attention layers use KV state. `src/qwen35_state.py` implements reference primitives for portions of those state transitions but does not load the model's weights or execute the full model.

## Conversion strategy

1. **Inventory / provenance:** inspect safetensors header and validate all dtype/shape/offset extents without loading tensor payloads. Save a manifest bound to the checkpoint hash.
2. **Teacher data:** run the untouched source teacher on curated prompts and approved tasks. Keep prompt, completion, source identity, tokenizer, task family, and train/valid/test split provenance. Teacher-generated outputs are candidates, not ground truth by default.
3. **Student design:** select an explicit-state recurrent student and tokenizer based on the memory/compute budget. A GRU-compatible state interface is required, but the student need not have the same internal width or tokenization as Qwen.
4. **Distillation:** first train next-token/sequence imitation on vetted teacher outputs. If teacher logits can be obtained safely, add temperature-scaled logit loss only when teacher and student token spaces can be aligned; otherwise do not fabricate a logit correspondence.
5. **Memory behavior:** train explicit read/write/update operations separately and evaluate state persistence, retrieval precision, forgetting, and multi-turn consistency. Keep host-side typed memory operations as the reference and safety boundary.
6. **Promotion:** compare student against the IQ4_XS teacher and existing baseline on held-out language, reasoning, arithmetic, memory, and tool-use tests. Require a user-approved quality threshold and exact source/data/checkpoint provenance before making it active.

## Implemented starting point

`src/ai/native/recurrent_conversion.py` provides a bounded, read-only safetensors header inspector and JSON manifest CLI. It reports layer/tensor inventory, checks dtype/shape/byte extents, hashes the source, and declares the architecture-preserving hybrid-state port contract. It deliberately does not rewrite or quantize weights.

Example:

```sh
python -m src.ai.native.recurrent_conversion \
  /storage/emulated/0/Download/AI_models/model.safetensors-00001-of-00001.safetensors \
  --output artifacts/qwen35-recurrent-source-manifest.json
```

## Current blockers / next engineering steps

- No validated complete Qwen direct-state forward runner or teacher-to-student training run exists yet; the current training code's character-level TinyCharGRU is not a drop-in recipient for Qwen's 248k token embedding/output tensors.
- If a pure-recurrent student is required, choose its tokenizer/parameter budget and design a trainable state-update module before distillation data is materialized.
- The available Termux environment currently lacks `transformers`, `safetensors`, and `gguf` Python packages. The header inspector does not depend on them. A full tensor-level conversion route should use a pinned, tested converter or implement only the exact required format handling—not guess tensor mappings.
- Keep this work track separate from native TinyCharGRU's existing training/checkpoint route until the student design is approved by evaluation.

### Explicit-state native GRU API

`TinyCharGRU.forward_step(token_ids, hidden_state)` now exposes a one-token transition for the existing GRU-only native model. It returns logits plus a new hidden-state tensor, validates the state shape/device/dtype and token range, and does not mutate the caller's state. The method explicitly refuses `attention_io_mode` because that mode depends on retained sequence history. This is a state-access building block; it does not itself distill Qwen weights or transfer Qwen's opaque runtime state.

## 2026-11-09 conversion strategy decision

The first path is now **architecture-preserving explicit-state porting**, not full teacher-to-student distillation. The reason is the inspected 24-layer hybrid: 18 layers already use Gated DeltaNet recurrent state and 6 use full-attention KV state. Keeping the existing pretrained structure while moving state ownership into DC-M01 has lower immediate compute cost and lower behavior-retention risk than replacing the entire model with a newly trained GRU.

- `src/qwen35_cache.py` now exposes `apply_linear_attention_step()` for the explicit per-token Gated Delta Rule state update, `append_full_attention_kv()` for the separate full-attention cache, and `inspect_layer_state()` for state metadata without exposing raw tensors.
- Tests confirm the layer-specific state operations, shape checks, bounded KV retention and state metadata. These APIs do not include projections, causal convolution, normalization, gated output, FFN, residuals or a full Qwen forward pass.
- `choose_conversion_strategy()` selects the hybrid state port by default. It selects selective teacher/student distillation only when `pure_recurrent_only=True` and the inspected model still contains full-attention layers.
- `TinyCharGRU.forward_step()` remains a generic explicit-state API, not the destination for Qwen's vocabulary/weights.

The source BF16 checkpoint and active IQ4_XS artifact remain unchanged. This is a runtime/state-ownership strategy decision, not a completed model conversion. See `docs/2026-11-09-memory-first-workbench-expansion.md`.
