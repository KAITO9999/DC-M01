> Historical design note (2026-10-30): this document describes the earlier loss-dampening controller. The active reward objective was subsequently revised in ledger v4: accuracy-convex positive motivation, correct/incorrect streak shaping, and compute cost excluded from the motivation objective. See docs/2026-10-31_md_cache_importance_reward_drive.md for the current implementation. The sections below preserve the rationale and test criteria for the earlier version and are not the current formula.

# Virtual learning forecast, attention I/O path, and staged memory policy

## Virtual reward / P&L forecast

`src/virtual_forecast.py` is a read-only scenario simulator. Each scenario contains:

- `expected_reward`: expected ordinal reward in `[-1, 1]`.
- `cost`: non-negative virtual execution/learning cost, default `0`.

The projected net change is `expected_reward - cost`. Gross profit/loss and the existing learning-weight schedule are recalculated per step. The output contains a detailed curve (`points`) and a reduced curve (`compact_curve`) for low-bit/QAT-oriented inspection. The QAT reward code is a 2-bit ordinal label; it is not model-weight quantization.

Usage:

```bash
npx DC-M forecast '[{"expected_reward":0.8,"cost":0.1},{"expected_reward":-0.5,"cost":0.1}]'
```

The simulator reads the current ledger but never writes it. Predictions are not training examples or realized outcomes. The curve is conditional on user-supplied assumptions, not a statistical claim that future model performance will follow it.

## Experimental attention input/output split

`TinyCharGRU` now exposes `encode_inputs()` and `decode_outputs()`. When `attention_io_mode` is enabled, the decoder applies causal scaled dot-product attention over the shared GRU state sequence, then uses a per-position gate to mix local and attended representations.

This is intentionally a partial, parameter-free attention path:

- Q/K/V share the existing GRU state tensor.
- Existing checkpoint parameter names/shapes remain compatible.
- Causal masking prevents future-token leakage.
- No independent expert networks, learned router, Transformer FFN, or full MoE dispatch is claimed.

`configs/experiment.json` enables this path for a future offline training run. Existing checkpoints lacking the flag continue to load with the legacy path. The active runtime checkpoint is not silently rewritten; retraining and validation are required before promotion.

## Staged memory consolidation

`AdaptiveMemory.write(..., retention_class=...)` supports:

- `transient`: explicitly disposable scratch information.
- `normal`: regular memories.
- `core`: protected durable information.

`memory.consolidate(stage=...)` applies conservative policies:

- `initial`: discard only transient, never-accessed, low-importance, non-rewarded records.
- `middle`: compress/archive low-utility records only when measured compressed size saves enough bytes.
- `late`: use a stricter utility threshold for compression/archive.

Core records are never automatically discarded or archived. Normal records are not irreversibly deleted by consolidation. The compressed archive remains restorable, subject to its configured capacity.

Usage:

```bash
npx DC-M memory consolidate initial
npx DC-M memory consolidate middle
npx DC-M memory consolidate late
```

The policy is available as an explicit operation. It is not yet automatically scheduled in the persistent worker; the caller must choose the stage.

## Media sampling correction

The media intake now has a deterministic scene sampling planner. It accepts frame-count-based scene intervals and normalized scene complexity, assigning each scene a sampling rate from 1 FPS to the user-selected maximum (12..120). Still-image metadata includes an elapsed-time origin and a one-second time-step convention.

The current Termux environment does not have `ffmpeg`, `ffprobe`, or Pillow installed. Therefore this planner is not yet connected to actual scene detection, pixel extraction, or vision inference. The existing video route remains metadata-only and explicitly reports this limitation. It must not be described as completed scene-aware frame acquisition.
