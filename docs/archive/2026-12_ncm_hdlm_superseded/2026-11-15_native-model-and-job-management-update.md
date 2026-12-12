# Native GRU scale-up and learning-job management

> **System-level amendment (2026-11-28):** the decisions below record the 2026-11-15 scale-up/job-management evaluation around the then-active shared-GRU baseline. Preserve checkpoint, warm-transfer and job-lifecycle safeguards, but do not treat single-GRU as the permanent DC-M architecture. Qwen-specific scale-up/quantization observations are historical comparison data; Qwen is expected to leave production inference after native/UICL acceptance and remain only as test/reference/teacher if useful and permitted. See the Unified Inference architecture and separate learning sequence.
Date: 2026-11-15

## Decisions

- Keep the existing shared-GRU TinyCharGRU as the Native compatibility baseline for this evaluation cycle. Do not assume Qwen3.5's 24-layer / 1,024-wide hybrid Transformer should be reproduced locally; future DC-M topology candidates require matched quality/resource evaluation.
- Move the Stage-A candidate from embedding 32 / hidden 64 / attention enabled to embedding 64 / hidden 128 / attention disabled.
- Preserve a matched attention-enabled ablation config with the same tokenizer, data split, batch size, learning rate, epoch cap, and evaluation schedule.
- Warm transfer is opt-in. The old recurrent subspace and mapped token rows are preserved; added dimensions stay initialized and learnable. Attention removal is separately opt-in. Shrinking is rejected.
- Keep the active checkpoint unchanged. Candidate training, comparison, promotion, and rollback remain distinct operations.
- Set Stage-A and public native-training defaults to 20 epochs for this evaluation cycle. Explicit `--epochs` can still override the default.

## Why 64 / 128 first

The active checkpoint is a compact 32 / 64 model. A 64 / 128 step is a controlled expansion rather than an attempt to match Qwen's 1,024 hidden dimension. It increases the GRU's representational width while avoiding the steep recurrent compute and memory growth of a much larger hidden size. With ByteTokenizer vocabulary 260, the 64 / 128 baseline has approximately 124,676 trainable parameters before optional adapters. This is a parameter-count estimate, not a measured capability result.

The `attention_io_mode` operation mixes all sequence states and retains history during generation. Its cost grows quadratically with sequence length and prevents `forward_step` from serving as the explicit one-token state interface. Attention therefore remains available in `stage_a_code_target_attention_ablation.json`, but not in the primary target.

## Warm-transfer contract

`checkpoint_transfer.allow_width_expansion` and `checkpoint_transfer.allow_attention_disable` are required to opt into the corresponding changes. For the currently supported one-layer, unidirectional GRU, transfer copies the three gate blocks independently, preserves the old embedding/hidden subspace, zeros newly introduced input/recurrent connections into old rows, and preserves the old token rows. New hidden rows, new embedding columns, and unmapped token rows retain their candidate initialization. Unsupported multimodal or expert-enabled widening is rejected rather than partially copied.

This deliberately does not claim full functional equivalence: disabling attention changes the decoder path, and new model dimensions have not been trained or benchmarked yet.

## Qwen3.5 practices worth reusing

- Treat architecture metadata and hashes as immutable model identity, separate from episodic memory.
- Distinguish recurrent state, convolution history, full-attention KV, logical memory, and task/workbench records as separate state domains.
- Include a model/checkpoint fingerprint and shape/dtype validation in persisted Native state snapshots.
- Take state layouts from explicit configuration, never layer-index guesses.
- Keep accelerator selection host-owned and based on verified execution/parity/latency, not model self-report.

The existing Qwen state/cache modules are CPU reference and state-lifecycle components, not a full Qwen forward executor.

## Job management

The file-backed learning-job manager remains the appropriate current solution for a single Android device. It already has atomic JSON state writes, per-job locks, detached workers, candidate isolation, baseline snapshots, and promotion/rollback hash checks. The improvements are operational:

- Stream child stdout/stderr to files from process start rather than buffering all output until exit.
- Derive latest epoch, train/validation loss, exact-match count, and full-validation status from the last valid JSONL history row in `show` and `list`.
- Preserve the raw negative return code and report the POSIX signal name for killed workers.
- Default this experiment to 20 epochs so the full validation lands at the end of the run; do not use automatic promotion.

SQLite remains a future option only if concurrent workers or richer transactional queries make the current locked JSON files inadequate. A separate queue service would increase idle resource use and operational complexity on the phone without solving the current visibility problem.

## Current experiment and constraints

`configs/experiments/stage_a_code_target.json` is the 64 / 128 no-attention target. `configs/experiments/stage_a_code_target_attention_ablation.json` is the matched attention-on comparison. Both use the existing 595 / 284 deduplicated Stage-A code data. The data's appended language-label/proportion instructions still need a separate quality review because the original prompt may request code-only output; do not interpret a loss decrease as coding competence until that task contract is made consistent.

The former Qwen 0.8B IQ4_XS rollback artifact was already absent from the searched Termux home and shared Download locations. IQ4_NL remains the configured 0.8B inference artifact, and the BF16 source master remains immutable. Historical IQ4_NL/IQ4_XS measurements are retained in `docs/2026-11-10_qwen35-quantization-assessment.md`; they are evidence, not a retained model binary.

No new model training, active-checkpoint promotion, or GPU/NPU execution is part of this change. The existing 20-epoch job's candidate checkpoint is retained with its full validation record; its worker was SIGKILLed after epoch 20 and the job remains marked failed.
