# NCM / Semantic Learning / Tokenizer Integration Plan (2026-11-15)

## Objective

Build a learned coarse-to-fine text path for DC-M01 while preserving the existing
single TinyCharGRU core. Keep three independent axes separate:

1. **Resolution**: whole-text meaning -> macro structure -> semantic units -> local detail.
2. **Epistemic status**: observed / inferred / predicted / unknown / contradicted.
3. **Execution depth**: how many refinement levels are needed for the current task.

The current `NCMInferencePath` is an inference-time prompt refinement adapter. It is
not the learned multiscale residual-VQ tokenizer/generator described by the NCM paper.

## Semantic objectives

### Whole-text meaning prediction (primary predictive objective)

Given an incomplete prefix or partial observation, predict a provisional semantic
frame for the complete text: likely topic, intent, claims, relations, direction and
possible conclusion. This prediction is a hypothesis distribution/frame, not a
verified summary.

### Observed semantic understanding (separate objective)

Given the complete input, extract what is actually stated: claims, entities,
conditions, negation, causal/temporal relations, constraints and unknowns. Preserve
source spans or evidence references where possible.

### Local concept prediction (integrated objective)

Predict the next relevant concept/argument/semantic transition as an update to the
whole-text hypothesis. Do not create a disconnected next-token-style semantic
predictor. New context revises the global prediction.

### Prediction-to-observation alignment

Compare the earlier whole-text prediction with the later observed semantic frame.
Train revision, calibration and contradiction recognition. Never reward a plausible
prediction as if it were an observed fact. Preserve both the prior hypothesis and
the actual observation for evaluation.

## Proposed variable-resolution hierarchy

The following are logical levels, not a claim that the original NCM paper uses these
exact labels or a fixed six/seven-level architecture:

1. Global hypothesis: provisional whole-text topic, intent and direction.
2. Macro structure: major sections, claims and dependencies.
3. Semantic decomposition: propositions, evidence, conditions and relations.
4. Local refinement: details, examples, terminology and exact wording.
5. Integration: reconcile local units with the global frame.
6. Verification: check support, contradiction, omission and uncertainty.

Levels may be skipped for simple tasks, subdivided for complex tasks, or revisited
when new evidence changes the global hypothesis. The system should record which
levels were used and why. Do not hard-code six passes as a universal pipeline.

## Tokenizer implementation status

The selected primary text/code path is H-Net-style byte-level dynamic chunking. It replaces the fixed tokenizer → language model → detokenizer pipeline with one end-to-end learned sequence model.

- Host-side input/output conversion uses UTF-8. The model receives only 4 special IDs plus 256 byte IDs; ByteTokenizer is a reversible codec, not a learned segmentation algorithm.
- Dynamic boundary routing learns content-dependent chunk boundaries from adjacent local states. The model processes selected chunk representatives at a shorter sequence length, then uses causal EMA dechunking and a decoder to restore byte-resolution logits.
- DC-M's current implementation reuses one shared GRU parameter set for Encoder/Main/Decoder. It is a DC-M-specific H-Net adaptation, not a line-for-line port of the upstream Mamba2 implementation.
- Char/HybridByte/BPE/Unigram remain only for legacy checkpoint compatibility and controlled historical comparisons. They are not parallel primary paths and should not be selected for new Native text/code checkpoints.
- Checkpoint metadata identifies `HNetLiteSharedGRU`, schema version 3, architecture version 2, canonical byte vocabulary, shared-GRU core, and causal EMA dechunk method. Legacy checkpoints are never silently reinterpreted.
- The existing active TinyCharGRU checkpoint remains unchanged until an H-Net candidate is trained, independently evaluated, and explicitly promoted.
- H-Net hierarchical state is not equivalent to the old single-GRU hidden state. The legacy Effective Neuron state bridge is not enabled for H-Net until a full hierarchical-state snapshot/restore contract exists.

## H-Net replacement and evaluation

The primary implementation task is to complete the H-Net byte path before starting new tokenizer sweeps or substantive model training.

1. Verify UTF-8 byte round-trip, including Japanese, mixed Japanese/code, control characters and unseen Unicode.
2. Verify causal behavior: future bytes cannot change earlier logits or previously committed chunk boundaries.
3. Verify batch/streaming parity and explicit per-stream hierarchical state.
4. Verify router gradients, boundary-density behavior, chunk compression statistics and finite gradients.
5. Compare H-Net against the preserved ByteTokenizer + TinyCharGRU baseline under equal source families, byte exposure, model/update budgets and independent holdout evaluation.
6. Report byte-normalized loss, code task correctness, syntax/compile/run outcomes, generation consistency, memory, wall-clock latency, and compression ratio. Do not treat compression ratio alone as model quality.
7. Keep all candidate checkpoints isolated. No active checkpoint promotion until independent evaluation and rollback gates pass.

## Learning-memory organization

See `learning/README.md` for the directory and data lifecycle index. Keep:
- raw source and provenance;
- curated train/valid/test examples;
- hidden evaluator labels;
- model-generated predictions;
- observed semantic labels;
- prediction/observation deltas;
- reward/feedback events;
- checkpoints and optimizer state

as distinct records or stores. Do not auto-promote diagnostics, generated answers,
or unverified model memory into the training corpus.

## Implementation gates

1. **Tokenizer primitive**: BPE/Unigram encode/decode, ID stability, checkpoint restore tests.
2. **Tokenizer trainer integration**: explicit config, vocabulary manifest/hash, checkpoint lineage.
3. **Semantic record contract**: separate whole-text prediction and observed-semantic targets.
4. **Training objectives**: distinct loss terms and held-out calibration/revision metrics.
5. **Hierarchical generator**: variable-depth levels and feedback/revision path.
6. **Memory consolidation**: verified evidence and independently evaluated outcomes only.
7. **End-to-end evaluation**: compare against existing Byte/Hybrid baseline under equal budgets.

No active training data or existing checkpoints are rewritten by this plan.
