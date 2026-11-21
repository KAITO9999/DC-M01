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

## Tokenizer design lineage and NCM boundary

### H-Net as the existing design reference

DC-M01's tokenizer design takes **H-Net** as a reference. This is an architectural
design reference for the project's hierarchical-tokenization direction; it must not
be confused with a claim that the current tokenizer code is a faithful or complete
reimplementation of H-Net.

When discussing or extending the tokenizer, preserve this distinction:

- **Design lineage:** H-Net is the reference point for DC-M01's hierarchical
  tokenization/representation direction.
- **Current concrete implementation:** the supported Char, Byte and HybridByte
  tokenizers, plus the experimental byte-level BPE and byte-fallback unigram
  implementations described below. Their actual behavior and checkpoint format are
  defined by the code, not by the H-Net label.
- **NCM integration:** NCM's learned multiscale residual-VQ representation is a
  separate proposed learned layer. It should be evaluated as an additional
  hierarchical representation over DC-M token IDs, not treated as the origin of
  DC-M's tokenizer design and not silently substituted for the existing text
  tokenizer.

Do not infer unimplemented H-Net mechanisms from the reference name alone. Before
claiming closer H-Net parity or changing segmentation/boundary behavior, document
the specific H-Net mechanism being adopted, map it to the corresponding DC-M
implementation, and add focused compatibility and behavior tests. Preserve the
existing reserved IDs, byte fallback, manual-token approval flow, and checkpoint
restoration contract unless a separately reviewed migration explicitly changes them.

### Planned extraction: NCM hierarchy + H-Net dual-input path

The next research/implementation track separates the source of hierarchical
representation from the source of dynamic segmentation:

- **Hierarchical representation:** use NCM as the reference for the learned
  multiscale / coarse-to-fine representation. Do not assume H-Net's chunk hierarchy
  defines NCM's semantic levels.
- **Dynamic segmentation:** extract the relevant H-Net mechanisms so they can be
  evaluated with both **Byte** and **byte-level BPE** inputs. Treat these as two
  explicit input-path variants, not as a claim that one tokenizer subsumes the other.
- **NCM interoperability:** investigate whether H-Net-produced chunk representations
  can feed, align with, or supervise NCM's multiscale representation. Compare
  composition against replacement and against independent baselines. Avoid stacking
  two compression hierarchies by default; demonstrate complementary information or
  measurable quality/compute benefit before combining them.

Research and validation order:

1. Establish Byte and BPE baselines with identical data splits, model capacity,
   training budget and evaluation.
2. Isolate the H-Net routing/boundary, chunking and reconstruction mechanisms needed
   for each input path. Record any mechanism that cannot be transferred directly.
3. Evaluate H-Net-style dynamic segmentation independently on Byte and BPE.
4. Evaluate NCM-style hierarchical representation independently of H-Net chunking.
5. Test NCM↔H-Net interfaces only after the independent paths have baselines:
   representation alignment, information loss, sequence/compute reduction,
   downstream quality, and reconstruction/generation behavior.
6. Keep the winning or complementary configuration experimental until held-out
   results show a repeatable advantage. Preserve the existing tokenizer IDs,
   byte fallback, checkpoint compatibility and manual-token approval contract.

This is a planned research direction, not an implemented feature or a claim of
H-Net/NCM parity. No active checkpoint or training corpus is migrated by this plan.

## Tokenizer implementation status

- Existing Char, Byte and HybridByte paths remain supported.
- New experimental Byte-BPE and byte-fallback unigram implementations are added.
- IDs 0..259 retain the existing PAD/EOS/SEP/UNK + 256-byte layout.
- Learned subword entries are appended after the byte base.
- BPE merge order and unigram piece scores are encoded in vocabulary marker entries,
  allowing current `CharTokenizer.from_vocab` checkpoint-loading call sites to restore
  the new tokenizer without requiring a second sidecar file.
- New BPE/Unigram experiments start at vocabulary size 512; 1024/2048 are later
  comparisons, not assumptions about the optimum.
- Existing character/hybrid checkpoints are not silently reinterpreted as BPE or
  Unigram checkpoints. A fresh byte-subword checkpoint or a separately tested
  migration is required.

The current unigram implementation uses substring-frequency estimates and Viterbi
segmentation. It is a lightweight unigram-probability baseline, not SentencePiece's
full EM/subword-regularization implementation. The current BPE implementation is a
deterministic byte-level merge trainer. Neither should be described as SentencePiece
parity.

Manual token candidates remain a separate approval channel. Approved pieces that
occur in the training split are now passed into Char/Byte/Hybrid, BPE and Unigram
tokenizer construction. BPE treats them as longest-match added pieces (or reuses an
identical learned merge); Unigram prioritizes them as forced vocabulary candidates.
Candidates absent from the training split remain unused. A resumed tokenizer does
not silently absorb newly approved pieces; changing its vocabulary requires an
explicit vocabulary extension and checkpoint transfer.

## Fair tokenizer experiment pair

Two candidate configs use the same Stage-A data, model dimensions, seed, batch size,
epoch budget and evaluation settings:

- `configs/experiments/stage_a_code_only_v2_bpe.json`
- `configs/experiments/stage_a_code_only_v2_unigram.json`

Both use a 512-token vocabulary ceiling. Do not launch both training jobs into the
same checkpoint directory concurrently. Give each run a unique checkpoint directory.

Evaluate more than token-level loss:

- sequence length / fertility and byte coverage;
- exact UTF-8 round-trip and unseen Unicode handling;
- validation loss and equal-compute learning progress;
- code syntax/compile/run success;
- Japanese text and mixed Japanese/code behavior;
- generation quality and consistency;
- memory, vocabulary parameter count and wall-clock tokenizer cost.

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
