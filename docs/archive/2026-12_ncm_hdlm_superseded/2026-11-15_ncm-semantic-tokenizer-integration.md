# NCM / Semantic Learning / Tokenizer Integration Plan (2026-11-15)

> **HISTORICAL / SUPERSEDED — 2026-12-10:** NCM and HDLM are retired from the active DC-M architecture and implementation. HMDLM is the sole hierarchical masked-diffusion path; H-Net remains independent. This document is retained only as historical design/evidence and must not be used as an active implementation plan.


> **2026-11-28 architecture alignment:** the single TinyCharGRU core mentioned below is a historical baseline, not a final DC-M topology requirement. This plan describes the repository-defined six-level semantic NCM conditioning path; it is distinct from the external Qwen IterativeRefinementPlanner and from the published residual-VQ Next-Concept Modeling algorithm. Its training dependencies are ordered in docs/2026-11-28_unified-inference-learning-sequence.md.

## Objective

Build a learned coarse-to-fine semantic NCM path for DC-M01. The earlier
TinyCharGRU route remains a comparison baseline, not a fixed model core. Keep three independent axes separate:

1. **Resolution**: whole-text meaning -> macro structure -> semantic units -> local detail.
2. **Epistemic status**: observed / inferred / predicted / unknown / contradicted.
3. **Execution depth**: how many refinement levels are needed for the current task.

The current `IterativeRefinementPlanner` is an inference-time prompt refinement adapter. It is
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

## 2026-11-21 curriculum extension: word units, local spans and answer visibility

This extension adds a training-data curriculum to the DC-M semantic NCM path. It
does not replace the six logical semantic levels above, change tokenizer IDs, add a
second recurrent core, or port the upstream HazyResearch residual-VQ architecture.
The NCM token stream remains a DC-M container over the existing shared TinyCharGRU
baseline.

### A. Syntactic granularity: word → local span → mixed resolution

Treat syntactic segmentation as a separate supervision axis from semantic level and
epistemic status.

1. **Word-unit stage:** begin with one lexical/morphological word as the supervised
   unit, while retaining its sentence and document context. Train boundary-aware
   reconstruction, identification, relation or next-unit prediction; do not reduce
   the task to isolated dictionary lookup.
2. **Local-span stage:** combine adjacent words into coherent local units such as a
   phrase, clause or short semantic span. Preserve exact source offsets and the
   parent sentence/semantic-unit link.
3. **Mixed-resolution stage:** mix word units and local spans. The model should learn
   when one word is sufficient, when a local span is needed, and when it must return
   to the wider semantic frame.

For Japanese and other languages without reliable whitespace word boundaries, use a
declared morphological segmenter or curated spans. Record segmenter name/version,
language, source byte offsets and boundary provenance. Whitespace splitting alone
is not an acceptable Japanese word tokenizer.

Keep segmentation in a versioned training sidecar initially. Suggested fields:
`span_id`, `parent_span_id`, `unit_kind`, `start_byte`, `end_byte`,
`segmenter_id`, `segmenter_version`, `language`, `source_hash`, `family_id` and
`split`. The current NCM token-stream schema v1 contains hierarchy levels and token
IDs but no span offsets; do not silently add fields to v1 or reinterpret old streams.
A future schema revision must have an explicit migration and round-trip tests.

### B. Answer-visible / answer-hidden mixture

Each approved task example has an evaluator-owned reference target and two possible
model-facing views:

- **Answer-visible:** include a verified reference answer or worked example as
  context. The supervised completion must perform a distinct operation such as
  explaining, checking, correcting, comparing or extending that answer. Do not make
  copying the already-visible answer the success criterion.
- **Answer-hidden:** omit the answer from model-facing input. Keep the reference
  answer in the loss/evaluator sidecar only; it must not be serialized into the
  prompt or conditioning context.

Mix both views within each task family and granularity stage. Let s_hat be a
smoothed, independently evaluated success rate for the same task family and unit
scale. Use a bounded answer-visible sampling probability:

    p_visible = p_floor + (p_ceiling - p_floor) * (1 - s_hat) ** gamma

with 0 < p_floor < p_ceiling < 1 and gamma > 0. Thus low success increases
scaffolding, while high success shifts exposure toward answer-hidden examples.
Because both bounds remain inside (0,1), neither route disappears. Numeric values
are experiment parameters, not fixed defaults.

The success estimate must come from a host-controlled evaluator on held-out examples,
not model self-confidence, training loss or teacher agreement alone. Smooth the
estimate per task-family/unit-scale (a Beta-binomial posterior is a candidate), set a
minimum evidence count, and update the mixture only at bounded evaluation/checkpoint
boundaries. If evidence is insufficient or unavailable, retain the previous ratio.
Report answer-visible and answer-hidden success separately; the hidden-answer path is
the primary measure of autonomous performance.

### C. Interaction with the existing semantic objectives

- Whole-text prediction remains a provisional hypothesis from a strict prefix.
- Observed-semantic understanding still requires claims to be grounded in source spans.
- Prediction revision preserves the earlier hypothesis and updates it only after new
  evidence is available.
- Word/local segmentation may be applied to any of these task families, but it must
  not collapse predicted and observed labels into one target.
- The answer-visible flag is independent of epistemic status. An answer being shown
  to the model does not make an unverified claim an observation.
- Keep all variants and spans derived from one source/problem/template family in the
  same train/valid/test split. Hidden evaluator targets stay in isolated sidecars.

### D. Rollout and ablations

1. Preserve the existing Byte/Hybrid SFT route as the baseline.
2. Build a word-unit dataset view and validate span round-trip, byte offsets and
   source-family split integrity.
3. Compare fixed 50:50 answer visibility against visible-only and hidden-only
   controls on the same source split and token/update budget.
4. Add the success-adaptive mixture only after the fixed-mix controls pass.
5. Add local spans after word-unit alignment is stable; then compare word-only,
   local-only and mixed-resolution variants.
6. Evaluate calibration, contradiction detection, prediction revision, answer-hidden
   task success, syntax/semantic boundary robustness, latency and memory separately.
7. Keep every run candidate-only. Promotion requires independent holdout improvement,
   multiple seeds where compute permits, exact lineage and rollback proof.

Do not let the success controller update the answer mix every batch: that would couple
sampling noise to the model's own short-term performance and can oscillate. Do not
allow answer-visible examples to dominate so strongly that answer-hidden capability
is never exercised. Reward/plateau shaping is a separate control channel and must not
be treated as the answer-visibility estimator.

### E. Research basis and caveats

- Bengio et al., *Curriculum Learning* (ICML 2009): supports ordering training
  distributions from simpler to richer tasks; it does not prove that word→local is
  the optimal sequence for DC-M.
  https://doi.org/10.1145/1553374.1553380
- Matiisen et al., *Teacher-Student Curriculum Learning* (2017): motivates adapting
  task exposure from measured student competence/learning progress. Use it as a
  scheduling reference, not as proof of the proposed answer-visibility equation.
  https://arxiv.org/abs/1707.00183
- Bengio et al., *Scheduled Sampling for Sequence Prediction with Recurrent Neural
  Networks* (NeurIPS 2015): a related exposure-control comparison, but not the same
  as showing/hiding reference answers.
  https://arxiv.org/abs/1506.03099
- Huszár, *How (not) to Train your Generative Model: Scheduled Sampling, Likelihood,
  Adversary?* (2015): highlights theoretical concerns with scheduled sampling; it
  should be treated as a comparator, not a correctness guarantee.
  https://arxiv.org/abs/1511.05101

### F. Implementation status

The current ncm_token_format.py reader/writer and semantic_learning.py prediction /
observation / revision triplet are implemented and have focused tests. The proposed
word/local span generator, answer-visibility sampler, hierarchical training objective
integration, held-out calibration/revision evaluation and end-to-end NCM training
integration are **not implemented**. This section is a design proposal only; it has
not generated training examples or changed any checkpoint.


### 2026-11-21 implementation status — span and visibility primitives

`src/ai/native/semantic_learning.py` now contains the first data-side primitives for the curriculum above:

- `build_semantic_span_sidecar()` accepts externally produced or curated offsets; validates UTF-8 byte boundaries, span IDs/kinds, parent containment and overlap; and records source SHA-256, segmenter identity/version, language, family and split. It intentionally does not invent Japanese token boundaries or split on whitespace.
- `validate_semantic_family_splits()` rejects identical source hashes or source/problem/template family IDs appearing across train/valid/test splits.
- `answer_visible_probability()` uses Beta(1,1) smoothing and the bounded probability equation. Insufficient evaluator evidence retains the previous ratio.
- `sample_answer_visibility()` uses an injected RNG for reproducible sampling. Its inputs are host-evaluated success counts; it does not create model prompts or move hidden evaluator targets into model-facing context.

Focused validation: `python -m unittest tests.test_semantic_learning -v` — 9 passed. These are pipeline primitives only. No approved corpus, annotated spans, dataset split, hierarchical model objective, held-out calibration run or model training has been created or started. The existing NCM token-stream v1 schema and TinyCharGRU ownership remain unchanged.
