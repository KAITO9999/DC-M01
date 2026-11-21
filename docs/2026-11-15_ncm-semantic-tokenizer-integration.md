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

## Initial NCM learning and early-training integration (2026-11-21)

This section connects NCM to the first Native learning stages. It is a separate candidate track under P1 in the master plan; it is not deferred until P4 semantic learning and does not silently replace the existing Byte/BPE tokenizer or Stage-A SFT baseline.

### Two-stage learning route

1. **Learn the multiscale representation codec.** Train a residual vector-quantized encoder/decoder over a declared base input path. Begin with Byte as the reference and compare byte-level BPE separately under matched data and compute. Use nested dropout or an equivalent level-drop ablation so early/coarse levels remain useful without depending on all later refinements. Track reconstruction cross entropy, quantization/commitment terms, per-level information retention, code usage/collapse, reconstruction fidelity, sequence/code length and encode/decode cost independently. Treat the encoder/decoder as a representation codec, not a second resident assistant or a second autoregressive language-model core; measure its parameters, residency and runtime cost separately.
2. **Freeze the selected codec and train the generator.** The codec's encoder/decoder/codebooks and level contract are frozen for the first generator comparison. Train a generator to predict clean hierarchical codes from the coarse level toward finer levels. The NCM paper generates positions within a level in parallel; DC-M must test how to realize that under its single shared-GRU core. Candidate approaches include a shared GRU state with level/position-conditioned readouts or sequential within-level decoding. Do not add a second resident Transformer as the main model, and do not describe a sequential GRU approximation as exact parallel NCM.
3. **Evaluate the full text path.** Decode predicted codes back through the frozen codec and measure exact reconstruction behavior, semantic/content preservation, generation quality, downstream task quality and resource costs. A low reconstruction loss alone is not evidence of useful language generation.

### Corruption/noise semantics and policy bootstrapping

The original NCM training route uses corruption of conditioning codes while retaining clean target codes. For DC-M's first NCM implementation, the primary noise operation should therefore be defined in the **discrete hierarchical-code space** (for example, mask or replace selected codes), with deterministic seeds and replayable masks. Do not add Gaussian noise directly to tokenizer IDs. Continuous latent perturbation may be evaluated as a separate representation and objective, not assumed to be part of the original NCM algorithm.

Begin with fixed, controlled corruption distributions and schedules to establish a baseline. Save the observed operation → intermediate state → independent evaluator outcome → resource cost trace. Only after that baseline exists should a candidate Noise Policy Controller learn to propose/select its initial corrupted state, corruption distribution/strength, scope/unit, level transitions, iteration count and stopping decision. Increase model control gradually and evaluate each control axis separately before combining them.

The controller's learning objective remains an experiment decision until trace volume and action granularity are known. Compare supervised action imitation, outcome-conditioned ranking/preference learning and bounded policy-gradient/RL variants only where their feedback/evaluator assumptions are satisfied. Do not self-train against an unverified model quality score; evaluator labels and action-reward provenance remain host-owned.

### Single-GRU compatibility and decision gate

The published NCM generator uses a Transformer, while DC-M's native design fixes one shared GRU core across modalities. This is a material architecture difference, not a naming detail. The NCM codec can be treated as a representation layer, but the generator must be adapted and evaluated without creating a second mainline recurrent/Transformer core. In particular:

- Test parallel prediction within each level against a GRU-compatible sequential or grouped-readout candidate.
- Keep text/code/visual modality adapters and task-specific output heads compatible with the one shared core; a level/code prediction head does not imply a second core.
- Do not resize GRU hidden width or mutate parameter shapes during a running job to achieve a scale change. Semantic/code resolution and operation granularity are separate from Adaptive Width; architecture width changes remain checkpoint/job-boundary migrations.
- If no single-GRU adaptation reaches acceptable quality/compute, record the incompatibility and compare bounded alternatives rather than quietly weakening the single-core design rule.

### Initial data, evaluation and checkpoint prerequisites

- Establish a family/source-held-out test set before comparing codec, generator or controller variants. Keep train/valid/test files and hidden evaluator labels separate.
- Define the NCM corpus scope (language, domain, task family, expected sequence lengths and modality) before data collection. Do not automatically reuse the Stage-A code-only corpus or treat its 595/284 train/validation baseline as a general-text NCM dataset; reuse is allowed only for a separately named code-focused NCM experiment with its own split and evaluation.
- Preserve data provenance, individual license review, raw-source hash, transformation recipe, group/split identity and generated-code version.
- Keep observed semantic frames, model predictions, prediction revisions and evaluation-only truth in separate fields and stores.
- Bind each run to base tokenizer identity, codec/encoder/decoder/codebooks, level definitions, generator architecture, corruption policy, resolved config, dataset hashes, source revision, optimizer/controller, RNG and sampler cursor. Test interrupted resume against uninterrupted training and test restore/rollback before a candidate is promoted.
- Compare Byte, BPE, token-level SFT and NCM paths at matched data exposure, non-padding tokens, update steps and compute budgets. Report per-level losses as well as task-family and semantic quality.
- Candidate traces and artifacts are not automatically ingested as training truth. Only independently evaluated outcomes may supervise the controller or enter a later approved dataset.

### Proposed source and artifact boundaries

The following are **proposed future source locations**, not files that exist today:

- `src/ai/native/ncm/representation.py`: multiscale encoder/decoder, residual codebooks, level schema and encode/decode contracts.
- `src/ai/native/ncm/generator.py`: shared-GRU-compatible hierarchical code prediction and per-level output contract.
- `src/ai/native/ncm/corruption_policy.py`: deterministic discrete corruption, operation candidates and replay semantics.
- `src/ai/native/ncm/trace.py`: typed policy/action/outcome trace validation.
- `scripts/train_ncm.py`: explicit tokenizer/codec, generator and controller stages with separate candidate output roots.
- `configs/experiments/ncm/`: versioned experiment recipes; do not bury hyperparameters only in ad-hoc command lines.
- `tests/test_ncm_*.py`: codebook/level invariants, deterministic corruption, codec round-trip, parallel/sequential generator parity where applicable, leakage rejection, resume/restore/rollback and candidate promotion gates.

Keep implementations small and tied to actual ownership boundaries. Do not create every proposed module in advance if the first runnable slice can be expressed through one well-owned module and tests.

### P1-NCM acceptance sequence

1. Freeze current Byte/BPE/token-level baseline identities and an independent test manifest.
2. Train and compare candidate codec variants; reject codebook collapse, poor reconstruction, data leakage or worse end-to-end cost.
3. Freeze a selected codec candidate and test hierarchical-code generator variants under the same single-GRU core.
4. Establish fixed corruption/schedule baselines and trace/replay support.
5. Train the policy candidate on verified action/outcome data; test selected initial state, adaptive scale and early stopping independently.
6. Compare foreground-only inference with bounded foreground/background exploration. Background work must remain interruptible and quota-bounded.
7. Promote only after independent holdout benefit, stability, recovery and resource gates pass. Existing active checkpoints and tokenizer IDs remain unchanged otherwise.

## Model-directed noise control and scale curriculum (research proposal, 2026-11-21)

This is an exploratory extension around the planned NCM hierarchy, not a claim
that the cited NCM paper itself defines a diffusion process. Keep the learned
multiscale semantic representation and the noise-manipulation mechanism as
separable components until experiments show that they should be coupled.

### Objective

Make the model learn not only how to refine a corrupted/noisy representation, but
also which initial state to start from, what corruption/noise distribution and
strength to use, at what granularity to operate, when to stop, and when to change
the operation scale. For the NCM code hierarchy, the primary initial state is a
replayable discrete corrupted-code state; continuous latent noise is a separate
experimental representation. The target is model-controlled initialization and
iterative operations rather than a permanently fixed externally selected schedule.
The NCM paper itself does not specify this adaptive controller; it is an additional
DC-M research proposal.

### Scale-changing curriculum

Expose the model to a curriculum that progressively expands the unit or spatial /
sequence extent affected by a noise operation:

1. Begin with small, local units so the model can observe the effect of a
   controlled change.
2. Increase the operation unit in stages, eventually covering larger coherent
   regions or representations. Record the exact unit size, scope and affected
   structure at every stage.
3. Include transitions between scales, not only fixed-scale examples, so the
   model must recognize what changes when the operation moves from local to
   larger units.
4. Evaluate whether the model learns scale-independent control and transfer to
   unseen unit sizes, rather than memorizing a finite set of predefined scales.

The curriculum must define what "unit" means for each representation (for
example, token span, latent group, spatial patch or semantic chunk). Do not
conflate increasing the operation's scope with increasing noise magnitude:
scope, magnitude, distribution and schedule are separate control variables.

### Interruptible and adaptive operation

The model should be able to:

- stop an operation early when its current state is sufficient or further
  manipulation is predicted to reduce quality;
- continue, resume or roll back from a recorded intermediate state;
- change operation granularity or strength during a run;
- compare alternative operation paths and select one based on observed
  intermediate results.

Record each operation as a trace containing initial state/seed, noise
distribution and magnitude, affected scope/unit size, operation count,
intermediate state references, stop/continue decision, reason, evaluator
result and resource cost. The model's self-assessment is a proposal; external
quality/evidence evaluators remain independent.

### Foreground/background iterative control

Use the shared-model duplex concept as a scheduling opportunity, not as a
requirement for a second resident model:

- Foreground work performs the current task and consumes or evaluates the
  currently selected representation.
- Bounded background work explores alternative initial noise states, scales,
  strengths or operation sequences.
- Results are compared against the same task objective and resource budget.
  Only useful, verified candidates are promoted to the foreground path.
- Background exploration must be interruptible and must not block foreground
  progress or bypass host quotas.

Repeated cycles should let the model update its choice from observed outcomes.
The intended progression is from externally fixed noise initialization toward
the model selecting an appropriate **starting noise state** and then controlling
subsequent operations itself.

### Required controls and ablations

Keep the following independently observable and adjustable: initial noise
state/seed, distribution, magnitude, operation scope, scale transition,
iteration count, stop criterion and foreground/background budget.

Compare at minimum:

- fixed initial noise and fixed schedule;
- model-selected initial noise with otherwise fixed operations;
- adaptive stop/continue with fixed initial noise;
- adaptive scope/scale with fixed magnitude;
- combined model-controlled initialization and operation policy;
- foreground-only versus bounded foreground/background exploration.

Use identical data splits and compute budgets where comparisons require them.
Measure task quality, calibration of stop decisions, reconstruction or
generation consistency, transfer to unseen scales, failure recovery, latency,
memory and total compute. Test whether a larger operation unit actually improves
generalization; do not assume that it does.

### Adoption gates and current status

1. Define representation-specific noise semantics and deterministic replay.
2. Establish fixed-noise/fixed-schedule baselines.
3. Implement traceable intermediate states and interrupt/resume/rollback.
4. Train and evaluate scale selection and early-stop decisions independently.
5. Evaluate model-selected initial noise state under equal-compute held-out tests.
6. Add bounded duplex exploration and measure whether it improves quality or
   search efficiency over foreground-only operation.
7. Adopt only components with repeatable held-out benefit and no unacceptable
   regression in stability, compute or recovery.

This remains a research proposal. It does not imply that current NCMInferencePath
or the current TinyCharGRU performs diffusion, predicts noise states, or has
learned adaptive noise control. Existing checkpoints and tokenizer IDs are not
changed by this plan.

## Decision record: NCM scope boundary (2026-11-21)

- **NCM source model:** learned multiscale residual-VQ representation plus a hierarchical generator objective. The original reference uses a Transformer; DC-M must adapt and test it under the single shared-GRU constraint.
- **Existing runtime adapter:** `src/ai/duplex_inference.py:NCMInferencePath` and `TinyCharGRU.generate_ncm()` implement heuristic inference-time stage planning/refinement only.
- **Separate H-Net candidate:** `src/ai/native/hnet_lite.py` and `scripts/train_hnet_lite.py` are an H-Net-inspired sequence experiment, not NCM codec/generator parity.
- **Separate semantic candidate data:** `src/ai/native/semantic_learning.py` produces whole-text prediction, observed-semantic and prediction-revision records; it does not connect an NCM objective into active SFT loss.
- **Not implemented as of this decision:** NCM residual codebooks/codec, learned hierarchical generator, discrete noise-policy controller, model-selected initial corrupted state and adaptive scale/stop policy. No claim of NCM training completion is made by this plan.

The detail in this document is the NCM design/learning specification. Global ordering remains in `docs/2026-11-13_master-implementation-plan.md`; current runtime facts remain in `docs/ACTIVE_PATH.md`; learning artifact placement follows `learning/README.md`.

## References for the NCM learning route

- *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation* (arXiv:2610.14162): https://arxiv.org/abs/2610.14162
- NCM reference implementation: https://github.com/HazyResearch/ncm
- H-Net reference implementation: https://github.com/goombalab/hnet

The NCM paper is a research reference, not evidence that DC-M's shared-GRU adaptation or model-directed corruption controller already works. Evaluate the DC-M-specific adaptation independently.

## Answer-visibility and word-to-local curriculum (proposal, 2026-11-21)

This is a task-supervision curriculum layered over the NCM representation/generator
track. It is not part of the original NCM paper and must not be conflated with
discrete-code corruption or the later model-controlled noise policy.

### Two independent curriculum axes

**A. Segmentation granularity**

1. **Word-unit stage:** begin with one lexical/morphological word as the smallest
   supervised unit. Preserve the surrounding sentence/document context and store
   byte offsets, source span, language and segmenter identity/version. The target is
   to align, reconstruct or classify the word in context, not to train isolated
   dictionary lookup.
2. **Local-unit stage:** combine adjacent words into coherent local spans such as
   phrases, clauses or short semantic units. Preserve boundaries and overlap/context
   links so local reconstruction does not erase dependencies across spans.
3. **Mixed-resolution stage:** mix word and local spans, then expose transitions
   between them. The model must learn when a local span is sufficient and when it
   needs finer word detail or broader context.

The existing ByteTokenizer remains the byte-level base. Segmentation is stored as
versioned span metadata and supervision masks; it does not silently change token IDs
or rewrite the tokenizer vocabulary. Japanese segmentation must use a declared
morphological/linguistic segmenter or curated spans; whitespace splitting is not a
valid Japanese word tokenizer. Every derived span retains source offsets and
family/source lineage.

**B. Answer visibility**

Each task example has one evaluator-owned target and two model-facing variants:

- **Answer-visible:** provide a verified reference answer or worked example as
  context. The supervised target must test a distinct operation (e.g. explanation,
  correction, comparison, transformation or next-step reasoning), not reward
  copying the supplied answer verbatim.
- **Answer-hidden:** omit the answer from model input. The reference target remains
  available to the loss/evaluator pipeline, but the answer and evaluator labels are
  not serialized into model-facing context.

The two variants are mixed within each curriculum stage. Let s_hat be a smoothed,
independently evaluated success rate for the relevant task-family and unit scale.
The answer-visible sampling probability should increase as success falls and
decrease as success rises:

    p_visible = clamp(p_floor + gain * (1 - s_hat), p_floor, p_ceiling)

The answer-hidden probability is 1 - p_visible. Keep a non-zero answer-hidden
floor even when success is low, so the model does not become dependent on hints.
Do not tune this ratio from model self-confidence or training loss alone. Use a
held-out host evaluator, a smoothed per-family estimate (e.g. Beta-binomial
posterior), minimum sample count and bounded update cadence. If the evaluation
window is too small or unavailable, retain the previous schedule rather than
reacting to noise.

This is a curriculum proposal, not a fixed numeric ratio. Determine p_floor,
p_ceiling, gain, minimum evidence and update cadence through an ablation against
fixed 50:50, answer-visible-only and answer-hidden-only controls. Report success
separately for visible/hidden variants and by task family; aggregate success must
not conceal a collapse in the answer-hidden route.

### Order and promotion

1. Establish the word-unit baseline with a fixed answer-visible/answer-hidden mix.
2. Increase answer-hidden exposure only when independently evaluated hidden-answer
   success improves without degrading answer-visible quality.
3. Introduce local spans after word-boundary reconstruction/alignment is stable.
4. Mix word and local spans and adjust answer visibility using the per-family
   held-out success estimate.
5. Test unseen sources, unseen templates and boundary perturbations. Promote a
   curriculum change only when the hidden-answer path improves or remains stable
   under matched data/compute budgets.

The NCM codec/generator's clean-code targets and corrupted-code inputs remain
separate from answer visibility. Do not leak answer-bearing text into the corrupted
conditioning state for an answer-hidden example. The independent evaluator retains
the answer and source truth. Keep all variants of one source/template family in the
same split.

### Research basis and limitations

- Bengio et al., *Curriculum Learning* (ICML 2009): motivates an ordered sequence
  of training distributions, from simpler units/tasks toward richer ones. It does
  not establish that this exact word-to-local schedule is optimal.
  https://doi.org/10.1145/1553374.1553380
- Bengio et al., *Scheduled Sampling for Sequence Prediction with Recurrent Neural
  Networks* (NeurIPS 2015): motivates gradually reducing reliance on ground-truth
  previous tokens to narrow train/inference mismatch. It is not identical to
  answer-visible/answer-hidden sampling.
  https://arxiv.org/abs/1506.03099
- Matiisen et al., *Teacher-Student Curriculum Learning* (2017/2020): supports
  selecting task/subtask exposure from observed learning progress and revisiting
  areas where performance regresses. Use this as the basis for per-family schedule
  feedback, not as proof that answer visibility should follow one exact formula.
  https://arxiv.org/abs/1707.00183
- Duckworth et al., *Parallel Scheduled Sampling* (2019): a possible parallel
  sequence-training comparison for the shared-GRU route.
  https://arxiv.org/abs/1906.04331
- Huszár, *How (not) to Train your Generative Model: Scheduled Sampling, Likelihood,
  Adversary?* (2015): documents theoretical objections to scheduled sampling.
  Therefore scheduled sampling is a comparator/inspiration, not an assumed
  correctness guarantee.
  https://arxiv.org/abs/1511.05101

The proposed schedule requires its own held-out ablation. It is not implemented in
ncm_training.py yet, and no training data has been transformed by it.
