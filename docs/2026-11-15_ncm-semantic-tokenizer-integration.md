# NCM / Semantic Learning / Tokenizer Integration Plan (2026-11-15)

> **SUPERSEDED (2026-12-09):** This file is retained as historical design/audit evidence only. The active hierarchical-generation plan is HMDLM in `docs/2026-12-09_hmdlm-integration.md`. Do not execute the former NCM Residual-VQ / codec-freeze / generator / corruption-policy steps or the former HDLM-family comparison route. Current decisions in the master plan and HMDLM document override this snapshot.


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

### 2026-11-29 extension — H-Net × Mamba-3 × NCM / RQ-MoE

**Status: PLAN ONLY.** This is a staged research extension, not an assertion that H-Net/Mamba-3/NCM/RQ-MoE are already integrated or faster in DC-M.

- **Paper-faithful NCM baseline:** reproduce the original multiscale residual-VQ codec and Transformer generator objective as an isolated external/non-resident research reference, including coarse-to-fine level ordering and parallel prediction of positions within each level. It is not a second Native DC-M main model.
- **H-Net + Mamba-3 candidate:** treat H-Net dynamic segmentation and its sequence modules as an independent path. First compare Mamba-3 replacement of H-Net sequence modules while keeping the remaining H-Net structure unchanged. Keep Byte and byte-level BPE baselines. Source/architecture audit and separate reference checks may proceed earlier, but full H-Net Byte/BPE training and formal H-Net↔NCM interoperability remain under the master plan's P4 parallel research gate.
- **Mamba-3 NCM generator candidate:** only after the faithful NCM baseline, test Mamba-3 as an alternative generator backbone. This is an NCM-objective-preserving adaptation, not paper-faithful NCM reproduction. A causal recurrent mixer may introduce within-level position dependencies and destroy NCM's parallel semantics; test parallel readout/independent position prediction explicitly rather than assuming equivalence.
- **RQ-MoE candidate:** test input-dependent residual codebooks as a separate quantizer variant against vanilla RQ at matched residual stage, input, decoder contract and compute. Measure routing, utilization, reconstruction and decoder cost. Do not change residual-level semantics or combine Expert codebooks across stages without a separate loss/compatibility study.
- **Composition order:** compare H-Net-only, NCM-only, H-Net→NCM, Mamba-3 H-Net, Mamba-3 NCM generator, and RQ-MoE quantizer variants with isolated baselines before testing a full stack. Formal H-Net→NCM composition begins only after the P4 H-Net Byte/BPE and NCM interoperability baselines. H-Net chunk hierarchy and NCM residual-code hierarchy may double-compress information; compose only when alignment and held-out quality/compute prove complementarity.
- **Native boundary:** current DC-M single-shared-GRU candidate remains its own baseline. Mamba-3/Transformer experiments are separately versioned reference/accelerated tracks; no second resident mainline model or silent replacement of active GRU/checkpoints.
- **Evidence:** preserve model/code/data/tokenizer/checkpoint fingerprints, per-level code usage and effective rank, chunk boundaries, reconstruction, same-level parallelism, task quality, compute, latency, memory, restore and fallback. Upstream claims are not DC-M results.

See `docs/2026-11-29_integrated-runtime-reasoning-architecture.md` §2 and the master plan's P1-NCM extension.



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

## Selective state reuse and partial refresh (dLLM-Cache × SPA-Cache adaptation, 2026-11-28)

This is a planned inference-efficiency subtrack for the canonical NCM route. It is not part of the original NCM paper and is not yet implemented or validated in DC-M.



### Low-resolution labelled snapshot discovery (2026-11-29)

A low-resolution cache/index may be used to find candidate snapshots by approximate similarity and labels. It is not a second canonical memory/cache manager and must not be confused with the dLLM-Cache/SPA-Cache region-reuse policy above.

- Keep the low-resolution descriptor as a rebuildable derived index; full snapshot and typed evidence remain authoritative.
- Filter/rank candidates by task family, modality, representation level, schema, intent, state revision, importance axes and utility. Importance dimensions remain distinct; rare-but-critical and context-specific records must not be demoted by global frequency alone.
- Similarity is discovery, not proof of state compatibility. Verify model/checkpoint/tokenizer fingerprint, topology/schema, conditioning identity, evidence lineage, integrity and pre/postconditions at full resolution before reuse or restore.
- Keep retention/placement, reuse validity and refresh scope separate. Unknown/stale identity requires refresh or fallback, not optimistic reuse.
- Begin with run-local ephemeral candidates. Persistent snapshot restore waits for the P3 full state bridge, manifest, restart and rollback tests.

### Intended division of responsibility

- **dLLM-Cache-derived region policy — what may be reused:** distinguish stable conditioning/prompt-derived regions from evolving generated-state regions. Define reuse domains for NCM's hierarchical codes and shared-GRU state rather than assuming Transformer KV tensors exist.
- **SPA-Cache-derived update selector — what needs refreshing:** derive a compact proxy from suitable hidden/state features, detect representation drift, and allocate update budgets by level and (where meaningful) recurrent stage. Select only the affected code positions/chunks for partial refresh.
- **DC-M host controller — whether reuse is safe and worthwhile:** select reuse, partial refresh, or full refresh using state identity, drift, confidence, expected quality impact, measured proxy cost, and resource availability. Always retain a conservative full-refresh fallback.

These are complementary roles, not two cache managers to stack blindly. If the dLLM-derived region policy already selects an update region, SPA-derived selection should refine that region or replace its expensive comparison—not repeat the same decision independently.

### Mapping constraints

1. The source methods target diffusion language models and their intermediate/KV states. DC-M's canonical NCM generator is adapted to one shared GRU; its recurrent state and hierarchical code sequence are not equivalent to Transformer KV cache. Reuse only the transferable policy/selection ideas after defining the DC-M state contract.
2. Keep three concerns separate:
   - **Retention/placement:** which records/states remain resident (frequency, recency, predicted reuse, semantic importance, HOT/WARM/COLD and backend placement).
   - **Reuse validity:** whether a prior computation is still valid for the current input, conditioning, model/checkpoint and state version.
   - **Refresh scope:** which levels, chunks or positions need recomputation.
   Frequency is a retention signal, not proof that a cached result is valid.
3. Begin with request/run-local ephemeral cache. Cross-request or persistent snapshots require the P3 state bridge's complete identity, serialization, integrity, restore and rollback contract.
4. Never reuse across a changed model/checkpoint fingerprint, incompatible level schema, changed conditioning identity, invalidated dependency, or unknown state version. Unknown validity must choose refresh, not optimistic reuse.
5. Keep model identity and host policy separate. A learned selector may propose refresh scope, but host-owned quality checks, resource limits and fallback rules remain authoritative.

### Evaluation sequence

1. Audit existing generate_cached paths, recurrent-state cache, KVStateCache, and current NCM inference path; document ownership, key identity, invalidation and actual call sites before adding code.
2. Establish an uncached/full-refresh reference and a region-only reuse baseline after the canonical codec/generator and fixed-corruption path are stable.
3. Add a low-dimensional proxy candidate; measure proxy construction/comparison overhead and drift-detection error against full feature comparison.
4. Compare region-only reuse, proxy-selective refresh, and their composed policy. Avoid double-selection and count all selector/proxy work in total compute.
5. Test state changes, conditioning changes, long generation, level transitions, interrupted runs, stale entries, checkpoint changes and forced full-refresh fallback.
6. Evaluate task/generation quality, exact or semantic consistency, latency (p50/p95), throughput, memory/residency, cache hit/reuse ratio, refresh ratio, proxy overhead, energy/thermal cost where measurable, and recovery correctness.
7. Adopt only if matched-compute held-out results show repeatable end-to-end benefit without unacceptable quality or recovery regression. Otherwise retain the existing cache path or reject the candidate.

### Status and dependencies

- Status: **PLAN ONLY**. No dLLM-Cache/SPA-Cache composition has been implemented or benchmarked in DC-M.
- Start after the canonical P1-NCM codec, shared-GRU generator and fixed-corruption baseline are stable enough to provide a repeatable inference path.
- Persistent cache/restore integration is gated by P3 full state bridge and restart/restore evaluation.
- References: dLLM-Cache (https://proceedings.mlr.press/v306/liu26fi.html); SPA-Cache (https://arxiv.org/abs/2602.02544). Confirm upstream paper revisions, repository behavior and licenses before porting code. Prefer concept-level adaptation over copying implementation.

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

## 2026-11-28 addendum — Residual-VQ collapse prevention and information-retention gates

**Status: PLAN ONLY.** This addendum strengthens the canonical P1-NCM candidate gates. It does not change the active model, tokenizer, checkpoint, provider, training configuration, or runtime path. A codebook metric passing in one run is not a universal mathematical guarantee against collapse.

### A. Required pre-freeze codebook health gate

Apply the following measurements **per residual level/codebook**, not only to the concatenated hierarchy:

- assignment histogram, active-code fraction, dead-code ratio, assignment entropy and perplexity;
- code-vector norms, pairwise similarity/duplicate-code rate, covariance spectrum and effective rank;
- quantization error, commitment/codebook losses, reconstruction error and per-level residual energy;
- code usage and reconstruction quality over time, including after curriculum/data-distribution transitions;
- downstream task quality and recovery on independent source-family/sequence-length holdouts.

Do not require a uniform assignment histogram by default. A skewed empirical data distribution can make non-uniform use appropriate. Diagnose collapse from code under-utilization **together with** poor coverage, rising quantization/reconstruction error, low effective rank, or downstream degradation. Report raw histograms and normalized metrics so a single scalar cannot hide a dead residual level.

### B. Prevention candidates — compare, do not assume

Establish a vanilla nearest-code assignment baseline first. Then compare, as isolated ablations where compatible:

1. balanced/optimal-transport or Wasserstein distribution matching between encoder-feature and codebook assignment distributions;
2. EMA/codebook update variants and dead-code reinitialization/reactivation;
3. stochastic-to-deterministic quantization schedules;
4. whole-codebook / non-stationary adaptation candidates, including SimpleVQ- or NSVQ/TransVQ-inspired update mechanisms where their assumptions fit;
5. Nested Dropout / prefix-level training to test whether coarse levels remain useful independently.

Distribution matching is a candidate regularizer, not a license to force every code to equal frequency. Measure whether it improves coverage without worsening distortion, semantic fidelity, or downstream quality. Any theoretical guarantee must be stated with its assumptions (distribution, dimensionality, optimization and finite-sample conditions); do not describe empirical utilization as a universal guarantee.

### C. Freeze gate — freeze only after the codec passes

Before codec freeze, require:

- all residual levels to pass predeclared dead-code / effective-rank / reconstruction thresholds on multiple seeds;
- no persistent collapse trend during the final training window or after a data/curriculum shift;
- reconstruction and per-level information retention to pass independent holdouts;
- a controlled comparison showing the selected prevention method improves the joint quality/resource objective over the vanilla baseline;
- deterministic encode/decode replay, codebook/version fingerprints, and checkpoint restore.

If a level fails, keep the codec trainable and diagnose/reinitialize/retrain that level; do not freeze a known-collapsed codec. Preserve the failed candidate and its metrics rather than overwriting it. Thresholds must be calibrated from the baseline distribution and declared before the final comparison, not invented after seeing the result.

### D. Representation and segmentation collapse diagnostics

Keep distinct failure modes separate:

- **Codebook collapse:** a small subset of discrete codes receives most assignments.
- **Dimensional/representation collapse:** nominal width remains large while covariance/effective rank or between-example separability shrinks.
- **Residual-level collapse:** later residual levels carry negligible information or are rarely selected.
- **H-Net segmentation collapse:** boundary/chunk-length distributions degenerate, or a small set of segmentation patterns dominates and harms reconstruction/downstream quality.

For H-Net Byte and byte-level BPE baselines, record boundary rate/entropy, chunk-length distribution, segmentation-pattern frequency, reconstruction fidelity and downstream task quality. Compare these independently before NCM↔H-Net composition. Do not treat codebook utilization as a substitute for segmentation diagnostics.

### E. Generator and corruption-policy information-retention gate

After codec freeze, compare clean-code reconstruction/decoding and generator outputs against the frozen codec reference. Track per-level code prediction, semantic/detail retention, long-range dependency tasks, unseen sequence lengths/scales, calibration and stop/continue decisions. Fixed corruption remains the first reproducible baseline; model-controlled corruption/scale policy is a later candidate and must not be allowed to hide codec information loss.

Keep the codec decoder and original source/target references available. Generated or compressed representations are derived candidates, not replacements for canonical source/evidence state.

### F. Shared P1 learning-quality gates

Before any candidate training or promotion, reuse the P1 common gate and add:

- old-task retention and new-task acquisition measured separately on independent task-family/source holdouts;
- pre/post-training regression suite for already validated capabilities, plus transfer to unseen task families;
- checkpoint lineage, tokenizer/vocabulary identity, optimizer/RNG state, deterministic resume and restore/rollback evidence;
- no automatic promotion from a lower validation loss or a single aggregate score.

For any teacher distillation or continual fine-tuning, preserve a frozen reference checkpoint and compare against it on the same old-capability holdouts. Rehearsal, regularization, or mixed-task replay are candidate mitigations only after ablation; do not silently alter the canonical curriculum.

### G. Quantization and retrieval are separate loss boundaries

- Keep a full-precision master checkpoint as the reference. Generate each lower-precision candidate directly from that master; do not use chained quantization as the canonical path.
- Compare BF16/F16 and each quantized format on matched prompts/tasks, including task correctness, calibration/logit divergence, perplexity where applicable, long-context retention, generation stability, latency and memory. Quantization quality is not measured by bit-width or file size alone.
- For memory/retrieval, measure four separate stages: stored source coverage → retrieval recall/ranking → selected context after token-budget trimming → answer/evidence fidelity. Include recall@k, MRR/nDCG where appropriate, source/evidence coverage, truncation/drop reasons and answer correctness. A source present in storage but absent from retrieved or injected context is a retrieval/presentation miss, not model forgetting.

### H. Completion evidence

The P1-NCM collapse/retention gate is complete only when the selected codec candidate has per-level metrics, multi-seed/holdout evidence, deterministic replay/restore, generator/corruption comparisons, and an explicit adopt/reject/defer decision. Until then, NCM remains candidate-only; current NCMInferencePath and HNetLite do not satisfy this gate.


## 2026-11-29 unified H-Net × NCM representation and residual contract

**Status: PLAN ONLY.** Detailed sequence and acceptance gates: `docs/2026-11-29_unified-hnet-ncm-burn-starpu-execution-plan.md`.

- Treat H-Net Encoder, Main Network and Decoder as functional stages of one architecture, not three independent resident models. NCM is the central learned multiscale latent codec/generator connected through a shared latent/boundary contract.
- Preserve separate identities for source token IDs, H-Net chunk/boundary IDs and NCM code IDs. Adapter metadata must retain source length, chunk boundaries, valid masks and reversible source-span mapping.
- Compare independent hierarchy, aligned hierarchy and nested/adaptive hierarchy. H-Net chunking and NCM residual-VQ levels are not equivalent and must not be blindly stacked.
- H-Net residual/bypass is a complementary information path, but not a free-generation shortcut. Codec reconstruction may use encoder residuals for reconstruction supervision. Conditional generation may use residuals only for already observed prompt/prefix spans. Free generation cannot receive target/future encoder residuals.
- Target-side residual detail must be encoded as a generated auxiliary NCM residual-code target or reconstructed by a decoder correction conditioned only on generated NCM codes, generated boundaries and valid prompt context. Train/inference masks must match; add target-residual leakage tests.
- Keep paper-faithful NCM Transformer generation as a separate external reproduction baseline. The Native candidate continues to use the shared GRU unless a separately approved architecture decision changes that invariant.
- Compare H-Net-only, NCM-only, composition without target residual, observed-prefix residual, generated residual-code prediction and generated-code-conditioned correction. Joint fine-tuning follows stable independent baselines only.
- Mamba-3 and RQ-MoE remain separate ablations; do not bundle them into the first H-Net/NCM composition.

## 2026-12-08 addendum — DLM-based hierarchy alternatives and NCM replacement gate

**Status: RESEARCH PLAN ONLY.** The project may replace the Residual-VQ NCM path if another DLM retains the useful hierarchical properties with better quality/compute/complexity. This does not change the existing NCM implementation status, active Native backbone, tokenizer, checkpoint, or P1 dependency gates.

### Candidate families

- **Canonical NCM Residual-VQ:** keep as a reference candidate. Its hierarchy is a learned multiscale residual-code representation; generator predicts levels coarse-to-fine. BSQ/LGQ/LFQ remain quantizer alternatives only inside this codec family.
- **HDLM (NeurIPS 2025):** discrete semantic hierarchy where detailed token IDs map to coarser cluster ancestors; diffusion progressively predicts finer semantic scales. This can preserve semantic coarse-to-fine behavior without assuming a separate Residual-VQ tokenizer, but it does not shorten the sequence at coarse levels as NCM does. Official MIT code is available at https://github.com/zhouc20/HDLM. Its pretrained embedding/GIDD-derived cluster setup must be adapted and evaluated for Japanese, code and DC-M's tokenizer.
- **HC-DLM (2026):** continuous latent is the persistent generative state; discrete token readouts feed back as the scaffold for each next latent update. It addresses joint consistency across parallel token predictions, but its reported LM1B setup uses a single latent token rather than NCM's progressively longer residual-code sequence pyramid. Published language modeling uses 118M sampling parameters excluding embeddings/training encoder and approximately 200.5M complete training parameters; the paper also reports 6M structured-task experiments. Paper: https://arxiv.org/abs/2610.02193 ; code/artifact availability requires a fresh check.
- **H-CDLM / H-CoBit (2026 preprint):** jointly diffuse token representations and coarser semantic-cluster representations, with per-modality samplers/schedules. This may better preserve multiple semantic granularities, but code/reproduction and multimodal generalization remain unverified. Paper: https://arxiv.org/abs/2610.08738 ; repository: https://github.com/matol-16/HCDLM.
- **Cola DLM (2026):** Text VAE + continuous latent sequence + block-causal DiT/Flow-Matching prior + conditional decoder. Retain as a cross-modal latent architecture reference, not an immediate candidate under the 1B device budget: the reported matched-scale regime is around 2B. Paper: https://arxiv.org/abs/2605.06548 ; Apache-2.0 implementation: https://github.com/ByteDance-Seed/Cola-DLM.

### Required comparison and decision

1. First preserve Byte/BPE and current Native text/code baselines. Start only after the P1 common data/provenance/holdout/resume/restore gate.
2. Reproduce small canonical NCM Residual-VQ and discrete MDLM baselines. Then prototype HC-DLM and HDLM separately; include H-CDLM only when its implementation/reproduction assets are accessible. Cola DLM informs continuous-latent and cross-modal interface design.
3. Match model parameter budget (separately report inference-resident and training-only parameters), data exposure, tokenizer/serialization, sequence length, compute budget, seeds and holdouts. Compare actual wall-clock and peak memory, not only denoising-step count.
4. Measure semantic/detail retention, byte/token reconstruction, code AST/test validity, Japanese morphology/Unicode, emotional/style consistency, long-context stability, OOD recovery, hierarchy/cluster utilization, effective rank, cross-position consistency and per-step compute.
5. Test whether coarse representations retain useful information independently of fine detail, and whether refinement adds information without propagating early mistakes. Compare fixed hierarchy first; adaptive depth is a later, separately gated experiment.
6. Do not combine H-Net chunk hierarchy, Residual-VQ levels, HDLM semantic ancestors and continuous latent hierarchy by default. Establish each independently and compose only if matched ablations show complementary information rather than redundant compression.
7. Select the lowest total training + inference cost architecture that passes all critical quality gates. If HC-DLM/HDLM/H-CDLM beats NCM, record a versioned architecture decision and migration contract; do not silently relabel it as NCM.

**Naming boundary:** NCM, HDLM, HC-DLM and H-CDLM are different research methods. Their shared use of “hierarchy” or “diffusion” does not make their state spaces, losses, quantizers or level semantics interchangeable. HDLM/HC-DLM should not be described as drop-in reproductions of NCM's sequence-length compression.


## 2026-12-09 replacement-track clarification

The project goal is to preserve useful properties rather than preserve the NCM name or Residual-VQ mechanism at all costs. The current planned comparison is:

1. **HDLM:** first code-backed reference for a reproducible discrete semantic-hierarchy DLM baseline.
2. **HC-DLM:** strongest current architecture-fit candidate for shared continuous state with token feedback; requires paper-faithful reproduction unless implementation assets become available.
3. **H-CDLM:** multi-granularity candidate when code/reproduction conditions are ready.
4. **Canonical Residual-VQ NCM:** reproducible comparator, not a guaranteed final winner.
5. **PHOTON:** historical adjacent comparison/partial-transfer reference, not the current selected full replacement route.

Compare matched data exposure, tokenizer/input, parameter and compute budgets, independent held-out families, reconstruction/semantic retention, generation quality, actual token/latent positions and forward passes, memory and latency. Freeze/version the winning hierarchy/latent contract before runtime use. Do not stack candidates before independent baselines demonstrate complementarity.

H-Net remains a distinct dynamic-segmentation / hierarchical-tokenization research path. H-Net chunk hierarchy and NCM/HDLM/HC-DLM semantic or latent hierarchy are not interchangeable; composition is a separate ablation.

No replacement has been selected or implemented. This clarification updates the research decision only; active tokenizer IDs, checkpoints, runtime and training configuration remain unchanged.

## 2026-12-09 addendum — DiffuMamba-H denoiser-backbone comparison

**Status: PLAN ONLY.** DiffuMamba-H is added as a backbone candidate under the HDLM/discrete-diffusion comparison, not as a replacement hierarchy.

- Keep the representations distinct:
  - HDLM: discrete semantic vocabulary hierarchy; fine token IDs map to coarse ancestor/cluster IDs, and diffusion transitions move between hierarchy scales before reverse denoising restores finer tokens.
  - Canonical Next-Concept Modeling (NCM): learned multiscale residual-VQ tokenizer; each level encodes the residual left by earlier levels, with progressively longer code sequences. Its generator predicts one level at a time and all positions within a level in parallel.
  - DiffuMamba-H: hybrid bidirectional Mamba/attention denoiser backbone for masked diffusion; it defines neither a semantic cluster hierarchy nor a residual-VQ code hierarchy.
- **Primary experiment:** HDLM Transformer vs HDLM + bidirectional Mamba vs HDLM + DiffuMamba-H. Change only the denoiser backbone; retain HDLM's cluster/ancestor map, corruption process, time conditioning, reverse transition and loss contract.
- DiffuMamba-H reports up to 4.3× long-sequence inference throughput against its Transformer diffusion baseline; the 8.2× figure is for pure DiffuMamba. These results are not HDLM combinations or DC-M measurements. The hybrid's attention layers retain sequence-length-dependent attention cost.
- A DiffuMamba-H × NCM generator is not the primary candidate: it changes NCM's level-conditioned parallel code-generation semantics into a masked-denoising objective unless explicitly redesigned. Any such path is a separately named adaptation and must test level-internal parallelism and matched quality/cost.
- The published NCM method itself is not a masked discrete-diffusion model. DC-M's project-specific corruption/state-control ideas must remain explicitly labeled as adaptations rather than attributed to the NCM paper.
- No hierarchy has been selected or replaced. Code, active tokenizer/checkpoints, training and runtime remain unchanged.
