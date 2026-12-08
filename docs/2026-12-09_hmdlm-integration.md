# HMDLM implementation and integration plan (2026-12-09)

## Decision

**HMDLM replaces the planned NCM learned representation/generator path and the HDLM / HC-DLM / H-CDLM architecture-selection sweep.** It is the single primary hierarchical masked-diffusion candidate for the next Native generation track.

This is a direct architecture replacement, not an additive NCM+HMDLM stack:
- Remove the planned Residual-VQ multiscale codec, codebooks, frozen-codec generator, and NCM discrete-corruption/scale controller.
- Do not implement or retain HDLM as a competing semantic-vocabulary hierarchy.
- Do not run the former HDLM / HC-DLM / H-CDLM comparison matrix as the active plan.
- Keep ordinary Byte/BPE tokenizers and current token-level SFT as independent baselines.
- Keep H-Net as an optional structural segmentation/encoder-decoder mechanism; it is not the HMDLM hierarchy and is not a prerequisite for the first HMDLM baseline.
- Keep GraphPlan as the owner of hard task dependencies and execution readiness. HMDLM hierarchy levels are probabilistic token-position priorities, not a dependency scheduler.

The old NCM/HDLM decisions remain historical evidence only. They must not be treated as current implementation requirements.

## Evidence boundary

Primary paper: Parul Gupta et al., *Hierarchical Masked Diffusion Language Models*, arXiv:2610.29255 (2026-10-21), https://arxiv.org/abs/2610.29255.

The paper's core method jointly corrupts token identities and per-position hierarchy labels. Reverse denoising uses two prediction stages:
1. Predict a hierarchy-level distribution for masked positions.
2. Predict token identities conditioned on the updated hierarchy state.

A level-specific reveal schedule biases which positions are restored earlier. The hierarchy is a task-dependent priority label attached to each sequence position. It is not a semantic-cluster vocabulary, residual-code depth, H-Net chunk depth, or dependency DAG.

The paper evaluates language modeling, WikiHow and Sudoku. The reported experiments do not establish a universal hierarchy-labeling method for arbitrary tasks, a multi-billion-parameter result, or an inference-speed advantage. The two-stage reverse step adds compute. The reveal schedule is a soft probabilistic preference, not a hard prerequisite guarantee.

No verifiable official HMDLM implementation repository was identified in the research pass. The initial DC-M path is therefore a paper-based reproduction with explicit equation/config/test traceability, not a port of an official codebase. Recheck the paper's code-release status before implementation begins.

## Target architecture

### Data and hierarchy contract

Each training position carries:
- token ID and padding/validity mask;
- task-specific hierarchy label in `[0, K)`;
- source of the label (dataset annotation, deterministic derivation, or model/host proposal);
- label-generation version and confidence/validity metadata where applicable.

Hierarchy labels must be derived without using hidden evaluation answers or future information unavailable at inference. Start with deterministic, reproducible labelers:
- language: frequency/rarity-derived labels, with train-split-only statistics;
- structured tasks: domain-defined readiness/constraint-propagation rounds where labels are observable from the task state;
- code/task planning: optional projection from GraphPlan dependency metadata, only when the dependency graph is explicitly available at inference.

Do not force one labeler across unrelated task families. Preserve the labeler identity in every run manifest. Unknown or ambiguous positions must have an explicit policy; never silently invent a hierarchy label.

### Forward corruption

Implement the paper's joint token/hierarchy corruption process with deterministic RNG, replayable masks and exact timestep/level schedules. Keep PAD and special-token behavior explicit. Corruption must affect model inputs only; clean token and hierarchy targets remain separate.

### Reverse denoising

At each reverse step:
1. Run the denoiser on the current token-plus-hierarchy state.
2. Predict hierarchy distributions for eligible masked positions.
3. Apply the configured per-level reveal schedule to form the updated hierarchy state.
4. Condition token prediction on that updated hierarchy state.
5. Reveal selected token positions and record the resulting state identity.

The two heads may share the denoiser representation, but their outputs and losses remain separately observable. The implementation must preserve the paper's ordering: hierarchy update precedes token prediction for the same reverse step.

### Backbone boundary

HMDLM requires full-context masked-sequence denoising. A causal autoregressive GRU pass is not automatically equivalent and must not be used as a drop-in backbone without demonstrating bidirectional context behavior.

Use a narrow denoiser interface so the HMDLM objective is independent of the mixer:
- first reproduce a small paper-aligned bidirectional Transformer reference;
- then compare a compatible bidirectional Mamba / DiffuMamba-H denoiser as a separate backbone replacement;
- assess H-Net-wrapped or H-Net-chunked denoisers only after the plain HMDLM baseline is stable.

Do not add a second resident model by default. Reference/reproduction models remain non-resident candidates until the existing Native quality, resource, state and promotion gates pass. Do not claim that a causal TinyCharGRU or current HNetLite already implements HMDLM.

## Cache and state-reuse constraints

HMDLM is bidirectional masked denoising, not causal autoregressive decoding. A token's visible context can change when another position is unmasked or remasked, so causal prefix K/V or recurrent state cannot be reused wholesale.

- Recompute the denoiser state whenever the input token/hierarchy state or mask pattern changes, unless an exact invariance proof supports partial reuse.
- Cache only immutable conditioning or proven unchanged regions. A cache key must bind model/checkpoint revision, tokenizer revision, hierarchy labeler/version, denoising timestep, token-mask identity, hierarchy-mask identity, conditioning identity, sequence/chunk layout and dtype/device contract.
- Invalidate entries on any change to those identities. Approximate similarity is not a correctness key.
- The existing `KVStateCache` is a bounded generic object cache; it is not a Transformer K/V cache layout or an HMDLM denoising-cache protocol. External Qwen llama.cpp state is unrelated.
- Bidirectional Mamba state is not interchangeable with causal recurrent decode state. DiffuMamba-H and H-Net cache reuse must be proven under the exact denoising update order.
- H-Net chunk-boundary reuse is permitted only if boundaries are frozen for the sample or the cache is keyed to the exact boundary version; refreshing boundaries invalidates dependent representations.

Cache reuse is a later optimization after the fixed-step correctness baseline. It must be compared against full recomputation with identical output quality and measured end-to-end cost.

## Implementation sequence

### H0 — paper and equation lock
- Extract the exact forward/reverse equations, reveal schedules, hierarchy-head/token-head dimensions, losses, special-token handling and training settings from the paper.
- Build a paper-to-code traceability table. Any detail not specified by the paper is marked as a DC-M design choice and ablated.
- Recheck official code/artifact availability and license. Do not infer a code release from a paper's planned-release statement.

### H1 — data, provenance and deterministic replay
- Pass the common P1 source/license, family-disjoint train/valid/test, independent holdout, manifest/hash, deterministic run identity, resume-equivalence, restore/rollback and resource-preflight gates.
- Preserve hierarchy labels and their derivation provenance in a separate typed field.
- Ensure no evaluator-only answer, hidden label or target-derived future state leaks into model input or hierarchy assignment.
- Add exact replay tests for corruption masks, timestep schedules and labeler outputs.

### H2 — minimal HMDLM reproduction
- Implement joint token/hierarchy forward corruption.
- Implement shared denoiser representation with separate hierarchy and token prediction heads.
- Implement the two-stage reverse update in the exact order above.
- Add loss decomposition and per-level diagnostics.
- Start with a small synthetic structured task where correct hierarchy labels and expected reveal behavior are fully known, then a small language subset.

### H3 — paper-aligned baseline and validation
- Reproduce the paper's relevant small-scale settings as closely as available resources allow.
- Compare against ordinary MDLM and current Byte/BPE token-level SFT using matched data, tokenizer, model budget, training tokens, seeds and evaluation.
- Report token PPL / generation PPL where applicable, task exact accuracy, per-level accuracy, hierarchy calibration, MAUVE/diversity where suitable, sequence validity, OOD/long-sequence behavior, NFE, wall-clock, throughput, peak memory and training cost.
- Report model size and all deviations from the paper. A partial reproduction is not a full paper reproduction.

### H4 — DC-M task hierarchy and GraphPlan adapter
- Add task-specific hierarchy labelers behind one typed interface.
- For code/planning tasks, GraphPlan may project dependency depth, readiness, downstream impact and goal relevance into candidate priority labels.
- Hard prerequisites remain enforced by GraphPlan/Host. HMDLM cannot authorize execution or reveal a dependent action as executable before its prerequisites pass.
- Compare paper-style labels, GraphPlan-derived labels and no hierarchy labels on matched tasks.

### H5 — backbone and H-Net ablations
- Compare the paper-aligned bidirectional Transformer with bidirectional Mamba / DiffuMamba-H under the same HMDLM objective, labeler, data and schedule.
- H-Net's structural chunk hierarchy remains separate from HMDLM's position-priority hierarchy. Test H-Net only as an optional front/back structural path after the unchunked baseline.
- Decide whether chunk boundaries are frozen per sample or refreshed per denoising step; measure cache invalidation, variable-length batching and batch imbalance.
- Do not equate H-Net structural depth with HMDLM priority. A structurally shallow position can still have low task priority, and vice versa.

### H6 — promotion / replacement gate
- Promote only after multiple seeds and independent task/source-family holdouts pass quality, calibration, reproducibility, restore, resource and regression gates.
- Require a matched improvement over MDLM and current AR/SFT baselines; report quality and compute separately.
- If HMDLM fails, retain the existing baseline path and record the failure. Do not silently revive NCM or HDLM; any alternative requires a new explicit decision.
- Keep model/checkpoint/tokenizer/labeler/schedule/data/code fingerprints in one immutable run manifest.

## Explicitly out of scope

- Residual-VQ codec, residual codebooks, codec freezing and NCM coarse-to-fine code generation.
- HDLM semantic-cluster vocabulary and its cluster-embedding/GIDD pipeline.
- HC-DLM/H-CDLM architecture sweep.
- HMDLM as a hard task scheduler, proof engine, or execution permission system.
- Automatic conversion of predictions into observed labels.
- Any training-data acquisition or training run before the common P1 gates and explicit execution authorization.

## Current DC-M implementation status at decision time

- No HMDLM model, hierarchy head, joint corruption path, two-stage reverse sampler, HMDLM trainer or HMDLM checkpoint is present in the inspected main branch.
- `NCMInferencePath` was a deterministic prompt-refinement heuristic, not a learned NCM codec. It has been renamed to the generic `IterativeRefinementPlanner`; its existing refinement behavior is not an HMDLM implementation.
- `HNetLite` remains a separate lightweight dynamic-chunking experiment and is not HMDLM.
- This document defines the replacement plan only. It does not claim HMDLM code, training, evaluation or checkpoint promotion is complete.
