# DC-M Knowledge-Boundary Learning & Calibration Plan (2026-12-08)

> **Status: PLAN / RESEARCH CANDIDATES ONLY.** This document records four selected research candidates and a cross-cutting calibration design. No model weights, active checkpoint, runtime path, dataset split, reward policy, or execution permission is changed. Global phase order and acceptance gates remain owned by `docs/2026-11-13_master-implementation-plan.md`.

## 1. Purpose and boundaries

Build a system that distinguishes:
- **Knowledge boundary (K):** whether the model can answer from its internal/parametric knowledge.
- **Evidence boundary (E):** whether available memory, conversation history, retrieved documents, and external sources sufficiently support the answer.
- **Capability boundary (C):** whether the current model, tools, and allowed compute can solve the task.

These are separate state estimates, not one averaged confidence score. The action policy may answer, retrieve, ask for clarification, continue reasoning, provide a supported partial answer, or abstain.

This track does not replace H-Net, NCM, GraphPlan, TaskTree, SRL, or the existing host permission boundary. GraphPlan/SRL may consume typed estimates and measured costs; Host remains authoritative for hard limits, tool permissions, verification, and writes.

## 2. Selected research candidates

All four are research/implementation candidates, not adopted runtime algorithms. Reproduce or adapt only after source/license/compute audit and controlled comparison.

### 2.1 CRaFT — knowledge-flow-aware refusal data construction

Paper: Zhu et al., *Utilize the Flow before Stepping into the Same River Twice: Certainty Represented Knowledge Flow for Refusal-Aware Instruction Tuning*, AAAI 2025. DOI: https://doi.org/10.1609/AAAI.V39I24.34812  
Official code: https://github.com/opendatalab/CRaFT

- Study both static conflict (similar samples with incompatible answer/refusal supervision) and dynamic conflict (the model's knowledge changes during SFT while refusal labels remain stale).
- Reproduce its two-stage process: probe correctness/certainty, then rehearsal training to estimate knowledge flow before constructing refusal-aware data.
- Keep correctness labels and response-certainty features separate. A certainty signal is not automatically a calibrated probability.
- Re-evaluate stale refusal labels after model/data/checkpoint changes; do not assume a prior unknown label remains valid forever.
- Export candidate data with model/checkpoint/tokenizer fingerprint, task/source/template lineage, probe method, verifier identity, and label revision.
- Gate: lower over-refusal without reducing answerable-question accuracy; report per-family results and independent holdouts.

### 2.2 DTA — internal knowledge × retrieved evidence alignment

Paper: Sun et al., *Divide-Then-Align: Honest Alignment based on the Knowledge Boundary of RAG*, ACL 2025. https://aclanthology.org/2025.acl-long.561/  
Official code: https://github.com/JiananXie/Divide-Then-Align

- Preserve its four-quadrant distinction between model-internal knowledge sufficiency and retrieved-evidence sufficiency.
- Build preference examples for answer-from-model, answer-from-retrieval, combine, and abstain when both are insufficient/unreliable.
- For DC-M, treat NCM memory, conversation history, and external retrieval as distinct evidence channels with provenance, freshness, and correlation groups. Do not equate retrieved text existence with sufficient evidence.
- Adaptation to NCM/history is a DC-M extension, not a result claimed by the original DTA paper.
- Gate: reduce unsupported answers and over-refusal under clean, noisy, missing, stale, and contradictory retrieval conditions.

### 2.3 CaRL — capability-boundary learning from futile reasoning

Paper: Guan et al., *Knowing When to Quit: Diagnosing and Training LLMs to Abort Futile Reasoning*, Findings of ACL 2026. https://aclanthology.org/2026.findings-acl.830/  
Official code: https://github.com/icip-cas/Knowing-When-to-Quit

- Reproduce capability-aligned reward shaping and hindsight refusal augmentation.
- Convert failed reasoning traces into refusal supervision only after classifying the failure cause.
- Do not label a task as beyond capability if it was actually solvable with missing context, retrieval, a permitted tool, or an available compute route.
- Keep task families and capability conditions explicit; initial paper evidence is concentrated in structured reasoning tasks and must not be generalized to all dialogue/software tasks.
- Gate: reduce futile reasoning and compute per correct solution while preserving answerable-task accuracy; measure false early-abstention and missed successful continuation.

### 2.4 KARL — evolving knowledge-boundary-aware RL

Paper: Gao et al., *KARL: Mitigating Hallucinations in LLMs via Knowledge-Boundary-Aware Reinforcement Learning*, arXiv:2604.22779. https://arxiv.org/abs/2604.22779

- Reproduce the within-group response statistics used for knowledge-boundary-aware rewards and the two-stage RL strategy: boundary exploration, then abstention calibration.
- Preserve the distinction between correct answers, incorrect answers, and guided abstention; explicitly monitor the abstention trap.
- The original method uses benchmark correctness/outcome information. Do not describe it as fully unsupervised or assume its reward can identify truth on arbitrary live queries without outcome labels.
- Keep knowledge-boundary estimates conditional on model/checkpoint, task family, and evaluation distribution.
- Gate: improve the accuracy–hallucination trade-off without collapsing coverage or increasing over-refusal; evaluate in-distribution and OOD separately.

## 3. Calibration — shared probability interface, not another refusal model

Calibration maps raw model/system signals to empirically meaningful probabilities. It does not itself make the base model more accurate and does not prove an individual answer true.

For example, among a sufficiently large set of predictions assigned 0.8 correctness probability, approximately 80% should be correct. Calibration must be checked on held-out verified outcomes.

### 3.1 Keep distinct targets

Never collapse these into one generic confidence:
- `p_answer_correct`: probability that the answer/claim is correct.
- `p_evidence_sufficient`: probability that the available evidence supports the requested answer to the required standard.
- `p_action_success`: probability that a proposed action (retrieve, execute a verified tool, continue reasoning, etc.) will achieve its specified goal.
- `p_continue_gain`: probability that another reasoning/compute step will materially improve the answer, if this target can be labelled reliably.

K, E, and C are state dimensions; the probabilities above are outcome estimates conditional on those dimensions and a specific action. They must not be averaged into a single K/E/C score.

### 3.2 Candidate raw features

Use observable features only when available and record their provenance:
- length-normalized sequence log-probability, token entropy, top-1/top-2 margin, or prefix-logit signals;
- answer stability across independent sampling seeds / semantic answer clusters;
- claim-level verifier verdicts (supported / contradicted / unknown) and independent evidence coverage;
- evidence relevance, freshness, source reliability, contradiction, and correlation-group counts;
- task family, answer mode (closed-book / memory / RAG), tool availability, model/checkpoint/tokenizer fingerprint, and verifier version;
- reasoning progress / repeated failure / validated intermediate results for capability estimates.

Model-verbalized confidence may be retained as one raw feature for ablation, never treated as ground truth or as a calibrated probability by itself. Hidden-state features are optional and only valid where the actual model interface exposes them.

### 3.3 Calibration methods and default order

1. **Logistic / Platt calibration (default first baseline):** fit a small mapping from one or a few raw scores to correctness probability. It is low-complexity and suitable for initial limited data; it cannot recover information absent from the raw features.
2. **Temperature scaling:** use for logits of a defined classification task. It calibrates class probabilities but does not automatically calibrate free-form semantic answer correctness.
3. **Isotonic regression:** compare when enough calibration examples exist and the score-to-outcome relationship is monotonic but non-logistic. It is flexible and can overfit small calibration sets; retain a simpler baseline.
4. **Feature fusion:** only after single-signal baselines. Use regularized logistic calibration first; add complexity only if independent holdouts improve probability quality and decision utility.
5. **Conformal / risk-control layer:** optional later layer for set/coverage or selective-risk guarantees under stated assumptions. It is not interchangeable with probability calibration. Standard conformal guarantees rely on exchangeability; distribution shift can invalidate them.

Calibration is fitted separately for materially different task families, model/checkpoint lineages, answer modes, and verifier versions when data supports the split. If there is too little data for a subgroup, return `unavailable/uncalibrated` or use a validated broader fallback; do not manufacture a precise probability.

### 3.4 Data protocol

- Preserve train / calibration-fit / threshold-validation / untouched-test roles. With small data, use out-of-fold predictions to avoid fitting and evaluating the calibrator on the same examples.
- Split by source, repository, problem/template family, paraphrase cluster, and time where relevant. Near-duplicates must not cross splits.
- Labels must come from deterministic task evaluators, verified tool outcomes, source-backed claim audits, or independent human review. A model's own confidence, self-approval, or same-family consensus is not independent ground truth.
- Keep raw score, calibrated probability, binary/multi-class outcome, verifier/source, sample ID, task family, model/checkpoint/tokenizer hash, calibration artifact version, and timestamp/provenance.
- Recalibrate after material checkpoint, tokenizer, prompt, retrieval corpus, verifier, or task-distribution changes. Monitor drift; unlabeled input similarity alone cannot establish that correctness calibration still holds.

### 3.5 Metrics

Report together:
- **Brier score** and **negative log-likelihood (NLL):** probability quality / penalty for confident errors.
- **ECE** with binning details and a reliability diagram: average confidence–accuracy gap. ECE depends on binning and sample size, so never report it alone.
- **Calibration intercept/slope** where appropriate.
- **AUROC/AUPRC:** ranking/discrimination, not calibration.
- **Risk–coverage curve / AURC:** error among answered examples as coverage changes.
- **Coverage, over-refusal, false-answer rate, evidence-sufficiency accuracy**, and action-specific success.
- **Compute/token/latency per correct answer** and retrieval budget, so calibration does not optimize correctness while hiding excessive cost.
- Bootstrap confidence intervals and per-task-family / per-source / per-model breakdowns.

### 3.6 Decision use

The calibrated probabilities are inputs to a decision policy, not hard-coded universal thresholds. Compare expected utility of answer, retrieve (including multiple budgets), ask, continue, partial answer, and abstain using task-specific failure cost and measured action cost. A low probability should trigger the cheapest useful information-gathering action where possible, not automatic refusal.

For multi-claim answers, retain claim-level verdicts and provenance, but also calibrate answer-level correctness directly. Do not multiply claim probabilities as if claims were independent. If one unsupported claim would invalidate the whole answer, evaluate the whole-answer risk explicitly.

## 4. Existing DC-M assets and non-duplication rules

Source audit found relevant existing components:
- `src/foundations/learning/evidence_weighting.py:SourceReliabilityLedger`: Beta-posterior reliability for sources, updated only by verified outcomes. This is source reliability, not answer correctness calibration.
- `BayesianEvidenceAccumulator`: correlation-aware hypothesis probability from evidence likelihood ratios. This is an evidence posterior under its stated assumptions, not a fitted empirical calibration map.
- `estimate_fast_evidence_weights`: bounded relative SFT loss multipliers, not probabilities.
- `LearningRewardLedger` / Learning Signal IR / `ResourceFeedbackController`: preserve their existing reward, verified quality, and resource-cost responsibilities; do not turn reward balances into confidence or add a second reward ledger.
- Existing P1 language curriculum already records confidence/calibration metrics. P5 Effective Neuron quality-aware threshold calibration concerns activation/topology thresholds, not output correctness probabilities.
- Reuse `VerifiedToolTraceStore`, TaskTree, Workbench evidence/provenance, existing evaluation reports, and checkpoint manifests as appropriate. Do not create a parallel task lifecycle, evidence store, source ledger, or resource governor.

A small versioned calibration artifact may be added alongside evaluation/checkpoint lineage when implementation begins. It must identify its target, model and data fingerprints, feature schema, fit split, calibration method, metrics, threshold policy, and validity scope.

## 5. Proposed staged implementation and acceptance gates

### CB-0 — schema and baseline audit
- Map current evaluator outputs, tool traces, evidence records, checkpoint fingerprints, and P1/P5 calibration-related code.
- Define typed K/E/C state observations and the separate probability targets above.
- Produce baseline reliability diagrams and Brier/NLL/ECE/risk-coverage on held-out tasks before adding a calibrator.

### CB-1 — post-hoc calibration baseline
- Add an offline evaluation-only logistic calibrator for one target at a time.
- Compare raw score, verbal confidence, sequence likelihood / entropy where available, and verifier/evidence features.
- Save versioned calibration artifacts and reports; no active runtime routing changes.

### CB-2 — DTA evidence-quadrant evaluation
- Build clean/noisy/missing/stale/contradictory retrieval cases across internal knowledge, NCM/history, and external retrieval.
- Measure evidence sufficiency separately from final answer correctness.

### CB-3 — CRaFT data-flow reproduction
- Reproduce static/dynamic conflict detection on a candidate checkpoint and isolated candidate data.
- Keep active SFT splits and checkpoints unchanged until explicit promotion gates pass.

### CB-4 — CaRL capability-boundary reproduction
- Start with bounded, objectively evaluable reasoning task families.
- Classify failures into knowledge, evidence, reasoning capability, missing context, unavailable tool, and resource limitation before generating hindsight refusal labels.

### CB-5 — KARL two-stage RL reproduction
- Requires a stable verifier, sufficient labelled groups, CB-0/CB-1 baseline, and isolated candidate checkpoint.
- Test boundary exploration and abstention calibration separately; gate against abstention collapse and answer-accuracy regression.

### CB-6 — GraphPlan/SRL decision integration (later)
- Consume calibrated estimates and measured action costs; keep policy thresholds task/risk-specific.
- Host continues to enforce hard limits, permissions, approval, and verified outcomes.
- Integrate only after offline decision-table replay demonstrates benefit over fixed baselines.

### Acceptance
- Accuracy and coverage are reported together; over-refusal and false-answer rates do not regress beyond predeclared bounds.
- Probability quality improves on untouched holdouts (Brier/NLL and reliability plots; ECE with binning and uncertainty intervals).
- Decision utility / risk–coverage improves against raw-score and fixed-threshold baselines.
- OOD, temporal drift, retrieval corruption, model-version changes, and small-sample cases are explicitly tested.
- No candidate is promoted based only on its own confidence, same-family consensus, or calibration-set performance.

## 6. Research references

- CRaFT (AAAI 2025): https://doi.org/10.1609/AAAI.V39I24.34812 ; https://github.com/opendatalab/CRaFT
- DTA (ACL 2025): https://aclanthology.org/2025.acl-long.561/ ; https://github.com/JiananXie/Divide-Then-Align
- CaRL (Findings of ACL 2026): https://aclanthology.org/2026.findings-acl.830/ ; https://github.com/icip-cas/Knowing-When-to-Quit
- KARL (arXiv 2604.22779): https://arxiv.org/abs/2604.22779
- Know Before You Fetch (2026): https://arxiv.org/abs/2606.29959
- Semantic calibration (ICLR 2026): https://openreview.net/forum?id=0sCyk9Tr5J
- CAP (ACML 2025): https://proceedings.mlr.press/v304/tayebati26a.html
- CLAIM-CAL (2026): https://link.springer.com/article/10.1007/s44163-026-02240-w
- Confidence-interval calibration for selective risk control (2026): https://www.mdpi.com/2571-905x/9/5/109

**Status:** Design/plan only. No implementation, training, benchmark, checkpoint promotion, or active inference policy change is claimed.
