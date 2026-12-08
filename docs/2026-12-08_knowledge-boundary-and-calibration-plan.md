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

All four are selected research/implementation candidates, not active runtime algorithms. Reproduce or adapt only after source/license/compute audit and controlled comparison.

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
- Know Before You Fetch (2026; comparison only, not preferred default because latency benefit is model-dependent): https://arxiv.org/abs/2606.29959
- Semantic calibration (ICLR 2026): https://openreview.net/forum?id=0sCyk9Tr5J
- CAP (ACML 2025): https://proceedings.mlr.press/v304/tayebati26a.html
- CLAIM-CAL (2026): https://link.springer.com/article/10.1007/s44163-026-02240-w
- Confidence-interval calibration for selective risk control (2026): https://www.mdpi.com/2571-905x/9/5/109

**Status:** Design/plan only. No implementation, training, benchmark, checkpoint promotion, or active inference policy change is claimed.


## 7. Additional selected and held research (2026-12-08)

### 7.1 US-Tuning — selected for comparative reproduction

Paper: Li et al., *Know the Unknown: An Uncertainty-Sensitive Method for LLM Instruction Tuning*, Findings of ACL 2025. https://aclanthology.org/2025.findings-acl.153/

- Two-stage contextual-QA tuning: first improve recognition of knowledge boundaries, then strengthen instruction adherence through causal prompts.
- Treat as a comparative training recipe alongside CRaFT, not as a second live refusal controller.
- Functional overlap: CRaFT also handles refusal-aware instruction tuning and changing knowledge boundaries. Keep separate ablations so any gain can be attributed to certainty/knowledge-flow handling (CRaFT) versus uncertainty/sensitivity and causal-prompt handling (US-Tuning).
- Evaluate answerable accuracy, unanswerable false-answer rate, over-refusal, contextual faithfulness and OOD transfer.

### 7.2 Abstain-R1 — selected for clarification-aware abstention

Paper: Zhai et al., *Abstain-R1: Calibrated Abstention and Post-Refusal Clarification via Verifiable RL*, arXiv:2604.17073. https://arxiv.org/abs/2604.17073

- RLVR rewards correct answers on answerable queries and explicit abstention plus semantically aligned clarification on unanswerable queries.
- Its distinctive target is identifying what information is missing after abstention, rather than emitting a generic refusal.
- Do not build a parallel general abstention RL stack beside KARL/TIAR. Reuse the clarification reward/target as a separately measured auxiliary objective or GraphPlan follow-up-question policy after verifier quality is established.
- Paper's clarification verifier is itself a learned verifier; audit its false positives/negatives and reference-clarification bias before relying on its reward.

### 7.3 KnowRL — selected paper: ACL 2026 factuality-aware RL

The user identified the intended source as Ren et al., *KnowRL: Exploring Knowledgeable Reinforcement Learning for Factuality*, ACL 2026. https://aclanthology.org/2026.acl-long.1840/

- Decompose reasoning traces into atomic facts and verify them against corresponding ground-truth knowledge, supplying process-level factuality supervision rather than relying only on final-answer outcome reward.
- Train the model to recognize its knowledge boundary and abstain instead of fabricating when the required knowledge is absent.
- The paper reports a 20.3% reduction in Incorrect Rate on SimpleQA for distillation-based slow-thinking models while maintaining performance on GPQA and AIME 2025; treat these as paper-specific results, not DC-M projections.
- Functional overlap: KARL also targets knowledge-boundary-aware abstention; CRaFT handles knowledge-flow-aware refusal data; Truthfulness Despite Weak Supervision is a peer-prediction track. Keep KnowRL's atomic-fact/ground-truth process verifier as the distinctive mechanism and do not create a duplicate generic refusal controller.
- Reproduction gate: audit ground-truth evidence construction, atomic-fact segmentation, verifier false positives/negatives, reasoning-trace provenance, compute cost and holdout contamination. Compare process-level factuality reward against outcome-only reward and existing KARL/CRaFT baselines.
- The other work titled *KnowRL: Teaching Language Models to Know What They Know* (arXiv:2510.11407) is a different paper and is not selected by this clarification.

### 7.4 TIAR — HOLD as a separate module; retain as KARL comparison/ablation

Paper: Pan et al., *TIAR: Trajectory-Informed Advantage Reweighting for LLM Abstention Learning*, arXiv:2605.25850. https://arxiv.org/abs/2605.25850

- TIAR dynamically reweights abstention advantages in GRPO using the model's group trajectories as a query-relative confidence signal.
- Functional overlap with KARL: both operate in GRPO-based abstention/knowledge-boundary learning and use grouped responses/trajectory behavior to shape abstention.
- Distinctive delta: TIAR's trajectory-informed advantage weighting, rather than KARL's two-stage knowledge-boundary exploration then abstention calibration.
- Hold a second independent RL learner. Compare TIAR's weighting as an alternative/ablation inside the same isolated RL experiment family only after reward definitions, rollout grouping and verifier contracts are reconciled.

### 7.5 Truthfulness Despite Weak Supervision — selected peer-prediction track

Paper: Qiu, Carroll & Allen, *Truthfulness Despite Weak Supervision: Evaluating and Training LLMs Using Peer Prediction*, ICLR 2026. https://proceedings.iclr.cc/paper_files/paper/2026/hash/650f33fdfaa83f432b9cfa2a2b45d663-Abstract-Conference.html

- Use mutual predictability / incentive-compatible peer prediction as a weak-supervision signal for informative, honest responses and as a model-evaluation method when strong labels are scarce.
- This is not ordinary majority voting or raw answer agreement. Preserve the paper's mechanism assumptions and scoring design.
- Risks include shared biases, correlated model lineages, collusion/coordination and uninformative equilibria. Require diversity audits, independent prompts/signals, anti-degeneracy checks and a smaller gold-labelled holdout.

### 7.6 Bayesian Truth Serum (BTS) — selected as a specialized peer-prediction reward candidate

Paper: Mytsyk, Zhang & Krishnamurthy, *Mitigating LLM sycophancy with RL-based fine-tuning: Bayesian Truth Serum approach*, arXiv:2608.25267. https://arxiv.org/abs/2608.25267

- BTS rewards responses that are more common than respondents predict; the paper applies this as a GRPO reward to reduce user-pressure answer flipping / sycophancy.
- Treat BTS as a specialized mechanism within the peer-prediction track, not a second independent truthfulness subsystem.
- The paper demonstrates anti-sycophancy, not a direct reduction in repeated wording or repetitive phrases. The user's repeated-expression objective is a separate hypothesis: measure exact/near-duplicate phrase rate, semantic redundancy, answer informativeness and factual accuracy under controlled prompts. Do not claim BTS solves repetition until that experiment shows it.
- Paper is an arXiv preprint; preserve this evidence status and its reported compute overhead.

## 8. Adaptive retrieval alternatives to Know Before You Fetch

Know Before You Fetch remains a comparison paper, not the default retrieval policy. Its own reported matched-accuracy cost model shows model-dependent latency: approximately +27% on Qwen3-8B and -8% on Qwen3-32B. Therefore, a calibrated gate does not guarantee end-to-end speedup.

### 8.1 Selected for DC-M implementation planning: Self-Routing RAG (SR-RAG)

**Status:** SELECTED / PLANNED; not implemented or enabled. Promote SR-RAG to the primary planned source-routing mechanism. The first integration design must reuse existing context retrieval and provenance/reliability components; it must not create a parallel retrieval store, source ledger, confidence ledger or resource governor. Initial source set: parametric model knowledge, H-Net/NCM memory, conversation/history evidence, and external retrieval. Preserve source identity, timestamp/freshness, reliability and correlation metadata through routing and answer generation. The policy may select one source or a justified combination; it must be able to abstain/ask for clarification when no source is sufficient. Keep existing HTTP/network permission frozen; routing over external retrieval is only a plan until the host permission boundary is explicitly changed.

Paper: Wu et al., *Self-Routing RAG: Binding Selective Retrieval with Knowledge Verbalization*, Findings of IJCNLP-AACL 2026. https://aclanthology.org/2026.findings-aacl.28/

- Treats the model's parametric knowledge as one source among multiple sources; learns source selection, optionally verbalizes internal knowledge, and uses an external policy datastore for calibration.
- Reported across four benchmarks and three 7B-class models: better results than a strong selective-retrieval baseline and 21–40% fewer retrievals depending on model/benchmark (the paper reports 26%, 40%, and 21%).
- Best conceptual fit for DC-M because source selection can be extended to parametric knowledge, NCM, conversation history and external retrieval. The extension to DC-M-specific memory channels is a proposal, not a result of the paper.
- Keep source provenance, freshness, reliability and correlation groups visible to the policy. Do not assume that source selection alone establishes evidence truth.

### 8.2 Production-oriented candidate: CONFRAG / CONFQA

Paper: Huang et al., *CONFRAG: Confidence-Guided Retrieval-Augmented Generation*, EMNLP 2026 Industry Track. https://aclanthology.org/2026.emnlp-industry.171/

- CONFQA teaches a model to answer when confident and express uncertainty otherwise; CONFRAG runs model answering and RAG in parallel with early stopping.
- The paper reports 5–39% fewer external retrievals and up to 800 ms P90 tail-latency reduction while matching always-on RAG quality in its production system.
- Strong operational candidate, but its KG-fact tuning and parallel RAG serving setup are not drop-in replacements for DC-M's current frozen HTTP path.

### 8.3 Lightweight baseline: TARG

Paper: Wang, Wei & Ling, *TARG: Training-Free Adaptive Retrieval Gating for Efficient RAG*, arXiv:2511.09803 / TMLR 2026. https://arxiv.org/abs/2511.09803

- Uses a short no-context draft and prefix logits (top-1/top-2 margin, entropy or small-N variance) for one-shot retrieval gating without training a new head.
- The paper reports 70–90% fewer retrievals on its QA benchmarks and favorable accuracy/latency frontiers. These results depend on access to prefix logits and its tested QA setting.
- Prefer the margin signal over entropy as the first comparison because the paper reports entropy compression for sharper instruction-tuned backbones.
- Use as a cheap baseline, not as a universal retrieval policy.

### 8.4 Relationship to existing DC-M components

- DTA is a post-training alignment/data construction method for the four internal-knowledge × retrieved-evidence quadrants.
- SR-RAG / CONFRAG / TARG are primarily retrieval-time routing/triggering approaches.
- Calibration is the shared probability/evaluation interface, not another retriever or source ledger.
- Reuse existing context retrieval, SourceReliabilityLedger, BayesianEvidenceAccumulator, ResourceBudgetVector and GraphPlan/SRL costs. Do not add a second retrieval store, source reliability ledger or resource governor.
- Compare closed-book, always-retrieve, SR-RAG-style source selection, CONFRAG-style parallel early stop and TARG-style prefix gate on identical prompts, sources, model/checkpoint and compute budgets. Measure answer quality, false-answer/over-refusal, retrieval calls, context tokens, total generated tokens, P50/P95 latency and energy/resource use.

**Status:** Selected/held research candidates only. No training, runtime routing, network permission, model checkpoint, or active dataset split is changed by this section.
