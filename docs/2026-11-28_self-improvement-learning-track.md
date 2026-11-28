# DC-M Self-Improvement / Active Learning Track（2026-11-28）

> Status: standalone candidate plan with a **narrow cross-link added 2026-11-29**. Only the bounded compute/code delegation and fallback-learning slice is now referenced by the master plan and execution queue via docs/2026-11-29_integrated-runtime-reasoning-architecture.md; SI-0..SI-6 as a whole, its learning architecture and training sequence remain independently gated and are not blanket-adopted.
>
> Authority: this track does not override `docs/2026-11-13_master-implementation-plan.md`, `docs/ACTIVE_PATH.md`, `docs/EXECUTION_QUEUE.md`, TaskTree, host permissions, resource hard limits or existing checkpoint/data lineage.

## 0. Goal and design principle

Build a system that can decide:

1. which unknown or limitation is worth investigating;
2. whether the target contains learnable structure rather than irreducible randomness;
3. which question, experiment or task would most improve future capability;
4. whether additional computation is worth its marginal cost;
5. what a failure actually teaches, and how to retain and reuse that lesson;
6. when to stop, wait or leave budget unused.

The intended behavior is not "maximize novelty", "always explore", "consume the whole budget", or "maximize reward balance". It is:

> Spend bounded resources when the expected value of additional information, capability gain or verified task progress exceeds the marginal cost. Stop when it does not. Do not treat unused budget as a loss, and do not let the model alter host-owned limits or evaluators.

The preferred exploration bias is **structured / learnable / testable / reproducible information**, not merely surprising or unpredictable information. Code execution is one example of a structured environment, not a hard-coded preference for programming.

## 1. Existing architecture and current-source reconciliation

The following is based on the current repository source and its authoritative project documents, not only on earlier discussion. Existing implementations should be reused; this track must not create a second task lifecycle, reward ledger, memory database or resource governor.

### 1.1 Existing components

| Existing component | Verified role in source | Gap relevant to this track |
|---|---|---|
| `src/curiosity.py:CuriosityController` | Deterministic bounded action planner; 11 actions; heuristic relevance/novelty/uncertainty/learning-potential/cost scoring; validated observations update per-action values; persistent state/event log | Action proposals are templates, not model-generated research plans. Novelty is character n-gram based. No learned epistemic/aleatoric distinction, LPM signal, model answer loop or curiosity-specific weight-training pipeline. |
| `src/curiosity.py:execute_local_action` | Bounded local adapters, including memory retrieval, decomposition, safe calculator, self-quiz and transfer exercise | Quiz/transfer proposals are not automatically answered and independently evaluated. No arbitrary shell, network or code execution. |
| `src/self_reflection.py:SelfReflectionController` | Deterministic numeric self-checking; safe AST calculator; repeated wrong-answer counts; uncertainty/repeated-failure reasoning switch; audit log | This is not a general agent failure-analysis or root-cause learning system. The action source is controller/policy, not autonomous model tool selection. |
| `src/self_reflection_worker.py:SelfReflectionWorker` | Learns against an existing labelled prompt/completion task pool; bounded retries/updates; replay examples; optional evidence/meta weighting; records compute time cost | It does not generate its own curriculum. It has a narrow expected-answer learning loop, not general failure taxonomy, corrective experiment design or cross-task causal diagnosis. |
| `src/foundations/learning/economy.py:LearningRewardLedger` | Version 6 task/attempt accounting; accuracy EMA; performance-margin signal; repeated-error penalty; reward drive bounded 1.0–1.5; task compute cost is recorded | Its task cost is explicitly diagnostic and is not a compute budget or stopping criterion. Do not mistake this ledger for a resource allowance. |
| `src/foundations/execution/resource_feedback.py:ResourceFeedbackController` | Host-side verified quality and measured resource-efficiency/failure feedback; unknown metrics remain unavailable; reward is not authorization | This is an evaluation signal, not an allowance allocator or metareasoning policy. Its resource-cost adjustment must not be conflated with an actual budget balance. |
| `src/reward_control.py:RewardCurveController` | Training reward smoothing, rollout baseline, conservative candidate update, progress reserve and verified-signal API | Row-level progress signals require external verified evaluator input; ordinary training calls do not provide them. This is training/checkpoint control, not autonomous task selection. |
| `src/foundations/execution/trace_store.py:VerifiedToolTraceStore` | Stores request, proposal, host decision, verification and resource record; training export requires accepted + executed + PASS | Strong reuse point for verified action outcomes. Do not create a competing trace store. |
| `src/foundations/planning/task_tree.py:TaskTree` | Persistent task/workflow lifecycle, dependencies, approval and completion evidence | This remains the only workflow lifecycle authority. Do not put a parallel curriculum/task-status state machine in Curiosity or Workbench. |
| MemoryWorkbench / typed evidence | FACT / INTENT / HYPOTHETICAL, evidence, references, proposals and bounded memory | Store durable verified lessons/evidence here through existing ownership. Do not duplicate workflow status or create a second memory system. |
| ResourceAwareExecutionController / CPUThreadBudget / WorkloadAwareScheduler | Cooperative admission, telemetry-aware scheduling, backend fallback and resource pressure handling | Reuse host resource snapshots and hard caps. They do not themselves estimate the future value of a reasoning step. |

### 1.2 Important current-behavior distinctions

1. **100% accuracy is not shown to produce a universal 0:0 reward/penalty state in the current primary ledger.** `LearningRewardLedger._performance_margin_reward()` compares accuracy EMA with `REWARD_TARGET_ACCURACY = 0.99995`; a near-perfect EMA approaches positive performance reward, and correct tasks receive no repeated-error penalty. The reward drive has a floor of 1.0. However, a separate curiosity observation can produce zero reward when information/capability gain is zero (before cost), and a solved fixed task pool provides no automatic next-task supply. The actual consumer/path where the user observed 0:0 must be identified before changing formulas.
2. **The current learning-economy task cost is not a budget.** `record_task()` explicitly records cost as diagnostic telemetry and excludes it from motivation score / reward drive. `ResourceFeedbackController` computes verified quality and resource cost terms, but does not grant the model a spendable allowance. The requested "reward as budget" behavior is therefore a separate policy/contract to design, not an existing meaning that should be silently assigned to `LearningRewardLedger`.
3. **The project master plan already defines a typed Learning Signal IR.** Preserve PENALTY, PENALTY_AMPLIFIER, REWARD_DECAY, NEUTRAL_DEMO, PENALTY_DECAY, REWARD_AMPLIFIER and REWARD with provenance, evaluator, scope, caps/floors and recovery conditions. Keep quality reward, progress, efficiency, resource/occupancy cost and policy penalty separate. Do not introduce a competing scalar reward ledger.
4. **The master plan already requires host-owned evaluators and hard limits.** The model cannot self-issue PASS, alter the evaluator, change quotas, grant permissions or approve its own generated task.
5. **P0 currently blocks autonomous model-generated actions.** The master plan records that the normal chat loop is not connected to autonomous tool selection and current checkpoints lack required JSON tokens. ActionDecoder is fail-closed. Self-generated tasks may be prepared as offline candidates, but do not imply autonomous execution.
6. **Arbitrary generated-code execution remains blocked.** Virtual Linux execution requires demonstrated OS-enforced isolation and the master plan's blind-code benchmark gate. Until then, use safe calculator / static analysis / host-provided deterministic fixtures; do not run model-generated shell or arbitrary code in PRoot and call it sandboxed.
7. **Existing Curiosity runtime is bounded and post-turn.** It is not a free-running autonomous research process. Preserve bounded execution and resource-aware scheduling; this track does not authorize always-on exploration.

## 2. Research review and design implications

### 2.1 Noise-resistant curiosity: prefer learning progress over raw surprise

**Beyond Noisy-TVs: Noise-Robust Exploration Via Learning Progress Monitoring (ICLR 2026)**  
https://proceedings.iclr.cc/paper_files/paper/2026/hash/803b9c4a8e4784072fdd791c54d614e2-Abstract-Conference.html

- The paper identifies the "noisy TV" failure: prediction-error or novelty-driven intrinsic reward can trap an agent in an unlearnable stochastic source.
- Learning Progress Monitoring (LPM) rewards improvement in the predictive model rather than raw prediction error/novelty.
- Its dual-network design estimates expected prediction error from the previous dynamics-model iteration and uses change in model error to guide exploration.
- DC-M implication: add a learning-progress signal to Curiosity candidate evaluation. A source that remains unpredictable but does not improve the model should lose priority; a difficult but learnable source can remain valuable while predictive capability improves.
- Do not claim the paper's theoretical guarantees automatically transfer to text/LLM agents. First implement a measurable proxy and validate it on controlled tasks.

**Curiosity in Hindsight: Intrinsic Exploration in Stochastic Environments (ICML 2023)**  
https://proceedings.mlr.press/v202/jarrett23a.html

- Uses structural causal representations to separate predictable dynamics from irreducibly unpredictable aspects of outcomes.
- DC-M implication: consider a learnability/causal-structure filter before novelty contributes to intrinsic value. LPM and hindsight-style noise separation are complementary candidates, not interchangeable implementations.

### 2.2 Self-generated tasks: proposer / solver / external verification

**Self-Questioning Language Models (2025)**  
https://arxiv.org/abs/2508.03682  
https://self-questioning.github.io/

- Asymmetric self-play: a proposer creates a question and a solver answers it. Both are trained with RL.
- The proposer is rewarded when a problem is neither too easy nor too difficult for the solver. Solver correctness uses majority vote as a proxy where ground truth is unavailable; coding tasks can use generated unit tests.
- DC-M implication: a proposer can produce curriculum candidates, but difficulty alone is insufficient. Add a separate task-quality guide and host-owned evaluator. Majority agreement is only a proxy, not proof of truth.
- This paper does not demonstrate reward-free autonomous self-improvement: its proposer and solver are trained with reinforcement learning.

**Self-Guided Self-Play / Guide-style task quality control**  
Treat as a research candidate only after verifying the exact paper/version and its evaluation protocol during implementation research. The required design property is independent assessment of task relevance, clarity, usefulness and unnecessary complexity, not simply adding another model role.

### 2.3 Failure learning: reflect, diagnose, test, retain

**Reflexion: Language Agents with Verbal Reinforcement Learning (NeurIPS 2023)**  
https://papers.nips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html

- Converts task feedback into a verbal reflection stored in episodic memory; the policy can improve future attempts without changing model weights.
- DC-M implication: use a verified failure episode to create a concise reusable lesson before attempting expensive weight updates. The lesson must preserve task context, cause confidence and supporting evidence.

**Where LLM Agents Fail and How They Can Learn From Failures / AgentDebug (2025)**  
https://arxiv.org/abs/2509.25370

- Introduces a modular failure taxonomy across memory, reflection, planning, action and system operations; uses trajectory-level root-cause analysis and corrective feedback.
- DC-M implication: capture a complete observable action/verification trace, distinguish the first causal failure from downstream symptoms, then design a discriminating corrective experiment. A guessed root cause must not be stored as FACT.

### 2.4 Computation as a decision: Value of Computation

**Rational Metareasoning for Large Language Models (NeurIPS 2024 Workshop)**  
https://arxiv.org/abs/2410.05563  
https://mlanthology.org/neuripsw/2024/sabbata2024neuripsw-rational-a/

- Uses Value of Computation (VOC) to train/select intermediate reasoning only when its expected benefit justifies cost; the reported method reduces generated tokens while maintaining performance on its evaluated tasks.
- DC-M implication: the controller should choose whether to spend more computation based on expected marginal decision/learning improvement minus marginal cost. It must be able to stop early and leave budget unused.
- The paper's reported token savings are not a guarantee for DC-M and must not be used as a target without a matched evaluation.

## 3. Target architecture (candidate; not yet implemented)

Reuse current owners and connect them through explicit contracts:

1. **Capability / Knowledge-Gap Estimator** — estimates known, unknown, uncertain, failed-before, not-yet-tested and learnability. Keep observed fact separate from model-estimated confidence.
2. **Curiosity Candidate Proposer** — expands current deterministic action candidates into candidate questions, hypotheses, tests and transfer tasks. Initially use deterministic templates and external teacher/reference generation offline; do not assume the Native model can generate valid action JSON.
3. **Structure & Learnability Gate** — distinguishes irreducible randomness from epistemic uncertainty / learnable dynamics; estimates learning progress and causal/testable structure. Raw novelty is only a weak feature.
4. **Task Guide / Curriculum Selector** — assesses relevance to capability gaps, clarity, novelty by task-family/source, expected transfer, difficulty and redundancy. Chooses a challenge near the solver's current frontier without rewarding meaningless complexity.
5. **Solver / Experiment Executor** — attempts the task through existing safe adapters or host-authorized tools. The proposer does not execute its own candidate or grant itself permissions.
6. **Host-owned Independent Evaluator** — verifies results through exact expected answers, safe calculator, deterministic tests, formal checks or approved external evaluation. Self-judgment and majority vote alone cannot issue PASS.
7. **Failure Diagnoser / Corrective Experiment Designer** — classifies the earliest causal failure, proposes competing root-cause hypotheses, and selects the smallest test that can distinguish them.
8. **Experience Consolidator** — stores verified outcomes and confidence-tagged lessons using existing Workbench, specialist memory and VerifiedToolTraceStore. Task lifecycle remains in TaskTree.
9. **VOC / Compute Budget Controller** — decides whether to continue, switch method, backtrack, defer or stop. Host owns the hard allowance and telemetry; model may propose allocation within bounds.

No separate permanent AI agents are required for these roles. They are responsibilities/interfaces. Role separation can be logical initially; evaluation independence must be enforced by data/control ownership, not by assuming two prompts are independent.

## 4. Reward, budget and stopping semantics

### 4.1 Separate four concepts

| Concept | Meaning | Owner |
|---|---|---|
| Task quality / outcome reward | Verified correctness, milestone or useful capability gain | Host evaluator issues evidence; Learning Signal IR records typed outcome |
| Learning progress | Measured improvement on a stable prediction/skill probe or transfer set | Evaluation subsystem |
| Compute allowance | Maximum resources available for this task/session/experiment | Host resource manager |
| Actual compute cost | Measured token, wall-time, CPU, memory, I/O, accelerator and energy/thermal usage where available | Host telemetry |

Do not use reward balance as a spendable compute wallet. Do not subtract a task's compute cost from its verified correctness label. Resource cost can influence whether to continue, but it must remain separately observable.

### 4.2 Value of Computation policy

For a proposed next computation (c):

`VOC(c) = E[U\mid c] - U_{current} - Cost(c) - Risk(c)`

- (U) may be expected verified task quality, expected learning progress, reduction of decision uncertainty or expected transfer value.
- Cost uses measured/estimated resource units converted by a calibrated host policy. Do not combine incomparable raw units without a normalization contract.
- Risk includes regression, unsafe execution, evaluator uncertainty and opportunity cost.
- Continue only when VOC is positive by a calibrated margin and all host limits permit it.
- Stop / idle when no candidate has positive VOC, no required task is pending and no external deadline/maintenance obligation applies.
- Do not stop merely because unused budget remains. Do not consume budget merely to exhaust it.
- Budget exhaustion is a host stop, not a negative reward. A task can be paused with a resumable TaskTree/checkpoint state.
- Model-proposed resource allocation is advisory. Host clamps it to hard caps and thermal/resource policy.

### 4.3 100% solved-task behavior

- A task family that reaches the verified mastery gate is marked mastered for that evaluation window; it is not repeatedly sampled just to accumulate positive reward.
- Curriculum selector searches for harder unseen task families, changed constraints, transfer tasks, adversarial boundary cases or independent generalization tests.
- If no meaningful harder task exists, idle is correct. No artificial bonus is issued for inventing arbitrary difficulty.
- A mastery claim requires independent holdout performance and no train/valid/test family leakage.
- Keep a low-rate spaced-retention probe only when forgetting risk or drift justifies its cost.

### 4.4 Current 0:0 symptom audit before formula changes

The repository's primary `LearningRewardLedger` does not currently establish the blanket 0:0 behavior described in the user observation. Before modifying reward formulas:

1. trace the exact runtime/training consumer that presents 0:0;
2. identify whether it reads `LearningRewardLedger`, `CuriosityController.observe()`, `RewardCurveController`, `ResourceFeedbackController`, `WorkspaceEconomics` or another policy;
3. record the state variables and exact branch that produce zero reward and zero penalty;
4. write a regression test for a mastered task, a harder candidate, a novel failure and a no-progress/no-value idle case;
5. only then change the relevant consumer.

Do not solve the symptom by adding constant positive reward or constant negative penalty. That would encourage reward farming or unnecessary action.

## 5. Failure-learning contract

Every failure record should distinguish:

- **Observed facts:** request, proposal/action, environment snapshot/reference, output, tool exit/status, verifier result, measured resource cost, timestamp/revision.
- **Failure class:** memory retrieval, missing/incorrect premise, planning/decomposition, tool selection, argument/schema, action execution, environment/system, evaluator/measurement, resource/timeout, unknown.
- **Root-cause hypotheses:** one or more hypotheses with confidence, evidence references and a falsifying test. These are not facts.
- **Corrective experiment:** minimal action/test that separates the hypotheses.
- **Verified correction:** what changed, which test passed, whether the original task and regression tests pass.
- **Reusable lesson:** condition → failure mechanism → correction → limits / cases where the correction does not apply.

Rules:

1. Do not punish an unverified outcome as a confirmed failure.
2. Do not group different causes just because the surface error text is similar.
3. Repeated same-cause failure may increase a scoped penalty; first-time exploration failure is not automatically equivalent to repeated negligence.
4. A failed experiment that eliminates a hypothesis can have positive information value, while the task itself remains failed. Keep these as separate signals.
5. Never turn a proposed root cause into durable FACT without supporting evidence.
6. Use verified trace data for training only under existing trace-store eligibility rules. No hidden chain-of-thought capture is required; store observable action, state delta and evidence only.

## 6. Standalone implementation schedule

This is a candidate track order. It does not alter the project's P0–P7 phase order, authorize long training, change active checkpoints or enable arbitrary code execution.

### SI-0 — Source-of-truth and reward-path audit

**Purpose:** identify the exact active consumer and avoid duplicate implementation.

- Trace all current reward/penalty/cost/progress consumers and their call paths.
- Confirm the exact source of the reported 0:0 behavior.
- Map Curiosity, LearningRewardLedger, RewardCurveController, ResourceFeedbackController, TaskTree, Workbench, VerifiedToolTraceStore and host resource control ownership.
- Record current baseline metrics: action count, verified task success, progress, repeated-failure rate, compute cost, idle decisions and resource-limit events.
- Produce a signal-flow diagram and a responsibility table; do not add a second ledger.

**Acceptance:** each displayed/consumed signal has one source, scope, evaluator and consumer; the 0:0 branch is reproducible by test; no duplicate task/memory/reward owner is introduced.

### SI-1 — Compute-budget semantics and VOC prototype

**Purpose:** eliminate the "preserve balance by doing nothing" incentive without forcing wasteful work.

- Define a host-owned ComputeAllowance separate from all reward ledgers. First prototype may be a pure policy adapter over existing telemetry; do not add a persistent database until state ownership is proven necessary.
- Record allowance, reservation, measured consumption, remaining capacity, estimate error and stop reason separately.
- Implement VOC-based continue / switch / backtrack / stop / idle decisions with bounded candidate lookahead.
- Keep hard resource/thermal limits, TaskTree deadlines, cancellation and checkpoint resume authoritative.
- Ensure positive-VOC work can proceed even when budget is not exhausted; ensure non-positive-VOC work stops while budget remains.
- Add a "no-op/idle is correct" outcome that is not penalized when no worthwhile work exists.

**Acceptance:** property tests prove no overspend, no forced budget exhaustion, no idle solely to preserve unused balance when positive-VOC work is available, and no work solely to consume allowance. Compare quality/cost against fixed-compute and always-continue baselines.

### SI-2 — Failure capture and taxonomy

**Purpose:** make failures diagnosable and replayable before trying to learn from them.

- Extend/reuse VerifiedToolTraceStore schema or add a compatible typed failure projection only after checking existing trace schema/version migration.
- Add failure classes and structured causal hypotheses without changing existing verified PASS eligibility.
- Link each failure episode to TaskTree task ID, trace ID, evidence references, resource record and immutable snapshot/revision where available.
- Preserve first failure, retries and downstream symptoms separately.
- Create deterministic fixtures for memory, planning, action/schema, tool execution, environment and resource failures.

**Acceptance:** every failure fixture records observations and provenance; inferred root cause remains explicitly hypothetical until independently tested; traces can be replayed or deterministically reconstructed where the environment supports it.

### SI-3 — Noise-resistant structured curiosity

**Purpose:** prevent "noisy TV" attraction and favor learnable structure.

- Add a candidate learnability signal based on measured prediction/skill improvement over a stable probe, not raw novelty or error magnitude.
- Separate epistemic uncertainty, aleatoric uncertainty, novelty, task relevance, expected information gain, transfer value, estimated compute and risk.
- Use LPM-inspired progress and optionally test a hindsight/causal representation filter as a separate ablation.
- Keep current deterministic CuriosityController as baseline and compatibility fallback.
- Candidate score must not let high novelty override zero learning progress indefinitely.
- Use bounded pulse/action budgets and resource-aware scheduling; no free-running background worker in this phase.

**Acceptance:** in a noisy-TV fixture, repeated random observations stop gaining priority after learning progress plateaus; a deterministic learnable fixture remains attractive while performance improves; mixed environments favor learnable transitions. Verify no regression in relevance and repeat-failure suppression.

### SI-4 — Failure diagnosis and experience learning

**Purpose:** convert failures into reusable improvement without requiring model-weight training first.

- Build a root-cause diagnosis protocol inspired by AgentDebug: identify earliest causal error, enumerate alternatives, select discriminating test, apply correction, rerun original and regression tasks.
- Build a Reflexion-style compact lesson memory using existing Workbench/specialist memory. Store condition, cause confidence, evidence, correction, validation and applicability boundary.
- Retrieve lessons on matching task-family/error signature; do not blindly replay unrelated reflections.
- Distinguish successful recovery from successful original attempt; record both.
- Only after verified memory-based improvement is measured, prepare optional SFT/online-learning examples with provenance and held-out separation.

**Acceptance:** known repeated failure is corrected more often than baseline; unrelated failures do not receive the same lesson; a lesson with no independent support cannot be promoted to FACT or training target; transfer is tested on a held-out task family.

### SI-5 — Proposer / Guide / Solver curriculum

**Purpose:** generate tasks that challenge current capability without generating meaningless complexity.

- Start with offline candidate generation using existing templates or an external teacher. Native model generation is gated on P0 action-output/tokenizer readiness.
- Proposer generates task, intended skill, prerequisite assumptions, expected answer/verifier contract, difficulty estimate, source/family identity and predicted transfer.
- Guide checks relevance to a real capability gap, clarity, solvability, novelty by family, redundancy, unnecessary complexity and resource cost.
- Solver attempts the task. Independent host evaluator verifies it. Majority vote may be a diagnostic proxy but never the sole PASS authority for consequential tasks.
- Difficulty calibration uses a solver success band plus task-quality constraints. Avoid tasks that are trivially solved by all candidates or impossible for all candidates.
- Use TaskTree for lifecycle and dependencies; Workbench for evidence/proposals; verified accepted traces for eligible learning export. Keep candidate datasets immutable and split by source/template family.

**Acceptance:** mastered tasks transition to harder unseen/transfer tasks; generated tasks pass quality and independent verification; no self-approval; no train/test family leakage; task utility improves held-out capability rather than only proposer reward.

### SI-6 — Controlled integration and training gate

**Purpose:** integrate only components that show independent value.

- Connect candidate proposer to the P0 action proposal route only after required JSON/tokenizer coverage and schema-valid generation are verified.
- Keep actual tool execution behind host approval, allowlists and P6 OS isolation requirements.
- Train policy/model components only after trace quality, source/license provenance, deterministic replay, train/valid/test family separation, interruption/resume, checkpoint restore/rollback and resource preflight are verified.
- Compare each candidate independently: baseline Curiosity vs LPM, raw novelty vs learnability filter, no reflection vs verified reflection memory, fixed curriculum vs Proposer/Guide, fixed compute vs VOC.
- Run paired seeds and independent holdout; report quality, transfer, failure recovery, compute, latency, memory and thermal metrics separately.
- The broader self-improvement track remains separate until its own acceptance evidence is reviewed; the explicitly cross-linked SI-6A delegation slice is governed by the 2026-11-29 integrated architecture plan.

**Acceptance:** all individual gates pass, no existing invariant is weakened, rollback is demonstrated, and end-to-end improvement is reproducible. Otherwise retain the successful components separately and mark the rest experimental.

### SI-6A — delegated compute/code work and fallback learning (2026-11-29)

This is a narrow integration of the existing Proposer / Guide / Solver, VOC and verified-failure concepts. It reuses the existing workflow, worker, resource and evidence owners; it does not create another task lifecycle, scheduler, trace store or agent process.

- A delegated work item must carry a TaskTree task/dependency ID, immutable input reference/hash, bounded operation class, expected result schema, independent acceptance tests/verifier, resource estimate, deadline/retry limit, permission class, data sensitivity and output artifact hash/provenance.
- Begin with deterministic local calculation and read-only retrieval/analysis. Delegate larger or parallelizable compute only when queue delay, verification cost and expected value justify it. A worker returning output is not a PASS.
- Arbitrary generated code/shell is not enabled by this subtrack. It remains blocked until the master P6 OS-enforced isolation, quota/cleanup/network-policy and blind-code benchmark gates pass.
- On worker loss, timeout, deadline/resource pressure, schema or test failure, stale environment or missing evidence: cancel/check status to avoid duplicate side effects; allow bounded safe retry; otherwise split to smaller work, invoke an already-authorized local fallback, or pause/defer with a resumable state and reason.
- Compare delegation versus local execution on verified success, correctness, latency, queue wait, compute/resource cost, fallback success and duplicate execution. Learn both correct delegation and correct non-delegation/pause choices.
- Positive action training retains the existing accepted + executed + PASS + evidence eligibility gate. Negative/failure episodes may inform diagnostic/contrastive evaluation only when independently verified; an unverified suspected cause is not FACT and cannot be promoted as a successful action sample. Learning never expands permissions or hard budgets.
- Source-of-truth remains TaskTree for lifecycle, ResourceBudget/Host for admission and hard ceilings, VerifiedToolTraceStore for execution/verification trace, and MemoryWorkbench for evidence/lessons.

See docs/2026-11-29_integrated-runtime-reasoning-architecture.md §6. This limited cross-link does not integrate or authorize the remainder of this standalone self-improvement track.

## 7. Cross-track dependencies and hard boundaries

- P0 action contract / verified trace: required for model-generated proposals and trace-backed learning. Until then, use offline candidates and deterministic local adapters.
- P1 data/holdout/reproducibility: required before any new model training from generated tasks or failure episodes.
- P3 Native state bridge: useful for durable internal-state learning, but not required for the first external/episodic lesson-memory prototype.
- P4 semantic/evidence: shares the evidence, source-conflict and task-family evaluation concepts; avoid implementing a parallel evidence framework.
- P6 OS-enforced isolation: required before arbitrary generated code execution. Until then no model-generated shell/code execution.
- Existing single shared-GRU design remains unchanged. This track does not introduce a second resident language model, new GRU, mandatory MoE, or diffusion/NCM architecture changes.
- Existing host-owned evaluator, permissions, resource hard limits, checkpoint reserve and rollback remain immutable from the model's perspective.
- Do not run long training or sustained benchmarks on the handset as part of the design-only stages. Use lightweight tests first; heavy training/building follows the existing execution/resource policy.

## 8. Research and implementation references

1. Hou, An & Du, **Beyond Noisy-TVs: Noise-Robust Exploration Via Learning Progress Monitoring**, ICLR 2026. https://proceedings.iclr.cc/paper_files/paper/2026/hash/803b9c4a8e4784072fdd791c54d614e2-Abstract-Conference.html
2. Jarrett et al., **Curiosity in Hindsight: Intrinsic Exploration in Stochastic Environments**, ICML 2023. https://proceedings.mlr.press/v202/jarrett23a.html
3. Chen et al., **Self-Questioning Language Models**, 2025. https://arxiv.org/abs/2508.03682 ; https://self-questioning.github.io/
4. De Sabbata, Sumers & Griffiths, **Rational Metareasoning for Large Language Models**, NeurIPS 2024 Workshop. https://arxiv.org/abs/2410.05563
5. Shinn et al., **Reflexion: Language Agents with Verbal Reinforcement Learning**, NeurIPS 2023. https://papers.nips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html
6. Zhu et al., **Where LLM Agents Fail and How They Can Learn From Failures (AgentDebug)**, 2025. https://arxiv.org/abs/2509.25370

Research results are evidence for candidate mechanisms, not proof that the same gains transfer to DC-M. Re-check exact paper versions, code, licenses and benchmark protocols before adopting implementations.

## 9. Open questions to resolve during SI-0

- Which exact runtime/UI/training consumer shows the reported reward:penalty 0:0 at 100%?
- Is the "budget" currently a scalar reward balance, a task allowance, a slot occupancy cost, or an external scheduler quota? Identify its owner and state transition before modifying it.
- Which probes can measure learning progress for the current TinyCharGRU without leaking the same validation set into repeated policy selection?
- What task families can be independently evaluated safely before P6 sandbox completion?
- What minimum evidence is required to promote a failure lesson from HYPOTHETICAL to FACT / training data?
- Which VOC utility should be optimized for each domain: immediate task correctness, future transfer, uncertainty reduction or long-horizon capability? Keep them separately reported before choosing weights.

## 10. Current status

- Research reviewed and candidate architecture/schedule documented.
- Existing source and master-plan constraints inspected.
- No source code, runtime config, checkpoint, dataset, active profile or master plan was changed by this track.
- No new tests or runtime behavior were executed; this document is a planning artifact only.
- Master plan / execution queue integration is intentionally deferred until separate review and approval.
