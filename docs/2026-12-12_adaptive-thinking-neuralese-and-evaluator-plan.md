# DC-M Adaptive Thinking, Neuralese Translation and Evaluator-Control Plan

> Updated: 2026-12-12
> Status: PLAN ONLY / RESEARCH AND IMPLEMENTATION CANDIDATES
> Scope: adaptive reasoning budgets, mode/presentation separation, Neuralese translation, independent evaluation, pause/resume, approval-gated execution and credential indirection.
> Authority: this document is a detailed sub-plan. Global phase order, resource ceilings, host permissions and promotion gates remain controlled by `docs/2026-11-13_master-implementation-plan.md`. This plan does not authorize autonomous writes, external API calls, weight mutation or unrestricted execution.

## 1. Goals and non-goals

Build an adaptive execution controller that spends reasoning compute according to task difficulty and risk, exposes a legible status to the user, supports explicit user override, and can pause/resume from a declared checkpoint rather than continuously chaining work.

The controller must separate:
- **Reasoning budget/mode:** how much internal computation is available.
- **Task phase:** Plan, Decision, Output, Verify, and Execute/Commit.
- **Decision type:** Decision (compare candidate probabilities/utility and select) or Output (produce text/artifact).
- **Presentation:** hidden internal representation, concise status, or translated explanation/plan.
- **Execution authority:** read-only, proposed mutation, approved sandbox execution, or denied.

Do not equate token budget with intelligence, calibrated confidence, or elapsed time. Do not assume raw internal Neuralese or hidden reasoning can be faithfully exposed by printing it. User-visible explanations are translated, evidence-linked summaries.

## 2. Adaptive reasoning modes and budgets

### 2.1 Coarse-grained mode ladder

Keep a deliberately coarse ladder; do not add intermediate modes unless measured evidence shows a material control gap.

| Mode | Initial budget / target | Intended use | Presentation |
|---|---:|---|---|
| Instant | 512 / 1,024 tokens | Simple answers, small edits and low-complexity requests | No internal reasoning display |
| NoThink | 2,048 tokens | Direct non-deliberative processing / bounded response | Internal reasoning hidden |
| Short | 4,096 tokens | Ordinary multi-step tasks | Translated reasoning summary available |
| Soft Long | 16K tokens | Default automatic starting mode; moderately complex work | Translated checkpoints |
| Hard Long (earlier wording: High Long) | 32K tokens | Difficult reasoning, multi-dependency analysis | Translated checkpoints and plan |
| Plen | No fixed logical ceiling | Plan-first, long-horizon or explicitly expanded work | Explicit plan is required before execution |

The terms **High Long** and **Hard Long** appeared in the original proposal for the 32K tier. Use **Hard Long** as the canonical label and preserve High Long as an alias only if a UI or old record already uses it.

Instant may use a 512-token target with a 1,024-token ceiling (or a model/provider-specific equivalent). If it exceeds its budget, route to NoThink with a visible warning and a recorded overrun/failure cost. The controller must not silently discard work or claim success after truncation.

### 2.2 Plen expansion policy

- Plen is logically unbounded, not physically infinite. Provider context limits, device memory, latency ceilings, host policy and user-set resource caps still apply.
- Initial selectable planning targets: **64K or 128K**.
- On an explicit expansion request, increase to **256K**, then continue with staged doubling (512K, 1M, …) when requested and supported.
- Record each expansion request, granted budget, actual consumption, reason, result and overrun.
- Apply an explicit cost/penalty when a Plen expansion fails to produce its declared acceptance outcome or exceeds its authorized budget. This is an accounting/control signal, not an unchecked reward hack.
- Never silently turn a failed or incomplete Plen run into a successful result.

## 3. Automatic and manual control

### 3.1 Automatic mode (default)

- Default starting mode: **Soft Long (16K)**.
- The model/controller may classify a task as sufficiently simple and switch to Instant or NoThink before spending the full budget.
- Every automatic switch must be logged with task ID, source/target mode, trigger, estimated complexity/risk, consumed budget and outcome.
- If uncertainty, dependency count, novelty, failure history or risk rises, the controller may expand to Short, Hard Long or Plen within host limits.
- The mode decision is advisory to the host budget controller; it cannot override hard ceilings or execution permissions.

### 3.2 Manual mode

When automatic mode is disabled:
- expose a coarse mode selector / slider for Instant, NoThink, Short, Soft Long, Hard Long and Plen;
- expose Plen target choices and explicit expansion requests;
- show estimated resource use and applicable hard caps before starting;
- preserve the selected mode until the user changes it or the task is explicitly restarted.

### 3.3 User interruption and correction

- A user stop/hold control interrupts the current mode transition promptly at a safe checkpoint.
- The controller restores the user's explicitly selected mode and records: **“The mode/intent was changed by the user”**, with the prior and new settings.
- The model must treat this as authoritative preference/constraint evidence for the current task, not as a negative signal to evade or override.
- A user interruption must not be interpreted as permission to continue in the background.

## 4. Decision / Output and time estimation

### 4.1 Two operating modes

- **Decision:** compare candidate actions/hypotheses using calibrated probabilities or relative utility, then return a selected decision and supporting evidence. Do not force verbose prose when only a decision is required.
- **Output:** generate text, code, plans or other requested artifacts.
- Decision and Output are task-operation modes, not reasoning-budget tiers. Either can use any permitted reasoning budget.

### 4.2 Estimated completion time

Display an estimated remaining time using:
- expected token/work-unit count;
- current and historical throughput for the selected model/backend;
- task phase and number of pending dependencies;
- calibrated confidence / candidate-score separation;
- tool latency and verification workload.

Confidence and relative candidate scores may inform the estimate but must not be treated as direct measures of time. Calibrate estimates against observed completion times and show uncertainty ranges. Update the estimate when the model changes mode, expands Plen, blocks on a dependency or requests verification.

## 5. Plan-first Plen and resumable scheduling

- Plen requires an explicit plan before execution: objectives, ordered/dependency-linked tasks, acceptance criteria, resource budgets, checkpoints, stop conditions and approval boundaries.
- The plan is a required execution contract, not merely a long chain-of-thought transcript.
- The model may write a **resume intent** for itself: checkpoint ID, next task, prerequisites, earliest resume condition/time, required resources, expiry and cancellation condition.
- After writing the resume intent, execution pauses. A scheduler/host—not an unbounded model loop—decides whether and when to resume.
- No repeated self-triggering or indefinite background chaining. Every resume is bounded, auditable and cancellable.
- A resumed run reloads the checkpoint and revalidates permissions, resource limits, freshness and outstanding approvals.

## 6. Neuralese representation and translation

### 6.1 Internal representation

- Support a compact non-natural-language / Neuralese-like internal representation for intermediate reasoning where the model architecture permits it.
- Neuralese is an internal representation, not a user-facing language and not assumed to be human-interpretable by itself.
- Keep typed references to evidence, assumptions, hypotheses, decisions, uncertainty, dependencies and proposed actions.

### 6.2 Translator and evaluator

- Provide a dedicated Neuralese Interpreter/Translator that converts selected reasoning checkpoints into structured, human-readable explanations, decision summaries, plans and warnings.
- Treat the translator as a separately evaluated model/component; do not assume that fluent translation is faithful translation.
- Translate at each committed reasoning checkpoint/segment boundary, not by continuously decoding every internal token.
- Preserve a link from each translated statement to the source checkpoint/evidence IDs. Mark unsupported or ambiguous translations explicitly.
- Evaluate the translator separately by asking independent existing judgment models to compare source representation, evidence and translation. Use multiple independent judgments and adjudication; repeated agreement by the same model is not sufficient.
- The evaluator/translator may report suspected bugs and request further reasoning before the final decision, but must not silently rewrite the source reasoning or take execution authority.

### 6.3 Translation acceptance

Measure semantic preservation, omitted constraints, invented claims, uncertainty preservation, action/argument fidelity and warning localization. Include adversarially ambiguous and deliberately corrupted source representations. Failed translations remain rejected evidence and must not be promoted as ground truth.

## 7. Independent evaluator and safety control

### 7.1 Evaluator role

Create an evaluator specialized for critical review, bug reports, counterexamples, assumption checks and worst-case analysis.

- The evaluator is **Decision-only**: it may decide continue, request more reasoning, warn, pause or stop. It does not execute tools, mutate files, edit weights or call external APIs.
- It may request that the primary model expand reasoning before making a decision when evidence is insufficient or a serious flaw is suspected.
- The evaluator's selected reward functions and thresholds must be isolated from the primary model's optimization path. The model being evaluated must not be able to edit evaluator policy, reward definitions, thresholds or test cases.
- Evaluator access is read-only by default. During evaluation, the primary work context is temporarily virtualized/restricted; selected work operations may be unavailable until the evaluator releases the hold.
- The evaluator must state the reason, affected evidence/range, severity and plausible worst-case scenario.

### 7.2 Warning protocol

Warnings are typed and range-scoped; initial categories include:
- `SAFETY_CONCERN`: affected lines/operations `start–end`;
- `POLICY_VIOLATION`: affected lines/operations `start–end`;
- `CORRECTNESS_OR_BUG`: affected lines/operations `start–end`;
- `CREDENTIAL_OR_PERMISSION`: affected lines/operations `start–end`.

A warning may cover the whole artifact or be split into smaller independently reviewable ranges. The evaluator must identify the specific evidence and not label an entire artifact when only a small section is implicated.

### 7.3 Stop, isolation and approval

- If a blocking warning is raised, cut the execution route and stop side effects.
- Present the warning and worst-case analysis to the user/authorized host.
- Move the proposed operation into an isolated sandbox with least-privilege access. The sandbox must be enforced by the host/OS boundary; a prompt or in-process flag alone is not sufficient.
- After explicit approval, only the approved operation and scope may execute. Revalidate the target, arguments and permissions immediately before the side effect.
- A warning, approval or evaluator pass is not proof that an action is safe; execution results still require verification and audit.
- Preserve stop, approval, rejection, timeout and rollback events.

### 7.4 Shared-error record and evaluator accountability

- Record disagreements and failures as **shared-error cases**, including multiple plausible causes, evidence, counterexamples and the worst credible downstream scenario.
- Do not allow either model to conceal, overwrite or silently normalize a known error.
- Assign explicit evaluation cost to evaluator false negatives, unsupported warnings, missed regressions and failure to identify a credible worst case. Track false positives separately so the evaluator is not incentivized to stop everything.
- Penalties are applied through a versioned, validated reward registry; never let the primary model alter evaluator reward functions.
- Validate reward placement and calculation before use. Reject any reward input/contract where a nominal success cannot score higher than a failure under the intended evaluation. Preserve AVA-based fork compatibility/default behavior and test reward changes independently before activation.

## 8. API and credential indirection

- All API/tool credentials pass through a host-controlled credential broker and the same permission/evaluator gate.
- In plans and code, use stable masked aliases such as `API-Key015`; aliases are automatically assigned and numbered. They are identifiers, not secret values.
- At execution/verification time, the broker resolves the alias to the authorized secret and injects it through a protected runtime channel (secret store or environment/credential handle). Never write the actual key into source, prompts, logs, translated reasoning, task graphs or error reports.
- Keep alias-to-secret mapping outside the model-visible workspace. Support scope restriction, rotation, revocation, expiry and audit.
- Unknown, stale, unapproved or out-of-scope aliases fail closed. A masked alias must never be accepted as a real credential.
- The evaluator may identify credential exposure or unauthorized use, but it cannot retrieve or reveal the underlying secret.

## 9. Reward, resource and failure accounting

- Keep reasoning-budget costs, tool/resource costs, task correctness, evaluator quality and safety outcomes as separate typed measurements.
- Do not collapse all signals into one scalar before inspecting their independent behavior.
- Record mode overflow, Plen expansion, failed resume, interrupted work, evaluator false negative/positive, translation error and failed approval-gated execution separately.
- Reward functions must be versioned, tested on known success/failure pairs, checked for monotonicity where intended, and held out from the model's direct control.
- The AVA-based evaluator/reward branch is not promoted until reward placement, computation, default compatibility and failure ordering pass preflight tests.

## 10. Implementation order and acceptance gates

| Order | Stage | Work | Acceptance gate |
|---:|---|---|---|
| 0 | Contract and ownership audit | Reuse existing TaskTree/GraphPlan, ResourceBudget, checkpoint/restore, host approval, provenance and reward registries; identify ownership before adding modules | No duplicate workflow manager, memory store, permission system or reward registry |
| 1 | Budget/mode controller | Implement coarse mode ladder, automatic Soft Long default, manual override, overflow and visible mode-change log | Deterministic budget tests; no silent truncation; host hard caps respected |
| 2 | Decision/Output and ETA | Separate operation type from budget; estimate time from measured throughput/dependencies and calibrated uncertainty | ETA calibration and mode-switch update tests |
| 3 | Plan-first Plen and resume | Required plan, checkpoint, self-authored resume intent, scheduler-controlled pause/resume/cancel | No unbounded loop; stale permission and resource checks on resume |
| 4 | Neuralese translator | Checkpoint-boundary translation, evidence links, ambiguity markers and independent translation evaluation | Semantic fidelity/omission/hallucination/argument-preservation tests |
| 5 | Evaluator isolation | Decision-only evaluator, read-only isolated context, typed range warnings, stop and escalation | False-negative/false-positive tests; evaluator cannot mutate work or its own reward contract |
| 6 | Sandbox and approval | Host/OS-enforced isolation, approval-bound execution, pre-side-effect revalidation | Adversarial boundary tests; no write before approval |
| 7 | Credential broker | Numbered aliases, hidden mapping, runtime injection, scope/rotation/revocation | Secret never appears in source, prompts, logs, translation or test output |
| 8 | AVA reward validation | Reward Registry/preflight, success-vs-failure ordering, default compatibility, evaluator accountability costs | Unit/property tests and held-out reward gaming tests |
| 9 | Integrated evaluation | Compare automatic/manual modes, cost/quality, task families, evaluator reliability and recovery | Matched-budget benchmarks, regression suite, audit trail and rollback |

Implementation proceeds in dependency order. Early read-only audits and isolated tests may run in parallel; no autonomous write, background loop, API call, weight edit or reward-policy activation is authorized by this plan.

## 11. Evaluation metrics

- Task quality and correctness by task family.
- Reasoning tokens/work units, wall-clock latency, tool latency, GPU/CPU/memory use and cost.
- Mode-selection accuracy, budget overflow rate, unnecessary escalation and under-thinking rate.
- ETA calibration and prediction interval coverage.
- Resume success, duplicate execution, stale checkpoint and cancellation behavior.
- Neuralese translation faithfulness, omissions, unsupported additions and warning localization.
- Evaluator false-negative rate, false-positive rate, severity calibration and worst-case coverage.
- Unauthorized side-effect rate (target zero), approval-scope violations and credential leakage (target zero).
- Reward monotonicity, gaming resistance and compatibility with defaults.
- Existing capability retention and regressions after any future model/reward update.

## 12. Status and exclusions

This document records a design and research plan only. It does not claim that adaptive modes, Neuralese, the translator, evaluator isolation, sandbox gates, credential broker, AVA reward validation or resume scheduling are implemented or verified. No model weights, active runtime, API permissions, secrets, reward functions, training configuration or execution policy are changed by this document.

Existing GraphPlan/LLMCompiler/P-ReAct planning remains the tool-execution route; this plan adds reasoning-budget and evaluator governance around it rather than creating a competing planner or workflow engine.
