# DC-M01 Curiosity and Active Exploration

## Intent

Curiosity is a bounded runtime drive to reduce relevant uncertainty, discover missing information, test assumptions, and improve future action selection. It is not a reward for novelty by itself and must not turn into unbounded browsing or repeated speculative output.

The first implementation is a deterministic runtime policy. It is not a trained neural curiosity head, and it does not claim that TinyCharGRU independently invents or understands these actions.

## Action space

- identify_unknowns: list unresolved premises, variables, and boundary conditions.
- retrieve_related_memory: retrieve exact problem/resolution records from specialist memory.
- decompose_problem: use the existing decomposition adapter.
- seek_counterexample: propose adversarial conditions and boundary probes. A proposal is not a discovered counterexample.
- design_discriminating_test: prepare a minimal test that could distinguish hypotheses.
- compare_alternatives: propose comparison dimensions.
- inspect_failure: propose a structured failure investigation order.
- run_safe_calculator: run the existing AST-whitelisted calculator only when a unique valid expression can be extracted.
- request_missing_information: identify information that may change the conclusion.
- self_quiz: create recall, explanation, premise, and transfer probes.
- generate_transfer_exercise: create a bounded practice task that changes one condition.

No shell, arbitrary file access, network, or external side effect is exposed through the curiosity action executor.

## Selection policy

For each candidate action:

score = (0.27 novelty + 0.24 uncertainty + 0.19 action_relevance + 0.18 expected_information_gain + 0.12 learning_potential + 0.10 learned_action_value - 0.18 estimated_cost - repeat_failure_penalty) * (0.20 + 0.80 global_relevance)

The planner selects at most the requested budget (1–5 in the dashboard, 1–3 in the persistent runtime). The runtime default is one action after a user-facing response. A pulse is skipped when prior-memory similarity is high and the answer does not appear uncertain.

Novelty currently comes from the specialist store's hashed character n-gram similarity. This is a baseline and can miss semantic paraphrases.

## Intrinsic learning signal

The observation reward is:

reward = clamp(0.55 information_gain + 0.35 capability_gain - 0.25 action_cost, -1, 1)

Only observations marked validated by the trusted local executor update action values. Examples:

- A unique expression successfully executed by the safe calculator can update the calculator action value.
- An exact, sufficiently similar specialist-memory record can update retrieval value.
- A suggested counterexample, hypothesis, quiz, or exercise is not ground truth and does not update values merely because it was generated.
- Unvalidated outcomes are logged but do not update policy values.

This updates the runtime action-selection preference only. It does not update model weights or create SFT data automatically.

## Persistence and concurrency

- memory/curiosity_state.json: action values, pending action IDs, bounded recent observations.
- memory/curiosity_events.jsonl: append-only plan and observation history.
- Pending action IDs expire after 24 hours and are capped.
- POSIX file locks protect state read-modify-write and event appends across dashboard/runtime processes.
- State writes use a temporary file and atomic replacement.
- The dashboard exposes current action values and recent events.

## Runtime integration

configs/runtime.json enables curiosity_enabled with curiosity_budget: 1.

After a normal response is produced and committed, PersistentAgentRuntime may run one small curiosity pulse when novelty or answer uncertainty is high. The result is stored as last_curiosity, included in the local agent socket chat response, and appended to the curiosity event log. It never replaces or edits the already-produced answer. Directly constructed runtimes remain opt-in by default so unit tests and embedding applications preserve prior behavior.

The Problem Lab dashboard also exposes a manual Explore & learn action with a bounded budget and relevance control.

## Current limitations / next steps

1. The action proposals are deterministic templates and adapters, not LLM-generated research plans.
2. The runtime pulse is post-turn and bounded; there is no free-running background exploration while idle.
3. Novelty and uncertainty are heuristic estimates. A learned confidence/knowledge-gap estimator is not connected.
4. The self-quiz and transfer-exercise outputs are not yet sent back through a model-generated answer/evaluator loop.
5. There is no curiosity-specific supervised training pipeline yet. Validated action-value updates are a small online runtime policy, not neural weight training.
6. External web research, code execution, device control, and destructive actions are deliberately excluded from this first executor.
7. Memory retrieval remains character n-gram based pending semantic embedding and reranker evaluation.

## Verification

- Focused tests cover relevance gating, bounded action budgets, repeat-failure suppression, validated-only updates, action persistence across controller instances, local memory retrieval, decomposition, safe calculator execution, ambiguity rejection, self-quiz, transfer exercises, and dashboard/runtime integration.
- Final full test suite: 396 tests passed, one CUDA-dependent test skipped. Python compilation, embedded dashboard JavaScript syntax, and Node CLI syntax checks passed. HTTP smoke tests confirmed the curiosity API and action path; cross-origin POST was rejected (403), non-JSON POST rejected (415), and loopback JSON accepted (200).
- Main model checkpoint is not modified by curiosity. The existing SelfReflectionWorker was already running independently and continued its own training updates during this work; those background updates are not caused by the curiosity controller.
- The currently running service process was started before the new config was loaded. The curiosity setting takes effect on the next runtime start; the active worker was not interrupted.
