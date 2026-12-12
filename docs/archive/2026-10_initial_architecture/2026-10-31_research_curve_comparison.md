# 2026-10-31 — Forecast and research comparison

## Measured baseline
Source: runtime/status.json and runtime/learning_economy.json, read-only.

- Tasks: 41,921
- Exact correct: 21,209
- Cumulative accuracy: 50.5928%
- Recent 100-task accuracy: 51%
- Historical attempt-ledger P/L: -42,378.8987
- Historical operating cost: 1,625.3987
- Historical cost per completed task estimate: 1,625.3987 / 41,921 = 0.0387729

The old ledger's reward events were counted per attempt. The v3 task ledger therefore starts separately and does not reinterpret that old balance. The old attempt P/L remains visible as a separate legacy figure.

## Terminal-task reward and break-even
Assumptions for the new task ledger:

- Verified terminal success: +1
- Terminal wrong answer or terminal execution failure: -1
- Intermediate wrong attempts: retained in the attempt trace; their inference/update time is counted as cost, but they are not each charged another terminal penalty.
- Operating cost per task: 0.0387729, estimated from the previous measured total cost divided by completed tasks.

With success probability p and equal +1/-1 terminal rewards:

`expected net reward = 2p - 1 - 0.0387729`

Break-even accuracy:

`p = (1 + 0.0387729) / 2 = 51.9386%`

The measured cumulative accuracy is 1.3459 percentage points below this break-even level; the recent 51% is 0.9386 points below it. This is close to break-even, but not yet profitable under the new terminal-task accounting.

## Three conditional curves
All scenarios use 150,000 future tasks in five stages of 30,000 tasks, a 0.1% execution-failure probability, +1/-1 terminal reward, and cost 0.0387729 per task. The current measured 41,921-task accuracy is used only as the starting accuracy estimate; legacy attempt P/L is kept separate.

| Scenario | Success-rate stages | Final task P/L | Final aggregate accuracy |
|---|---|---:|---:|
| Conservative | 51%, 52%, 53%, 54%, 55% | +3,184.065 | 52.474% |
| Moderate | 51%, 53%, 55%, 58%, 60% | +10,384.065 | 54.350% |
| Optimistic | 51%, 55%, 60%, 65%, 70% | +24,784.065 | 58.102% |

These are conditional projections, not a prediction that the model will achieve those success rates. The conservative curve is the appropriate reference until measured accuracy improves. The moderate and optimistic curves are sensitivity bounds.

## Research comparison and implementation fit

### Transformer attention
Vaswani et al., Attention Is All You Need (2017), define a Transformer built around attention and report the benefits of parallelizable sequence processing. DC-M01's TinyCharGRU has a narrower partial implementation: it retains a GRU encoder, then applies causal multi-head attention to its hidden states using identity Q/K/V views, with a content gate mixing the attended and direct streams. It has no learned Q/K/V projections and is not a full Transformer block. The implementation is consistent with the requested partial attention path, but it should not be expected to inherit the original Transformer's scaling or parallelization results.

Reference: https://research.google/pubs/attention-is-all-you-need/

### MoE-inspired input/output separation
Shazeer et al., Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer (ICLR 2017), use a trainable gate to select a sparse combination of many feed-forward expert subnetworks. DC-M01 intentionally does not reproduce that expert bank. Its gate mixes two representations (direct GRU state and attended state), while the host-side MemoryRegionReasoner separately manages input/context and answer-output slots. This is a content-dependent gate inspired by conditional computation, not a true sparse MoE.

Reference: https://research.google/pubs/outrageously-large-neural-networks-the-sparsely-gated-mixture-of-experts-layer/

### Importance-based memory consolidation
Chen and Cheng (2026), Learning What to Remember, compare a learned seven-factor memory value function against uniform, single-factor and recency baselines. Their blind-regime evidence-retention result is 0.770 ± 0.011 for learned multi-factor scoring, 0.657 for uniform weights, 0.518 for the best single factor and 0.368 for recency. This supports the decision not to use age alone as a value score. DC-M01 currently uses a much simpler static score: importance for consolidation, then importance plus query overlap for retrieval. It does not yet model reliability, goal relevance, task utility or learned weights. The paper supports the direction, not the numerical thresholds 0.05/0.30/0.55; those remain tunable engineering defaults.

Reference: https://arxiv.org/abs/2606.12945

### Retrieval experience should itself be remembered
Feng et al. (2026), The Retriever Should Remember, store sparse query-memory relevance scores and use causal low-rank completion to reuse retrieval experience. Their long-term memory experiments report 2.14–6.62% answer-accuracy improvements over semantic retrieval and useful performance when only 17.5% of candidates receive direct scoring. DC-M01 currently stores session content and importance but does not persist query-memory relevance feedback. The next research-aligned improvement is a small retrieval-feedback ledger that records whether a retrieved memory helped a verified task, then adjusts future ranking. The reported percentage gains cannot be copied into this model's forecast because the benchmark, model size and tasks differ.

Reference: https://arxiv.org/abs/2608.22767

### Learned eviction under tight memory budgets
The 2026 ACL Anthology paper Learning What Not to Forget reports a CPU-only learned relevance-eviction scorer and matched-budget gains over several baselines. DC-M01's current importance heuristics are not equivalent to that learned scorer. It should be evaluated against a keep-all baseline, recency-only, importance-only and query-overlap baselines with matched prompt budgets before claiming a quality improvement.

Reference: https://aclanthology.org/2026.emnlp-industry.177/

### Reward optimization versus supervised correction
Episodic Policy Gradient Training (AAAI 2022) uses episodic experience to adapt policy-gradient hyperparameters online. DC-M01's new reward drive is not policy-gradient RL: it adjusts the strength of supervised corrections using task accuracy and task-level net P/L. This is a safer incremental controller, but it cannot yet discover new strategies or autonomously choose reward-maximizing actions. A later RL stage would need generated trajectories, policy log-probabilities, a held-out verifier and explicit exploration controls.

Reference: https://ojs.aaai.org/index.php/AAAI/article/view/20694

### A shared rate-distortion view across KV and long-term memory
Colaco and Lahjouji (2026), What to Keep, What to Forget, frame KV-cache eviction, prompt compaction, recurrent state and agent-memory consolidation as a shared rate-distortion problem: retain information at a fidelity that preserves downstream task utility under a resource budget. They warn that recency or attention magnitude can discard information before the future query is known, and call for repeated-compaction evaluation under a common budget axis. This supports keeping the MD cache separate from KV cache at the implementation level while evaluating both with a shared utility/budget methodology. DC-M01 currently measures session-cache bytes and archive savings, but it does not yet measure end-to-end task-utility loss per byte across both caches.

Reference: https://arxiv.org/abs/2607.08032

## Research-informed adjustment
1. Keep the conservative scenario as the planning baseline; do not treat the optimistic 70% endpoint as evidence-based.
2. Preserve the separate attempt and terminal-task ledgers. This prevents retry penalties from distorting the task objective.
3. Keep importance-driven consolidation separate from query-conditioned retrieval.
4. Add reliability/task-utility factors and persist retrieval-feedback outcomes before tuning the memory weights. Treat KV cache and MD cache as different substrates but compare their retained task utility under a common memory/latency budget.
5. Compare memory policies on a held-out task set with equal context budgets. Track exact accuracy, task P/L, total compute cost, retrieval hit rate and bytes retained.
6. Do not claim the model has autonomous reward-seeking behavior until it actually selects among actions/policies using learned expected utility. Current reward drive only increases supervised correction effort when accuracy or task P/L is poor.
