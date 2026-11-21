# Nonlinear curves and learning-readiness gate (2026-11-21)

## Status boundary

This document records the first implementation slice, not a claim that the complete autonomous learning architecture is ready.

- Implemented in this branch: bounded nonlinear curve primitives, assigned-interval occupancy clamping, separate objective progress/regression channels, and a time-aware ResourceFeedbackController path.
- Not yet wired: resolve_occupancy() into the peer-slot scheduler; measured duration_seconds from real training/runtime call sites; objective_progress_delta() into a trusted per-example evaluator/REINFORCE route.
- The SFT code path exists, but the default feature-freeze policy blocks it. This branch adds an isolated candidate-training feature profile; no training is started. This does not mean combined MoE + Effective Neuron learning is ready.
- No default model config, checkpoint, tokenizer, optimizer state, or production promotion policy is changed by this branch.

## 1. Pressure and duration curves

src/foundations/execution/curve_policy.py separates occupancy severity from elapsed-time accumulation.

For normalized occupancy rho and soft-start rho0 = 0.35, the bounded queueing-inspired pressure basis is:

q(rho) = min(1, (((max(0, rho-rho0)/(1-rho))/10)^1.25)

with q(rho)=1 at or above full utilization. This borrows the steepening shape of the M/M/1 response-time relationship W/S = 1/(1-rho); it is a bounded engineering penalty, not a claim that every DC-M resource behaves as an M/M/1 queue.

The time constant is:

tau(rho) = 120 / (1 + 7 min(rho,1)^2) seconds

and the saturating duration term is:

d = (1 - exp(-elapsed/tau))^1.15

The applied time multiplier is 0.10 + 0.90d. This retains a small immediate cost for short overload bursts while allowing sustained high pressure to accumulate cost much faster than sustained low pressure. The saturation prevents unbounded penalty growth for a long but steady task.

ResourceFeedbackController.evaluate(..., duration_seconds=...) now:
- Computes per-metric nonlinear pressure costs from observed usage divided by the supplied budget.
- Normalizes weights over metrics that were actually observed; missing metrics are not fabricated as zero.
- Applies the measured resource-cost channel once to verified quality.
- Keeps hard budget overrun, execution failure, and policy-violation penalties as separately attributable channels. The same in-budget occupancy is not charged again as a hard-constraint penalty.
- Exposes per-metric curve diagnostics and the supplied elapsed duration.

Important integration limit: duration_seconds defaults to zero for API compatibility. Call sites must pass measured task duration before the time-dependent curve affects real runtime accounting. No duration is inferred from wall-clock text or an unrelated metric.

## 2. Assigned occupancy interval and emergency cap

resolve_occupancy(requested, assigned_interval, ...) clamps the model's normal choice to the already assigned interval. Global free RAM, SSD capacity, filesystem free space, and system-wide memory pressure do not continuously resize that interval.

Only an explicit host emergency path may raise or tighten the effective upper bound, and it still cannot cross the immutable hard ceiling. The helper returns the original assigned interval and whether the emergency override was used, so the trace can distinguish ordinary model choice from host intervention.

This helper is implemented and unit-tested in isolation. It is not yet connected to the peer-slot/KV/memory/storage allocation runtime. Until that integration exists, it must not be described as enforcing the policy throughout DC-M.

## 3. Objective progress and regression

objective_progress_delta(previous, current) accepts independently verified, normalized objective potentials in [0,1]:

- delta = current - previous
- progress_reward = 0 when current = 1; otherwise max(0, current^1.5 - previous^1.5)
- regression_penalty = max(0, (1-current)^1.5 - (1-previous)^1.5)

The channels are separate. The reward curve rises more strongly as the potential approaches the goal; the regression curve grows as the state moves farther away. A transition whose resulting state is full completion (current = 1) is deliberately 0:0. Task-success reward, if any, remains a separate verified signal. No change and a stable achieved goal are also 0:0. This avoids paying the shaping curve for merely remaining at the terminal state.

This is deliberately nonlinear and therefore does not carry the strict policy-invariance guarantee of potential-based reward shaping. Ng, Harada and Russell's policy-invariance result requires the shaping term to retain the potential-difference form gamma*Phi(next)-Phi(current). The new helper is an objective-utility curve, not a drop-in replacement for that theorem. It must be evaluated against an unshaped control, with terminal-state handling and reward-hacking checks.

The existing persistent high-water progress reserve in RewardCurveController remains unchanged. It is a non-decreasing accounting reserve, not the same signal as the new per-transition objective delta. Do not merge the two balances or count one transition twice.

Integration limit: no trusted per-example evaluator currently feeds the default SFT/REINFORCE path. Dataset progress_potential metadata and model self-scores remain non-authoritative. The helper is ready for a future evaluator adapter, but is not automatically issuing training reward.

## 4. Research basis and limits

- Queueing theory: the M/M/1 mean response-time curve steepens as utilization approaches capacity. Reference overview: https://web.mit.edu/dimitrib/www/Queueing_Data_Nets.pdf. DC-M's multi-resource and thermal behavior is not literally an M/M/1 queue; the implementation uses the curve shape only.
- Potential-based reward shaping: Ng, Harada and Russell (1999), https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf. The policy-invariance condition is not preserved by arbitrary nonlinear positive/negative splitting.
- Constrained policy optimization: Achiam et al. (ICML 2017), https://proceedings.mlr.press/v70/achiam17a.html. This supports keeping hard constraints separate from the reward objective rather than relying on a single penalty to enforce safety.
- MoE routing: Switch Transformer, https://arxiv.org/abs/2101.03961; Loss-Free Balancing, https://arxiv.org/abs/2408.15664; φ-Balancing (2026), https://arxiv.org/abs/2605.15403. Auxiliary balancing losses can interfere with the primary objective; compare the current auxiliary-loss route against bias-adjustment and convex-potential/online-mirror-descent alternatives before tuning the current coefficient.

## 5. MoE and Effective Neuron: what is real now

- LatentExpertPool is already connected to TinyCharGRU.forward, with top-k routing, a router, expert MLPs, load statistics, and a differentiable balancing auxiliary loss.
- The current paired micro-experiment found that a parameter-matched dense FFN outperformed sparse MoE on the small numeric holdout (93.3% vs 78.3% mean exact accuracy across three seeds). This is not a general verdict, but it is sufficient reason to keep MoE opt-in rather than enabling it by default. See reports/experiments/latent_moe_paired_2026-11-06.md.
- Effective Neuron is a separate CPU reference state graph (SoA/CSR, ACTIVE/PARTIAL/DORMANT/SUPPRESSED, event/dense/auto, snapshots). NativeMemoryStateBridge can observe GRU state and issue typed proposals behind host approval; this is not a differentiable MoE expert layer and does not make the Effective Neuron graph part of the GRU's learned hidden state.
- effective_neuron_learning.py already provides threshold calibration, structured topology rewiring and four-way ablation report validation (dense / effective-neuron / MoE / MoE+effective-neuron). The missing piece is a reproducible experiment runner that produces all four reports from the same dataset lineage, seed and update/compute budget.

## 6. Learning start gates

| Route | State | What remains |
|---|---|---|
| Existing SFT baseline | CLI exists; default policy blocks it; run-scoped candidate profile added | Use the isolated profile and smoke dataset only after preflight |
| MoE SFT | Existing opt-in path | Repeat parameter-matched, multi-seed holdout; do not promote by toy result |
| Effective Neuron CPU reference | Implemented | Measure on target workloads; do not claim GPU/NPU execution |
| Threshold/topology calibration | Helpers and tests exist | Add a trace-producing offline runner and quality-gated checkpoint/rollback |
| Combined four-way architecture ablation | Comparator exists | Produce comparable dense/EN/MoE/combined reports |
| Dynamic objective reward | Pure curve helper exists | Connect only verified evaluator signals; compare shaped/unshaped |
| Occupancy interval policy | Pure helper exists | Wire to peer-slot and KV/memory/storage admission; preserve hard host caps |
| Time-aware resource penalty | Controller API updated | Pass measured elapsed duration from actual task lifecycle |

### Minimum safe sequence before the first integrated learning run

1. Keep the current checkpoint and default config as the dense reference.
2. Add a dedicated candidate experiment that records dataset fingerprint, tokenizer/model config, seed, update budget, wall time, memory, thermal state, and exact evaluation lineage.
3. Produce dense and MoE candidates first; do not mix Effective Neuron topology changes into the same first comparison.
4. Run Effective Neuron CPU reference and threshold/topology calibration on the same task traces, then add its combined variant only after each independent baseline is reproducible.
5. Keep reward-shaping, resource cost, failure penalties, and host hard constraints in separate ledger fields.
6. Only connect online policy learning after duration telemetry, assigned occupancy enforcement, evaluator provenance, holdout isolation and rollback are tested.

### Candidate SFT smoke command

The repository default configs/feature_freeze.json still keeps model.student_training and model.weight_mutation frozen. The isolated configs/feature_freeze_candidate_training.json enables only those two flags for a process that explicitly points DCM01_FEATURE_FREEZE_PATH at that file. model.student_promotion and agent.autonomous_tools remain frozen.

```bash
DCM01_FEATURE_FREEZE_PATH=configs/feature_freeze_candidate_training.json \
python -m src.ai.native.train_sft \
  --config configs/experiment.json \
  --checkpoint-dir checkpoints/candidate_sft_smoke_20261121 \
  --logs-dir logs/candidate_sft_smoke_20261121
```

The current experiment config points to the 80/20 numeric-response random-holdout dataset and is a pipeline smoke test, not evidence of general language competence. Do not add --promote-best. The command above was documented but not executed.

The integrated MoE + Effective Neuron + objective-shaped learning program is not yet ready to start as one combined run.

## 3.1 Stateful attainment controller follow-up (2026-11-21)

The pure transition helper intentionally returns zero shaping reward on the transition
that reaches 100%, but the stateful RewardCurveController.observe_attainment() now
adds a separate one-shot terminal_success_reward (default 0.05). It persists
terminal_success_awarded, so a first observation already at 100% or a later
transition to 100% is paid once, while repeated observations at 100% are not paid
again. The full-completion path is therefore not 0:0 in the stateful controller.

The same stateful path:
- decays the carried shaping reward balance during repeated attainment plateaus;
- adds a separate convex regression penalty when independently evaluated attainment
  falls;
- treats the first non-terminal observation as a baseline, not invented progress
  from zero;
- makes a repeated observation_id idempotent and rejects reuse with a different
  score;
- preserves the separate high-water progress reserve.

Focused tests for one-shot completion, plateau decay, regression and persistence are
in tests/test_attainment_feedback.py and are included in the current focused CI
workflow.

The requested "18–19" attainment band has not been encoded as a numeric default:
the scale/unit of that band was not present in the controller contract, whose
attainment input is normalized to [0,1]. Do not silently assume a 20-point scale or
reinterpret it as 18–19 percent. Add a bounded target band only after its scale is
explicitly defined.

