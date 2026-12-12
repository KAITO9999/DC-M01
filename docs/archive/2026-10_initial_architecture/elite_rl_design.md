# DC-M01: reward-guided training and elite snapshots

> **Historical design reference (2026-11-21):** This document captures the early SFT/REINFORCE/elite-checkpoint design. Current reward semantics and host-owned evaluator boundaries are governed by `docs/2026-11-13_master-implementation-plan.md` §1.6/§17 and the current reward/training source. Do not apply historical numeric thresholds without revalidation. Retained for design lineage.

Date: 2026-10-29

## Scope

This project now separates three concepts:

1. **SFT**: supervised cross-entropy updates, the default training method.
2. **REINFORCE**: an optional, small-policy-gradient phase that samples answers and uses the bounded answer reward.
3. **Elite snapshot selection**: a model-selection archive that only admits a checkpoint after at least one exact validation answer.

These are related but not interchangeable. A checkpoint being selected as an elite does not itself mean its weights were updated by RL. Training logs include a phase marker so SFT and REINFORCE steps can be distinguished.

## Reward used

The function in src/reward.py computes:

R = 1.0 for exact output; otherwise 0.05 × (character_similarity − 1.0) − 0.85 × bounded_distance − repeat_penalty

- Exact answer: +1.0.
- Non-exact answer: never receives positive terminal reward from character similarity alone.
- Numeric answers use bounded relative numeric distance; non-numeric answers use normalized edit distance.
- Far-error penalty is capped at 0.85; repeated wrong answers add 0.05 per repeat, capped at 0.2.
- Repetition is counted per identical (prompt, expected completion) pair. Unrelated prompts do not share a repeat counter.

This is a compact experimental reward, not a calibrated universal reward model. Exact-match validation remains the strongest admission signal for this numeric task.

## Optional REINFORCE phase

Use --rl-steps N to run N REINFORCE updates after SFT. The default is intentionally 0 in configs/experiment.json, because policy-gradient updates can increase variance or overfit this small character-level model.

Each step:
1. Samples rollouts from a subset of the training split at the configured temperature.
2. Scores each sampled answer with the answer reward, including the distance and repeat penalties.
3. Computes a baseline-adjusted REINFORCE loss from sampled-token log probabilities.
4. Adds a small entropy term and clips gradient norm to 1.0.
5. Measures validation loss and reward after the update and records the result.

The baseline is an exponential moving average of rollout rewards. This minimal implementation is intended as a local experiment, not a substitute for GRPO, PPO, RLHF, or a large-scale verifiable-reward pipeline.

Example:

    python -m src.train_sft --config configs/experiment.json --epochs 10 --rl-steps 2 --promote-best

Keep the validation split held out. Repeatedly tuning reward settings against it can overfit model selection to the validation set.

## Elite snapshot archive

Location: checkpoints/elite/

- manifest.json lists selected snapshots and their validation metrics.
- A candidate is admitted only if valid_exact_matches >= 1.
- Duplicate model weights are detected by SHA-256 over the state-dict tensor data.
- At most elite_snapshot_capacity candidates are retained (default 5).
- Ranking order: exact validation matches descending → mean total reward descending → validation loss ascending → earlier epoch.
- Lower-ranked files are removed after the manifest is atomically updated.
- Existing active/best checkpoints are re-evaluated against the current validation split before the first training epoch. Tokenizer-incompatible checkpoints are skipped.
- With --promote-best, the top elite snapshot is promoted when one exists. If the elite pool is empty, the persistent RewardReserve champion is preferred; the best validation checkpoint is the final fallback. A checkpoint with zero exact validation answers is never mislabelled as an exact-success elite.

The archive is intentionally strict. If the current model remains at 0/N exact validation answers, the correct result is an empty elite pool plus a visible explanation, not a fabricated success snapshot.

## UI and inference routing

Compute backend and inference route are separate saved settings:

- Compute backend: CPU / GPU / NPU. A hardware fallback can happen for one run if the chosen backend cannot pass its model inference probe; it does not rewrite the saved compute choice.
- Inference route: DC_MEMORY or MODEL_NATIVE. Menu item 4 toggles this setting explicitly; it does not select a hardware backend based on detection.
- Default inference route: DC_MEMORY (memory_first: true).
- DC_MEMORY uses MemoryWorkspace for prompt/context/answer handling and cached-state generation on CPU.
- MODEL_NATIVE bypasses MemoryWorkspace and uses standard full-prefix CPU generation.
- If Vulkan is explicitly selected and verified, Vulkan remains the compute backend; the inference-route choice controls whether input/output pass through the DC logical workspace.

MemoryWorkspace is a logical application-level workspace. Its slots do not physically relocate OS RAM pages or PyTorch tensors.

## UI result format

- Backend probe results use named checks with readable states: available, warning/partially connected, or unavailable.
- Inference health tests report compute backend, route, execution method, successful runs, and fallback errors separately. Execution PASS means the inference code ran; exact-answer PASS means the output equals the expected test value. One must not be inferred from the other.
- Training logs show 成功目標回数 / 成功回数 = validation examples / exact matches, plus reward, penalties, and elite-pool count. Runtime health separately prints 推論実行目標回数 / 実行成功回数 and 成功目標回数 / 成功回数（回答完全一致） = inference attempts / exact-output matches, plus a final expected-versus-actual answer judgement.

## Verification requirements

Before calling a result an improvement, compare:
- exact validation matches and held-out exact matches;
- mean reward and each penalty component;
- validation loss;
- standard inference vs DC memory-mediated inference on the same prompt/checkpoint;
- selected elite manifest entries and their weight hashes;
- whether --promote-best chose an actual elite or the reward-best fallback.

Do not use reward alone as proof of reasoning or generalization.


## Current persistent reward management (2026-11-01)

The detailed current contract is maintained in [2026-10-31_reward_control.md](2026-10-31_reward_control.md); the long-term design authority is [core_design_philosophy.md](core_design_philosophy.md).

Current integrated behavior:

- RewardCurveController persists dataset-scoped EMA, EWMA variance, recent reward samples, learning-rate scale, rollout EMA baseline, and monotonic progress reserves.
- Abnormal reward spikes and drops are both detected after warmup. The residual used for variance estimation is clipped so a single outlier cannot mask the next abnormal change.
- A curve anomaly halves the next learning-rate scale down to the configured floor; stable observations recover it gradually. The raw reward is not rewritten.
- RewardReserve keeps champion.pt, manifest.json, previous.pt, and previous.json. The manifest contains the checkpoint SHA-256 and evaluation; updates are staged and the previous champion/manifest are restored if replacement fails.
- Existing checkpoints are re-evaluated against the current dataset fingerprint. Compatible exact-success checkpoints seed the RewardReserve; prior best metrics also seed the best-validation rank so the first new epoch cannot overwrite a better result.
- Before REINFORCE, the best verified reserve is restored as the reference policy. Candidate updates are accepted only when exact matches, total reward, and validation loss pass the conservative guard and at least one metric improves. Rejected candidates restore both model weights and optimizer state and reduce the next learning-rate scale.
- Progress potential is currently derived from normalized validation loss, not from the numeric answer target. A dataset-scoped high-water balance is non-decreasing and has a hard 0.00 floor. The runner accepts optional per-row progress_potential and explicit progress_key fields and passes only new high-water increments into REINFORCE. The current numeric dataset has no such fields, so per-action progress reward is 0.00 until an independent evaluator supplies them; answer similarity is not used as a substitute.
- Training history is append-only JSONL and each run has a run_id. Dataset JSONL metadata is retained and included in the dataset fingerprint.
- These mechanisms are still calibrated for the small numeric task. Natural-language SFT, code, tool use, preference learning, and hardware routing need task-specific evaluators; numeric exact-match reward is not a universal LLM reward.
