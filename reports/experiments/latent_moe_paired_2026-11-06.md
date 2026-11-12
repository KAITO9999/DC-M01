# TinyCharGRU latent-MoE paired comparison

Date: 2026-11-06 / 07 (JST)

## Setup

- Fixed project split: 80 training rows / 20 validation rows.
- Three paired seeds: 17, 42, 73.
- Each run: 8 epochs × 40 batches = 320 optimizer steps.
- Same tokenizer, data fingerprint, batch size, learning rate, attention-I/O path and optimizer.
- MoE: 4 anonymous experts, top-2 routing, auxiliary coefficient 0.01, embedding 32 / hidden 64.
- Dense FFN control: same embedding 32 / hidden 64, one residual FFN 64 → 516 → 64.
- QAT, evidence weighting, external feedback weighting and RL were disabled.
- Checkpoints and logs were isolated in temporary directories and removed after each run.
- Validation generation calls TinyCharGRU.forward, so the MoE path is used during inference as well as training.

## Main results

| Seed | Variant | Parameters | Validation exact | Validation loss | Seconds |
|---:|---|---:|---:|---:|---:|
| 17 | Base (MoE off) | 21,338 | 1/20 | 0.7687 | 5.8480 |
| 17 | Sparse MoE | 87,898 | 14/20 | 0.1859 | 6.0968 |
| 17 | Dense FFN | 87,966 | 18/20 | 0.1612 | 5.6438 |
| 42 | Base (MoE off) | 21,338 | 4/20 | 0.7668 | 2.8832 |
| 42 | Sparse MoE | 87,898 | 20/20 | 0.0213 | 3.2293 |
| 42 | Dense FFN | 87,966 | 20/20 | 0.0010 | 2.7634 |
| 73 | Base (MoE off) | 21,338 | 4/20 | 0.6753 | 1.7898 |
| 73 | Sparse MoE | 87,898 | 13/20 | 0.3470 | 2.9895 |
| 73 | Dense FFN | 87,966 | 18/20 | 0.1078 | 3.4169 |

| Mean across 3 seeds | Base | Sparse MoE | Dense FFN |
|---|---:|---:|---:|
| Final validation loss | 0.7369 | 0.1847 | 0.0900 |
| Exact-match accuracy | 15.0% | 78.3% | 93.3% |
| Wall time | 3.507 s | 4.105 s | 3.941 s |
| Parameters | 21,338 | 87,898 | 87,966 |

## Key comparison: sparse MoE vs parameter-matched Dense FFN

- Dense FFN has only **68 more parameters** than MoE (0.078% difference).
- Dense FFN obtained **93.3%** average exact accuracy; MoE obtained **78.3%**.
- Dense FFN beat MoE on exact matches in seeds 17 (18 vs 14) and 73 (18 vs 13), and tied at 20 in seed 42.
- Mean validation loss was 0.0900 for Dense FFN vs 0.1847 for MoE.
- Mean wall time was 3.941 s for Dense FFN vs 4.105 s for MoE; only three tiny runs, so this is a rough observation rather than a stable speed result.

This means the initial gain over the 21k-parameter baseline cannot be presented as a MoE-specific gain. A parameter-matched dense feed-forward expansion does better on the current task. It is evidence that **capacity was a major confound** and that the current sparse routing implementation has not demonstrated a useful advantage.

## Capacity and compute caveat

Parameter count is matched, but compute is not. Per valid token, the control FFN performs approximately:

- Dense control: 64×516 + 516×64 = 66,048 multiply-accumulate terms.
- Sparse experts: top-2 × (64×128 + 128×64) = 32,768, plus a small 64×4 router.

The dense control therefore has roughly twice the FFN matrix work per token, yet performed better in this toy task. The wall-time measurements also include Python dispatch and small-tensor overhead and should not be used as a hardware throughput benchmark.

A second control widened the dense GRU hidden dimension to 152, reaching 89,626 parameters. Its mean exact accuracy was 16.7% and mean validation loss 0.7528, also below the sparse MoE result. That control changes recurrent width, so it is a budget-level comparison rather than a tightly isolated FFN control.

## Router observations

All four expert slots received assignments in all three MoE seeds. Mean assignment shares were approximately 23.9%, 30.7%, 19.8%, 25.6%; mean routing entropy was 1.119 nats (uniform maximum ln(4) ≈ 1.386); mean load-imbalance CV was 0.276. The router did not collapse to one expert in this micro-run, but numeric routing balance does not prove meaningful semantic specialization.

## Interpretation and next decision

This remains an **engineering smoke comparison**, not evidence of general learning improvement. The task is a tiny numeric-response holdout with only 20 validation rows, three seeds, and eight epochs. The current dense FFN baseline should remain the stronger capacity control for subsequent tests.

Recommended next:
1. Keep MoE opt-in; do not promote it to the default.
2. Use symbolic relation / transform tasks and later spatial datasets, with transformation-family holdouts.
3. Check whether expert routing yields a gain per active FLOP, not merely whether the experts receive balanced assignments.
4. Measure on a larger corpus before deciding whether to alter router loss, expert width, or dispatch implementation.

No production default was changed.
