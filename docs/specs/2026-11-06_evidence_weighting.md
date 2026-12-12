# DC-M: evidence probability and fast sample weighting

Date: 2026-11-06

Status: the evidence-aware path is implemented for opt-in SFT and the online correction API. Unit/integration tests pass. The current small synthetic benchmarks have **not** demonstrated a learning-speed improvement.

## Problem being addressed

A larger number of examples does not necessarily provide more information. Repeated outputs from the same model family, duplicated samples, and examples with unreliable labels can increase apparent evidence volume without adding independent information.

DC-M separates three quantities:

1. **Source reliability** — an estimate of how often a source's outputs passed independent validation.
2. **Hypothesis probability** — updated from the likelihood of supporting and contradicting evidence, with correlated outputs prevented from counting as independent votes.
3. **Relative training-sample weight** — a bounded multiplier on each sample's loss, not a probability that the label is correct.

A model's self-reported confidence is not treated as calibrated correctness probability. High uncertainty alone is not a reason to increase a sample's weight: noise and out-of-distribution examples can also be uncertain.

## Implemented components

### 1. Source reliability posterior

`SourceReliabilityLedger` uses a Beta posterior, defaulting to Beta(1, 1).

- An observation requires a non-empty `verifier_id`, a source ID, and a unique observation ID.
- Repeating the same observation ID is idempotent; conflicting reuse is rejected.
- The posterior mean is exposed as `probability_correct`, together with variance and observation count.
- JSON persistence uses temporary-file replacement; failed saves roll back the in-memory update.
- The configured prior is persisted and restored with the ledger.

The ledger does **not** authenticate a verifier. The caller must only submit outcomes from an actual deterministic evaluator or independent human review. A non-empty validator string is provenance, not cryptographic proof. Model self-approval and DC-M's own consensus output must not be counted as external verification.

### 2. Correlation-aware hypothesis probability

`BayesianEvidenceAccumulator` updates log odds:

[
log O(H\mid E)=\log O(H)+\sum_g \Delta_g
]

An evidence item contains a unique `evidence_id`, a `correlation_group`, a direction (`support=-1, 0, +1`), and the source's estimated reliability (r). A supporting item adds (+\log(r/(1-r))); contradicting evidence subtracts the same quantity.

Items in one correlation group are combined and capped at the magnitude of the strongest single item in that group. Multiple outputs from the same teacher family therefore cannot become many independent votes merely by repetition. Independent groups can accumulate. The grouping is explicit caller metadata; this conservative cap is not a learned model of arbitrary source dependence.

The current likelihood-ratio expression assumes a symmetric binary source (equal accuracy for support and contradiction). Domains with asymmetric false-positive and false-negative rates need separate sensitivity/specificity estimates.

### 3. Fast evidence-derived sample weights

`estimate_fast_evidence_weights` performs only source-ledger lookups and log-odds calculations. It does not run a model forward pass, gradient, or second-order update.

- Unknown source history starts at (P=0.5), yielding a neutral weight.
- Source reliability contributes to the support/contradiction likelihood ratio.
- Correlated evidence is grouped and capped before conversion into relative weights.
- Weights are projected into [0.25, 2.0], with mean 1 across the input collection.

The values are **relative optimization weights**, not calibrated probabilities. Their usefulness depends on the quality of source history, evidence provenance, and correlation-group assignment.

### 4. Optional one-step meta sample weighting

`estimate_meta_sample_weights` is an OMSI-inspired small-batch meta-update:

1. Compute one virtual SGD update using the correction/replay batch.
2. Evaluate the virtual model on a separate verified proxy batch.
3. Differentiate proxy loss through the virtual update to estimate which training samples help or harm the proxy objective.
4. Project weights to [0.25, 2.0].
5. Accept only if proxy loss improves; otherwise return uniform weights.

The real model parameters are not changed during estimation. The later online update performs the actual model update. This is substantially more expensive than the fast evidence path and is disabled by default in `SelfReflectionWorker`; it must be explicitly enabled.

## Current integration

### SFT

The normal SFT entrypoint supports explicit opt-in:

```sh
python -m src.ai.native.train_sft --include-approved-teachers --evidence-weighting
```

Alternatively, `configs/experiment.json` can set:

```json
{
  "evidence_weighting": {
    "enabled": true,
    "ledger_path": "logs/source_reliability.json",
    "minimum_weight": 0.25,
    "maximum_weight": 2.0
  }
}
```

The CLI flag enables the feature; otherwise it remains off unless the config enables it.

When approved teacher rows are included, `TeacherDataset.sync_source_reliability` imports all artifact outcomes with explicit passed/failed validation, verifier identity, teacher ID, model version, and artifact ID. Failed historical examples inform source reliability but are not included as approved training samples. Repeated synchronization is idempotent. Unverified records, records without explicit validator identity, and `dc-m:` consensus artifacts are skipped.

The training rows' provenance is retained. Corpus-wide sample weights are computed once before epoch shuffling and then indexed into each batch. They are **not renormalized within each batch**: doing so would erase source-quality differences whenever a batch happened to contain one teacher family only. The loss denominator remains the unweighted completion-token count, so a high- or low-trust batch keeps its relative scale through the optimizer step. The corpus weights have mean 1 and bounds [0.25, 2.0].

When evidence is absent, the original global token cross-entropy path is used. With all weights equal to 1, the weighted loss is mathematically and numerically equivalent to that original path.

Training history and checkpoints record whether weighting was enabled, number of affected batches/examples, corpus/batch weight spread, number of source observations synced/skipped, and ledger path.

### Online correction

- `OnlineLearningController.learn(..., evidence_weights=...)` accepts one bounded weight per correction/replay sample and applies it to each sample's completion loss.
- The online API validates weight count, bounds, and mean-one normalization (the correction/replay set is normalized together).
- `SelfReflectionWorker` can retain task provenance, derive evidence rows, and send fast weights when a `SourceReliabilityLedger` is supplied.
- The one-step meta path is optional; `enable_meta_weighting=False` is the default.
- Legacy learner signatures retain the previous replay behavior.

### Explicitly deferred

DC-M MCP/API integration is deferred until the DC-M core itself is considered complete. No MCP endpoint, transport, authentication, or runtime connection is implemented here.

## Validation performed

Focused validation on 2026-11-06:

- Source ledger: verified-only updates, idempotency, conflict rejection, persistence/restoration of custom priors.
- Bayesian evidence: correlated repetition cap, independent support/contradiction, neutral unknown-source behavior.
- Fast weighting: source history separates strong and weak sources; unseen sources stay neutral.
- Meta weighting: controlled contradictory-label sample is downweighted against an independent clean proxy; no model parameter mutation during estimation.
- TinyCharGRU compatibility and online checkpoint persistence.
- Teacher dataset integration: passed and failed outcomes sync once; missing validator and DC-M consensus are skipped.
- SFT loss: equal weights preserve the old global token loss; global corpus weights persist into single-source batches; absent provenance preserves the legacy route.
- Full new/affected focused test group: 60 tests passed after corpus-level weight normalization.
- Full project discovery run: 646 tests passed, 1 skipped, 0 failed (exit code 0).

## Performance results and limits

### Initial online correction pilot

Three seeds, 20 updates per seed, 20% injected label noise, and a small proxy/test split:

- Uniform replay: mean final test loss 3.217793, mean exact accuracy 3.3%, mean time 1.354 s.
- One-step meta weighting: mean final test loss 3.217811, same mean exact accuracy, mean time 1.536 s (about 13% slower).

### Source-grouped pilot

Three seeds, 30 updates per seed, 40 training rows, 10 verified proxy rows, and 10 untouched test rows. Source quality histories and source-specific corruption were synthetic and independent from the held-out labels:

| Route | Mean final test loss | Exact accuracy | Mean update time | Relative time |
|---|---:|---:|---:|---:|
| Uniform replay | 3.262200 | 0% | 0.633 s | 1.00× |
| Fast evidence | 3.262178 | 0% | 0.660 s | 1.04× |
| One-step meta | 3.262254 | 0% | 2.059 s | 3.25× |

In this small pilot, fast evidence made a tiny loss difference but did not improve loss reduction per second; one-step meta was much slower. Exact-generation accuracy stayed at zero for all routes. These data **do not demonstrate faster learning**. The benchmark is a mechanism/stress check, not a generalization claim.

### Known limitations / next work

- No semantic/embedding duplicate detection; exact duplicate identity is idempotent, but near-duplicates can still over-count.
- Source reliability is available to the teacher/SFT and online-worker paths, not every provider route.
- Source correlation groups are caller-supplied and may need a hierarchy (provider family, model family, shared fine-tune/base).
- Source reliability uses a symmetric binary correctness assumption and requires more data to be stable.
- A probability-calibration claim requires a separate calibration split and metrics such as Brier score, reliability diagrams, and ECE.
- The current test split is small and exact accuracy did not improve. The next meaningful experiment needs larger independently held-out task families, multiple seeds, and matched compute budgets.
- Compare with simpler baselines (uniform, fixed source weighting, loss-priority/replay) before adding complexity. Measure updates-to-target-quality and wall-clock-to-target-quality, not only final loss.

## Research references

- Hemati & Borth, *Sample Weight Estimation Using Meta-Updates for Online Continual Learning* (OMSI), 2024: https://arxiv.org/abs/2401.15973
- Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017: https://proceedings.mlr.press/v70/guo17a.html
- Schaul et al., *Prioritized Experience Replay*, 2015: https://arxiv.org/abs/1511.05952
