# DC-M01 Learning & Memory Layout

This file is the navigation index for learning artifacts. It does not move, delete,
or promote any existing data.

## Canonical boundaries

| Location | Responsibility | Training eligibility |
|---|---|---|
| `data/curriculum/` | Curated task curricula and split datasets | Only explicitly selected train/valid files |
| `data/demonstrations/` | Demonstration-derived examples with source manifests | Candidate until independently verified and approved |
| `data/token_candidates.jsonl` | Manual tokenizer-piece proposals and approval state | Approved pieces only; only if present in the current training split |
| `learning/jobs/` | Job requests, run configuration, status and execution metadata | Never treated as training examples |
| `learning/diagnostics/` | Generated samples, loss snapshots and failure analysis | Evaluation/diagnostics only; never auto-ingested |
| `learning/candidates/` | Candidate heads and experimental artifacts | Not active production weights |
| `learning/approvals/` | Explicit host approval records | Authority metadata, not model knowledge |
| `checkpoints/` | Model/tokenizer/optimizer snapshots and lineage | Load only after compatibility and integrity checks |
| `memory/` and Workbench stores | Persistent operational/epistemic memory | Not automatically copied into SFT |

## Semantic data separation

Every semantic training example must keep these epistemic classes distinct:

- **Observed**: directly present in the input or independently verified evidence.
- **Inferred**: derived from observed information, with the inference path retained.
- **Predicted**: a hypothesis about the whole text or its continuation, not yet confirmed.
- **Unknown**: information that cannot be established from available input.
- **Contradicted**: a claim that conflicts with observed information or evidence.

A prediction must never be silently converted into an observation. Prediction targets and observed-semantic targets must have separate task labels and evaluation metrics. Alignment examples may teach the model to revise predictions when new evidence arrives, but should preserve the original prediction and the later observation as separate fields.

## Split and provenance rules

1. Keep train, validation and test splits physically separate.
2. Split by problem/template/source family where applicable, not merely by row.
3. Keep evaluator-only target frames and hidden labels out of model-facing training rows.
4. Store source/license/hash lineage in manifests or sidecars.
5. Diagnostics, generated completions and unverified demonstrations do not become training data automatically.
6. Checkpoint identity includes model architecture, tokenizer vocabulary identity, dataset fingerprint and run configuration.

## Existing implementation entry points

- `src/foundations/learning/semantic_evidence.py`: validated semantic frames, evidence relations and leakage-aware semantic SFT export.
- `src/foundations/learning/demo_snapshots.py`: verified demonstration snapshots and consolidation gates.
- `src/foundations/learning/memory.py`: feedback history and context-memory storage.
- `src/foundations/memory/workbench.py`: epistemic memory/evidence and host-approved model proposals.
- `src/ai/native/token_candidates.py`: pending/approved/rejected manual tokenizer candidates.
- `src/ai/native/semantic_learning.py`: separate whole-text prediction, observed-semantic and prediction-revision candidate records.
- `src/ai/native/subword_tokenizer.py`: experimental byte-fallback BPE and unigram tokenizer implementations.

## Current caution

This index documents the intended data contract; it does not claim that all stores are
already wired into one unified memory system. Integration, retention, deduplication,
consolidation and restore behavior must be tested before any store is considered canonical.

## NCM representation, controller and run artifacts

NCM introduces learned artifacts that must remain tied to the exact base tokenizer and data version. Keep these categories separate:

- **Versioned source:** codec/quantizer, level contract, generator, corruption policy, trace schema, training scripts, experiment recipes and tests belong in Git. Proposed module boundaries and learning order are documented in `docs/2026-11-15_ncm-semantic-tokenizer-integration.md`; paths remain proposals until those modules are implemented.
- **Dataset inputs:** raw sourced text, curated train/valid/test splits, source/license/provenance manifests and evaluator-only labels must remain distinct. Split by problem/template/source family and retain hashes and transformation lineage.
- **Derived representation:** base-tokenized sequences and hierarchical code sequences are derived from a specific tokenizer/codec version. Store their fingerprints and generator version; caches may be rebuilt, but must never be silently reused after any identity change.
- **Learned binary state:** encoder/decoder weights, residual codebooks, GRU/generator heads, optimizer/RNG/sampler state and selected intermediate checkpoints live under a run-specific experiment artifact directory, not mixed into source files or active checkpoints.
- **Policy traces:** persist initial state/seed, corruption type and parameters, affected scope/unit, level changes, intermediate-state references, stop/continue/rollback decisions, independent evaluator outcome and resource cost. Store evidence-bearing action/outcome records, not hidden chain-of-thought.
- **Promotion:** all artifacts remain candidate-only until independent holdout, replay, restore/rollback and resource gates pass. A manifest must bind base tokenizer, codec/codebooks, level definitions, model architecture, config, data split hashes and code revision.

Large latent tensors and repeated per-iteration states should not be committed to Git. Keep content-addressed references and selected checkpoints in the artifact store, with immutable manifests/hashes. Important candidate runs need a separate backup outside the working device; `.gitignore` excludes mutable `learning/experiments/` and checkpoint state, so local presence alone is not a backup. Never mix predicted semantic frames with observed labels or hidden evaluator truth.

## Peer-slot policy and internal model primitives

- Persist policy traces: model revision, slot topology, ready/idle/active/draining counts, occupancy/context/KV allocation, task partition/merge, typed inbox IDs, evaluator evidence, latency and measured resource/thermal cost.
- Store resident holding cost and verified attributable-failure multiplier separately. Baseline is two slots; additive holding cost applies above baseline, while only attributable verified failures receive 1.05. Do not rewrite historical reward events.
- Typed inbox content preserves source, parent task, trust class, provenance, expiry and delivery status.
- Toggle Notebook items persist content, enabled state and optional source/task references. OFF means not selected for current context, not deleted or completed.
- Timer traces persist purpose, monotonic elapsed measurement, session/boot identity and any wall-clock deadline needed across restart.
- Immutable snapshots persist revision, timestamp, component versions, scope and hash. Reads do not mutate live state; restore is separate.
- Large slot/KV states and tensors use content hashes/run artifact IDs rather than Git blobs. Keep source schemas/tests in Git and run artifacts in `learning/experiments/` or designated artifact store.

### NCM word/local and answer-visibility curriculum (planned)

- Word and local-span boundaries are derived metadata over the immutable base tokenizer. Store byte offsets, source language, segmenter identity/version, and source/template family.
- Keep answer-visible and answer-hidden variants in the same training curriculum, but never put hidden evaluator answers into model-facing records.
- Choose the visible/hidden sampling ratio only from smoothed, independently evaluated per-family success. Preserve a minimum hidden-answer share and report both routes separately.
- Do not create a second copy of a source/template family across train/valid/test when generating span variants.
- This curriculum is proposed in docs/2026-11-15_ncm-semantic-tokenizer-integration.md; it is not yet implemented by the current NCM byte-code training runner.

