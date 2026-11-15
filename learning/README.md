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
