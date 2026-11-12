# External evaluation and correction records

This directory is separate from AI-generated evaluation scores, reward curves,
validation metrics, and model self-reflection.

The JSONL store accepts only these external source types:

- human_review
- external_tool
- dataset_annotation

Model self-evaluation is forbidden. Each record references a stable training
subject, an evidence/source ID, an explicit level 1–4, an outcome, and an
external verification flag. Unverified records may be retained for audit but
never change training priority.

## Four explicit priority levels

| Level | Priority label | Multiplier |
|---:|---|---:|
| 1 | Highest | 1.50 |
| 2 | High | 1.25 |
| 3 | Normal | 1.00 |
| 4 | Low | 0.75 |

These are relative training-priority labels, not correctness probabilities,
validation scores, or reward values. They are only accepted when explicitly
provided by an external source. The model cannot infer a new level from its own
confidence or score.

Corrections are stored as separate annotations and never overwrite a dataset
completion. A later promotion/import step must explicitly decide whether the
corrected answer becomes a training target.

The JSONL data is ignored by Git to avoid accidental publication of reviewer
identity, notes, and provenance. Keep this schema README under version control.
