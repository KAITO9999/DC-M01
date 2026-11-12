# Training / validation integrity (2026-10-31)

## Findings

- The old numeric split used 1-80 for training and 81-100 for validation. This is an extrapolation split, not a representative holdout for selecting a character-copy model.
- Checkpoint admission previously re-evaluated old weights against a new validation split without proving that the checkpoint's training data did not overlap that validation data.
- QAT proxy scores were used for best/elite selection even though the active runtime loads the float master model_state_dict.

## Changes

- Checkpoints and every SFT/REINFORCE history record now carry a SHA-256 fingerprint of the ordered train/validation rows.
- Existing checkpoints without provenance, or with a different fingerprint, are excluded from elite admission.
- The default numeric experiment now uses a deterministic random 80/20 split (seed 42). The old contiguous split remains available for separate range diagnostics and rapid-loop workflows.
- python src/evaluate.py now defaults to the validation file in the selected experiment config; an explicit --data still overrides it.
- QAT proxy evaluation remains recorded as a quantization diagnostic. Best-checkpoint and elite selection use float-master metrics because that is the current deployable inference path.

## Observed trial

- Float/no-attention random-split trial: 7/20 exact.
- QAT + attention trial: QAT proxy reached 19/20, but its promoted float checkpoint evaluated at 16/20.
- After switching selection to float-master metrics, the selected epoch-102 checkpoint scored 18/20 (90%) on the disjoint random holdout.
- The old contiguous 81-100 set scored 18/20, but it is not a clean holdout for this model because most values in that range were included in the new random training split.

The current score is a small controlled copy-task measurement, not evidence of general reasoning or open-domain language capability.

- SFT tokenizer vocabulary is now built from training rows only. Validation-only symbols map to the tokenizer's UNK ID; this avoids using held-out text to expand the vocabulary. A dedicated test covers this contract.
