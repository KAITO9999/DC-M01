# External correction path audit and repair (2026-11-07)

## Finding

The feedback store persisted verified correction text and used feedback priority to weight the original training row, but the SFT pipeline did not materialize correction text as the completion target. A correction could therefore increase priority on the original (incorrect) completion while its replacement remained unused.

## Repair

- ExternalFeedbackStore.apply_verified_corrections() copies rows and applies verified corrections only.
- A correction is interpreted as the full replacement completion for its matching subject.
- The original subject ID is retained in external_feedback_subject_id so priority lookup still resolves after the completion changes.
- Corrections are applied before tokenizer construction, token-budget validation, and SFT loss calculation.
- Unverified corrections are ignored.
- If verified reviewers disagree, the original target is preserved; the system does not choose by priority.
- Conflicted correction rows receive neutral external sample priority, preventing unresolved feedback from boosting the original target.
- Summary metrics record applied corrections, conflicts, and unmatched subjects.
- The feature remains opt-in through the existing external-evaluation config/CLI switch. No default config was enabled.

## Verification

- Store-level tests cover correction materialization, conflicting target handling, and neutral priority for conflicts.
- Existing external-feedback, evidence-weighting, and training integration tests: 25 passed after the first integration.
- Dedicated end-to-end test verified the correction enters the tokenizer vocabulary and training fingerprint: 1 passed (2.375 s).
- Scoped Ruff check passed.
- py_compile passed for implementation and test files.
- Full suite after initial correction integration: 691 tests, 1 skipped, 0 failures (24.412 s).
- Final full-suite task `6b0d9d8028624f22` completed successfully after the conflict-priority guard: 691 tests, 1 skipped, 0 failures (22.871 s).
- Workspace has no .git metadata. Review against backups/2026-11-06-pre-moe-routing-metrics/ is required instead of git diff.

## Completion and remaining verification

The previously pending full-suite result is now confirmed. The correction integration and conflict-priority guard are covered by the test suite. Source comparison against `backups/2026-11-06-pre-moe-routing-metrics/` remains useful because this workspace has no `.git` metadata. No real feedback records or training checkpoints were modified by these tests.
