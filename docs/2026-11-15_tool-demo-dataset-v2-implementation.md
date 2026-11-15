# Tool-demo dataset v2 — implementation record

Date: 2026-11-15

## Scope

Continue the HyAI/DC-M01-side memory-first implementation plan, not the Termux MCP-side plan. This candidate milestone expands the local tool-routing demonstrations and adds typed memory lifecycle traces while preserving host approval and read-only model-tool boundaries.

## Implementation

- `src/foundations/memory/workbench.py`
  - Added `fingerprint(placement_id)` for exact-record optimistic concurrency. The digest covers stable record content/state but omits wall-clock `created_at` and `updated_at` fields.
  - Added host-side `edit(...)`: requires exact placement ID, the current SHA-256 fingerprint and new provenance; resets `verification` to `UNVERIFIED`, clears confidence and disables reuse after content changes.
  - Added host-side `forget(...)`: requires exact placement ID and current fingerprint; static records require explicit `allow_static=True`; records with incoming references cannot be forgotten.
  - Static edit/forget writes use the existing atomic `MemoryStore.save_snapshot` path and roll back in-memory state if persistence fails.
  - These mutation methods are not exposed through the model-facing read-only tool adapter.
- `src/foundations/memory/lifecycle_verifier.py`
  - Added independent read-only checks for exact identity/payload, explicit freshness, conflicting verified original facts, and correction pairs.
  - Expiry is inferred only from an explicit `source.valid_until`; missing expiry is `UNKNOWN`, not implicitly current or stale.
  - Conflicts never select a winner. A correction requires the old fact to be `REFUTED`, the replacement to be `SUPPORTED` or `CONFIRMED`, both to be original facts on the same topic, and distinct source IDs.
- `src/ai/native/tool_demo_dataset.py`
  - Versioned the generator as `tool-demo-v2`.
  - Expanded calculator/tool-routing examples to 41 `tool_selection` rows and 39 separate `tool_interpretation` rows.
  - Added 40 memory lifecycle interpretation examples covering store/retrieve, edit/reverification, exact-ID forget, stale facts, conflicts, stale writes, reference guards, valid/invalid corrections and unknown freshness.
  - Lifecycle rows are host-observation interpretation tasks (`tool: null`); they do not train the model to call unimplemented write/edit/forget tools.
  - Split assignment is grouped by `template_family`, so a prompt family cannot leak across train/valid/test.
  - Export remains candidate-only and does not modify `data/train.jsonl`, `data/valid.jsonl`, or the active dataset.
- Output: `data/curriculum/tool_demos_v2/`

## Generated candidate

| Metric | Result |
|---|---:|
| Total samples | 120 |
| Tool-selection proposals | 41 |
| Tool-result interpretations | 39 |
| Memory lifecycle interpretations | 40 |
| Template families | 25 |
| Train | 83 |
| Valid | 22 |
| Test | 15 |
| Dataset SHA-256 | `91a1d42ccf35cb61590bea0295503b4eb7b36a7a488a703b7f1bdbc4c00f7e77` |
| Promotion | `candidate_only` |

## Focused verification

- `test_memory_workbench.py`: 37/37 passed, including stale fingerprint rejection, exact-target deletion, incoming-reference protection, static persistence and rollback on failed writes.
- `test_memory_lifecycle_verifier.py`: 7/7 passed.
- `test_tool_demo_dataset.py`: 9/9 passed, including runtime allowlist/schema, deterministic export, candidate-only isolation, 40 lifecycle rows, 41 tool-selection rows and template-family split isolation.
- `test_qwen35_memory_runtime.py`: 59/59 passed after connecting `workbench.search`, `workbench.read` and read-only `memory.compute` to the existing Qwen tool loop.
- `test_memory_compute.py`: 22/22; `test_tool_learning.py`: 7/7; `test_execution_trace_store.py`: 6/6 passed in the prior focused run.
- `compileall` passed for the edited Python modules. `git diff --check` is recorded separately below. Ruff is not installed in the Termux environment.
- Full project suite: `python -m unittest discover -s tests -q` passed **1,382 tests, 7 skipped, 0 failures** after v2 changes.

## Training/job state observed during resume

- `train-20261114-222807-adfc9ee3`: failed with SIGKILL after epoch 20; 0 exact matches in the saved full 284-row generation evaluation; baseline comparison did not complete. Candidate was not promoted.
- `train-20261115-020835-b737456c`: completed 6 epochs and full 100-row evaluation; 0 exact matches against a target of 1. Validation loss improved, but the exact-success gate was not met; no elite/reward-reserve promotion occurred.
- Neither run is evidence that the v2 tool-demo dataset has been trained or evaluated.

## External dataset review

A source/format/license review was appended to `docs/LEARNING_DATA_CANDIDATES.md`. `SFT-General-Japanese-60K`, `JaMathCoT`, `function-calling-ja-trial`, and `JaMARD` remain external candidates only. No external records were downloaded or merged. Immutable revision pinning, complete sample audit, source-overlap checks and independent answer validation remain acquisition gates.

## Test discovery cleanup

- Removed the untracked `tests/test_attention_generation_context.py` orphan. It imported a nonexistent helper and expected generation-time phase-weighting constructor arguments that are not in the agreed design. The architecture review explicitly keeps full-sequence attention as a measured ablation rather than the default generation path; training-time context phase weighting remains in `train_sft.py`. No production model behavior was removed.

## Deliberately deferred

- No `workbench.edit` or `workbench.forget` model tool was added; host-only mutation boundary remains.
- No native TinyCharGRU action-schema/chat-loop expansion was made. It remains gated on data-contract review and tokenizer/output compatibility.
- The planned 40 web-result evaluation examples and 30 structured-output examples remain outstanding. Calculator examples provide verified arithmetic routing coverage, but a dedicated wrong-draft numerical correction set is still outstanding.
- No candidate dataset was promoted to active training data.

## 2026-11-15 follow-up status

The 30 structured code-answer comparison examples are now implemented in data/demonstrations/structured_code_answer_v1/ with 18/6/6 splits and template-family isolation. The 40 real web-evidence examples remain pending source collection and provenance/licensing checks; they are not being replaced with synthetic rows. See docs/2026-11-15_backend-and-structured-output-followup.md.
