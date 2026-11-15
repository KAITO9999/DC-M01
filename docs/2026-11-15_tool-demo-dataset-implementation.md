# P0 tool-demonstration dataset implementation (2026-11-15)

## Scope

This is the first implementation unit from the 2026-11-12 memory-first plan: demonstrate when DC-M01 should use deterministic calculator, typed memory, and independent verification capabilities before broad language SFT. It does not enable autonomous model-side execution.

## Added implementation

- `src/foundations/memory/workbench_tools.py`
  - `WorkbenchReadOnlyTools.search(query, limit, include_unverified)`: bounded lexical search over typed placements.
  - `WorkbenchReadOnlyTools.read(placement_id)`: exact-ID read.
  - `WorkbenchReadOnlyCompute.execute(program)`: bounded MemoryComputeSpace execution over a host snapshot, with read-only operations only.
  - Results preserve `reality`, `interpretation`, `verification`, source, and address labels.
  - The adapters have no write, edit, promotion, delete, or workflow mutation methods. `memory.compute` excludes all mutating operations and only indexes verified original relation facts.
  - Wall-clock timestamps and counters are omitted from the model-facing result to keep examples deterministic.

- `src/ai/native/tool_demo_dataset.py`
  - Uses the actual `safe_calculate`, `MemoryWorkbench`, `WorkbenchReadOnlyTools`, and `WorkbenchReadOnlyCompute` implementations. The Qwen runtime tool loop now exposes the same `workbench.search`, `workbench.read`, and `memory.compute` contracts.
  - Tool-selection proposals use the existing terminal `<dcm_tool_call>` schema and exact runtime allowlist names. Result-interpretation examples are separate SFT rows; the action proposal does not contain the tool result, and the later interpretation prompt receives the host-produced observation and verification record.
  - Includes arithmetic success, division-by-zero failure, confirmed memory retrieval, explicitly unverified/hypothetical memory, bounded path search and verification, incomplete-evidence refusal, and a no-tool-needed case.
  - Stable scenario IDs keep paired selection/interpretation samples in one split.
  - The manifest records generator version, source hashes, split counts, dataset hash, and candidate-only status.

## Generated candidate

Command:

```sh
python -m src.ai.native.tool_demo_dataset --output-dir data/curriculum/tool_demos_v1
```

Result:

| Item | Value |
|---|---:|
| Scenarios | 18 |
| Samples | 32 |
| Tool-selection samples | 17 |
| Result-interpretation samples | 15 |
| Train | 23 |
| Validation | 6 |
| Test | 3 |

Dataset SHA-256: `2fad64a954a58dea6ca9c8db65a212f7381bead5211059d6f60c4cee7d4dd25e`

Promotion status: `candidate_only`.

Active `data/train.jsonl` and `data/valid.jsonl` were not changed. No training job was launched and no checkpoint was promoted.

## Validation

- `python -m unittest discover -s tests -p 'test_tool_demo_dataset.py' -v`: 6/6 passed.
- The tests cover bounded/read-only search, typed verification labels, invalid arguments, selection/result separation, deterministic export, atomic per-file writes, and active-split preservation.
- Existing learning-job tests: 22/22 passed during the same work session.
- The focused Qwen runtime suite passed 59/59 after the read-only tools were connected. Full project suite, Ruff, and compileall have not yet been rerun after this addition.

## Remaining P0 work

1. Add memory lifecycle traces: store, retrieve, edit, forget, stale facts, conflicts, and exact target identity.
2. Add independent verifier negative cases and correction traces.
3. Expand the first batch toward the planned 40–60 tool-routing and 40 memory-lifecycle examples.
4. Review SFT-General-Japanese-60K, JaMathCoT, and Japanese Function Calling Trial source revisions, licenses, formats, contamination, and answer-verification quality before acquisition.
5. Keep external web-result training separate while `web.http` remains frozen. Do not silently enable network acquisition.
6. Only after the data contract is reviewed should the action proposal schema be expanded and connected to the TinyCharGRU chat loop. Host approval and FeatureFreeze remain mandatory.

## Explicit boundaries

- This candidate dataset is not active SFT data.
- It does not prove the model learned tool selection.
- It does not connect the Native Action Decoder to normal chat.
- It does not grant model autonomy, file/network/shell permissions, or memory mutation.
- It does not alter active model weights, checkpoint lineage, or provider selection.
