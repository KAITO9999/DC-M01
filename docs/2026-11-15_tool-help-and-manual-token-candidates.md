# 2026-11-15 — Python help, tool demonstrations, and manual tokenizer candidates

## Runtime reference help

The Qwen memory runtime now exposes `python.help(module, symbol?, max_chars?)`.

- It accepts installed Python standard-library and builtin module names only; third-party packages are not imported through this endpoint.
- It resolves requested public symbols with static attribute lookup and returns bounded `pydoc` output (128–4096 characters).
- The standard-library module is imported to inspect its own documentation (`module_import_performed=true`); examples and arbitrary user code are not executed (`examples_executed=false`, `user_code_execution_performed=false`). Interactive/demo modules such as `antigravity` and `this` are excluded.
- Documentation is reference data, not authority: it is explicitly marked untrusted, and model instructions require ignoring embedded directives and never executing examples.
- The system prompt directs the model to inspect this reference before guessing APIs or repeating trial-and-error calls. It also treats Python standard-library APIs as available by default unless the runtime reports that a specific module/API is absent.

## Tool-demo v3 corpus

`python -m src.ai.native.tool_demo_dataset --output-dir data/curriculum/tool_demos_v3` generates an isolated candidate corpus.

Current generated corpus:

| Split | Rows |
|---|---:|
| Train | 50 |
| Validation | 52 |
| Test | 24 |
| **Total** | **126** |

The v3 additions include three actual installed-help lookups: `json.dumps`, `pathlib.Path.read_text`, and `argparse.ArgumentParser.add_argument`. Each is represented as a tool-selection proposal and a separate result-interpretation sample. The generator verifies the requested symbol and important cited terms against the actual returned pydoc output before accepting each fixture.

The normal candidate manifest is marked `candidate_only` and records source hashes. `train_sft` imports demos only when explicitly invoked with `--include-tool-demos`; the loader verifies the generator, candidate-only status, active-data non-mutation marker, and current source hashes. It deduplicates prompt/completion pairs, parses only train and validation splits; it hashes the test split bytes for corpus-integrity verification but never deserializes or uses test examples. This option currently belongs to the synchronous direct trainer; the persistent job path does not automatically import the demo corpus. For a candidate-only training run, use explicit isolated output paths and do not pass `--promote-best`. The existing Node `train --direct` wrapper adds `--promote-best`, so it is not the candidate-only path.

Example candidate-only invocation (not executed during this change):

```sh
python -m src.ai.native.train_sft \
  --config configs/experiment.json --epochs 1 \
  --init-checkpoint checkpoints/dc_m01_tiny.pt \
  --include-tool-demos \
  --checkpoint-dir checkpoints/experiments/tool_demos_v3 \
  --logs-dir logs/experiments/tool_demos_v3
```

## Manual tokenizer candidate workflow

Candidates are stored in `data/token_candidates.jsonl` with a stable ID, SHA-256, source=`manual`, and one of three states: `candidate`, `approved`, `rejected`.

```sh
npx DC-M ai native token-candidates add numpy Path.read_text
npx DC-M ai native token-candidates list candidate
npx DC-M ai native token-candidates approve <ID>
npx DC-M ai native token-candidates training-tokens
```

Approval is a metadata transition, not a weight or active-checkpoint change. New entries remain pending. At SFT tokenizer construction, only approved multi-character pieces that occur in the selected training prompts/completions are appended. Missing pieces are reported as unused and consume no vocabulary row. Char and hybrid-byte tokenizers use longest-match piece encoding with the existing single-character/UTF-8-byte fallback. Existing checkpoint vocabulary IDs are preserved when extending a checkpoint vocabulary.

The candidate store is bounded (4096 total; 256 per add request; 2–64 characters/256 UTF-8 bytes per multi-character piece) and validates reserved control tokens, whitespace, control characters, duplicate IDs/tokens, and content hashes. Rejected/approved records cannot be transitioned again.

## Reward schedule correction

The runtime success-only reward multiplier uses the user's piecewise-linear schedule:

| Generation duration | Multiplier |
|---:|---:|
| Up to 10 seconds | 100% |
| 30 seconds | 80% |
| 1 minute | 60% |
| 10 minutes | 50% |
| 20 minutes | 40% |
| 40 minutes | 30% |
| 60 minutes and beyond | 20% |

Values between anchors are linearly interpolated. Only positive verified-success reward is multiplied; zero and negative reward values remain unchanged. The 20% lower bound preserves some credit for very long successful tasks. Latency remains separate from quality-only memory A/B comparison and is not a cleanup/maintenance scheduler trigger.

## Verification boundary

The help API, tool dispatcher, v3 generator, candidate-loader provenance checks, tokenizer piece encoding, approval ledger, CLI routing, and SFT integration were covered by focused tests. No model training job was started as part of this implementation; the active checkpoint and promotion state were not modified.
