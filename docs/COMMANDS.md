# DC-M01 Command Access Map

Updated: 2026-11-08 (Qwen3.5 provider integration)

## Intent

The CLI is a capability access layer, not a declaration that a specific model is the whole DC-M system. Public commands are organized by runtime lifecycle, AI provider, shared foundations, experiments, and interfaces. Legacy flat commands remain aliases during migration.

## Capability index (CLI-discoverable)

`npx DC-M capabilities list` is the command-access directory: it lists working access paths and explicitly labels experiments and planned capabilities. `npx DC-M capabilities show <id>` returns one machine-readable entry; `npx DC-M capabilities json` returns the full catalog. Provider manifests are discoverable through `npx DC-M -c providers list` and `npx DC-M -c providers show <id>`; select a chat-capable provider with `npx DC-M -c providers select <id>`. This catalog is an access index, not a provider registry, and does not advertise roadmap-only actions as runnable commands.

```bash
npx DC-M capabilities list
npx DC-M capabilities show ai.external.memory
npx DC-M capabilities json
```

## Canonical command groups

Runtime startup uses `npx DC-M start` as the standard public entry. `npx DC-M core start` and `npx DC-M -c start` are compatibility/namespace routes to the same handler; the `-c` prefix is the compact Core Runtime namespace. `-c` used after `train` (for example, `train -c CONFIG`) remains a separate training-option context. The HTML dashboard is exposed as `npx DC-M -html` and `npx DC-M interface dashboard`; both reach the same dashboard handler.


| Group | Command | Current implementation mapping | Status / boundary |
|---|---|---|---|
| Core Runtime | `start` (standard); `-c start` (compact namespace) | src.agent_runtime entry → ProviderRegistry → ProviderSupervisor | Starts only the selected inference provider; learning/reflection are separate jobs. `core start` remains a compatible namespace form. |
| Core Runtime | `-c status` | Existing live runtime monitor and backend report | Active. Ctrl+C exits monitor only. |
| Core Runtime | `-c stop` | Resident runtime stop request | Active. |
| Core Runtime | `-c config` | Existing settings menu | Active; config surface is still shared rather than provider-specific. |
| Core Runtime | `-c providers list` / `show <id>` / `select <id>` / `trust <id>` | Built-in and providers.d manifests, persisted selection, package-hash trust | Dynamic provider code is not imported until explicitly trusted; selection applies after restart. |
| AI | `ai chat` | `interact` against resident socket | Active; currently selected `qwen35-memory`; TinyCharGRU remains available as native fallback. |
| AI / Native | `ai native train [--epochs=N] [--config=FILE] [--without-teachers] [--auto-promote]` | Persistent learning-job manager and detached SFT worker | Default path trains an isolated candidate, evaluates it against the frozen active checkpoint, and never promotes unless explicitly requested and gated. |
| AI / Native | `ai native train --direct ...` | Legacy synchronous SFT trainer | Developer compatibility path; advanced legacy flags require explicit `--direct`. |
| AI / Native | `ai native status` | Existing runtime status monitor | Active alias to the resident monitor. |
| AI / Native | `ai native jobs list|start|show ID|cancel ID|promote ID|rollback ID` | Isolated learning job manager | Start trains a candidate from a job-frozen active checkpoint; cancellation, stale-worker reconciliation, evaluation, and runtime-stop/hash guards protect checkpoint operations. |
| AI / Native | `ai native token-candidates list|add TOKEN...|approve ID|reject ID REASON|training-tokens` | Manual tokenizer-piece candidate ledger | New entries remain pending; only explicitly approved pieces that occur in the selected SFT training split are appended to its tokenizer. |
| AI / Native | `python -m src.ai.native.train_sft --include-tool-demos [--tool-demo-dir DIR]` | Opt-in verified tool-demo SFT candidate import | Direct trainer only; validates v3 source hashes, imports train/valid splits, and holds test out. Use isolated checkpoint/log directories and omit `--promote-best` for candidate-only training. The Node `--direct` wrapper currently adds `--promote-best`. |
| AI / Native | ai native teacher list|ingest JSON|aggregate|aggregate-ingest|evaluate ID|approve ID JSON|reject ID REASON|delete ID|training-pairs | Provenance-aware teacher artifacts and consensus proposals | Consensus remains pending; only approved and passed rows enter SFT. HTML preview/raw/delete is also available. |
| AI / External | `ai external memory-test PROMPT` | `runtime_cli smol-memory` | Adapter experiment; stored input/output/state is not private KV/activation capture. |
| AI / Testing | ai test list|inspect|backend cpu|gpu|npu|state | Isolated ModelTestSuite | Backend and opaque llama.cpp slot-state tests are separate; state round-trip does not verify answer content or hidden-layer transfer. |
| AI / External | `ai external benchmark TASKS.json` | Paired baseline and memory-assisted harness | Experimental; reports exact match/latency and model/task fingerprints. Requires configured GGUF/llama.cpp. |
| Foundation / Memory | `foundation memory ...` | Existing memory command bridge | Active where the underlying runtime subcommand exists. |
| Foundation / Memory | `foundation memory history ...` | Markdown history cache (`md-cache`) | Active. |
| Foundation / Memory | `foundation memory compute ...` | Memory-compute experiment | Active as a specialized memory compute surface, not a general model provider. |
| Foundation / Compute | `foundation compute health|status|benchmark|route` | Existing health, live status monitor, benchmark, and route paths | Active; capabilities depend on actual backend availability. |
| Foundation / Learning | `foundation learning self-reflection ...` | Self-reflection control/benchmark | Active as existing experiment/control path; not equivalent to general-purpose autonomous learning. |
| Foundation / Execution | `foundation execution action ACTION [JSON]` | Bounded `agent-action` gateway | Active; allow-listed and audited. No model-generated action decoder is claimed. |
| Experiments | `experiments external-memory PROMPT` | External-model memory bridge | Explicit experiment; not selected as the resident default. |
| Experiments | `experiments self-reflection ...` | Existing self-reflection command | Active. |
| Experiments | `experiments media ...` | Media observation route | Active only for the currently implemented inspection route; vision model connection is not implied. |\n| Media | `media analyze PATH [--prompt TEXT]` | FFmpeg-normalized local image / scene-aware video keyframes → existing Qwen Vision provider | Active on the Qwen vision-enabled provider; at most 4 frames per request, video is sparse keyframe analysis rather than continuous decoding. No network input. |
| Interface | `-html` / `interface dashboard` | HTML dashboard server/browser entry | Both public forms use the same handler. Includes teacher candidate preview/raw inspection/deletion and learning-job promotion/rollback; starting jobs remains CLI-driven. |

## Compatibility aliases

The following flat commands continue to work: `start`, `interact`, `status`, `stop`, `train`, `settings` / `-s`, `benchmark`, `health`, `memory`, `memory-compute`, `md-cache`, `self-reflection`, `state-response`, `smol-memory`, `media analyze|inspect|snapshot|view`, `forecast`, `forecast-compare`, `route`, `agent-action`, `tool`, `memory-view`, and `token-candidates`.

They are implementation aliases, not separate architectural owners. Use `npx DC-M start` for standard startup; use `-c` for compact Core Runtime commands. New documentation should prefer the access forms listed above.

## Runtime / provider boundary

The provider registry and selection setting are connected to resident startup. `-c providers select <id>` switches the resident chat adapter; `qwen35-memory` is currently selected and TinyCharGRU remains the native fallback. Provider-neutral lifecycle is owned by src/core_runtime/supervisor.py. Third-party local manifests are hash-trusted before import. System SAF is the intended AI-selection authority, but its live resolver is not connected; the selector fails closed instead of using a substitute.

## Not yet implemented / must not be implied

- Direct import of arbitrary hidden-layer activations or private KV tensors into DC-M/TinyCharGRU; llama.cpp slot state is opaque same-model session state.
- Live System SAF integration and SAF-selected multi-teacher invocation (SAF resolver remains unconnected).
- Autonomous source acquisition is not active while the allowlist is empty; teacher consensus does not prove truth and does not auto-approve.

These are target capabilities. The command surface may reserve conceptual categories, but does not claim their implementation.


### Manual tokenizer pieces and tool demonstrations

Use `npx DC-M ai native token-candidates add numpy Path.read_text` to register multi-character pieces as pending candidates. Review with `list candidate`; use `approve ID` or `reject ID REASON`. Approval does not update weights: the next SFT run appends an approved piece only if it appears in that run's training split.

The generated tool-demo-v3 corpus remains separate by default. Import it only through `python -m src.ai.native.train_sft --include-tool-demos`; the loader verifies the manifest and current runtime source hashes, merges train/valid without duplicates, hashes test bytes only for integrity, and keeps test examples out. For candidate-only training, select isolated `--checkpoint-dir` and `--logs-dir` paths and omit `--promote-best`. The existing Node `train --direct` wrapper adds `--promote-best`, so it is not the candidate-only route.

## CPU thread budget

The admin dashboard's AI execution resource profile uses `cpu_cores` as the maximum compute-thread count for cooperating runtime paths. Save the profile and restart the resident provider for Native PyTorch / Qwen llama.cpp thread settings to take effect. Virtual Linux child commands receive per-process affinity and common numerical-library thread environment limits at launch. This is not a percentage CPU quota; see `docs/2026-11-15_cpu-thread-budget.md`.
