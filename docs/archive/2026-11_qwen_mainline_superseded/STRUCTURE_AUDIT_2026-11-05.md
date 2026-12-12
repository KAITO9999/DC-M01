# DC-M01 Structure Audit — 2026-11-05

## Scope / Active Path impact

Documentation-only inventory. **Active Path impact: none; no runtime code, import, CLI behavior, or training behavior changed.**

See [ACTIVE_PATH.md](ACTIVE_PATH.md) for the declared baseline and boundaries.

## Entry points

- Primary user-facing entry: `npx DC-M <command>` (`package.json` maps `DC-M`/`dc-m` to `cli/dc-m.js`).
- Resident service path: `npx DC-M start` → Node launcher → `python -m src.agent_runtime --service`.
- Compatibility/developer CLI: `python -m src.runtime_cli ...`; it is a broad internal command dispatcher, not the primary user-facing entry.
- Training: `npx DC-M train ...` invokes `python -m src.train_sft`; direct `python src/train_sft.py` is a developer route.
- Dashboard/HTML launch and low-level runtime controls are additional specialized interfaces, not alternative primary entries.

## Hub import inventory

A static AST import scan found approximately 35 import statements in each of `agent_runtime.py` and `runtime_cli.py` (including duplicate imports). The scan is syntactic: it does not distinguish imports needed on every path from feature-specific imports, and it does not inspect dynamic imports.

### `agent_runtime.py`

The resident runtime directly imports model/state/cache, canonical weights, runtime backend settings, learning/context/economy, memory reallocation, self-memory, pattern/context compression, self-reflection worker, curiosity/problem-solving, and Vulkan backend modules. The file contains service orchestration plus several feature-specific paths. This is the highest-value place to distinguish essential startup dependencies from optional feature imports. Keep model loading and resident service ownership explicit; lazy-load only optional features with demonstrated startup/dependency benefit.

### `runtime_cli.py`

The CLI dispatcher directly imports backend/configuration, capability routing, context/reward, learning runtime, memory reallocation, runtime extensions, self-improvement/reflection, model, self-memory, markdown history, tool learning, forecasting, Vulkan, subprocess, and memory-compute runtime components. It combines dispatch with many command handlers. A facade/handler split is a candidate, but first preserve exact CLI behavior and test coverage.

### `train_sft.py`

The training module directly owns JSONL validation, tokenization/example building, SFT/evaluation, elite selection, QAT, reward-control integration, optional REINFORCE, and the CLI. It imports TinyCharGRU and its character tokenizer directly. Split candidates are training data/encoding, evaluation/selection, optional RL/QAT, and CLI orchestration; do not mix this with resident inference. Preserve the current training contract until a model-neutral adapter is designed.

## Large-file split candidates (proposal only; not implemented)

1. `problem_solving.py` — separate problem/resolution storage and schema; scoring/priority; specialist-memory store; router; deterministic strategy adapters. Retain a compatibility facade for existing imports.
2. `train_sft.py` — separate dataset/encoding, train/evaluate loop, elite snapshot selection, optional QAT/RL components, CLI. First map shared functions/tests before extracting.
3. `runtime_cli.py` — retain dispatch and shared argument parsing; move cohesive command families to handlers/facades (memory/context, reflection/tuning, tool, forecast/media, route/agent-action). Lazy imports should occur at command boundaries.
4. `agent_runtime.py` — separate resident lifecycle/protocol from inference-turn orchestration and optional worker/feature adapters. Do not split merely by line count; keep socket ownership, checkpoint lock, model lifetime and request semantics cohesive.

## P0/P1 review notes

- The proposed Active Path includes model, memory, memory compute/reasoning, executor and runtime, but `model` currently means TinyCharGRU-specific code and is the planned replacement seam.
- `memory_layout_reasoner.py` and adaptive reasoning are not prerequisites for the current resident baseline; mark Experimental rather than adding them to core by default.
- CPU is the trusted baseline. OpenCL is an optional memory arithmetic executor; Vulkan is an optional current-GRU inference route. Automatic task-shape executor selection is not part of this baseline.
- The model-generated typed operation decoder is not implemented. The host-side planner/policy remains trusted; natural-language output must not be treated as direct memory mutation.

## Implementation-plan documents reviewed after this inventory

- `docs/2026-11-05_memory_reasoning_intent_and_priorities.md`: priorities 1–5, with priority 1 bounded ReAct/Plan-and-Execute/failure escalation, then dynamic memory reallocation, path comparison, state/history continuity, and learning/reflection integration. The plan states the SmolLM2 target is a real model replacement/conversion experiment, not an external reviewer. This remains future work and is not made Active by this audit.
- `docs/2026-11-04_360m_inference_console.md`: documents the 360M console and memory-augmented inference experiment; limitations explicitly include no claim of persistent cross-turn memory integration or learning from the 360M model. It should not be read as proof that the current TinyCharGRU has been replaced by SmolLM2.
- `docs/architecture_plan.md`: core philosophy is the source of truth; its older “next implementation step” focuses on typed numeric task-state and should be reconciled with the newer SmolLM2 replacement target before implementation begins.

## Remaining implementation proposals

- P0: clarify which exact modules constitute the stable memory/model adapter contract; add tests for entry/dispatch parity before changing imports.
- P1: collect measured import-time/startup costs and call-graph evidence; then lazily import only optional CLI/runtime feature families.
- P1: split the three large files only after extraction boundaries and compatibility facade are approved.
- P1: document model-dependent versus model-independent training/reward/self-reflection pieces in a separate migration matrix.
