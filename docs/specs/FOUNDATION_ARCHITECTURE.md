# DC-M01 Foundation Architecture

Updated: 2026-11-28 (upper inference architecture alignment).

> This document defines implementation ownership boundaries within the wider DC-M Dynamic Memory system. Native Learning, External AI Intake, and Shared Foundations are technical lifecycles, not separate products or separate cognitive worlds. The single-GRU visual model in `docs/2026-11-11_gru-native-multimodal-rebuild-plan.md` remains an implementation candidate, not a permanent system-wide topology constraint. The 2026-11-21 system design is `docs/2026-11-21_dynamic-memory-system-architecture-amendment.md`; the upper inference controller is `docs/2026-11-28_unified-inference-architecture.md`; training order is `docs/2026-11-28_unified-inference-learning-sequence.md`; reconciliation and current implementation gaps remain in `docs/2026-11-13_design-implementation-reconciliation.md`.

## Purpose

DC-M01 keeps two different model lifecycles separate:

1. **Native AI**: models whose architecture, weights, tokenizer, training and model-specific state are owned and changed by DC-M. TinyCharGRU is the current native model. The long-term path includes distillation from multiple external teacher models and controlled acquisition of verified learning material.
2. **External AI**: models created and maintained outside DC-M. DC-M imports them through a runtime adapter, observes only the capabilities they expose, and connects their input/output/session state to DC-M's memory and execution foundations.

Both model families use shared, model-independent foundations. A model adapter must not make an external model appear to expose weights, hidden activations, or a private KV cache when the underlying runtime does not expose them.

## Clarified target: separate foundations, shared core

The user clarified the intended long-term roles on 2026-11-05. This is the governing interpretation for future implementation:

- **Native-learning foundation (`ai/native`)**: DC-M-owned models, model-native state, training, distillation, and eventual self-directed acquisition of learning material. TinyCharGRU is the initial native model, but the foundation must not assume that its current character-GRU architecture is permanent.
- **External-AI intake foundation (`ai/external`)**: imports models created elsewhere and provides adapters for their real inference/state interfaces. The immediate experiment is to integrate an external model into DC-M-managed memory as directly as the available runtime permits, then measure how much inference continuity/state retention is achieved. It is not merely an external reviewer or a prompt-history feature.
- **Shared DC-M foundations (`foundations/*`)**: model-independent logical memory, compute, execution, and learning/feedback services. They support both paths without pretending their model internals are interchangeable.

The native-learning path may consume external-AI outputs as teacher material, but external outputs are **candidate data**, not verified truth. Source identity, model/version, provenance, validation, and evaluation results must travel with each candidate. Autonomous collection remains gated by host-side source permissions, budgets, validation, and rollback.

### External memory integration: staged evidence, not a naming shortcut

The experiment must distinguish these levels:

1. **I/O bridge** — DC-M invokes an external model and stores selected context/output/history. This proves the adapter and persistence path only.
2. **Runtime-managed state continuity** — a supported runtime keeps or restores session/KV state; DC-M can inspect or control it only to the extent the runtime API exposes it.
3. **DC-M-managed model state** — model inference state is represented in DC-M's managed memory with verified read/write/restore semantics during inference. This is the target of the direct-integration experiment; it cannot be claimed from prompt injection or post-hoc history storage alone.
4. **Physical memory placement** — movement/placement of actual tensors, cache pages, or RAM/GPU allocations. This is a separate claim requiring separate instrumentation and is not implied by logical memory management.

The comparison should record which level each tested model/runtime actually reaches. Do not infer level 3 from level 1, or level 4 from levels 1–3.

## Canonical package map

    src/
    ├── ai/
    │   ├── native/                    # DC-M-owned models and model-specific learning
    │   │   ├── model.py               # TinyCharGRU and CharTokenizer
    │   │   ├── train_sft.py           # native-model training pipeline
    │   │   └── online_learning.py     # correction-driven TinyCharGRU updates
    │   └── external/                  # third-party model adapters and memory bridges
    │       ├── llama_cpp.py           # GGUF / llama.cpp process adapter
    │       ├── llama_inference.py     # SmolLM2-360M inference and route checks
    │       └── memory_runtime.py      # external inference through DC-M memory
    └── foundations/
        ├── memory/                    # shared logical memory, state and persistence
        │   ├── store.py
        │   ├── reasoning.py
        │   └── workspace.py
        ├── compute/
        │   └── executor.py            # trusted CPU/OpenCL numeric executors
        ├── learning/
        │   ├── memory.py              # context and feedback records
        │   └── economy.py             # reward/cost accounting
        └── execution/
            └── actions.py             # bounded action gateway

## Ownership boundaries

| Area | Native AI | External AI | Shared foundation |
|---|---|---|---|
| Model weights / architecture | Owned by DC-M | Opaque or provider/runtime-managed | No ownership assumption |
| Tokenizer / model-specific cache | Native implementation | Adapter reports actual support | Common metadata contract |
| Model-specific training | SFT, online update, future distillation | Only when an explicit fine-tune/conversion path exists | Verified feedback and evaluation services |
| Memory | Native active state can be integrated where supported | DC-M stores observations, selected context, outputs and exposed session state | Memory graph, workspace, snapshots, history |
| Compute | Model-compatible executor | Runtime-supported executor only | CPU reference, verified backend interfaces |
| Execution | Native inference and future learned actions | Adapter invocation and capability-gated actions | Bounded action protocol and audit |

The shared learning foundation stores and evaluates feedback. It does not imply that every registered model can be trained through it. online_learning.py remains in ai/native because it directly updates TinyCharGRU parameters.

## External-model memory experiment

The immediate experiment is to compare how much task continuity is retained when the same external model is used:

- **Baseline**: external model invocation without DC-M memory retrieval.
- **Memory-assisted**: DC-M observes the supplied state, selects memory, composes the inference input, commits the answer, and restores that history on the next turn.
- **Native comparison**: TinyCharGRU through the native path, where its own recurrent state and weights are visible to DC-M.

Keep model fingerprint, task set, prompts, generation budget, temperature, and evaluation rules fixed. Report answer correctness, cross-turn recall, state continuity, latency, token/context cost, memory storage cost, and failure rate separately.

### State visibility must be reported honestly

The current SmolLM2-360M route uses a llama-cli subprocess. DC-M can persist observed state, prompts, selected memory, answers, and turn history. This does **not** mean the GGUF weights, hidden activations, private KV cache, or internal reasoning trace have been imported into DC-M memory. The current route therefore measures **memory-mediated continuity around an external model**, not direct capture of the model's hidden inference state.

Each adapter should report these independently:

- weights: opaque / readable / DC-M-owned
- tokenizer: opaque / exposed / adapter-owned
- KV cache: inaccessible / session-managed / exportable
- activations or hidden state: unavailable / partial / exportable
- session continuity: stateless / runtime-persistent / DC-M-restored
- training or fine-tuning: unavailable / external-only / DC-M-controlled

Only claim a stronger form of direct integration when the actual runtime supports it and read-back is verified.

## Native AI long-term learning direction

The planned native path is broader than supervised training on a fixed local file:

1. Import teacher outputs from multiple external models through the external-AI foundation.
2. Preserve teacher identity, model version, source, task, timestamps, and evaluation provenance.
3. Filter and cross-check candidate material; do not treat model-generated text as verified truth by default.
4. Distill selected outputs and verified material into native-model datasets or intermediate representations.
5. Train native models and evaluate on held-out tasks, regression sets, and cross-model transfer tests.
6. Let the native AI propose new material-acquisition tasks and tools; the host enforces source permissions, budgets, provenance, safety, and validation.
7. Promote only candidates that pass evaluation; retain rollback checkpoints and rejected candidates for audit.

Current implementation supports provenance-tagged teacher candidate intake, explicit approve/reject validation, exact-normalized-answer consensus reports, and materializing consensus only as pending candidates (never auto-approved). The dashboard supports preview/raw inspection and explicit deletion with content-free audit metadata. Learning jobs isolate config, initial checkpoint snapshot, candidate checkpoint, logs, and evaluation; promotion is gated against the job's starting checkpoint hash, and rollback is guarded by the promoted hash. Approved teacher pairs can enter TinyCharGRU SFT. The allowlist acquisition broker exists, but configs/acquisition_sources.json currently has no enabled sources and the System SAF resolver is not connected; autonomous collection and SAF-selected multi-teacher invocation remain inactive.

## Runtime entry points and compatibility

The primary entry remains `npx DC-M <command>`, with a capability-oriented command tree documented in `docs/COMMANDS.md`.

- `npx DC-M core start|status|stop` is the public runtime lifecycle entry.
- npx DC-M core providers list|show|select discovers and selects providers; provider-registry trust <id> explicitly enables a dynamic local package after its code hash is reviewed. Selection persists and applies after restart.
- `npx DC-M ai chat` reaches the currently selected resident provider from `configs/runtime.json`; the 2026-11-13 configuration selects the external `qwen35-memory` route, while TinyCharGRU remains the DC-M-owned native provider/fallback. This runtime selection is distinct from the main native-model architecture target in `docs/2026-11-11_gru-native-multimodal-rebuild-plan.md`. `ai native train --include-approved-teachers` opts approved teacher artifacts into SFT.
- `npx DC-M ai external memory-test` and `ai external benchmark TASKS.json` expose the external-model memory experiment.
- The resident host resolves a provider and delegates to the generic ProviderSupervisor; provider-specific initialization, request handling, status, and close behavior live behind the factory/session contract.
- Flat commands remain compatibility aliases.
- Existing `src.*` imports remain compatibility aliases to canonical modules while other call sites migrate.

The resident entry remains in src.agent_runtime for compatibility, but provider-neutral socket/service lifecycle is implemented in src/core_runtime/supervisor.py. A live System SAF resolver remains an explicit external integration boundary; absence of SAF blocks selection rather than silently falling back.

## Non-goals and guardrails

- Do not equate stored prompt/answer history with captured hidden reasoning.
- Do not equate logical memory placement with OS physical RAM relocation.
- Do not let reward values cancel financial/resource costs or act as training budget.
- Do not train on unverified self-generated outputs as if they were ground truth.
- Do not allow a model to bypass source permissions, evaluation gates, resource limits, or rollback controls.
- Do not change the existing TinyCharGRU primary runtime merely because an external adapter exists.

## 2026-11-09 memory-first workbench and tool boundary

The detailed implementation status is tracked in `docs/2026-11-09-memory-first-workbench-expansion.md`.

- `src/foundations/memory/workbench.py` provides typed, language-independent placements. Input fact, declared intent and predicted interpretation occupy distinct records/axes. Checklists use operation, success criterion, status and evidence fields.
- The active Qwen memory runtime retains one `MemoryReasoningCore`; static schemas are saved to the separate `workbench_static_v1` snapshot. Dynamic, turn-local placements are cleared between turns after checking that no persistent static record references them.
- Dynamic desk capacity has no soft occupancy penalty inside its bounded budget. Static desk occupancy increases storage cost and decays reward. Promotion requires verified reusable information and repeated use. Capacity is not physically unlimited.
- `src/foundations/execution/tool_gateway.py` and the provider expose bounded file CRUD/list. The default workspace is `workspace/agent`; command execution has an empty default allowlist; Remote calls require an explicitly injected capability adapter.
- The Remote adapter is only an interface contract. The boolean authentication input is a host assertion, not a cryptographic challenge-response implementation. No HyAI MCP peer is connected.
- `src/foundations/graphics/scene_graph.py` connects text, 2D paths, 3D meshes and animation tracks under shared node identities. It is a representation/validation layer, not a learned generator or 3D renderer.
- `src/foundations/knowledge/expertise.py` reads local manifest-backed knowledge packages with hash/path validation and a restrictive no-attribution license allowlist. It does not download or execute packages.
- `src/foundations/compute/placement.py` keeps memory/control/accounting on CPU and reports unsupported accelerators honestly. It does not move physical RAM/VRAM.
- External HTTP search and teacher-data acquisition are frozen. Local dashboard/provider and local llama-server loopback RPC remain local control traffic and are not external browsing.
- `src/qwen35_cache.py` exposes primitive Gated DeltaNet recurrent state update and full-attention KV append APIs. A complete Qwen forward path and model-level parity are not yet implemented.

