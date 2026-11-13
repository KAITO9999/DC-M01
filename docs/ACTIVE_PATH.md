> **Project-wide implementation order (2026-11-13):** `docs/2026-11-13_master-implementation-plan.md` is the single source of truth for overall priority, phase dependencies and completion gates. This file describes the operational Active Path; track-specific P0/P1 labels in older documents do not override the master schedule.

# DC-M01 Active Path / Experimental Boundary

**Identity:** DC-M is the formal AI/system name; DC-M01 is this project/repository identifier. `TinyCharGRU` names the current small GRU implementation and its checkpoint lineage only. Do not present it as the formal DC-M name or as the completed final architecture.

Status: runtime-path inventory refreshed 2026-11-10; architecture priority clarified 2026-11-13. `configs/runtime.json` currently selects `qwen35-memory` as the external resident-provider route, while `tinychargru` remains registered as the native provider/fallback. This records configuration/provider wiring, not proof that the Qwen process is currently running or can freshly start with the present missing mmproj file.

**Target native-model architecture:** the main development path is one DC-M-owned GRU core shared by text, code, and visual modalities through adapters, as specified in `docs/2026-11-11_gru-native-multimodal-rebuild-plan.md`. Qwen/llama.cpp is a lower-priority external reference/teacher/comparison route, not the architecture that the native model must become. Current implementation gaps and phase ordering: `docs/2026-11-13_design-implementation-reconciliation.md`.

## Primary entry

- **User-facing / primary entry:** capability-oriented `npx DC-M <command>` via `cli/dc-m.js`; discover routes with `npx DC-M capabilities list`; see `docs/COMMANDS.md`.
- **Resident inference service:** npx DC-M core start → python -m src.agent_runtime --service → trusted ProviderRegistry.resolve() → ProviderSupervisor → provider session. The selected provider is `qwen35-memory`; `tinychargru` remains available as the native fallback, and `smollm2-memory` remains a separate legacy experiment. Third-party packages are discovered from providers.d/ but require package-hash trust before import.
- **Development/compatibility entry:** `python -m src.runtime_cli <command>` for lower-level controls and inspection.
- **Training/development entry:** `npx DC-M train ...` → `python -m src.train_sft`; direct `python src/ai/native/train_sft.py` is a developer compatibility path, not the normal user entry.


## Configured external provider route: Qwen3.5 + DC-M01 memory (optional / low priority)

The selected qwen35-memory provider is an external llama.cpp CPU session. Its profile is configs/model_profiles/qwen35-memory.json; the active IQ4_NL GGUF, separate F16 mmproj, and BF16 source master are SHA-verified. The provider is registered in src/core_runtime/providers.py and enters through the trusted provider factory/session boundary.

- Configured inference artifact: Qwen3.5-0.8B weight-space-programming IQ4_NL GGUF. The profile also points to a separate F16 mmproj, but that projector file is currently absent from the configured Download/AI_models path, so a fresh full-profile startup cannot presently be revalidated. The BF16 Safetensors file remains the immutable precision/source master. The previous IQ4_XS artifact is preserved as rollback, not the active profile target.
- The active profile enables direct image input and MTP speculative decoding (draft-mtp, max draft 3). A live synthetic-image request passed through DC-M01 and described the green square on the red background. This is a functional smoke test, not broad vision-quality evidence.
- DC-M01 owns system policy, bounded memory retrieval, interaction-history persistence, safe arithmetic/tool context, answer commit, and model-metadata quarantine. Actual IQ4_NL runtime recall was verified after correcting the English direct-past-fact recall-intent detector.
- Model identity/architecture metadata is stored separately from interaction history. Its history, latent-MoE routing, adaptive transformation, and weight-mutation flags are disabled.
- llama-server executes model text/vision/MTP. This is not a native DC-M01 rewrite of Qwen's learned forward computation.
- llama.cpp still owns live Qwen hybrid-attention recurrent/KV state and opaque slot snapshots. src/qwen35_state.py remains a CPU state-layout/reference module and is not wired into llama.cpp internal state transitions.

- Default reasoning mode is off. Device-side evaluation of reasoning=on ran for about 180 seconds and was canceled after roughly 1.9k generated tokens without returning a final answer. A bounded 256-token reasoning-on sample did return, but misparsed a simple algebra word problem and contradicted its own check. The reasoning-off sample also stopped at its 256-token cap with an incomplete derivation. These are observed limitations, not a claim that all reasoning prompts fail. Simple arithmetic is independently evaluated by DC-M01's safe calculator; the validated expression/result is used for the final answer rather than trusting an inconsistent model draft.

Select or revert the route with npx DC-M core providers select qwen35-memory or npx DC-M core providers select tinychargru. Provider selection takes effect after the service is restarted.

## Model-neutral integration contract (new)

`src/ai/model_contract.py` defines a host/model boundary and reports shared DC-M capabilities separately from model-owned state, training, and inference backends. Both TinyCharGRU and Qwen can declare the same host policy, logical-memory, interaction-history, verified-tool-context, and answer-commit services; that shared host route does **not** imply equal model-internal state, training, or accelerator support. The provider session status reports the integration contract. Qwen currently declares `qwen_finetune_unconnected`, opaque llama.cpp recurrent/KV state, and CPU-only inference. TinyCharGRU declares native SFT/online correction and its CPU/Vulkan-specific state path.

The verified BF16 source master is now included in DC-M's immutable model identity as a distinct source artifact. This is provenance/precision tracking, not active BF16 execution or a conversion into DC-M-native weights. A direct Qwen-native training/representation route remains unimplemented; no GRU weight/state mapping is asserted.

## Native fallback path: resident inference + memory-first route

Required runtime components for the current TinyCharGRU-backed resident service:

1. src/agent_runtime.py — thin resident entry/configuration layer. Provider-neutral socket/service lifecycle is owned by src/core_runtime/supervisor.py; it does not start the self-reflection worker.
2. `src/ai/native/model.py` — current `TinyCharGRU` and character tokenizer. This is the replaceable model-specific component, not the intended model-independent core.
3. `src/adaptive_core.py` — current recurrent state cache / state support used by the model path.
4. `src/self_memory.py` and `src/memory_store.py` — logical workspace and persisted snapshots/state.
5. `src/memory_reasoning.py` and `src/memory_compute.py` — typed memory graph, operations, prompt/context handling.
6. `src/compute_executor.py` — trusted CPU reference executor; optional OpenCL execution is not required for the baseline.
7. `src/runtime_backends.py` — runtime configuration and backend resolution used by the service.
8. `src/canonical_weights.py` — canonical checkpoint/weight handling for current model execution.
9. `src/learning_memory.py`, `src/learning_economy.py`, `src/online_learning.py` — currently integrated task/context/learning-state services where invoked by the resident runtime. Their presence does not mean every training experiment is Active.
10. `src/markdown_history_cache.py` — history storage/retrieval used by the service where enabled.
11. src/self_reflection_worker.py — optional host-side reflection/learning worker. It is not part of core start; its lifecycle belongs to an explicit job path.
12. `src/vulkan_gru_backend.py` — optional inference executor route when selected/available; not required for CPU baseline.

The runtime's actual route can be narrower by settings/profile. The CPU reference path remains the fallback. Logical slot/layout changes are not physical RAM relocation.

## Experimental / optional boundary

These are not required to establish the baseline resident inference path. Some have user-facing commands or can be imported by the service, but remain optional, exploratory, or separate evaluation/training paths:

- Adaptive exploration/reasoning: `adaptive_reasoning_controller.py`, `adaptive_media_observation.py`, `adaptive_scene_sampler.py`, `adaptive_core.py` features beyond the state-cache contract.
- Specialist/complex problem solving and routing: `problem_solving.py`, `curiosity.py`, `pattern_reasoning.py`, `capability_routing.py`, `context_value_policy.py`, `virtual_forecast.py`, `forecast_visualizer.py`.
- Media observation: `media_observation.py`, `adaptive_media_observation.py`.
- Benchmark/dashboard and evaluation-only modules: `benchmark_dashboard.py`, `runtime_benchmark.py`, `arithmetic_generalization_benchmark.py`, `concept_benchmark.py`, `memory_codec_benchmark.py`, `evaluate.py`, `self_memory_test.py`.
- Alternative or specialized training/optimization: `qat.py`, `rl_finetune.py`, `elite_snapshots.py`, `reward.py`, `reward_control.py`, `reward_management.py`, `delta_progression.py`, `state_transition_cost.py`, `self_improvement.py`, `weight_delta.py`, `numeric_data.py`, `rapid_loop.py`, `tool_learning.py`, `tool_learning_cli.py`, `learning_runtime.py`, `learning_economy.py` extensions not on the resident inference route.
- Optional learned sparse-MoE training: src/ai/native/latent_experts.py is an anonymous numerical expert pool used only when latent_moe.enabled is explicitly enabled in SFT. Expert slots have no fixed semantic names; padding tokens are excluded from routing, and SFT records epoch-level load/importance/entropy metrics. The default remains disabled; this is an experimental TinyCharGRU extension, not a proven general-purpose MoE model.
- Legacy deterministic specialist adapters: src/problem_solving.py and benchmark_dashboard.py retain the fixed five-label VirtualMoERouter behind experimental dashboard control APIs; it is not the learned latent MoE and the inspected primary CLI/dashboard HTML has no expert-selection control. The post-answer curiosity path in src/agent_runtime.py also retrieves SpecialistMemoryStore and may call a deterministic decomposition adapter when curiosity_enabled is true. Keep this compatibility/curiosity path explicitly separate until a tested replacement is ready.
- Model/backend experiments: `qwen35_cache.py`, `qwen35_state.py`, `src/ai/external/llama_cpp.py`, `runtime_extensions.py`, `rust_core.py`, `rust_cpu_executor.py`, `rust_wgpu_executor.py`, `vulkan_gru_batch_backend.py`, `memory_compute_agent.py`, `memory_compute_runtime.py`, `memory_layout_reasoner.py`, `memory_reallocation.py`, `context_compression.py`, `memory_precision.py`, `forecast_visualizer.py`.
- `train_sft.py` is the explicit native-model training pipeline, separate from resident inference. It is active when the user invokes training, not a runtime dependency of `npx DC-M start`.

This list is a first-pass boundary: optional features may be reachable from CLI or imported lazily. Do not move/delete modules solely because they are marked Experimental. Reclassify only after checking the exact invocation and test dependencies.

## External slot snapshot integrity (2026-11-08)

`src/ai/external/llama_server.py` now writes schema-2 opaque slot snapshots with file size and SHA-256 metadata and validates them before restore. Schema-1 snapshots remain backward-compatible but explicitly report that integrity was not verified. This provides local artifact integrity checks; live cross-process llama-server restart durability remains a separate acceptance test.

## Model replacement boundary

The current model-specific coupling is centered on src/ai/native/model.py, src/ai/native/train_sft.py, and checkpoint transfer. The typed memory workspace, verified operation interpreter, and trusted executor remain model-independent. The SmolLM2 adapter exists at src/ai/external/llama_inference.py, with the memory bridge at src/ai/external/memory_runtime.py. The configured llama.cpp server supports same-model opaque slot save/erase/restore; this is not general hidden-layer extraction, TinyCharGRU state transfer, or weight conversion. A live slot round-trip was verified for the configured 360M GGUF and llama-server 0.8.0 in this work session.


## Canonical foundation split (2026-11-05)

The model and foundation implementations now have canonical package locations:

- src/ai/native/: TinyCharGRU, its SFT pipeline, and model-specific online learning.
- src/ai/external/: GGUF/llama.cpp adapter, SmolLM2 inference adapter, and external-model memory bridge.
- src/foundations/memory/: shared memory store, typed memory reasoning, and workspace.
- src/foundations/compute/: shared trusted compute executors.
- src/foundations/learning/: shared context/feedback memory and reward/cost ledger.
- src/foundations/execution/: shared bounded action gateway.

The existing src.* module paths are identity-preserving compatibility aliases. They remain available to old tests, scripts, and external callers. Production source imports use the canonical package paths.

**Current runtime lifecycle:** npx DC-M core start enters src.agent_runtime, which resolves the persisted provider through the registry and delegates socket/service lifecycle to ProviderSupervisor. Provider factories/sessions are provider-neutral at the host boundary. Dynamic local provider packages are hash-trusted before import. Learning/reflection jobs are separate from core startup.

See FOUNDATION_ARCHITECTURE.md for ownership boundaries, the external-model memory comparison, and the long-term distillation/material-acquisition direction.

## 2026-11-08 incremental additions

- Qwen's external provider now advertises direct DC-M01 logical memory management through `memory_list`, `memory_edit`, and `memory_forget`. This applies to the bounded persisted interaction records and does not imply access to llama.cpp's opaque recurrent/KV state.
- The DuckDuckGo parser and separate usefulness/resource reward policy remain available for isolated tests, but external HTTP search is now frozen in the normal runtime. Provider search raises `WebAccessFrozen`; teacher-data HTTP intake raises `AcquisitionError`; the main chat UI no longer exposes search and the local endpoint returns HTTP 423 without fetching. `web_search_score` remains a local calculation only.
- Main chat UI lives at `dashboard/index.html`; the prior experiment/test dashboard is separated at `dashboard/admin.html` and `/admin`. The chat API sends bounded requests to the resident provider socket, queues user messages and stores bounded uploads. Text files can be excerpted; binary image/video/audio is stored but not decoded by the current text-only model. External search preview is disabled while HTTP is frozen.
- The chat UI can request context sizes 512/1024/2048/4096/8192. Qwen runner restarts with rollback and persists the selected size in its profile; opaque saved slot states remain context-size-bound. Live reconfiguration under actual model memory pressure is still unverified.
- External HTTP is frozen by the 2026-11-09 policy. The older DuckDuckGo smoke test used an injected test transport and is not evidence of current runtime Internet access. Local dashboard and local llama-server loopback RPC remain enabled.
- BF16 remains the immutable precision master, not the active llama.cpp inference file. The active model is now the direct-BF16-derived IQ4_NL GGUF; the prior IQ4_XS file is retained as rollback.
- Current train/valid JSONL remains a single numeric-string task family (80 train / 20 valid); `docs/LEARNING_DATA_CANDIDATES.md` lists prioritized, unapproved data families and a split/provenance plan. No candidate examples were promoted into active training data.



## 2026-11-10 media snapshot and Vulkan verification

- `media.snapshot` is now individually enabled after local-only FFmpeg decode and atomic GIF output passed runtime-CLI smoke tests plus ffprobe frame-count validation. HTTP/network video input remains rejected; this is not screen capture or semantic video understanding.
- The portable Vulkan GRU parity test reports the actual loader device instead of hard-coding Adreno. Current Termux execution resolves to llvmpipe software Vulkan, not a physical GPU; treat it as parity verification only, not hardware acceleration.

## 2026-11-10 Qwen3.5 quantization and integration update

- The Android Safetensors source remains immutable; its SHA-256 is fd1e42acdd118ac1b300d37500fd2885e75f5a09de3a33010d802bf7f737b553.
- All 246 matrices passed layout preflight for IQ4_NL 32-value blocks and IQ4_XS 256-value superblocks. Paired same-source PPL on a 6,782-token project-document diagnostic favored IQ4_NL in both windows; this is not held-out general quality evidence.
- The direct-BF16-derived IQ4_NL GGUF and separate F16 mmproj are active and SHA-verified. Actual DC-M01 image inference, MTP, memory recall and arithmetic smoke tests passed.
- Full Qwen-native KV/GDN ownership and NPU dispatch remain outside this provider integration.
- Evidence: docs/2026-11-10_qwen35-quantization-assessment.md and reports/qwen35-quantization-comparison-20261110.json.

## 2026-11-08 recurrent conversion track (historical / optional external research)

This Qwen state-port sequence is not the current native-model mainline. The 2026-11-11 single-GRU multimodal decision supersedes it for the native model; retain it only as optional external-model research or teacher/reference work.


- The initial conversion target is now **architecture-preserving explicit-state porting of Qwen3.5's hybrid recurrent/KV layers**, not BF16 execution and not direct Qwen tensor copying into `nn.GRU`. Selective teacher/student distillation is reserved for components that must be replaced to meet a pure-recurrent requirement.
- `src/ai/native/recurrent_conversion.py` is a read-only safetensors manifest inspector/CLI. It validates header descriptors and tensor extents, inventories hybrid-attention layers, and records source hash + conversion contract without loading or mutating tensor payloads.
- The configured source was inspected: 488 tensors (452 BF16 / 36 F32), 24 language layers (18 linear-attention and 6 full-attention), 1024 hidden width, 248,320 token vocabulary, 3584 FFN width. Its hash matches the immutable profile master.
- No trained student or model promotion exists yet. Existing TinyCharGRU's character tokenizer is not a direct recipient for Qwen's tensor layout; student architecture/tokenizer and distillation dataset need to be designed and evaluated separately.
- See `docs/2026-11-08-recurrent-model-conversion.md`. Autonomous model tool selection remains unconnected; provider actions are host/API routes, not an autonomous capability claim.


## 2026-11-09 memory-first and tool foundation update

- Added `src/foundations/memory/workbench.py`: language-independent typed placements, FACT/INTENT/HYPOTHETICAL and ORIGINAL/PREDICTED distinctions, evidence-bearing checklists, ordered stages, dynamic/static desks, static occupancy reward decay and idle-consumption penalties. The Qwen memory runtime passes a bounded JSON context and parses model checklist/interpretation proposals into non-executable pending-review placements. This is a serialization bridge, not native tensor/slot input. Only static schemas persist; turn-local data clears between turns, while pending proposals await host review.
- Added `src/foundations/execution/tool_gateway.py` and provider actions for bounded file CRUD/listing, allowlisted command execution and injected Remote calls. Each executor enforces FeatureFreeze directly. Provider default workspace is `workspace/agent`; host/model entry points are separated (`handle_host` vs `handle`), while write/delete/command/Remote and model autonomy remain feature-frozen by default; command allowlist is empty; no Remote peer is connected; host API is not yet wired to the admin UI.
- Added `src/foundations/graphics/scene_graph.py` for common text/2D/3D/animation nodes; this is a data contract, not an image/3D generator. Added `src/foundations/knowledge/expertise.py` for local manifest-backed knowledge packages with 0BSD/Unlicense/CC0-1.0 allowlist; it does not execute code or fetch remotely.
- Added `src/foundations/compute/placement.py`; CPU owns memory/control by default, NPU requires an integrated executor, and Qwen3.5 inference remains CPU until architecture-specific GDN execution is verified.
- Added direct GDN recurrent step and full-attention KV append APIs to `src/qwen35_cache.py`; these are primitive state APIs, not a complete Qwen forward implementation.
- Actual cryptographic HyAI mutual authentication/MCP transport, command allowlist population, learned autonomous tool selection, measured reward training, multimodal generation/rendering and NPU/GDN kernels remain incomplete.
- Full design and status matrix: `docs/2026-11-09-memory-first-workbench-expansion.md`.

- Reward/cost correction: event reward is a positive event-local signal; resource, idle and static-storage costs are separate and always charged. The historical LearningRewardLedger is audit-only and cannot offset future costs.
- Feature-freeze consistency repair: `configs/feature_freeze.json` now matches the registry. `model.weight_mutation` remains frozen but is host-approvable (`hard=false`); `web.http` remains non-overridable (`hard=true`). A regression test covers the persisted classification.
- Validation checkpoint: `python -m unittest discover -s tests -q` passed 855 tests with 1 skipped; `ruff check` passed on the changed Python files; `python -m compileall -q src tests` passed. The Python 3.14 multiprocessing fork deprecation warning remains non-fatal.
- Roadmap restructured into seven phases with acceptance gates in `docs/2026-11-09-memory-first-workbench-expansion.md`; Phases 0/1 foundations are present, while full native model execution and later integrations remain incomplete.


## Memory-first implementation schedule (2026-11-09)

`docs/2026-11-09_memory-first-implementation-roadmap.md` is the current implementation-order source for memory-defined cognition, measured replacement, device residency/blocking, HOT/WARM/COLD, preallocation, and CPU/GPU/NPU benchmarking. The specialized symbolic memory runtime remains an experimental reasoning path, not yet part of the resident Qwen inference route.

> **終盤目標・未実装境界:** [TERMINAL_GOALS_memory-world-checklist-hyai.md](TERMINAL_GOALS_memory-world-checklist-hyai.md) を参照。チェックリストのモデル内部統合、実効ニューロン仮説、Qwen内部認知state接続は目標であり、現在の外部memory/tool loopが達成済みという意味ではない。

## 2026-11-11 shared-model duplex and NCM inference path

- The Qwen profile now configures `parallel_slots=2` and `duplex.enabled=true`. `LlamaServerRunner` starts one model process with two inference slots and uses `--kv-unified-per-slot` to preserve the configured context allowance per slot. This is shared weights with independent request/KV sequences, not two model instances.
- `DCM01MemoryRuntime` exposes the bounded `reasoning.defer(task,context)` and `reasoning.status(task_id)` tools. A background task uses the same `chat` callable, returns without blocking the foreground tool loop, and can be injected as reference context into a later related turn.
- `NCMInferencePath` chooses a complexity-bounded coarse / structure / detail / verification route and controls retrieval count/context budget. It is an NCM-inspired inference-time route; it does not claim to reproduce NCM's learned multiscale residual-VQ codebooks.
- Native `TinyCharGRU` can encode a separate routing-context stream with its existing embedding/GRU weights and condition the existing `LatentExpertPool` router. `generate_cached` now executes the expert path, and `generate_ncm` supplies the multiscale route. No new model weights are introduced.
- The configured Qwen3.5-0.8B has dense feed-forward layers and immutable `moe_routing_eligible=false`; its metadata was not changed. Duplex/NCM are active in the Qwen host runtime, while dynamic MoE routing is implemented on the native MoE-capable TinyCharGRU path.
- Detailed design, config, tests and runtime caveats: `docs/2026-11-11_shared-model-duplex-ncm-inference.md`. The Qwen mmproj path is currently missing, so full live server startup was not re-tested; the server command and runtime behavior are covered by mocks/integration tests.

- Validation after this addition: `python -m compileall -q src tests` passed; Ruff passed on all changed Python source/tests; the full suite passed 1017 tests with 7 skipped. Existing Android linker and Python 3.14 fork warnings were non-fatal.

## 2026-11-12 learning-start and inference-path candidate update

The current implementation-order roadmap now includes a dedicated section for prerequisite capabilities to equip before scaling language/reasoning SFT, the existing DC-M01 capability inventory and boundaries, prioritized training/inference candidates, and transport policy candidates for bounded Web dataset acquisition. See `docs/2026-11-09_memory-first-implementation-roadmap.md` → **2026-11-12 推論前提能力の先行装備・学習開始候補**. This is a plan/research update only: no HTTP freeze, model config, training data, checkpoint, or runtime behavior was changed.

## 2026-11-13 Effective Neuron CPU reference runtime

`src/foundations/compute/effective_neuron_runtime.py` now provides an experimental CPU reference for memory-resident SoA/CSR neuron state, ACTIVE/PARTIAL/DORMANT/SUPPRESSED states, and event/dense/auto scheduling. It is not connected to the DC-M GRU/Model I/O or model-generated actions, does not pin or relocate OS memory, and has no GPU/NPU dispatch. See `docs/2026-11-13_effective-neuron-research-plan.md` and `reports/effective_neuron_cpu_baseline_20261113.json`.

## 2026-11-13 Effective Neuron system plan and persistence

The selected research-to-implementation path, paper comparison, architecture boundaries, MoE decision, and phase gates are maintained in `docs/2026-11-13_effective-neuron-system-plan.md`. The CPU reference remains an independent memory-state execution substrate, not yet the Native GRU hidden state or autonomous cognition loop. Runtime state snapshots now support schema/topology validation and save/restore; this is not a full model/workspace checkpoint. Current CPU results only show a modest event-scheduler advantage at very low activity; no universal sparse/dense threshold is established. GPU/NPU/PIM remain unverified execution paths.

## 2026-11-13 Native visual structured-learning slice

`SceneGraph` schema v2 adds explicit LAYER/PALETTE/CONTOUR/REGION nodes and deterministic SVG export while accepting legacy schema v1. `src/foundations/graphics/synthetic_dataset.py` creates seeded exact-label scenes and atomic JSONL datasets. `src/ai/native/visual_training.py` rasterizes them, encodes contour/region/layer/palette targets, and runs a training batch through `TinyCharGRU.forward_image_tokens` using the same GRU and shared text output head. This is an implementation/gradient smoke path, not evidence of trained visual understanding; multi-epoch holdout and render-cycle evaluation remain open. Overall priority: `docs/2026-11-13_master-implementation-plan.md` → P2.

## 2026-11-13 workflow lifecycle ownership correction

`MemoryReasoningCore` now creates and updates workflow nodes only in `TaskTree`. It no longer creates a parallel Workbench TASK or CHECKLIST_ITEM set. `MemoryWorkbench` continues to own epistemic memory, evidence and non-executable model proposals. Its `current_workflow` and completion-drive fields are compact read-only projections derived from TaskTree; the full node list is provided only by the TaskTree context. The legacy `workbench_task_id` property/inspection key remains as an alias to the TaskTree root for compatibility; new code should use `workflow_id`. The Qwen memory runtime fallback now checks the TaskTree decomposition node.

## 2026-11-13 typed action proposal contract

`SafeAgentActionGateway` exposes `proposal_schema()` (JSON Schema 2020-12), `validate_proposal()` and `execute_proposal()`. The host contract is strict and allow-listed; audit records carry `proposal_id`. Feature freeze remains enabled by default. This is not a connected Native Action Decoder: TinyCharGRU tool selection remains false, and no autonomous tool execution was enabled.

## 2026-11-13 verified execution trace substrate

`src/foundations/execution/trace_store.py` provides append-only, schema-validated execution traces. Records include the request, typed proposal, host decision/result, explicit verification/evidence and resource metrics. Only accepted+executed+PASS records with evidence export to training JSONL; unverified/rejected traces remain audit-only. It is not yet wired into a live model/tool loop, and no real trace dataset has been collected.

## 2026-11-13 P0–P2 action, language curriculum and visual evaluation

- Native Action Decoder is connected only to an explicit provider request. It validates a model-generated JSON proposal and stores it as pending/unverified; ordinary chat has not gained autonomous tool selection. Both current TinyCharGRU checkpoints are vocab26 and lack required JSON punctuation, so the decoder currently fails closed before inference.
- The provider exposes a Virtual Linux policy-plan endpoint and an allowlist/denylist mode setting. Default is allowlist; unknown commands, history access, shell interpreters, path traversal, host/private paths and destructive commands are denied. This is a host-side policy broker only: no command is spawned, process execution remains disabled, and OS isolation is unverified.
- The future educational workspace is workspace/virtual_linux; it is a logical placeholder, not a VM/container/namespace.
- The input-language registry is C, C++, Rust, Shell, Python, Java, JavaScript, TypeScript, WebGPU/WGSL and mcaddon. The first external capability remains read-only web search.
- src/ai/native/language_curriculum.py defines Stage A–D. Stage A mixes Python/Java/Rust. Stage B mixes Python/Java/Rust/C/C++, keeps C++ always unknown, and rotates one more hidden label through Python/Java/Rust/C by mask round; the sidecar preserves true labels/mask metadata, and promotion requires task+label correctness including masked unknown predictions. Stage C reveals C++ and only enters hard challenges after 95% task+label accuracy for every language across three consecutive independent windows. Stage D removes all input labels, adds JavaScript/TypeScript, and combines language_prediction with hard_code_challenge. Shared gates require independent held-out windows and at least 100 examples per language. The 22 curriculum tests pass. No public task corpus has been imported and no language curriculum training has started.
- P2 now has a masked visual token/exact-sequence evaluator using the same GRU and shared output head; evaluation does not update weights and restores the model's previous train/eval mode. Existing 12/4, three-epoch smoke remains a small synthetic test, not broad visual competence evidence.
- New detailed plan: docs/2026-11-13_language-virtual-linux-demo-learning-plan.md. New global phase P4 is natural-language understanding, utterance/semantic decomposition, evidence-based true/false/suspicion judgement, and demonstration snapshot learning. Old dynamic activation/MoE phase shifts to P5, placement/backend/OS isolation to P6, and integrated release evaluation to P7.
- Demo snapshots are planned around observable action/observation/result/evidence/state deltas, not hidden chain-of-thought. The model may learn to propose an initial snapshot after a demonstration, but the host retains scope/budget approval. Event-based deduplication, retention until stable holdout performance, consolidation and reward decay/utility penalties are specified; implementation remains future P4 work.
- Current local test slice: 37 tests passed after the latest policy/curriculum validation additions. Full-suite validation is pending for this revision.


## 2026-11-13 Stage A–D curriculum correction and P6 preparation

- Stage A: Python / Java / Rust mixed from the beginning, with language_label metadata in A–C inputs. A–C label accuracy measures metadata preservation/unknown handling; Stage D is the first blind code-only language identification stage.
- Stage B: all five languages are mixed; C++ is always unknown, and one of Python / Java / Rust / C is additionally rotated to unknown per mask round. The gate now checks both task correctness and predicted unknown-label accuracy for each masked fold, plus C++ unknown accuracy.
- Stage C: C++ label becomes visible only after Stage B. Hard tasks are promoted only after every language has at least 95% task correctness and language-label accuracy across three consecutive independent holdout windows (minimum 100 samples per language per window). The dataset writer requires the measured Stage-C gate report; a caller-supplied boolean cannot bypass it.
- Stage D: all language labels are removed from inputs; JavaScript and TypeScript are added. Separate language_prediction tasks and joint hard_code_challenge tasks require the model to identify every fragment and solve hard tasks.
- Each stage advances only after independent heldout generalization evidence. No stage accuracy or successful promotion is claimed yet; data collection and model training have not started.
- P5 completion now includes a DC-M v1.0 whole-project cleanup, Active Path/experimental-path boundary, checkpoint/state lineage, restore/rollback and integrated regression gate before P6 begins.
- P6 pre-entry research memo: docs/2026-11-13_p6-learning-method-review.md. Current SFT/curriculum has not been proven superior; it is to be compared against raw-code pretraining, CodeT5-style objectives, hybrid/adaptive curricula, replay, execution feedback/RL and tokenizer alternatives under controlled budgets.


## 2026-11-13 P3–P5 current implementation status

- P3 Native state bridge: `src/ai/native/effective_neuron_bridge.py` is connected to the normal CPU cached-generation observer in `src/ai/native/provider.py`. GRU hidden state and Effective Neuron state remain distinct. Model proposals cannot mutate memory until explicit host approval and version/budget validation. Provider status reports bridge state; no GPU/NPU dispatch is claimed. Full model/tokenizer/optimizer/Workbench/TaskTree/effective-state restore is not yet integrated.
- P3 checkpoint lineage: `src/ai/native/checkpoint_manifest.py` hashes named artifacts and fixes restore order. It reports partial state honestly and rejects incomplete manifests when full restore is required.
- P4 primitives: `src/foundations/learning/semantic_evidence.py` validates semantic frames and evidence independence; `demo_snapshots.py` captures only verified execution traces, deduplicates event snapshots and gates consolidation on independent holdouts. These are host-side infrastructure, not trained natural-language or demonstration competence.
- P5 primitives: `src/ai/native/effective_neuron_learning.py` provides quality-aware threshold calibration, structured top-K topology candidate rewiring and same-lineage four-way ablation reporting. It is not yet wired into the training optimizer and has no real four-way benchmark result.
- P3–P5 remain **in progress**. P1 corpus/SFT and generalization evidence also remain outstanding. The DC-M v1.0 cleanup gate, P6 placement/backend/OS isolation and P7 release gate must not be marked complete or started early.

## 19. P3 checkpoint restore transaction (2026-11-13)

- Added `NativeCheckpointRestoreCoordinator.restore()` to `src/ai/native/checkpoint_manifest.py`.
- The coordinator verifies manifest hashes and completeness before mutation, optionally checks code revision and architecture signature, requires an exact callback set for every present artifact, snapshots every target first, and loads components in `RESTORE_ORDER`.
- If a loader fails, rollback runs in reverse order and includes the component whose loader failed (it may have partially mutated state). Rollback failures are attached to the original exception as diagnostic notes.
- This is a transaction coordinator with component-specific loader/snapshot/restore callbacks. It does **not** yet supply production codecs/wiring for TinyCharGRU, tokenizer, optimizer, Workbench, TaskTree, topology/state, config, dataset and traces. Therefore it does not yet prove an actual DC-M full-state restore/restart cycle.
- Focused validation: `python -m unittest tests.test_checkpoint_manifest -q` (8 passed); changed-file Ruff and compileall pass.

### P3 bridge snapshot persistence follow-up

- `NativeMemoryStateBridge.save_snapshot()` / `load_snapshot()` now persist the GRU hidden state and Effective Neuron mutable state together in an atomic NPZ archive with `allow_pickle=False` on read. The topology itself remains an independently fingerprinted prerequisite and must already be restored to a matching runtime before state load.
- The archive stores the two state domains separately; it does not bundle model weights/tokenizer/optimizer or replace the full manifest coordinator. Float16/32/64 hidden tensors are supported; other tensor dtypes fail closed.
- Focused bridge tests: 13 passed, including persisted round-trip and corrupted-archive non-mutation.

## 20. P4 semantic SFT dataset export

- `make_semantic_sft_record()` now optionally attaches problem/template lineage, source URL, license, content hash and split. Legacy calls without provenance remain compatible but cannot be exported as a curated split.
- `write_semantic_splits()` validates target-frame consistency, provenance, HTTPS source references and problem/template split separation. It writes SFT-compatible `train/valid/test.jsonl` plus `.eval.jsonl` sidecars; target frames and source lineage are kept out of the SFT rows.
- This supplies a leakage-aware export path, not an imported/approved corpus or a learned semantic model. No training or blind evaluation is claimed.
- Focused validation: `python -m unittest tests.test_p4_semantic_learning -q` (13 passed); changed-file Ruff and compileall pass.

## 21. P5 CPU scheduler measurement smoke

- Ran the existing Effective Neuron benchmark on a deterministic 256-neuron / 507-edge graph, one input activation, 2 warmups and 7 interleaved repeats across event/dense/auto schedulers.
- All three outputs matched Dense parity. The recorded run showed p50 wall time event 4.492 ms, dense 6.976 ms, auto 6.608 ms; mean neuron scans were 41 / 6,656 / 41 respectively. This is one tiny CPU-resident graph on the current Android/Termux host; it is not a model-level Dense/EN/MoE comparison and does not measure energy/thermal or GPU/NPU.
- Full raw report: `reports/experiments/p5_effective_neuron_scheduler_smoke_20261113.json`. No universal cutover threshold is inferred from this run.

## 22. P2 expanded synthetic visual training smoke

- Ran the same shared TinyCharGRU visual path for 20 epochs on 32 synthetic scenes (seed 31001), validating on 8 independently seeded scenes (seed 42002), ByteTokenizer, patch size 8, batch 4, hidden 12.
- Mean training loss fell 5.401 → 3.115. Validation token accuracy was 16.49% (219/1,328); exact-sequence accuracy remained 0/8. Training exact-sequence accuracy was also 0/32. This confirms the train path and measurable loss reduction, but the model has not learned usable scene decoding at this scale.
- Report: `reports/experiments/p2_visual_shared_gru_smoke_20261113.json`. No real-image or broad generalization claim.

## 23. P1 Stage-A code corpus and ByteTokenizer migration

- Added `src/ai/native/code_corpus.py` and `scripts/build_stage_a_code_curriculum.py`. The builder streams `.jsonl.zst` shards, filters Python/Java/Rust source files, removes exact content duplicates (including cross-language ambiguous hashes), splits repositories deterministically into train/valid/test, caps per-repository sampling, and emits Stage-A code-continuation records plus evaluator-only sidecars.
- Curated 600 train / 300 valid / 300 test rows: 200/100/100 per language. Valid and test use disjoint repository sets. Selected repository counts: Python 129/43/44; Java 21/7/7; Rust 35/11/13.
- Source: `KoalaAI/GitHub-CC0`, 8 downloaded shards, 592,590 source rows scanned. The publisher claims CC0 or Unlicense for original repositories; individual repository LICENSE files were not independently checked. Provenance/shard hashes are recorded in `reports/experiments/stage_a_code_dataset_manifest_20261113.json`. Generated corpus files and compressed source shards are intentionally gitignored.
- `train_sft.build_tokenizer(..., tokenizer_kind="byte")` now permits explicit CharTokenizer→ByteTokenizer migration. `transfer_checkpoint()` reuses special-token and one-byte ASCII rows; multi-byte source characters are reported as unmapped rather than guessed. Existing `dc_m01_tiny.pt` migration smoke reused 15 rows, left 245 byte rows newly initialized, and reported 11 unmapped multi-byte source tokens.
- Candidate training config: `configs/experiments/stage_a_code_warmup.json`. A 2-epoch on-device training attempt did not reach its first epoch checkpoint; the S26+ thermal sensors reached approximately 49–50 °C during sustained CPU load. All duplicate jobs were stopped, no candidate checkpoint was produced, and the active checkpoint was not modified. Do not retry the full 600-row run on-device; use a separate host/CI or a deliberately reduced smoke run after cooling.
- This closes Stage-A data preparation and tokenizer migration only. No SFT result or Stage-A generalization pass is claimed.

### P1 Stage-A ByteTokenizer training smoke

- Created a balanced 30-train / 15-validation smoke subset (10/5 per language) with aligned evaluator sidecars.
- One epoch, batch 4, initialized from `dc_m01_tiny.pt` via CharTokenizer→ByteTokenizer migration. Training loss 13.2993→10.9008; validation loss 13.5813→8.7119; exact completion matches 0/15; no elite snapshot selected. Candidate saved only under `checkpoints/experiments/stage_a_code_smoke_byte/`; active checkpoint and global freeze policy remain unchanged.
- Report: `reports/experiments/p1_stage_a_training_smoke_20261113.json`. This proves the Stage-A code-data/ByteTokenizer training path executes, not that the model learned coding competence. Five validation examples per language are far below the 100-per-language/two-window gate.

### P1 tokenizer comparison smoke

- Repeated the same 30/15, one-epoch Stage-A smoke with an extended CharTokenizer initialized from the same active checkpoint. CharTokenizer: vocab 139, 26 rows retained + 113 new, train loss 13.3903→11.5003, validation loss 13.6294→9.2970, exact 0/15. ByteTokenizer: vocab 260, 15 rows retained + 245 new, validation loss 13.5813→8.7119, exact 0/15.
- Both paths execute and reduce loss, but neither produces an exact continuation. This does not establish a tokenizer winner; sample size/training duration are too small. Both candidates remain isolated and unpromoted.
