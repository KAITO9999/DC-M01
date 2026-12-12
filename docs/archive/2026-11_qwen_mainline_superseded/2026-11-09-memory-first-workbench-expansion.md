> **Historical design snapshot (2026-11-09):** its IQ4_XS/no-projector baseline has been superseded. The current configured external model profile is recorded in `docs/ACTIVE_PATH.md`; that provider selection is not the final native-model architecture.
> **System-level direction update (2026-11-21):** the 2026-11-13 single shared-GRU selection was a Native baseline choice, not a permanent system-wide architecture constraint. Keep this document’s model-independent Workbench, memory, safety, tool, Remote, and provenance contracts as reusable foundations. Qwen state-port work remains one optional external-model research / teacher-student branch, not a prerequisite. The current system target is the shared Dynamic Memory / Spatial World contract in `docs/2026-11-21_dynamic-memory-system-architecture-amendment.md`.

# DC-M01 Memory-First Workbench / Tool & Representation Expansion

Updated: 2026-11-09

## 1. Decision summary

The first conversion target is **architecture-preserving explicit-state porting of Qwen3.5's hybrid state**, not full conversion to a vanilla GRU and not BF16 execution. Selective teacher/student distillation is reserved for layers or functions that cannot be preserved when a later pure-recurrent constraint is demonstrated.

The model checkpoint remains immutable. The active IQ4_XS inference path is unchanged. The host-side memory, tool, and safety boundaries remain independent from student-model training.

## 2. Conversion choice: direct hybrid-state port vs distillation

The inspected source has 24 language layers: 18 Gated DeltaNet/linear-attention layers and 6 full-attention layers. The linear-attention layers maintain recurrent matrix state and causal-convolution history; full-attention layers maintain KV state. These are real recurrent states, but are not identical to a vanilla GRU hidden vector.

| Criterion | Architecture-preserving explicit-state port | Pure recurrent student via distillation |
|---|---|---|
| Reuse trained weights | High; preserve the source layers and projections | Low; student parameters must be trained |
| First implementation cost | Low to medium; runtime kernels and state ownership are the main work | High; student architecture, tokenizer, dataset and training/evaluation |
| Time to useful state API | Shorter | Longer |
| Source behavior risk | Lower if the same kernels and order are preserved | Medium/high; compression of behavior into a different model |
| Pure-GRU / pure-recurrent end state | Not achieved; full-attention layers remain | Possible, not guaranteed |
| Need for teacher data | No for state API; yes for validation | Yes, plus careful student targets |
| Best first use | Preserve current model capability while removing opaque state ownership where possible | Replace attention or shrink architecture after a measurable need |

**Selected:** architecture-preserving explicit-state port. It has the best initial cost/benefit because most of the source is already recurrent and the trained source weights can remain intact. Distillation should be selective rather than a mandatory first step. If the fixed requirement later becomes *no full-attention layers at all*, the 6 remaining attention layers must be replaced, and selective distillation becomes the likely route. This may require retraining projection, state-update, and output pathways; direct one-to-one GRU weight copying is not a valid assumption.

"Direct port" here means DC-M01-owned, typed and inspectable state operations first. It does **not** yet mean a complete Qwen forward pass, a new model binary, or a verified performance win.

## 3. Language-independent placement record

src/foundations/memory/workbench.py adds a language-independent JSON placement contract:

- Identity and location: id, kind, address.desk, address.bucket, address.offset.
- Epistemic axes: reality (FACT, INTENT, HYPOTHETICAL) and interpretation (ORIGINAL, PREDICTED).
- Evidence: verification, source, confidence, and explicit links.
- Reuse policy: reusable, reuse_count.
- Payload: finite JSON-compatible values, arrays, objects, numbers and text. Logic does not require Japanese or English words in the payload itself.

A new turn stores the literal user input as FACT/ORIGINAL, the declared request as INTENT/ORIGINAL, and an unresolved inference slot as HYPOTHETICAL/PREDICTED. Prediction is not an actionable fact. The first checklist item records that the three are separate before context retrieval and prompt composition.

This preserves two different questions:
1. What did the source actually state?
2. What might it mean or imply?

The second answer can later be verified, rejected or retained as a hypothesis without rewriting the first.

## 4. Staged reasoning and checklist

Tasks use typed placements rather than language-only checklists. The default stages are:

INGEST → CLASSIFY → DECOMPOSE → EXECUTE → VERIFY → COMMIT

Each checklist item contains an operation description, a success criterion, status and evidence. Stage completion is ordered; a later stage cannot be marked complete while a preceding stage is pending. Invalid task definitions are rejected before partially writing checklist records.

This is a staged work protocol and state record. It is not proof that a model has learned general multi-step reasoning. The existing host interpreter advances the initial stages. Training a model to propose and update these placements is a later step.

## 5. Static and dynamic desks

- **DYNAMIC:** default for current input, predictions, temporary calculations, candidate plans, checklists and turn-local results. No storage cost is deducted from the reward signal inside the allocated budget. Each new reasoning turn clears its previous dynamic desk, after confirming no persistent static record points into it.
- **STATIC:** reusable schema, tools, validated knowledge and durable procedures. It is persisted separately. Promotion requires a reusable flag, supported/confirmed evidence and repeated use (at least two uses).

Initial workbench capacity is 4 MiB per desk in the Python implementation. "Unpriced dynamic" therefore means no *soft occupancy penalty* within a host-bounded budget; it does not mean physically unlimited RAM. Exceeding the host cap is a hard failure, never silent truncation.

Initial heuristic economics use strictly separate event-local channels:
- Positive reward: usefulness × work-product size (diminishing returns), progress, and completion efficiency.
- Cost: resource consumption, idle consumption (resource used with zero progress and zero state change), and static storage occupancy.
- Static occupancy also decays that event's positive reward multiplier.
- A historical reward balance never reduces the current or any future resource/idle/storage cost. `net_score` is a report-only difference, not a spendable budget or permission.
- The separate `LearningRewardLedger` is retained as an audit/history ledger only; it does not feed `MemoryReasoningCore` drives or discounts runtime costs.

These are **initial heuristics**, not calibrated coefficients and not an already-trained reward model. They should be tuned using measured latency, token/compute usage, memory pressure, and held-out task utility before being connected to weight updates.

MemoryReasoningCore is integrated into the active Qwen memory runtime as a persistent object. Static schemas survive runtime reconstruction via a separate workbench_static_v1 snapshot; dynamic placements are recreated per turn and are not persisted. Existing interaction history remains a distinct snapshot and record type.

## 6. Shared internal world: text, 2D, 3D and animation

src/foundations/graphics/scene_graph.py provides a common serializable graph for:
- text objects;
- 2D vector paths;
- 3D mesh vertices, indices and optional normals;
- animation tracks with ordered keyframes.

Text and graphics use the same node identity/reference graph, rather than requiring all visual content to be flattened into prose. The current implementation validates and serializes these representations and exports basic SVG for text/path nodes.

It is **not** a generative model. It does not yet synthesize pictures, 3D assets or animation. The target is to train/implement structured generation that creates scene elements from primitives, while using diffusion/noise-reconstruction selectively where it is advantageous. A representation API alone is not evidence of image-generation capability.

## 7. Tools, MCP and Remote

src/foundations/execution/tool_gateway.py and the external provider now expose bounded file operations: create, read, exact-match edit with SHA-256 optimistic concurrency, list, and explicitly confirmed delete.

- The default provider file workspace is DC-M01/workspace/agent.
- Absolute paths, traversal and symlink files are rejected.
- File sizes and directory listing sizes are bounded.
- The implementation is an application-level workspace boundary, **not an OS security sandbox** against hostile same-process or concurrent filesystem mutation.

Command execution is routed through argv-only CommandToolRunner, with timeout/output bounds and no shell execution. Its host allowlist is empty by default; no arbitrary command runs merely because the API exists.

RemoteToolAdapter defines a capability-scoped injected transport with peer identity, replay-request tracking and bounded JSON arguments. The external provider exposes a remote_call route, but it has no connected authenticated peer by default. The boolean authenticated flag is a host-provided assertion in this contract; it is not a cryptographic challenge/response implementation. Actual HyAI MCP mutual authentication, key lifecycle, scope issuance and end-to-end transport remain unconnected. Do not call the project "MCP-connected" until those tests pass.

## 8. External expertise packages

ExpertiseRegistry accepts local manifest-backed knowledge packages only. It validates hashes and paths and permits 0BSD, Unlicense, and CC0-1.0 because the current requirement excludes mandatory attribution. It reads knowledge assets but does not execute package code. Remote acquisition is unavailable while external HTTP is frozen.

Before any package is used for training, preserve license, provenance, artifact hash, version, and evaluation outcome. No-attribution does not mean no license conditions at all; keep the license identifier.

## 9. Compute placement

ComputePlacementPlanner treats memory/control/accounting as CPU-owned. It will not choose NPU without a real integrated executor. Qwen3.5 Gated DeltaNet inference remains CPU-only until the exact architecture-specific kernel and its state consistency are verified. Unsupported image/3D operations are reported as unavailable rather than silently sent to a generic backend.

The planner chooses/declares a route; it does not move physical memory or allocate GPU/NPU pages. Physical placement and concurrent CPU/GPU/NPU partitioning require backend-specific measurement and synchronization tests.

## 10. Web access freeze

Arbitrary outbound HTTP and HTTP-based data acquisition remain frozen:
- `web.http` is a hard freeze and cannot be changed through the ordinary feature-freeze CLI;
- teacher-data HTTP acquisition, arbitrary URL fetches, redirects, page scraping and destination-link retrieval remain unavailable;
- the configured `web.search.readonly` capability is a narrow exception: fixed-host, GET-only query search with bounded results and no redirect/destination fetch. It is individually enabled in the current host policy, while new/default policies keep it frozen;
- query-only search does not permit URL arguments, comments, replies, form submissions or arbitrary page controls. It must not be treated as unrestricted Internet browsing.

The loopback HTTP used between the local dashboard/provider and local llama-server is **local RPC**, not external web browsing, and remains necessary for the current runtime.

## 11. Safety and learning

The long-term design is to teach the model why harmful actions, externalities, laws and consent boundaries matter, using cause/effect, interests, benefits and losses. This is a semantic-learning objective. It is not a replacement for host enforcement.

Until the model and tools pass dedicated safety evaluation, the host retains non-bypassable capability checks, bounded workspaces, command allowlists, deletion confirmation, resource ceilings, explicit Remote grants and stop/rollback controls. A model's predicted interpretation must not become an actionable instruction without verification.

## 12. Current status and boundaries

| Capability | Status |
|---|---|
| Language-independent placement memory, typed facts/intent/prediction | Implemented in Python workbench; structured JSON bridge wired to Qwen memory runtime; native tensor/slot input not yet implemented |
| Model-generated interpretation/checklist proposals | Parsed, bounded, retained as unverified and non-executable placements; host review required |
| Ordered stages and evidence-bearing checklist | Implemented for host-driven reasoning flow |
| Persistent static / turn-local dynamic desks | Implemented with snapshot persistence and bounded budgets |
| Static occupancy and idle-use reward/cost | Event-local heuristic scoring; reward and cost are separate, historical reward never offsets future costs; not connected to model weight updates |
| Qwen GDN recurrent step / full-attention KV append | State-cache APIs implemented; primitive-level tests only |
| Complete Qwen direct-state forward execution | Not implemented |
| Pure recurrent conversion / teacher-student training | Not implemented; distillation only selected if architecture is replaced |
| File CRUD through provider | Implemented, bounded local workspace |
| Command tool route | Implemented but empty allowlist; no commands run by default |
| MCP/Remote adapter contract | Implemented; no authenticated HyAI peer connected |
| Common text/2D/3D/animation representation | Implemented as validated scene graph; no generative model/render engine |
| Local expertise package registry | Implemented; remote download and executable packages disabled |
| CPU/GPU/NPU planning | CPU/control policy and capability-aware reporting; real NPU/GDN GPU integration absent |
| External HTTP | Frozen in search and acquisition runtime |
| Local media snapshot (video to GIF) | Implemented and host-enabled after local FFmpeg/ffprobe runtime validation; local file only, bounded recent-window capture; not semantic video understanding or screen capture |
| Visual generation, 3D rendering, animation synthesis | Not implemented |
| Model-autonomous tool selection and placement updates | Not implemented |

## 13. Recommended order of subsequent work

1. Complete Qwen architecture-preserving state execution: projections, causal convolution, GDN update, normalization, gated output, FFN, residual and full-attention layer, with per-layer parity against a trusted teacher/runtime.
2. Benchmark that path on the actual Android CPU before attempting a GPU/NPU port.
3. Add student/distillation only for components that must be replaced; compare quality, latency, memory and energy with the direct hybrid port.
4. Connect usefulness feedback and measured resource telemetry to a persistent reward ledger; keep "user usefulness" separate from inferred quality.
5. Complete cryptographic HyAI pairing and MCP protocol transport, with multi-client conflict and replay tests.
6. Train a scene-graph generator for text/2D/3D/animation and compare procedural generation, vector/mesh decoding and limited diffusion.
7. Add independently versioned modality parsers/decoders before exposing binary media as understood.

Do not expand the visible main UI until these capabilities have working execution paths. Expose a small capability-oriented interface and keep experiments in the admin/development surface.

## 14. Rebuilt implementation roadmap / completion gates

This is the execution order, not a list of promises. Each phase has a distinct acceptance gate; a passing lower-level test does not imply the next capability is complete.

### Phase 0 — Host-owned feature freeze (foundation; implement before new autonomy)

- Maintain one registry and persisted policy for every externally consequential capability.
- Keep HTTP hard-frozen; keep model-weight mutation, student training/promotion, model-autonomous tool selection, file mutation, command execution, Remote, media generation/decoding and accelerator execution individually soft-frozen until their gates pass.
- A policy record's `hard` classification must match the code registry. Hard freeze cannot be toggled through the normal CLI; unknown features and corrupt policy files fail closed.
- Every side-effecting executor checks the policy at the operation boundary. Provider visibility or a model proposal is not authorization.
- Acceptance: registry/config consistency test; global and per-feature freeze tests; proof that blocked operations cause no file/network/process side effect; HTTP tests must prove no external fetch is attempted. Loopback RPC remains a separate local route.

### Phase 1 — Memory contract and workbench correctness

- Preserve source text as FACT/ORIGINAL; keep requested intent separate; keep model interpretation as HYPOTHETICAL/PREDICTED until evidence changes its verification state.
- Validate placement schema, reference integrity, stage order, capacity ceilings, static snapshot restore and dynamic cleanup.
- Keep static promotion host-reviewed, evidence-backed and reusable; proposals stay pending and non-executable.
- Acceptance: round-trip/persistence tests, adversarial malformed JSON and dangling-link tests, restart reconstruction test, and tests that model proposals cannot invoke tools or mutate policy.

### Phase 2 — Event-based reward and measured cost

- Score verified state changes and task outcomes, not mere activity or self-reported effort.
- Keep positive reward, resource cost, idle cost, static occupancy cost and penalty relief in separate fields. Any earned relief is bounded to the current non-resource penalty; it must never reduce resource, idle, storage or future costs.
- Historical ledgers remain audit/training data and are not spendable budgets. Learning or policy updates remain disabled until the objective is evaluated against held-out tasks.
- Acceptance: invariance tests proving prior reward balance cannot alter current/future resource cost; paired success/failure and no-progress tests; bounded relief tests; calibrated CPU/RAM/latency measurements.

### Phase 3 — Native state execution / model architecture

- Finish Qwen3.5 layer-by-layer explicit state execution and compare logits/state against a trusted source runtime; keep source and active IQ4_XS artifacts immutable.
- First benchmark CPU. Only consider GPU/NPU after architecture parity and device-specific correctness, synchronization and memory tests.
- Distill only those components that must be replaced to meet a concrete pure-recurrent or efficiency constraint. Compare quality, latency, memory and energy to the architecture-preserving path before promotion.
- Acceptance: deterministic per-layer parity thresholds, full-sequence vs stepwise consistency, long-context/state restore tests, and held-out task evaluation. No active profile promotion from primitive APIs alone.

### Phase 4 — Tools, authenticated Remote, and isolated execution

- Complete file/command/MCP adapters with host-controlled capabilities, least-privilege grants, race-safe writes, conflict detection and audit logs.
- Implement cryptographic HyAI identity, key lifecycle, replay protection, per-peer scope, cancellation and concurrent-client conflict handling. Do not treat an `authenticated=True` adapter constructor as cryptographic proof.
- Add OS-level sandboxing for hostile or model-generated commands; current workspace path checks are not an OS sandbox.
- Acceptance: multi-client collision tests, replay/identity-negative tests, capability revocation during operation, filesystem escape tests, resource/time ceilings, and no external HTTP dependency.

### Phase 5 — Unified visual/world representation and expertise

- Retain a common scene graph for text, 2D, 3D and animation, but implement modality-specific parsers/decoders and generation paths behind independent capabilities.
- Prefer structured primitive generation where practical; evaluate diffusion/noise restoration as a complementary decoder rather than a required core representation.
- Expertise imports must preserve source, version, license, hash and evaluation provenance. No package code execution by default; HTTP acquisition stays frozen until a separate policy review.
- Acceptance: modality-specific quality and robustness tests, round-trip scene tests, license/provenance audit, and explicit CPU/GPU/NPU resource reports.

### Phase 6 — Production hardening and promotion

- Keep experiments and benchmark controls off the primary user path. Every capability is versioned and has rollback, health status, bounded failure behavior and documented owner.
- Compare against existing permissively licensed implementations and current research before replacing a stable route; record why a bespoke implementation wins on cost, capability or integration.
- Acceptance: full test suite, static analysis, compile check, actual execution-path smoke test, recovery/rollback test, and a release note that distinguishes measured results from unverified targets.

**Current checkpoint:** Phase 0 has its central registry, CLI and operation-level enforcement; the policy classification mismatch found during verification was corrected and regression-tested. Phase 1 has the typed workbench and bounded Qwen JSON proposal bridge. Later phases remain partially implemented or not started as listed in the status matrix; this checkpoint is not a production promotion.


## 2026-11-09 resumed implementation closure

This checkpoint records implementation work resumed after the prior conversation was interrupted.

- **Qwen state-cache copy cost:** recurrent GDN updates and full-attention KV append now use a per-layer rollback transaction instead of cloning the complete 24-layer cache for a single-layer update. A cache-level reentrant lock protects snapshots/restores/fingerprints and transaction boundaries. A regression test asserts one-layer update clones only one layer. Full snapshots remain explicit operations.
- **KV snapshot validation:** malformed cache rank is rejected with a stable `ValueError` before shape indexing.
- **Task-tree persistence:** `complete_ready()` allows an approved READY task to transition to COMPLETED with one persisted revision instead of separate activation and completion writes. The memory reasoning path uses this for its READY-stage transitions. A persistence-count test covers the single-write behavior.
- **Reward integration:** `DCM01MemoryRuntime.score_workspace_event()` routes host-measured workspace outcomes through the existing event-local reward policy and audit ledger. Verified earned credit may only provide bounded relief to a non-resource penalty; resource and idle costs remain independent. The ledger cannot be passed as a caller-supplied spendable credit parameter. This remains a host-measured scoring API, not a learned reward policy.
- **Weight-mutation freeze coverage:** direct sparse delta application, self-improvement candidate runs, REINFORCE optimizer updates and `ModelSelfAccess.nudge_parameter()` now check the shared `model.weight_mutation` gate; student training also checks `model.student_training`. The tests use isolated temporary policies with explicit grants. The live project defaults remain frozen.
- **Validation:** full suite returned 908 successful, 1 skipped. Python 3.14 multiprocessing fork deprecation warning remains non-fatal.
- **Boundaries:** this does not complete Qwen's full forward pass, prove teacher parity, connect cryptographic HyAI MCP, make model proposals executable, or implement visual generation/device-specific GDN kernels. The active IQ4_XS and BF16 master remain unchanged.


## 15. Reprioritized memory-first runtime / device roadmap (2026-11-09)

Execution now prioritizes the original DC-M01 cognition/memory intent before accelerator placement. See `docs/2026-11-09_memory-first-implementation-roadmap.md` for the detailed sequence and acceptance criteria. First complete and cost-test memory-defined reasoning; replace only components whose memory representation improves useful retrieval/control semantics or measured quality/latency/resource use. Then implement block aggregation, persistent device-resident data, AI-memory vs hardware-memory separation, HOT/WARM/COLD, data/compute proximity and fused execution/transfer reduction. After that, implement bounded startup preallocation based on Linux/Android free-vs-reclaimable memory signals (512 MiB floor-rounded units) and 256 MiB initial storage reservation, with memory-pressure/OOM evaluation. Finally consolidate available CPU/GPU/NPU paths behind launch latency, completion latency, observable utilization, transfer and correctness measurements. The AI should read a measured ranking rather than repeatedly probe execution.

`MemoryLayoutReasoner` now uses a specialized typed logical-memory runtime instead of the generic JSON/snapshot/deepcopy interpreter for this bounded proof task. The generic interpreter remains available for general memory programs. This is not yet memory-defined cognition inside the resident Qwen model and does not establish physical device residency.
