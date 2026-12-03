# DC-M architecture realignment — 2026-12-03

> Status: architecture direction / implementation audit baseline. This document supersedes conflicting Burn-first statements in older plans. It does not change the active provider, checkpoint, model weights or runtime.

## 1. Target architecture

Research references: [H-Net (arXiv:2507.07955)](https://arxiv.org/abs/2507.07955), [NCM (arXiv:2610.14162)](https://arxiv.org/abs/2610.14162), [Mamba-3 (arXiv:2603.15569)](https://arxiv.org/abs/2603.15569), [Efficient-DLM (ICML 2026)](https://proceedings.mlr.press/v306/fu26q.html).

The current target is a connected sequence and state system:

`H-Net → NCM → H-Net`

- **H-Net input stage:** dynamic chunking and hierarchical encoding of the observed sequence.
- **NCM middle stage:** learned multiscale residual-code representation and coarse-to-fine generation. The paper-faithful reference retains same-level parallel position prediction.
- **H-Net output stage:** decode/dechunk generated representations back to the output sequence. The decoder must not receive target/future encoder residuals unavailable at generation time.
- **Mamba-3:** model-side state/sequence management backbone candidate. It governs logical sequence-state evolution; it does not own physical device truth, OS resource limits or worker scheduling. Preserve NCM's same-level position parallelism: do not put an ordinary causal Mamba recurrence across positions within a level unless the changed dependency semantics are explicitly accepted and benchmarked. Prefer testing Mamba-3 for level/global state conditioning with a separate parallel position readout first.
- **Block-wise DLM:** a separately evaluated generation/execution mode (e.g. block-causal between blocks, bidirectional/diffusion-style within a block). Its block-level semantics and KV reuse must be preserved and compared against NCM's level-wise parallelism rather than being treated as a synonym for NCM.

H-Net chunk hierarchy and NCM residual-code levels remain separate axes. Their alignment, nesting or independent operation must be measured; do not assume that stacking both hierarchies improves quality or efficiency.

## 2. KV state: DCKV + R-KV + DGE

Research references: [DCKV (arXiv:2610.36950)](https://arxiv.org/abs/2610.36950), [R-KV (arXiv:2505.24133)](https://arxiv.org/abs/2505.24133), [DGE (arXiv:2609.33334)](https://arxiv.org/abs/2609.33334).

The mechanisms have distinct responsibilities and must not be collapsed into one cache algorithm:

- **DCKV — Learned Transform Coding of the Prompt KV Cache in Hybrid Language Models:** learned transform/quantization/entropy coding for compact KV persistence or movement. Treat its reported results as paper-specific; verify compatibility with DC-M's layer types, model, precision and restore path.
- **R-KV — Redundancy-aware KV Cache Compression for Reasoning Models:** decoding-time selection balancing attention importance and key-vector redundancy, with a bounded cache plus a buffer for new tokens.
- **DGE — Draft-Guided Eviction:** delay eviction until a short draft trajectory (the cited paper's default analysis uses the first two answer tokens) exists, then apply an eviction policy using trajectory information. DGE changes eviction timing, not the underlying selection score.

Provisional composition: DGE determines *when* to evict; R-KV can determine *which* entries to retain; DCKV can encode/decode the retained KV snapshot. This is a compatibility hypothesis, not an established combined result. Validate ordering, error accumulation, restore equivalence and end-to-end latency before enabling the stack.

DCKV's prompt-KV codec does not automatically encode Mamba-3 recurrent state, H-Net boundaries, NCM codebooks or TaskTree state. Those require explicit typed state records and versioned adapters.

## 3. DiffuPlan, GraphPlan and dynamic execution

Research reference: [DiffuPlan (arXiv:2610.24717)](https://arxiv.org/abs/2610.24717), [official implementation](https://github.com/Jaasssoooonnnnn/DiffuPlan). The paper's Action Mode emits search/update/replan/answer actions; Edit Mode reconstructs selected earlier plan spans using later evidence, with unselected content preserved.

DiffuPlan is the intended paper reference, not the unrelated Differentiable Planning Library named DiffPlan. Its core is an editable plan state: later evidence can rewrite affected earlier spans while preserving unaffected content. The DC-M adaptation should keep:
- DiffuPlan editable plan/canvas state and local edit masks;
- GraphPlan's canonical task IDs, dependency edges, lifecycle, ready-state and execution status;
- a validation/commit adapter that maps accepted plan edits to GraphPlan revisions, invalidating only affected descendants;
- evidence provenance and state-version checks so stale edits cannot overwrite newer observations.

Do not make DiffuPlan and GraphPlan competing task managers. DiffuPlan decides *which plan region to revise*; GraphPlan remains authoritative for *what tasks exist and what has executed*. LLMCompiler contributes task-fetching and asynchronous DAG execution mechanics. P-ReAct is a capability-gated early-dispatch adapter only for compatible diffusion-generation paths.

## 4. Dynamic execution and resource placement

Research references: [StarPU runtime](https://starpu.gitlabpages.inria.fr/), [DARTS data-aware reactive task scheduler](https://www.sciencedirect.com/science/article/pii/S0743731525001376). StarPU provides task execution, dependency tracking and data movement across heterogeneous memories; DARTS is a scheduler integrated into StarPU, designed around data locality and memory-constrained/out-of-core task graphs. Treat DARTS as a StarPU scheduling policy/extension, not as a second independent runtime.

- **StarPU/DARTS:** candidate runtime for dynamic coarse-grained task/data assignment across eligible CPU/GPU/NPU workers. Candidate work units include chunk groups, NCM levels, multimodal subgraphs and memory batches—not individual tokens or neurons.
- **GraphPlan:** is the target canonical workflow/task dependency and lifecycle structure. TaskTree is retained only as a migration/compatibility source until GraphPlan parity is proven.
- **LLMCompiler:** contributes ready-task fetching, dependency-aware scheduling and asynchronous DAG execution; it is not a second plan manager.
- **DiffuPlan:** maintains editable planning state and reconstructs only affected plan spans when later evidence changes an earlier assumption. Commit accepted edits into GraphPlan through validation rather than letting diffusion state bypass canonical lifecycle. The paper's shared block-diffusion model uses block-causal Action Mode and full-canvas Edit Mode.
- **P-ReAct:** may dispatch validated tool-call spans early only when the active model route has compatible diffusion/denoising semantics; it is not forced onto H-Net/NCM/PHOTON paths.
- **ResourceGovernor / ResourceBudgetVector:** retain hard ceilings, admission, telemetry confidence and fallback authority.
- **PlacementLedger / ResidentMemoryStore:** retain canonical identity and physical placement ownership. External scheduler handles are temporary mappings only.

## 5. Static World and Dynamic World

### Static World
Versioned, integrity-checked, relatively persistent information:
- snapshots and serialized model/runtime state;
- memos, knowledge records and evidence;
- NCM codebooks/tokenizer metadata and H-Net boundary/representation metadata;
- manifests, lineage, schema versions and rollback references.

### Dynamic World
Live, mutable execution state and the routes that operate on it:
- RAM, VRAM and NPU-resident buffers;
- active model/recurrent state, temporary KV and activation buffers;
- CPU/GPU/NPU workers, queues, transfer paths, synchronization and runtime availability;
- physical placement, residency, dirty ranges, versions and execution telemetry.

The Dynamic World view must distinguish **resource inventory**, **current placement**, **available execution route**, and **observed utilization**. A device being present does not mean a compatible execution route is available. A buffer being mapped does not mean its contents are current. Static snapshots are restored into Dynamic World only after schema/model/topology identity and integrity checks pass.

## 6. Execution backend decision: PyTorch + NumPy baseline; Burn conditional

The inspected repository contains PyTorch model execution and a Torch-free NumPy inference path, but no Burn execution implementation or DC-M-specific Burn-vs-PyTorch/NumPy end-to-end benchmark.

Therefore:
- PyTorch + NumPy remains the baseline.
- Burn is an optional candidate, not the default and not a prerequisite for StarPU/DARTS.
- Consider Burn only for a concrete hotspot where Rust-side execution can avoid repeated cross-language calls and data conversion.
- Adoption requires matched end-to-end latency (p50/p95/p99), throughput, transfer/sync/allocation costs, memory, state/checkpoint parity, sustained device behavior and maintenance/build cost.
- If PyTorch + NumPy is sufficient or Burn does not win end-to-end, do not add the Burn runtime.

## 7. Upstream reference code inventory

Both upstream implementations use MIT licenses.

| Reference | Upstream repository | Code/config/test footprint observed |
|---|---|---:|
| NCM | https://github.com/HazyResearch/ncm | approximately 241 KB |
| H-Net | https://github.com/goombalab/hnet | approximately 103 KB |

The figures are source/config/test files, not model weights or datasets. NCM's model core includes the next-concept generator, residual quantization and VQ-VAE components. H-Net's core includes the hierarchy, routing/dynamic chunking and sequence modules.

Important dependency constraint:
- NCM uses PyTorch, NumPy, Hydra/OmegaConf and Transformers-related tooling.
- Official H-Net pins a Mamba-SSM source revision and depends on Triton, FlashAttention, causal-conv1d, einops and optree. Its upstream sequence stack is not a drop-in Android/Termux implementation.
- The upstream H-Net uses Mamba-2-related components; a Mamba-3-based DC-M adaptation must be labelled as an adaptation, not as unmodified paper-faithful H-Net.

The code size is manageable for a focused source integration. A selected upstream core subset is now vendored under `third_party/research_refs/` (NCM: 15 files / 124,144 bytes; H-Net: 16 files / 91,168 bytes, including README/license/dependency metadata). It does not include weights, datasets or every upstream training/evaluation utility. No optional dependency was installed and no reference module is imported by the active runtime.

## 8. Conservative legacy trimming rules

Current known legacy components:
- `src/ai/native/legacy/hnet_lite.py` — 16,123 bytes; the H-Net-inspired GRU experiment has been moved out of the active native namespace. Its training script and tests remain for reproducibility.
- `src/ai/duplex_inference.py:LegacyNCMRefinementPath` — heuristic prompt refinement, not paper NCM. Active callers now use the explicit legacy name; `NCMInferencePath` remains as a backward-compatible alias.

Do not delete these solely by name. Before removal:
1. enumerate imports/call sites and distinguish active runtime, experiments, tests and documentation;
2. preserve a compatibility adapter only where a live caller requires it;
3. move obsolete behavior behind an explicitly named legacy/experimental module;
4. replace tests with paper-faithful mechanism tests and integration-boundary tests;
5. remove duplicate code only after test coverage and rollback references are updated.

The existing `NCMInferencePath` is explicitly a heuristic adapter, and `HNetLite` is an H-Net-inspired experiment. Neither is to be presented as the actual NCM/H-Net implementation.

## 9. Implementation order

1. Map active Qwen and Native call paths, state ownership and existing cache/snapshot formats.
2. **Done on this branch:** vendor selected paper-faithful NCM/H-Net core modules in an isolated research package with upstream attribution and optional dependencies.
3. Define and test the shared representation/boundary contract for H-Net → NCM → H-Net.
4. Define Mamba-3 state management and the Block-wise DLM comparison without changing the active provider.
5. Integrate DCKV, R-KV and DGE as separate, testable cache stages; first verify compatibility with the actual KV owner.
6. Define Static World / Dynamic World typed records and connect DiffuPlan's editable state to validated TaskTree revisions.
7. Add StarPU/DARTS only at coarse-grained scheduling boundaries after a measurable scheduling/data-locality bottleneck is identified.
8. Keep old HNetLite isolated as legacy and retain the heuristic refinement adapter only for current compatibility; remove either only after the new integrated path passes its own tests.

No active runtime, checkpoint, training corpus, provider or default execution route is changed by this document.


## 8. 2026-12-03 amendment — workflow and backbone authority

The master plan §§25 and `docs/2026-12-02_unified-learning-and-runtime-roadmap.md` §10 supersede older TaskTree-canonical and shared-GRU-final-backbone wording in this document.

- GraphPlan replaces TaskTree as the target workflow authority; TaskTree remains a migration source/temporary compatibility facade only.
- GRU/TinyCharGRU is prototype-only. Final backbone selection remains open.
- Encoder/Decoder MoE uses a shared Expert Pool and shared learned expert memory within one model; router details remain open.
- NCM is a candidate; PHOTON-like hierarchical alternatives may replace it only after matched comparison and explicit approval.
- No runtime or implementation status is implied by these plan amendments.
