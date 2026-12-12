# DC-M01 Execution Queue

Updated: 2026-12-10 (JST)

## Role

This file contains only the **current actionable engineering queue**. Project-wide phase order and completion gates belong to [the Master Implementation Plan](2026-11-13_master-implementation-plan.md). Runtime entrypoints and Active/Experimental boundaries belong to [Active Path](ACTIVE_PATH.md). Model-specific training order belongs to [Unified Inference Learning Sequence](2026-11-28_unified-inference-learning-sequence.md).

Dated implementation logs are preserved in `docs/history/EXECUTION_QUEUE.appended-through-2026-11-29.md`; they are evidence, not a second live queue. The 2026-11-17 pre-cleanup snapshot remains unchanged.
## Current hierarchy-generation work order — 2026-12-10

**Decision:** remove DC-M NCM and HDLM from the active plan and active code paths. HMDLM is the sole hierarchical masked-diffusion architecture. `semantic_triplet` generation/consumption is retired; semantic span sidecars and answer-visibility calibration remain generic utilities. H-Net remains a separate structural-segmentation mechanism; H-Net/HMDLM composition is not yet implemented.

| Item | Status | Next gate |
|---|---|---|
| HMDLM two-stage model | Implemented in src/ai/native/hmdlm.py; joint absorbing mask, shared bidirectional RoPE backbone, hierarchy-first reveal and token head | Full-suite regression and paper-equation audit |
| HMDLM data contract | Implemented in src/ai/native/hmdlm_data.py; explicit labels and in-sentence-frequency labeler | Verify task-specific labelers on approved datasets |
| HMDLM trainer | Implemented in scripts/train_hmdlm.py; approval manifest, source-family-disjoint splits, candidate-only checkpoints | Approved dataset/evaluator manifest; no acquisition enabled |
| Native provider | native-masked-diffusion loads HMDLM and independent BLT-D checkpoints | Runtime smoke on a trained candidate; no active provider switch |
| NCM/HDLM removal | NCM-specific model, codec, token stream, dKV, H-Net adapters, trainers, triplet recipe/consumer and tests retired; generic tokenizer manifest and semantic-span utilities retained | Verify remaining NCM mentions are historical records or explicit rejection tests |
| H-Net relation | H-Net stays independent; no shared hierarchy index | Only evaluate composition after both standalone trained baselines pass |
| Cache/export | No causal K/V reuse for bidirectional HMDLM; old NCM dKV path removed; no HMDLM LiteRT export yet | Correctness first, then fixed-shape graph/export feasibility |

The current implementation is a small reference, not a paper-scale reproduction. No project-data training, dataset acquisition, checkpoint promotion, LiteRT export or provider switch has occurred. See docs/2026-12-09_hmdlm-integration.md.

> All dated queue entries below are append-only historical records. Their NCM/HDLM implementation and training instructions are superseded by the 2026-12-10 HMDLM decision above; use them only as provenance/evidence.

## Immediate queue — 2026-11-30 engineering-delivery override (historical; superseded by 2026-12-10)

The previous queue placed the T0 training-data rebuild first. That order is superseded for engineering implementation by the user's current decision: implement host-side capabilities first, then leave model-dependent routes frozen until learning/evaluation gates permit activation. T0 remains mandatory before training; it no longer blocks independent runtime engineering.

### A — P0 action and tool boundary

- Connect normal-turn model tool selection to the existing NativeActionDecoder / Host gateway path.
- Complete strict output/schema validation, typed proposal, pending approval, bounded execution, independent verification and VerifiedToolTraceStore finalization.
- Keep normal autonomous actions frozen until blind task, approval and P6 isolation gates pass. No arbitrary command execution is enabled by implementation alone.

### B — P0.5 Peer-Slot lifecycle

- Finish the existing PeerSlotPool / DuplexTaskManager integration: persistent ingress reservation, explicit execution-slot addition/removal, typed inbox, drain, cancellation, stale-result handling, recovery and background result handoff.
- Include context/KV/occupancy accounting, timer/toggle state and immutable snapshot boundaries where the existing design requires them.
- Reuse TaskTree and ResourceBudget; do not create another worker pool or workflow store.

### D — Burn / resource autonomy / placement / media and teacher routes

1. Burn migration: complete B0/B1 contracts and CPU substrate, port stable Native operations one at a time, then stateful GRU and device backends behind parity/restore gates. Python/PyTorch is transition/reference only, not the intended production hot path.
2. Composite dispatch: integrate model-semantic MoE routing with Burn kernels and a Rust task/data scheduler using DARTS/StarPU principles. Use Strata only as the exact-semantics, out-of-core VRAM/RAM/NVMe architecture reference. Do not change router top-k, expert identities or precision during placement. A planning-only moe_placement.py adapter now converts exact router traces to the existing Host-qualified DARTS task graph; expert kernels, gather/scatter, weighted reduction and NVMe streaming remain pending.
3. ResourceState / placement: extend ResourceGovernor, PlacementLedger and ResidentMemoryStore; implement ResourceBudgetVector from its documented design contract. Implement measured transfer, prefetch, eviction and recovery; no duplicate cache, ledger or governor.
4. Media intake: connect bounded image/GIF/video preparation to the ordinary provider route; add PDF text extraction, page rendering, OCR, page/box provenance and bounded context selection.
5. Media creation: introduce typed DiffuPlan media-plan stages and provider adapters for image, 2.5D/3D, animation and video. Keep the current read-only DiffuPlan tool catalog read-only; generation is a separate Host-approved capability path. A plan-only media.plan tool has now been wired into the normal Qwen runtime loop for five modalities; its result is non-dispatchable and provider-free. Provider execution, export, and PDF intake remain unimplemented.
6. External teacher/evaluation: register model/version/license/terms/output-right metadata; implement blind evaluation adapters separately from training-output admission. All candidate outputs remain excluded from training until explicit rights approval.
7. Freeze and validate: keep difficult/unlearned functions Host-frozen by default; test that every adapter checks the corresponding feature immediately before side effects.

### C — Native persistent state bridge (complete last in this set)

- After A, B and D are accepted, finish Native logical-memory ↔ recurrent/session-state ownership, versioned checkpoint manifests, full save/restore, pause/resume, restart recovery, exact model/tokenizer/weight identity checks and rollback.
- Keep external Qwen/llama.cpp internal KV/GDN state opaque unless a verified supported interface exists. Do not claim direct state control from a host-side snapshot adapter.

### Parallel but separate — learning and dataset approval

- Keep source/license/provenance/source-family/evaluator approval as a hard prerequisite for HMDLM training and checkpoint promotion.
- It is not a prerequisite for independent Rust runtime, scheduler, media parser, provider-adapter or Host-freeze implementation.
- Model curriculum order is maintained in the unified learning sequence: text → 2D/2.5D/3D drawing/spatial models → text revisit → drawing + text models → progressive joint learning. HMDLM is the current masked-diffusion text/sequence candidate; J-light starts early and J-full remains the final quality stage.
- No network dataset acquisition, teacher-output training ingestion, model promotion, active provider switch or feature unfreeze occurs by this queue update.

Detailed plan: docs/2026-11-30_burn-strata-media-teacher-delivery-plan.md.

> The following 2026-11-30 and older checkpoints are historical records. Their NCM/HDLM paths, dataset tasks, dKV status and H-Net composition are superseded by the 2026-12-09 HMDLM decision above; do not execute them as current work.
## Latest verified checkpoint (2026-11-30 continuation)

- H-Net/NCM schedule is split into H-Net-only (T8), published residual-VQ NCM-only (T2), and H-Net+NCM composition (T10). BLT-D is deferred/excluded from the active path and no longer gates T2/T8. Existing BLT-D/HNetLite artifacts are preserved as historical experiments.
- Hierarchy contract corrected: H-Net variable-length input boundaries and NCM residual-VQ levels are different mechanisms but their sequence-compression effects overlap. Keep metadata separate; do not assume the standalone NCM codec accepts H-Net activations. Composition waits for both standalone gates.
- Runtime/tool focused regressions: 170 passed across calculator, DiffuPlan catalog, Qwen runtime tools, Mamba-3 state snapshot, published H-Net, published NCM and composition. Ruff, py_compile and git diff --check passed.
- Added bounded read-only tools: numeric.verify, resource.snapshot, snapshot.inspect and trace.search; DiffuPlan catalog exposes the full 14-entry typed catalog. P2 placement.explain and benchmark.compare remain intentionally excluded. numeric.verify is CPU dtype emulation, not live accelerator parity; trace.search does not yet cover the normal Qwen synchronous tool loop.
- Memory/residency/placement focused regressions: 113 passed across disk-backed tiers, CPU/GPU residency contracts, placement ledger, resident-buffer cache, resource pressure, DARTS task graph and workload scheduler.
- Existing memory architecture was re-audited: HOT/WARM/COLD logical lifecycle; COLD disk persistence; CPU/GPU authority/mirror with generations and rollback; RAM/VRAM memory nodes and directional transfer-aware DARTS; evidence-gated backend selection. There is still no single SSD/RAM/VRAM/NPU auto-placement policy; NPU memory residency and physical GPU benchmark remain unverified.
- Qwen3.5-0.8B IQ4_NL CPU server ablation at 4 threads: two 64-token decode trials averaged 33.13 token/s without MTP vs 23.30 with MTP (-29.69%), despite 94/96 draft tokens accepted. Cold prefill is a single sample (66.02 vs 55.23 token/s), not a repeated mean. The profile now selects 4 threads / MTP off; no server process was running, so the change applies on next launch.
- No training, checkpoint promotion, provider switch, physical GPU/NPU execution, commit or push. Approved HMDLM data/evaluator manifest remains the main model-training gate.
- T0 audit: acquisition catalog has 11 candidates (6 planned, 5 review_required), network acquisition disabled, and no approved H-Net/NCM corpus manifest. The only approval file is the Stage-A code-target freeze; local Stage-A code-only/demo data is not the general raw-byte/text corpus. The 1.1 GiB GitHub CC0 bundle is under external_evaluation and remains evaluation-only.

## Latest verified checkpoint (2026-11-29)

- Focused regression set: **163 passed, 0 failures, 0 errors, 0 skipped** across P0, PeerSlot/Duplex, P1 dataset logic, VirtualLinuxRunner, Burn/DARTS and H-Net/NCM composition.
- Python compileall, Stage-A builder `--help`, JSON sidecar/audit validation, Rust `cargo fmt --check`, Rust `cargo metadata --no-deps` and `git diff --check` passed.
- Not performed: full repository suite, native Cargo build, Stage-A source-shard rebuild, model training, blind code benchmark, physical GPU/NPU execution, checkpoint promotion, provider switch or release.
- No commit or push was made in that work segment.

These results are a dated checkpoint, not a claim about the current live environment. Re-run the relevant checks after subsequent source changes.

## Detailed references

- Overall phase order and acceptance gates: `docs/2026-11-13_master-implementation-plan.md`
- Operational entrypoints and Active/Experimental boundary: `docs/ACTIVE_PATH.md`
- Data, curriculum and P0–P6 phase research: `docs/2026-11-15_p1-p6-training-research-and-p0-plan.md`
- UICL and method-composition architecture: `docs/2026-11-28_unified-inference-architecture.md`
- Method-specific data/training/promotion order: `docs/2026-11-28_unified-inference-learning-sequence.md`
- Cross-cutting runtime/reasoning/tool-access integration: `docs/2026-11-29_integrated-runtime-reasoning-architecture.md`
- Research source identity and evidence limits: `docs/2026-11-28_research-sources-index.md`
- Native compute implementation evidence: `docs/2026-11-16_native-compute-implementation-status.md`
- Full append-only queue history through 2026-11-29: `docs/history/EXECUTION_QUEUE.appended-through-2026-11-29.md`

## 2026-12-01 user-directed residual work — dKV / snapshot / history / quantizer candidates

### Completed code paths (focused tests only)

- H-Net → NCM → H-Net byte-token composition smoke is operational at the tested small configuration; it does not prove latent alignment or quality.
- Added a dKV-Cache-Decode-style inference path to `NCMHierarchicalDiffusion`, exposed through `DiffusionProviderSession`, default OFF. Small random-model smoke: standard 273.60 ms mean vs dKV 191.79 ms mean over 3 runs; median 263.63 vs 164.44 ms; 46.9% active-level K/V positions reused; token sequences differed. No quality promotion.
- Audited the existing snapshot route: active `LlamaServerRunner.save_state` / `restore_state` still stores raw schema-v2 state files. The Qwen35HybridStateAdapter has no active source call sites, so its temporary compression prototype was reverted. Active-runner compression, UUID deduplication and context selection remain open.
- Extended the active Qwen `memory.search` tool to merge shared FTS5 session results with hot/warm/cold interaction memory. Qwen turns are appended to the shared history index. This reuses existing MarkdownHistoryCache/FTS5 rather than adding a separate search database. The Native fallback keeps automatic FTS5 retrieval; its explicit action protocol remains disabled by the current 26-token vocabulary gate.

### Added to plan, not yet implemented

- **TCDA:** offline task-specific sampler/schedule selection after approved paired calibration/evaluator data exists.
- **CE:** first training-free trajectory-confidence prototype after NCM trajectory logging.
- **TSPD:** learned temporal-spatial commitment controller after approved trajectory traces and stable-token labels exist.
- **RQ-MoE:** medium-high feasibility for an isolated residual-quantizer adapter only; preserve static NCM codec baseline and compare reconstruction, code utilization, retrieval, memory and latency. No whole-model migration.
- Compare dKV with EntropyCache and layer-selective/elastic cache ideas before further cache optimization.

### Resource-budget correction

The live source has ResourceGovernor host pressure/thermal scaling, DiffuPlan plan-level resource constraints, and fixed NCM step/token budgets. `ResourceBudgetVector` is described in the resource-budget document but no implementation class was found under `src/`; it is not a current runtime API. TCDA/TSPD/CE are complementary model-level controls, not replacements for host capacity enforcement.

### Not performed / gates remain

- No GGUF benchmark was run for dKV: the named Qwen/Granite models are autoregressive and cannot validate diffusion cache behavior. Existing Qwen token/s results remain the separate AR baseline.
- dKV token-quality parity on trained NCM, longer contexts/layers, randomized thermal-controlled benchmarks, active llama-server snapshot compression/dedup/context selection, approximate future-cache merge and real GPU/NPU are unverified.
- No TCDA calibration, CE/TSPD training, RQ-MoE code import, corpus acquisition, training, checkpoint promotion, provider switch, commit or push.

Detailed evidence: `docs/2026-12-01_dkv-cache-snapshot-history-retrieval.md`.


## 2026-12-01 latest override — residual implementation

Completed in source:
1. Active LlamaServerRunner schema-v3 compressed/content-addressed snapshots, exact dedup, unique/canonical UUIDs, parent lineage, logical-context fingerprint, exact state_find, verified restore materialization, and reference-aware blob deletion. Legacy schema-v1/v2 restore retained.
2. dKV default-on for inference only in NCMHierarchicalDiffusion; training mode auto-disables. Trained-model quality is not certified.
3. TCDA selector + CE confidence extrapolator + TSPD observe-only candidate detector and NCM trajectory logging. No active schedule/commit control until calibration.
4. Published NCM per-level Phi residual refinement now matches the main paper quantizer path; generator cumulative conditioning uses the same Phi. Variable level schedule helper supports geometric refinement. Training defaults now include same-level uniform conditioning-code replacement with clean targets and alpha=0 per-code ELBO-preserving loss weighting (DC-M default; upstream alpha default unspecified); exact corruption endpoints remain provisional.
5. Acquisition imports automatically attach track-specific H-Net/NCM/SFT/semantic recipes. H-Net/NCM examples are kept out of TinyCharGRU SFT.
6. Frozen HTTP URL preflight hardened; network transport remains disabled.
7. Canonical-to-Vulkan resync avoids unchanged state_dict cloning using tensor version signatures; file SHA-256 remains verified on every call.

Research decisions:
- H-Net dynamic boundaries and NCM multiscale residual-VQ levels remain separate. M0 byte bridge is tested; M1 boundary-aware conditioning waits for trained standalone baselines.
- RQ-MoE is not a drop-in replacement. Its nested residual code structure changes NCM's code/generator/checkpoint contract; repository README research-only language conflicts with its MIT LICENSE file. No import until clarified and equal-code-budget ablation is justified.
- Burn replacement remains staged. The observed no-change resync cost was full state_dict cloning, which is now optimized directly; Burn still needs persistent GRU weight/state ownership and remote build evidence.

Remaining gates:
- Live host chat/session context-fingerprint integration; standalone real Qwen 0.8B llama-server schema-v3 save/find/erase/restore/delete passed (40.91 MB raw → 38.49 MB zlib, 5.91% reduction).
- No binary delta or approximate future-cache merge until slot/position/attention/RoPE compatibility is proven.
- dKV trained-model quality/long-context evaluation; TCDA calibration; trained TSPD; H-Net/NCM trainer consumers and approved corpus/evaluator.
- H-Net/NCM M1 composition and joint training.
- Burn CPU operation port, persistent GRU state, remote compile and real-device transfer/sync tests.
- Full repository suite was not run. Focused GGUF runtime/benchmark smoke tests were run for both named autoregressive models; they do not validate diffusion dKV.

Focused verification: 241 tests passed, 1 skipped; Ruff, py_compile and git diff --check passed. Full repository suite and trained-model quality evaluation remain unrun.

Detailed record: docs/2026-12-01_residual-implementation-update.md.


## 2026-12-02 override — H-Net/NCM/Mamba-3 and PyTorch/StarPU route

Supersedes the Burn-first execution items and shared-GRU target path above. Historical entries remain for provenance; they are not active work.

1. H-Net: upstream dynamic chunking with Mamba-3 SISO as the first causal SSM candidate; local Python recurrence is correctness-only. Keep Transformer main-network baseline.
2. NCM: retain published residual-VQ codec and block-diagonal level-wise parallel Transformer. Do not substitute causal Mamba-3 SISO for the parallel generator.
3. Composition: M0 byte bridge is regression-only; M1 must implement a separately fingerprinted continuous-latent bridge between H-Net bottleneck and NCM codec, then H-Net decoder. No forced boundary/code-level alignment.
4. dKV: optimize only the custom NCM-Diffusion denoiser path. Implement paper-aligned concat_reorder and reduce allocations/host-device synchronization; trained-model quality and sequence-length break-even remain mandatory gates.
5. Runtime: PyTorch tensor/autograd core + NumPy CPU preprocessing/metadata + StarPU codelets/DARTS coarse data-aware scheduling. Existing DartsTaskScheduler remains planning-only until actual StarPU runtime is validated.
6. Resource evidence: reuse existing ResourceGovernor, ResourceAwareExecutionController and WorkloadPerformanceLedger. Add queue-wait/scheduler-overhead telemetry at the StarPU boundary.
7. Burn is removed from planned implementation; preserve existing code as historical reference only. GRU/TinyCharGRU/HNetLite are not part of the new active path.

Focused smoke evidence on 2026-12-02: 146 tests passed across Mamba-3 reference, H-Net/NCM/H-Net, NCM-Diffusion, provider, StarPU/DARTS planner, resource/workload and NumPy suites. No trained-model evaluation, official Mamba-3 fused kernel, or actual StarPU runtime was run. HyAI lanes were offline; device resource pressure was elevated. Full record: docs/2026-12-02_hnet-ncm-mamba3-pytorch-starpu-amendment.md.

## 2026-12-02 completion sweep

- Safe local verification for the current H-Net/NCM/Mamba-3/PyTorch-StarPU path is closed for this environment: 179 focused tests passed; selected Ruff, py_compile and worktree diff checks passed.
- No source/runtime/checkpoint/dataset/dependency/provider changes were made in this sweep. dKV concat_reorder is deliberately not patched with a KV-only concatenation: correct integration needs token + positional reordering and inverse output mapping. See docs/2026-12-02_hnet-ncm-mamba3-pytorch-starpu-amendment.md §8.
- Remaining work is gated, not silently marked complete: trained-model dKV quality/break-even; H-Net/NCM M1 after approved trained baselines and continuous-latent codec; official fused Mamba-3 and real StarPU execution on supported Linux/CUDA; full repository suite. No commit/push.


## 2026-12-08 diffusion/backbone and decoding research candidates

This is a research candidate track, not a change to the project-wide phase order or immediate engineering queue.

### Added to plan, not yet implemented

- DiffuMamba-H: evaluate as an alternative masked-diffusion backbone. Preserve NCM's semantic hierarchy and H-Net boundaries until matched trained-model comparisons justify a replacement.
- Generate-then-Edit (GTE): add an edit-capable training experiment so visible tokens can be corrected after parallel generation. This is not implemented by simply adding another forward pass.
- DC-Leap: evaluate as a training-free draft-guided contiguous decoding/sampling route. Verify ordered dependency constraints against NCM's level-causal generation before integration.
- R-KV: evaluate only on a separate autoregressive reasoning route where KV-cache control is available. It is not a replacement for dKV and is not assumed compatible with masked diffusion or Mamba SSM state.

### dKV audit correction — current behavior

- The custom NCM dKV adaptation already existed and remains default-on for inference in .eval() only, per user direction.
- Earlier same-level delayed K/V reuse was incompatible with NCM's timestep embedding, which changes for every token in the active level at each denoising step. Current code reuses only immutable coarser/prompt context K/V and recomputes all active-level K/V each step.
- concat_reorder is deferred: the corrected NCM path recomputes the full active level, so it has no sparse cached/recomputed active-token partition to reorder. The upstream positional permutation mechanism must not be copied without forward/inverse position mapping.
- Focused NCM + diffusion-provider tests: 23 passed after the correction. Corrected-path CPU smoke: 5 alternating runs per path, standard median 113.10 ms vs context-only dKV 100.70 ms; output texts matched on a random untrained NCM. Trained-model quality, longer-context speed and GPU/NPU behavior remain open.

Detailed decision and compatibility boundaries: docs/2026-12-08_diffusion-backbone-decoding-cache-roadmap.md.
