# DC-M01 Active Path / Experimental Boundary

Updated: 2026-12-10 (JST)

## Document roles and authority

- **Project-wide order and completion gates:** docs/2026-11-13_master-implementation-plan.md (current hierarchy decision amended 2026-12-09). This is the only source of truth for overall phase order.
- **System-wide architecture amendment:** `docs/2026-11-21_dynamic-memory-system-architecture-amendment.md` (Dynamic Memory / Spatial World / cost-aware learned placement / static world / teacher roles).
- **Upper inference architecture:** UICL above independent H-Net structural segmentation, HMDLM priority-guided masked diffusion and other verified methods; BLT-D remains a separate baseline.
- **Cross-cutting execution/reasoning integration:** `docs/2026-11-29_integrated-runtime-reasoning-architecture.md` (Burn/StarPU, Effective Neuron, LRT/DiffuPlan/CID/AP-MDM, evidence and delegated work ownership).
- **Research source index:** `docs/2026-11-28_research-sources-index.md` (paper/source identity, status labels, compatibility and evidence limits).
- **Training order:** `docs/2026-11-28_unified-inference-learning-sequence.md` (method-specific learning prerequisites and promotion gates).
- **Operational entrypoints and current/experimental boundary:** this document.
- **Immediate technical work order:** `docs/EXECUTION_QUEUE.md`.
- **Detailed compute implementation and verification:** `docs/2026-11-16_native-compute-implementation-status.md`.
- **Native compute / multiscale design contract:** `docs/2026-11-16_native-compute-and-multiscale-architecture.md`.
- **Training, research and phase acceptance details:** `docs/2026-11-15_p1-p6-training-research-and-p0-plan.md` and the phase-specific documents linked from the master plan.
- **Pre-cleanup chronology:** `docs/history/ACTIVE_PATH.before_cleanup_2026-11-17.md`. It is retained as historical evidence, not an operational instruction source.

When this file conflicts with the master schedule, the master schedule controls phase priority. Historical documents record what was believed or implemented at that time; their old statuses are not automatically current.

> **Current hierarchy decision (2026-12-10): HMDLM is the sole hierarchical masked-diffusion architecture; NCM and HDLM are retired from active code, training recipes, CI and execution plans.** NCM-specific semantic triplet generation is removed. Generic semantic span sidecars and answer-visibility calibration remain independent utilities.
>
> NCM/HDLM codec, generator, dataset, dKV and H-Net-composition instructions in dated sections below are historical only and must not be executed. H-Net remains an independent structural-segmentation mechanism. Current HMDLM implementation status and remaining gates are recorded in docs/2026-12-09_hmdlm-integration.md.


## Identity and architecture boundary

- **DC-M** is the formal AI/system name; **DC-M01** is the repository/project identifier. **Scales of Memory** (SoF-V0.1) remains a model-family label for the H-Net/HMDLM research line; it does not imply an implemented H-Net/HMDLM composition or rename the repository/CLI.
- **TinyCharGRU** is the current native development model and checkpoint lineage, not the final DC-M identity.
- The current Native development/checkpoint baseline is TinyCharGRU with a shared GRU path; retain it for compatibility and measured comparison. It is not a permanent DC-M-wide architecture constraint. The system target is a canonical Dynamic Memory World and shared Spatial World across text/code, 2D UI, 2.5D, 3D and photographs. Select model topology using quality, cost, modality-generalization and integration evidence; treat TinyCharGRU, Multi-timescale GRU and MoE as candidates rather than fixed identity; the separate HNetLite GRU candidate is retired.
- Qwen/llama.cpp is the currently configured external provider/comparison route during migration; whether it is actively serving requests is a separate runtime fact. The target is to retire it from resident production inference and automatic fallback after native/UICL acceptance; retain it only as an isolated test/reference/teacher route if useful and permitted. It does not represent a conversion of Qwen opaque recurrent/KV state or weights into DC-M native model.
- `TaskTree` owns workflow lifecycle. `MemoryWorkbench` owns typed memory, evidence and proposals; it is not a parallel task-state system.
- GRU hidden state, Effective Neuron state, Workbench memory and TaskTree workflow state are distinct domains. Effective Neuron remains a CPU reference/state-graph runtime until the typed bridge and full restore contract are demonstrated.
- CPU is the correctness reference. GPU/NPU/Vulkan become preferred only after real dispatch, parity and transfer/synchronization-inclusive end-to-end benefit are measured. llvmpipe/lavapipe is software execution, not hardware acceleration.
- Model proposals never grant themselves execution, approval, PASS or memory-mutation authority. Host validation, explicit approval, trace evidence and OS-enforced isolation remain separate controls. Android/PRoot is not treated as a secure sandbox.

## Current HMDLM execution contract (2026-12-09)

- src/ai/native/hmdlm.py implements the HMDLM two-stage masked-diffusion reference: one shared bidirectional RoPE AttentionStack, a hierarchy prediction head, and a token prediction head. Forward corruption uses one shared absorbing mask for token and hierarchy state.
- Reverse sampling predicts the hierarchy distribution first, samples per-level reveals using lambda_k(t) * g_k(t), then recomputes the shared backbone with the updated hierarchy state before predicting tokens. The training objective implements token NLL, hierarchy NLL and reveal-rate consistency weighting.
- src/ai/native/hmdlm_data.py accepts explicit per-position hierarchy labels or the deterministic in-sentence-frequency labeler. Prompt and completion segments are labeled independently so prompt conditioning can reproduce the prefix labeler at inference.
- scripts/train_hmdlm.py requires explicit train/valid/test JSONL files, a SHA-256 approval manifest and source-family-disjoint splits. It writes an unpromoted HMDLM candidate checkpoint only; no source acquisition or automatic promotion is enabled.
- native-masked-diffusion loads HMDLM checkpoints and retains BLT-D only as a separate baseline. HMDLM uses full bidirectional recomputation; causal K/V reuse and the deleted NCM dKV path are not valid defaults.
- src/ai/native/tokenizer_contract.py now owns generic tokenizer/checkpoint fingerprints. The NCM-specific semantic token-stream format has been removed.
- H-Net dynamic chunk boundaries remain a separate structural axis. HMDLM hierarchy labels are per-position reveal priorities, not H-Net tree depth, semantic-cluster IDs or GraphPlan dependency edges. No H-Net/HMDLM composition is implemented yet.
- The current model is a small DC-M reference implementation, not a paper-scale reproduction. No project-data training, benchmark promotion, LiteRT export or active provider switch has occurred.

## Primary entrypoints

| Purpose | Canonical route |
|---|---|
| User-facing CLI | `npx DC-M <command>` via `cli/dc-m.js`; discover with `npx DC-M capabilities list` |
| Resident service | `npx DC-M core start` → `python -m src.agent_runtime --service` → `ProviderRegistry.resolve()` → `ProviderSupervisor` → provider session |
| Lower-level development / compatibility | `python -m src.runtime_cli <command>` |
| Native model training | `npx DC-M ai native train [--epochs=N] [--config=FILE]` → persistent learning job → detached worker → isolated candidate → evaluation → explicit promotion |
| Legacy direct training | `--direct` only when intentionally opting into the synchronous legacy trainer |

The resident provider configured in `configs/runtime.json` is currently `qwen35-memory`; `tinychargru` remains registered as the native provider/fallback. The configured Qwen profile's IQ4_NL GGUF and F16 mmproj files were both present at their configured paths during the 2026-11-17 filesystem check. This confirms configuration artifacts exist, not that the provider process is currently running or that a new live request has succeeded.

Third-party local provider packages discovered under `providers.d/` require package-hash trust before import. Training, reflection and benchmark jobs are separate from resident-service startup.

## Canonical ownership map

- `src/ai/native/`: TinyCharGRU, native model-specific SFT, tokenizer/model checkpoint logic and native inference.
- `src/ai/external/`: external GGUF / llama.cpp and other model adapters.
- `src/foundations/memory/`: shared memory, typed reasoning, Workbench and memory tools.
- `src/foundations/compute/`: shared trusted CPU reference and optional backend executors / placement contracts.
- `src/foundations/learning/`: shared learning context, feedback and reward/cost services.
- `src/foundations/execution/`: host-owned bounded action gateway and execution policy.
- Existing `src.*` compatibility facade paths remain until their callers and external contracts are retired. Do not move or delete modules based only on static import counts.

## Current operational state (2026-11-21)

### Resident inference and memory

- The configured resident provider is `qwen35-memory`; `tinychargru` is the registered native fallback. Provider configuration must not be mistaken for a live process-health check.
- The external Qwen runner owns its opaque recurrent/KV state. DC-M owns host policy, bounded memory/workbench services and persistence where enabled.
- Native inference retains its CPU reference route. Vulkan is an optional route; current Termux Vulkan discovery has resolved to llvmpipe software in prior checks.

### Compute work added on 2026-11-16

- Memory Compute uses caller-owned typed buffers and the existing Rust vector ABI when available. On-device p50 microbenchmarks measured 2.00×–4.25× versus the Python reference for 256–32,768 elements, with exact output parity in the measured cases.
- Effective Neuron CSR and byte-BPE Rust exports are implemented in source, but the installed shared library has not yet been rebuilt with those new exports. Python/NumPy reference fallbacks remain available.
- Vulkan GRU has a resident worker protocol with hash-based restart and one-shot fallback. C++ syntax-only validation, GLSL compilation/SPIR-V validation and fake-worker tests passed; native linking and physical-GPU execution remain unverified.
- The Rust GRU step is opt-in and remains unmeasured. The real TinyCharGRU NumPy export passed 10/10 checkpoint parity cases; in-process CPU p50 was about 2.29× faster than Torch for an 8-token sample, but supervised worker IPC overhead remains unmeasured.
- Context MMR caches pairwise similarities. Synthetic and real SQLite indexed-term paired benchmarks now pass exact selection/tie parity; the real index has 33 records/312 terms but no query logs, so historical-query validation remains open.
- Attention CPU microbenchmarks show 1.26×–4.30× p50 overhead vs GRU-only at 32–768 tokens. The memory estimator now accounts for the actual dense/blockwise dispatch workspace; no model setting was promoted.
- Exact test/build state and residual work are maintained in `docs/2026-11-16_native-compute-implementation-status.md`.

### Isolated architecture candidates

- Multi-timescale Predictive GRU is a new isolated shared-GRUCell candidate. It has not been trained, connected to the provider, or promoted.
- No active Stage-A checkpoint or resident provider selection was changed by the 2026-11-16 compute/candidate work.

## Static World bootstrap (2026-11-21)

- Extended eight-schema bootstrap is explicitly selected by `DCM01MemoryRuntime` (`static_schema_profile="dcm"`). Generic `MemoryReasoningCore` retains the legacy three-schema baseline by default so unrelated runtimes such as Smol do not inherit DC-M-specific world schemas.

- DC-M's `static_schema_profile="dcm"` seeds the existing MemoryWorkbench STATIC desk with epistemic / interpretation / workspace policy plus type-relation, spatial, cost-compute, source-catalog and logical-Virtual-Linux schemas.
- The model-facing projection is read-only. Source/license/output-rights metadata is represented as schema; no autonomous web acquisition or dataset promotion is enabled by this change.
- TaskTree remains the workflow lifecycle owner. Model context receives a compact root/revision/count/status summary, not raw TaskTree nodes or execution authority.
- `src/foundations/compute/calculator.py` now owns the bounded arithmetic evaluator; `src.self_reflection.safe_calculate` remains a compatibility export and Qwen runtime imports the foundation directly.
- `src/foundations/execution/logical_virtual_linux.py` provides an in-memory filesystem, simulated process lifecycle, explicit device inventory and bounded resource budget. It has no host filesystem, subprocess or network path.
- Qwen `DCM01MemoryRuntime` exposes bounded `logical_linux.*` tools for simulated filesystem/process operations. Tool output explicitly marks `logical_simulation`; device registration remains Host-owned, and no host command or process execution is exposed.
- This simulator is intentionally separate from `VirtualLinuxCommandExecutor`, which mediates real workspace commands and is not an OS security boundary. The logical state is process-local and not yet persisted or adapted into the Native provider.
- Cost vectors are captured around Qwen turns: end-to-end latency, DC-M runtime CPU time, model-server process CPU-time delta/RSS, system memory and load average. GPU/NPU per-request time/memory, energy, thermal, transfer, storage IO and queue wait remain explicitly UNAVAILABLE.
- `TaskTree.record_resource_observation` stores bounded vectors on the completed turn; the next turn receives a compact prior-cost projection. Shared model-server CPU time may include duplex/parallel work and is not exclusive per-request attribution.
- Qwen MemoryReasoningCore and Workbench compute now share a Host-selected CPU/Rust CPU executor. The profile defaults to CPU reference; RUST is opt-in because the current-device microcheck showed FFI overhead for the small vectors typical of this path.
- A4 Spatial bridge now has a tested SceneGraph v1/v2 → versioned Spatial World adapter carrying frame/transform/unit, relation, explicit-axis depth, layer order, provenance and epistemic/uncertainty status. It is not yet wired through every observation adapter and does not establish P2 cross-modal learning competence.

## Experimental / optional boundary

The following areas may have CLI, test, lazy-import or candidate entrypoints, but are not required dependencies of resident inference unless explicitly configured:

- Alternative reasoning, curiosity, forecasting, specialist routing and media observation.
- Dashboard, benchmark, evaluation-only and diagnostic modules.
- QAT/RL/reward experiments, demo-learning dataset candidates, code-intent and semantic-learning candidates.
- Latent MoE, Multi-timescale Predictive GRU, dynamic topology learning and experimental backends.
- `rust_core.py`, `vulkan_gru_backend.py`, Vulkan batch backends and optional memory-compute agents are backend/compute components; their existence does not mean every corresponding kernel is built, available or selected.
- Historical Qwen state-layout/reference modules do not give DC-M access to llama.cpp's internal state transitions.

Never delete an experimental or low-static-import module without checking CLI entrypoints, subprocess launch paths, dynamic registries/config, tests, compatibility facades and external callers. Large-file/hub splitting remains a separate impact-reviewed task, not routine cleanup.

## Historical material

The previous 412-line append-heavy Active Path was copied without alteration to `docs/history/ACTIVE_PATH.before_cleanup_2026-11-17.md`. Dated implementation notes remain available there and in their specialized status/research documents. Do not use the chronology copy to decide current task order.


## 2026-11-21 compute / NCM follow-up

- `src/foundations/compute/memory_residency.py` now provides a typed-vector dual-authority contract: CPU-backed authority with an optional hardware-VRAM mirror, or explicit per-record VRAM authority with generation checks and readback before release. CPU remains the fallback/correctness reference, not a preselected global physical owner. Only probed IntegratedGpu / DiscreteGpu devices are accepted; software Vulkan/llvmpipe is rejected. This is not yet connected to Workbench Dynamic Desk or an active provider. Final CPU-RAM vs VRAM placement requires paired real-hardware end-to-end measurements.
- `RustWgpuExecutor` resident buffer reuse is consumed through `ResidentMemoryStore` only for full-buffer overwrite. This reduces native allocation churn; no compute speedup is claimed without device measurements.
- `src/ai/native/ncm_token_format.py` defines a versioned DC-M-specific semantic token stream, not upstream HazyResearch NCM. SFT checkpoint writes include tokenizer manifests; training resume, Native provider load and NumPy verification validate the manifest or legacy vocabulary hash when present. Hierarchical semantic model objectives and dataset/training integration remain experimental/not complete.
- `.github/workflows/native-core-ci.yml` locally defines Rust build/FFI, Linux Vulkan build/protocol and Spatial/NCM/residency contract jobs. The workflow has not been run because these local changes have not been pushed to a remote ref.
- Previous 96-test follow-up remains historical. The dual-authority update adds 9 focused residency tests; 36 residency/ledger/store/cache tests and 71 additional compute regressions passed (4 real-Vulkan tests skipped because only llvmpipe was available). Hardware GPU, Rust release build, Vulkan link/device run and full suite remain unverified.


## 2026-11-21 addendum — Torch-free provider

- `tinychargru-numpy` is an opt-in built-in inference-only provider. `NumpyWorkerClient` supervises a persistent JSONL child worker and `ProviderSupervisor` owns its lifecycle. Parent and child import without Torch; only chat/status are exposed. The existing `tinychargru` provider is unchanged.
- End-to-end supervisor tests pass with a generated export. Real project checkpoint/export parity now passes 10/10 in-process; supervised worker IPC p50/p95 remains unmeasured.
- The focused test total was **75 passed** at this historical checkpoint; later 2026-11-21 validation supersedes it.


## 2026-11-21 final verification addendum

- Focused test total: **96 passed** = 75 Spatial/NCM/residency/cache/worker/inference/provider tests + 21 provider-registry/supervisor/action-protocol tests. These were run as two successful focused groups; the complete repository test suite was not run.
- Python syntax: **13 changed Python source/test files passed** using Python's compile() check.
- GitHub Actions workflow: PyYAML BaseLoader parse passed; the four jobs and manual dispatch were confirmed. Foundation job includes MMR/retrieval, Torch-free worker, provider registry/supervisor, cache and residency contracts; a separate CPU PyTorch job covers attention and memory-estimate contracts.
- `git diff --check`: passed after the workflow update.
- At this earlier 96-test snapshot Ruff was unavailable; later 2026-11-21 checks passed Ruff 0.17.5 on 16 selected changed Python files.
- Historical device snapshot at that earlier run: about 3.16 GB MemAvailable and 68 MiB SwapFree. It is not a current measurement. No training was started.
- GitHub Actions has still not run because the local patch has not been pushed. No commit/push or unrelated working-tree mutation was made.


## 2026-11-21 addendum — CPU / VRAM dual-authority contract

- `MemoryResidencyRuntime.put_vector` now accepts an explicit per-record `physical_owner` choice (`CPU` or `GPU`). This is a selectable test path, not a globally selected default.
- GPU-authoritative records reject stale CPU snapshot reads. A completed GPU write must be recorded through `mark_gpu_write`; `sync_to_cpu` reads back and updates the logical snapshot only for the current generation.
- `release_gpu` and `close` read back GPU-authoritative data before releasing the allocation. A readback failure retains GPU authority and the allocation.
- Focused verification: 36 residency/ledger/store/cache tests passed; 71 additional compute regressions passed with 4 hardware-Vulkan tests skipped because the device selected llvmpipe. Ruff and compile checks passed for the changed Python files.
- This does not prove real GPU dispatch or select CPU RAM vs VRAM. Paired hardware measurements remain pending, and the runtime is not connected to Workbench Dynamic Desk or the active provider.


## 2026-11-21 resumed continuation — current state

- CPU/VRAM authority remains undecided. The paired benchmark source is ready, but the current adapter is CPU llvmpipe; no hardware result or winner exists. Queue-idle confirmation, checkpoint rollback and suspect-buffer quarantine are implemented in source, with native FFI build still pending.
- MMR synthetic and real indexed-term comparisons pass exact selection/tie parity. The SQLite index contributes 33 records/312 terms, but contains no historical query logs or source text.
- Attention CPU benchmark shows 1.26×–4.30× p50 overhead vs GRU-only over 32–768 tokens. Memory estimation now follows dense/blockwise runtime dispatch; no setting/model was promoted.
- Real NumPy checkpoint/export parity passed 10/10; in-process 8-token CPU p50 was 1.98 ms vs Torch 4.55 ms. The opt-in worker's real-checkpoint child-process/IPC performance remains pending; active provider stays `qwen35-memory`.
- ExecuTorch remains a research candidate only; no installation or provider integration.
- Latest combined focused regression: 177 passed, 6 hardware Vulkan skips. Full repository suite not run. Actions workflow has four jobs and 50 push/PR path filters; YAML validation passed, Actions not run.
- No native compile, APK package, training, provider switch, model promotion, commit or push. Existing queued native task remains paused; do not duplicate it.


## 2026-11-27 typed memory and research-feature audit

- Added model-independent five-axis typed state to MemoryWorkbench, with conservative UNKNOWN handling, lazy migration of legacy static snapshots, evidence-backed host transitions and explicit receipt-event scope for USER_INPUT. `list_placements`, model-context selection and promotion eligibility now use typed axes; static schemas must be current and supported, model proposals must remain unverified/proposed, and receipt-only inputs or unexecuted plans cannot be promoted. Accepted proposals become APPROVED, never EXECUTED. Full axes remain host-side for now; model context receives only the compact receipt-scope clarification to preserve the 8 KiB context ceiling. Claim-level retrieval/ranking and contradiction-aware reasoning remain future work.
- HNetLite was a single-stage GRU-based H-Net-inspired experiment, not the published H-Net path. It is retired and its code/trainer/configs/tests are removed; any retained checkpoint is historical only. Generic byte-token training-data utilities were separated so the independent Multi-timescale experiment remains functional.
- External Qwen IterativeRefinementPlanner is a real sequential one/three/four-pass draft-refinement route, not the published residual-VQ Next-Concept Modeling algorithm. Native `generate_refined` is a generic difficulty-gated iterative-refinement method. `ncm_token_format.py` is a DC-M serialization contract, not a learned tokenizer/generator.
- Detailed source/artifact distinctions and paper references: `docs/2026-11-27_cold-start-memory-and-paper-feature-audit.md`.
- Validation: 77 typed-memory/Workbench/ReasoningCore tests passed; 45 HNet/NCM/Duplex/semantic tests passed; Qwen memory-runtime tests had 68 passes and one environment error because the expected IQ4_NL GGUF is absent. Ruff and targeted Python syntax checks passed. Full repository suite was not run; no training, promotion, provider switch, commit or push occurred.


## 2026-11-28 diffusion-model path — implementation snapshot

- Implemented the ordered BLT-D → DC-M NCM → H-Net path. The detailed architecture, research fidelity, deviations, tests and remaining acceptance gates are in docs/2026-11-28_blt-ncm-hnet-diffusion-integration.md.
- BLT entropy patching remains the baseline; H-Net replaces it in a separate variant rather than being stacked as a duplicate segmenter. DC-M NCM remains the repository-defined six-level semantic stream, not the unrelated upstream residual-VQ codec, and shares BLT's global Transformer.
- The training entrypoints require approved train/valid/test data, source-family separation and exact manifest hashes. Candidate checkpoints are not auto-promoted. No real training, provider switch or active checkpoint change has occurred.
- Focused unit tests exercise the new model chain. Full repository test suite and corpus-level evaluation are tracked separately; do not infer learned capability from source/unit tests.


## 2026-11-28 diffusion continuation

- NCM now receives actual causal BLT prompt-memory tensors during semantic diffusion training and inference; prompt SHA-256 remains an identity/provenance guard, not a substitute for content conditioning.
- Registered `blt-diffusion` as a separate experimental native provider. Its checkpoint loader accepts BLT-D and NCM-conditioned BLT-D candidates (including optional H-Net), validates training-data provenance, and exposes chat/status through ProviderSupervisor. It does not alter the configured Qwen/TinyCharGRU routes or promote candidates.
- H-Net config is retained across resume unless explicitly overridden. Synthetic provider and training-chain tests cover the changes.
- Real corpus approval/training, held-out evaluation and hardware profiling remain uncompleted.


## 2026-11-28 NCM semantic dataset pipeline

- Added `scripts/build_ncm_diffusion_dataset.py` and `src/ai/native/ncm_diffusion_data.py`: curated annotations become prompt-bound prediction, observation and revision NCM diffusion examples without changing token-stream v1.
- Answer-visible examples use a verified separate worked example; the current task answer stays in evaluator-only sidecars. Adaptive visibility uses host-evaluated evidence per task family/unit scale, with fixed/hidden-only/visible-only ablations.
- Both current-source and demonstration-source families are checked across splits. The generated manifest is candidate/pending and requires human source/license/annotation approval. No real corpus or training run exists yet.
- NCM trainer now rejects completion truncation that would desynchronize semantic targets from byte targets.

## 2026-11-29 learning-source catalog and capability curriculum

- `configs/acquisition_sources.json` now registers 11 planned source URLs for H-Net Japanese raw text, Japanese NLU/reading comprehension, general SFT, NCM Japanese/math reasoning, correction tasks and evaluation-only numerical benchmarks.
- Provider-neutral distillation policy is documented: dataset rights, upstream rights, teacher/output rights, model-card disclosure obligations and internal provenance are separate checks. Authorized generic distillation data may be considered even when public teacher-model disclosure is not required.
- Current DC-M local rule still excludes OpenAI GPT-family generated content from learning records; this is not a blanket prohibition on other providers. Provider-specific restrictions apply only to their covered purpose/data path; unrelated work continues.
- Acquisition catalog entries are planned-only / fetch-disabled. External HTTP remains hard-frozen and no dataset has been downloaded, ingested, approved or trained in this update.
- `src/ai/native/acquisition.py` now rejects local payload ingestion for planned-only/fetch-disabled catalog entries until explicit host enablement; a regression test covers this guard.
- The capability curriculum now explicitly covers necessary generation, unnecessary removal, gap filling, correction, speaker-intent understanding, literal/context understanding, efficiency/organization, self-awareness/inference and independently verified self-improvement/correction.

## 2026-11-28 Unified Inference architecture status

- BLT-D → NCM conditioning → H-Net is an implemented experimental method path, not the final system architecture. UICL (provisional name) is the planned upper controller for task decomposition, method composition, resolution/budget selection, evidence/verification and stop/revise decisions.
- UICL is a design target, not an implemented or trained controller. src/ai/native/inference_runtime.py is the Torch-free NumPy GRU worker runtime; it is not UICL. src/ai/duplex_inference.py contains a separate prompt-based NCM/duplex route; it is not the six-level NCM diffusion architecture.
- Qwen remains the currently configured resident provider until migration gates pass. Its target role is test/reference/teacher only after native production replacement; no provider switch or Qwen retirement is performed by this plan edit.


## 2026-11-29 research training-plan correction

- Published HazyResearch NCM is now the training target: residual VQ-VAE multiscale codec → reconstruction/codebook validation → freeze + fingerprint → level-wise Next-Concept Transformer with parallel within-level prediction. The DC-M six-level semantic stream / triplet builder remains a separate legacy semantic-conditioning adaptation, not paper NCM.
- Published ICLR 2026 H-Net is treated as an independent paper-faithful training branch: raw-byte causal hierarchy, similarity-based boundary routing, EMA smoothing, straight-through upsampling and ratio + autoregressive losses. FineWeb-Edu is the paper main corpus; FineWeb2 Edu Japanese is an adaptation corpus only.
- The previous plan that converted generic QA into six-level semantic annotations for NCM training is superseded. No dataset download, rights approval, model training, checkpoint promotion or provider switch occurred.


## 2026-11-30 method-track and runtime amendment

- Active paper-method research is separated into **H-Net-only (T8)**, **published residual-VQ NCM-only (T2)** and **H-Net+published-NCM composition (T10)**. T2 and T8 are independent; T10 waits for both. The existing H-Net→NCM→H-Net byte-token bridge is inference-only and is not a trained composition.
- H-Net chunk boundaries and published NCM residual-code levels are different mechanisms but their sequence-compression effects overlap. Keep metadata and checkpoints separate; do not assume the NCM-only codec accepts H-Net activations.
- BLT-D is deferred/excluded from the active path, not deleted. Its entropy patching overlaps H-Net chunking; its blockwise diffusion objective may offer distinct parallel-generation benefit, but no matched DC-M gain is established. Reopen only with a controlled quality/latency ablation.
- Native shared-GRU NCM and the legacy six-level semantic stream are not substitutes for the published NCM paper track.
- Qwen3.5-0.8B IQ4_NL CPU profile now selects 4 threads and MTP off based on a short local ablation. Two 64-token decode trials: 33.13 token/s without MTP vs 23.30 with MTP. No live server was running at configuration change; next provider launch uses the updated profile.
- Focused validation after re-entry: 170 runtime/model/tool tests and 113 memory/residency/placement tests passed. Ruff, py_compile and git diff --check passed. Full repository suite, training and physical GPU/NPU execution were not performed.
- Memory placement already has separate logical HOT/WARM/COLD lifetime tiers, COLD disk persistence, CPU/GPU residency ownership, PlacementLedger and DARTS RAM/VRAM transfer-aware routes. No unified SSD/RAM/VRAM/NPU automatic placement policy or NPU-residency implementation is claimed.
- T0 audit: 11 acquisition candidates remain planned/review_required (6/5), network acquisition is disabled, and there is no approved H-Net/NCM corpus/evaluator manifest. The only approval file is the Stage-A code-target freeze; Stage-A code-only/demo corpora do not satisfy the general raw-byte/text gate.
- The GitHub main and work branch schedule files inspected during this task do not match this local worktree schedule. Local updates are retained; no remote update, commit or push was made.


## 2026-11-30 delivery and capability-freeze boundary

- The selected external Qwen route remains separate from the Native replacement path. Qwen's internal llama.cpp KV/GDN state remains opaque unless a supported API is verified.
- Rust/Burn is the intended Native production inference/runtime path. Existing Burn Rust code currently covers only a bounded matrix-multiplication bridge; the Python adapter and NumPy/Torch references are transitional/test paths, not proof of complete Burn model execution.
- Existing DARTS code is a planner with sequential task-graph execution. It is not upstream StarPU and does not yet prove physical transfer, prefetch/eviction or parallel execution.
- Existing LatentExpertPool is model-semantic MoE state in the current model implementation. It is not yet a Rust/Burn production router or an expert-residency manager.
- Strata is architecture/reference-only for out-of-core VRAM/RAM/NVMe expert residency. No Strata runtime/code port or physical SSD/RAM/VRAM expert stream is active.
- Media intake: bounded image/GIF/video metadata and image/video keyframe preparation exist. The general provider route is partial; PDF parsing/OCR and generation providers are not yet implemented.
- SceneGraph v2 and SceneGraphSpatialBridge are the canonical starting points for layered 2D, 2.5D, 3D and animation structure. DiffuPlan remains a deterministic selective-revision controller, not a generative diffusion provider. A separate plan-only media.plan tool is now connected to the Qwen tool loop and reuses DiffuPlanController to validate stage graphs for 2D/2.5D/3D/animation/video; it never dispatches generation.
- New media PDF/video/animation and external teacher/evaluation capabilities are registered as default-frozen Host capabilities. Registry entries alone do not implement a provider; each adapter must call FeatureFreezeController immediately before side effects. media.plan is a proposal-only exception: it does not perform side effects and always returns dispatchable=false.
- Current delivery order: A P0 action boundary → B P0.5 Peer-Slot → D Burn/resource/placement/media/teacher routes → C Native persistent state/full restore last. Model activation follows independent learning/evaluation gates, not engineering completion alone.
- Detailed design and measured token/s caveats: docs/2026-11-30_burn-strata-media-teacher-delivery-plan.md.


### MoE / Burn / DARTS composition checkpoint — 2026-11-30

- Existing ComputePlacementPlanner.plan_task_graph() already composes WorkloadAwareScheduler Host qualification with DARTS task/data placement. execute_task_graph() routes supported matrix DAGs into BurnDartsExecutor.
- New src/foundations/compute/moe_placement.py translates an explicit per-token MoE router trace into one task per active expert and reuses that existing Host/DARTS planner. It rejects changes to top-k, duplicate IDs, out-of-range IDs, non-normalized weights, missing expert manifests and stale/incorrect shard byte sizes.
- The adapter is planning only. Current BurnDartsExecutor supports matrix multiplication only; the MoE MLP/GELU kernels, input gather/scatter, weighted expert reduction and full Native router bridge are not implemented. dispatchable=false; no expert kernel ran.
- Strata-style NVMe is not yet a DARTS memory node. An NVMe-origin expert must be prefetched to a current RAM handle before planning; physical SSD→RAM→VRAM streaming remains unimplemented.

## Prior cache / history / diffusion checkpoint — superseded by residual implementation below (2026-12-01)

- `NCMHierarchicalDiffusion` has an optional dKV-Cache-Decode-style path with periodic full refresh. It is default OFF; small untrained-model smoke showed a speed signal but token outputs differ, so quality is not accepted. H-Net and published residual-VQ NCM do not use this path.
- Active snapshot path is `LlamaServerRunner.save_state` / `restore_state`, currently raw schema-v2 state files. `Qwen35HybridStateAdapter` has no active source call sites; compression, UUID deduplication and context selection remain unimplemented.
- The active Qwen external runtime existing `memory.search` now includes shared FTS5 session history. The Native fallback keeps automatic FTS5 retrieval; its explicit action protocol is disabled by the current 26-token vocabulary gate.
- `ResourceGovernor` is live host pressure/thermal control. `ResourceBudgetVector` remains design-only in docs; do not assume it is a current class/API.
- TCDA is planned after paired evaluation data approval; CE prototype is next after trajectory logging; TSPD training follows approved trace labels. RQ-MoE is an isolated quantizer ablation candidate, not a whole-model migration.
- Evidence and limitations: `docs/2026-12-01_dkv-cache-snapshot-history-retrieval.md`.


## 2026-12-01 residual implementation — latest status

- Published residual-VQ NCM now includes the paper's per-level Phi residual-refinement path in codec forward/decode and generator cumulative conditioning. Its generator training path also applies uniform same-level codebook replacement to conditioning codes (clean targets) and the alpha=0 per-code ELBO-preserving loss weighting (DC-M default; upstream alpha default unspecified); the default linear corruption endpoints are DC-M provisional because the released paper/repo do not specify them. Variable NCM levels can be refined geometrically (e.g. 1/4/16/64 → 1/2/4/8/16/32/64); adding levels requires matching codebooks and new checkpoints.
- Local H-Net matches the official identity-Q/K boundary routing, compacting chunk layer, probability-weighted EMA dechunk and STE residual; Termux uses the sequential reference scan unless the optional Mamba2 SSD kernel is available. H-Net training loss includes byte-level autoregression plus boundary load balancing. M0 byte-token H-Net→NCM→H-Net remains retained. M1 continuous H-Net→NCM composition is implemented experimentally with nested chunk alignment; training adoption remains gated by standalone trained baselines and measured residual/code retention.
- dKV is default-on for inference only in the custom NCMHierarchicalDiffusion route; training mode auto-disables it. It does not apply to H-Net or published residual-VQ NCM. Quality on trained models is not verified.
- Active LlamaServerRunner snapshots now have schema-v3 compressed content-addressed blobs, exact duplicate deduplication, unique/canonical UUIDs, parent lineage, host logical-context fingerprint, exact-match state_find, verified restore materialization and reference-aware deletion. Real Qwen 0.8B llama-server round-trip passed: 40.91 MB raw → 38.49 MB zlib (5.91% reduction), exact duplicate dedup, latest exact-context lookup, erase/restore and blob GC. A timed second save reused the existing blob in 199 ms versus 3.08 s for the first save (single run). Live chat-session fingerprint wiring remains pending; legacy v1/v2 raw snapshots remain supported.
- TCDA/CE/TSPD prototypes are in src/ai/native/diffusion_control.py. CE/TSPD are observe-only; TCDA has no certified profiles. No schedule or commit policy is changed.
- HTTP remains frozen. URL preflight rejects unsafe authority/host/path forms; no DNS/redirect/TLS/response streaming transport is enabled. Source imports auto-attach H-Net/NCM/SFT/semantic recipes, but H-Net/NCM-specific trainer consumers are not yet implemented.
- Vulkan resync now skips full canonical state_dict cloning when tensor version counters are unchanged; SHA-256 of the derived weight file remains checked. force_refresh is required for out-of-band .data mutations.
- RQ-MoE is deferred pending architecture-compatible equal-code-budget ablation and clarification of README research-only language versus the MIT LICENSE. Burn remains matrix-op-only; no remote build was possible because HyAI lanes were offline.
- Focused verification and remaining gates are recorded in docs/2026-12-01_residual-implementation-update.md. No training, checkpoint promotion, provider switch, commit or push occurred.


## 2026-12-01 OpenAI-assisted dataset-selection quarantine

- ChatGPT-assisted discovery/shortlisting of DC-M training-source candidates is quarantined under the Usage Policies effective 2026-11-20 because DC-M may serve as an alternative/substitute for OpenAI models/services.
- configs/acquisition_sources.json has an empty sources array; nine training candidates are preserved under quarantined_sources; two evaluation-only benchmarks are separate and marked not_for_training. Neither array is read by AcquisitionBroker. Network acquisition remains disabled.
- No external rows from those 11 candidates were downloaded/ingested; data/teacher_candidates.jsonl is absent. Active experiment data remains the local numeric random-holdout split.
- Stage-A GitHub-CC0 data remains independently training_eligible=false due split duplicates, unverified per-repository license claims, and pending content-safety review.
- Detailed inventory: docs/2026-12-01_openai-assisted-dataset-quarantine-audit.md.


## 2026-12-02 architecture/runtime override (historical; superseded 2026-12-07)

- Historical decision: retire shared-GRU from the target path and evaluate H-Net Mamba-3 SISO with published NCM. The active 2026-12-07 M1 recipe is now all-Attention. Mamba-3 is optional for H-Net experiments only and is completely excluded from NCM.
- M0 remains the byte-token regression baseline. M1 continuous H-Net bottleneck ↔ NCM latent integration is implemented experimentally as v5; it is not promoted or trained on project data.
- Keep H-Net boundaries and NCM code levels as separate namespaces; no forced 1:1 mapping.
- dKV-Cache is confined to the custom NCMHierarchicalDiffusion denoising Transformer. It is not used by Mamba-3 SSM or the published NCM level-wise generator. Current trained-model quality remains unverified; the cache is not promotion evidence.
- Mamba-3 SISO remains an optional H-Net-only candidate. The local Python recurrence is reference-only; production performance requires the upstream fused kernel on a supported Linux/CUDA host. The NCM Mamba-3 path is removed because it violates same-level parallel generation semantics.
- Burn is removed from the active runtime plan. Existing Burn code remains historical/reference only; do not extend it. PyTorch owns tensor/autograd execution, NumPy is CPU utility/metadata only, and StarPU/DARTS is the planned coarse task/data runtime.
- Existing ResourceGovernor, ResourceAwareExecutionController, WorkloadPerformanceLedger, WorkloadAwareScheduler, PlacementLedger, ResidentMemoryStore and DartsTaskScheduler remain canonical. No duplicate resource governor or placement ledger.
- StarPU/DARTS is currently planner-only in DC-M. Actual StarPU codelet execution, physical transfer and GPU stream integration remain unimplemented and require Linux validation.
- Full amendment and source/verification details: docs/2026-12-02_hnet-ncm-mamba3-pytorch-starpu-amendment.md.

## 2026-12-02 completion sweep status

The 2026-12-02 local reference/planner path passed 179 focused tests. As of 2026-12-07, M1 latent composition is implemented as v5 and has a separate focused regression suite; actual fused Mamba-3 and StarPU execution, dKV concat_reorder, trained-model quality and GPU performance remain gated. Do not treat those gates as completed or route around them with unverified adapters.

## 2026-12-07 — H-Net / NCM continuous M1 integration (latest)

- **M0:** byte-token H-Net → NCM → H-Net baseline retained; existing 8 dedicated tests remain part of verification.
- **M1-ChunkAligned v5:** H-Net all-Attention active route; NCM single-forward training with block-diagonal segmented attention; generation remains coarse-to-fine per level. H-Net nested boundary masks are composed into root coordinates. NCM child bins are contained by their parent bins; stride compression explicitly merges boundaries by nested depth then router confidence. The layout builder is tensor-vectorized, with compact-width synchronization and opt-in CPU diagnostics.
- **Future Target layout:** a checkpointed Prefix-only predictor produces nested Target boundaries. Target H-Net boundaries are training supervision only; they are never predictor inputs or inference-time placement. Prefix conditioning includes normalized chunk length/span, router confidence and nested depth.
- **NCM Attention:** `query_level0=true`, `predict_level0=false`; learned Level-0 queries; shared Prefix/Target input projection; shared output projection across all levels when vocabularies match, with per-level bias; RoPE/QK-RMSNorm and zero-initialized post-upsampling Conv1d.
- **Residual safety:** M1 rejects an inactive zero residual projection by default. An explicit ablation switch exists. Codec-transfer diagnostics are opt-in and do not prove trained-model retention.
- **Codebook initialization:** M1 requires source-coordinate aligned `NCMChunkLayout`; use `adapter.initialize_codec_codebooks_from_stage(stage_output)` and refresh fingerprints after updates. This initializes codebooks only; a separately fitted codec or compatible checkpoint is still required before generator training.
- **Mamba-3:** completely removed from NCM. It remains an optional H-Net experiment only; the local PyTorch reference is not the official fused high-throughput path. Official fused CUDA integration is unverified.
- **NCM residual VQ:** remains the default M1 quantizer. RQ-MoE remains an isolated optional backend; it is not a drop-in replacement for NCM temporal hierarchy.
- **GRU retirement:** HNetLite GRU model/trainer/tests/configs are removed. TinyCharGRU and Multi-timescale Predictive GRU remain independent experiments.
- **Status:** focused regression suite passes (**145 passed, 1 skipped**); Ruff checks, scoped formatting checks, compileall and diff checks pass. Full repository discovery was not run because Android memory headroom and swap were insufficient. Training quality, predictor accuracy/calibration, residual retention on trained models, CUDA execution, throughput, memory and adoption remain unverified. M1 requires fixed full context; partial padding is rejected. Old v1-v4 M1 checkpoints/layouts are not assumed compatible with v5.
- Details: `docs/2026-12-07_hnet-ncm-m1-integration.md`.


## 2026-12-07 Attention route and HNetLite retirement

- Active H-Net path: causal Transformer Attention for the sequence encoder, compressed main network and decoder, with 50% RoPE, RMSNorm, SwiGLU and an 8/3 MLP ratio. This is the requested all-Attention adaptation; it is not a byte-for-byte reproduction of the upstream H-Net default configuration, whose one-stage large config uses Mamba-2 outer encoder/decoder blocks around a Transformer main network (m4, T22).
- Active NCM path: Transformer Attention with RoPE (base 10000), Q/K RMSNorm, learned level encoding and zero-initialized post-upsampling Conv1d. Block-diagonal target semantics are preserved. `query_level0=true` uses learned Level-0 queries; `predict_level0=false` leaves the separate Prefix-slice prediction mode disabled. Prefix/Target input projection is shared; when vocabularies match, the output projection is shared across all levels including Level 0, with per-level bias.
- H-Net residual merge remains dechunked_main * STE(selected_boundary_probability) + residual_projection(encoder_hidden), before the NCM codec. M1 rejects zero/inactive residual projection by default; residual codec-transfer diagnostics are opt-in.
- Nested H-Net boundaries are composed into root coordinates. NCM layout uses nested-depth priority then router confidence, and each finer bin is contained in exactly one parent. Layout construction is vectorized; detailed CPU diagnostics are opt-in. Recipe/adapter identity advanced to v5 and includes the Prefix-only future-layout predictor.
- HNetLite GRU model/trainer/configs/tests are retired. Multi-timescale Predictive GRU and TinyCharGRU are separate experiments and were not deleted. Generic byte training helpers moved to src/ai/native/byte_training_data.py; BLT-D reuses the published HNetRoutingModule.


## 2026-12-07 Mamba-3 scope decision

- NCM has no Mamba-3 selector, module or execution path. Same-level NCM prediction remains parallel block-diagonal Transformer Attention.
- Mamba-3 remains optional for H-Net causal sequence-stage experiments only. The current local PyTorch reference is not a fused performance implementation; official CUDA `cu_seqlens` integration remains unverified.
- H-Net / NCM / Mamba-3 source revisions and licenses are recorded in `docs/2026-12-07_hnet-ncm-m1-integration.md`.

## 2026-12-07 interrupted-session recovery clarification

- H-Net/Mamba-3 semantic fit is acceptable for causal sequence stages, so Mamba-3 is not globally deleted. However, the local PyTorch reference is not high-throughput, and HNetPaperStage does not thread Mamba3State across nested stage calls. Keep it optional/reference-only; active H-Net recipes remain Attention. Do not claim streaming or fused-kernel efficiency.
- M1 fixed-context/full-valid-input behavior is an explicit supported contract; variable-length and partial padding are unsupported and tested as rejected, not an unfinished implementation silently accepted.
- Recovery focused suite: 130 passed, 1 skipped; scoped Ruff/format/compile checks passed. Full repo suite, CUDA kernel integration, training quality and hardware performance remain gated/unverified.


## 2026-12-08 — Diffusion backbone / decoder / dKV boundary (latest)

- The custom NCM dKV implementation reuses only immutable coarser/prompt context K/V. It recomputes every current-level position at each denoising step because NCM adds a changing timestep embedding to all active-level tokens. Same-level decoded-token reuse is not valid under the current training contract.
- dKV remains limited to NCMHierarchicalDiffusion, default-on for inference .eval() per user direction and unavailable during training. It is not attached to H-Net Mamba state, DiffuMamba-H, the published residual-VQ NCM generator or autoregressive GGUF.
- DiffuMamba-H, GTE, DC-Leap and R-KV are planned research candidates only. No model replacement, training, provider routing or cache promotion occurred.
- Corrected-path random untrained CPU smoke (5 alternating runs per path): standard median 113.10 ms, context-only dKV 100.70 ms; output level texts matched. Trained-model quality, long-context performance and GPU/NPU behavior remain unverified.
- Full plan: docs/2026-12-08_diffusion-backbone-decoding-cache-roadmap.md. dKV regression/evidence: docs/2026-12-01_dkv-cache-snapshot-history-retrieval.md.
