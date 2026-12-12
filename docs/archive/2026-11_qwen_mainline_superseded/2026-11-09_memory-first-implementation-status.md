# DC-M01 memory-first implementation status

> **Status-snapshot scope (updated 2026-11-21):** this file records implementation evidence for the 2026-11-09/10 memory, compute, and external-Qwen runtime work. Its `Active Qwen` wording describes that operational snapshot. The shared-GRU model selected on 2026-11-11 was the subsequent Native baseline decision, not a permanent DC-M-wide architecture invariant. Qwen-specific live-test results remain historical external-route evidence. Current system goals and priorities are defined by the master plan and `docs/2026-11-21_dynamic-memory-system-architecture-amendment.md`.

Updated: 2026-11-10

## Latest authoritative state (2026-11-10)

- Active Qwen3.5 DC-M01 profile is IQ4_NL GGUF + separate F16 mmproj + MTP draft mode. The BF16 Safetensors master remains unchanged and IQ4_XS is retained as rollback.
- The live DC-M01 route has passed synthetic image description, MTP, memory remember/recall, and safe arithmetic smoke checks.
- The English direct-past-fact memory recall regression was fixed and covered by a test.
- Latest validation: 1005 Python tests passed, 7 skipped; compileall and Ruff on changed Python files passed.
- See docs/2026-11-10_qwen35-quantization-assessment.md and reports/qwen35-quantization-comparison-20261110.json for hashes and PPL diagnostic.
- Older dated sections below are historical measurements. Where they say IQ4_XS active, vision disabled, or mmproj unavailable, they describe the earlier state and are superseded by this update.

## Implemented in this work

- `src/foundations/memory/tiered_store.py` + `disk_backed_tiered_store.py`: logical HOT/WARM/COLD metadata plus actual storage placement. HOT/WARM payloads are RAM-resident; COLD payloads are atomically persisted as JSON files with lazy reads. DCM01MemoryRuntime archives turns outside bounded history and recalls them with a bounded lexical scan. This does not replace Qwen internal cognition or KV/GDN states.
- `src/foundations/memory/preallocation.py`: Linux `/proc/meminfo` observation, 512 MiB downward rounding, reserve/cap, explicit releasable arena, and fail-open behavior. For DCM01 external llama.cpp, default `scope=external_model_process` is plan-only and does not consume parent RAM; same-process allocation is explicitly scoped. This is not llama.cpp model allocator. `storage_cache_bytes` remains a 256 MiB target, not an allocated disk cache.
- `src/foundations/compute/backend_benchmark.py`: CPU, wgpu/Vulkan GPU, and available OpenCL comparison with warmups, parity, mean/median/p95/min, measured ordering, and honest unavailable fields for counters not exposed by the adapter. It is runnable with `python -m src.foundations.compute.backend_benchmark --vector-size 4096 --warmup 3 --repeats 15`.
- `src/foundations/compute/resident_memory.py`: a `ResidentMemoryStore` binds logical cognitive-memory IDs to backend-owned resident buffers via opaque in-process handles, with explicit allocate/upload/release and failure cleanup. Logical payload/identity remains independent; device handles are not persisted. This is a generic foundation adapter, not a Qwen-internal state binding.
- Tests: `tests/test_tiered_cognitive_memory.py`, `tests/test_disk_backed_tiered_memory.py`, `tests/test_memory_preallocation.py`, `tests/test_preallocation_startup.py`, `tests/test_backend_benchmark.py`, `tests/test_compute_capability_probe.py`, `tests/test_dcm_memory_tier_integration.py`, `tests/test_resident_memory_store.py`, actual Vulkan resident/batch/fused tests in `tests/test_rust_wgpu_executor.py`, plus runtime/tool/vision/provider tests in `tests/test_qwen35_memory_runtime.py` and `tests/test_external_provider_context.py`.

## Actual observations

- Vulkan is available through the installed wgpu backend. Device: Qualcomm Adreno 840.
- OpenCL loader and `clinfo` are installed, but OpenCL enumerates zero platforms. NNAPI API enumeration returns one `nnapi-reference` CPU device (driver `SCG38KDU1BZI9`, feature level `1000008`) and no accelerator. QNN/HTP vendor candidates exist, but none of `libQnnHtp.so`, `libQnnSystem.so`, `libQnnCpu.so`, or `libSNPE.so` is loadable as a client runtime. No NPU model dispatch has been executed or measured.
- 1024-element vector add, 2 warmups / 7 repetitions: CPU mean 0.5471 ms, median 0.5108 ms, p95 0.7129 ms, min 0.3709 ms; Vulkan GPU mean 1.5614 ms, median 1.5602 ms, p95 1.8314 ms, min 1.3469 ms. Both pass numerical parity. GPU is slower at this size due to dispatch and host/device transfer overhead.
- 65536-element vector add, 2 warmups / 5 repetitions: CPU mean 48.4099 ms, median 47.1332 ms, p95 52.2669 ms, min 45.7428 ms; Vulkan GPU mean 66.2582 ms, median 63.9352 ms, p95 76.8293 ms, min 62.3721 ms. Both pass parity. This is the host-call-to-result path; input bytes are uploaded and output is synchronously read back. The separate new resident API now permits caller-managed device data residency.
- The ordinary vector API reuses internal GPU buffer allocation, bind group, pipeline and device context but still uploads host arrays and synchronously reads back each result. The resident API exposes persistent caller-managed buffers, one-submit batches, a specialized fused2 dispatch, and explicit readback; model weight/KV/GDN residency and general graph fusion remain incomplete.
- Vulkan timestamp-query support is detected at adapter creation. Opt-in query mode measures compute-pass begin-to-end device duration (current Adreno sample median 6,667 ns for a 1,024-element vector add). It is kept off during ordinary dispatch and enabled in a separate benchmark pass so query mapping/poll overhead does not contaminate host latency. Exact submission-to-device-start latency still cannot be derived because host/device timestamp clocks are not correlated; utilization/driver counters remain unavailable. Host payload transfer count/bytes are measured at the Python adapter boundary and exclude dispatch parameters/driver-internal movement.
- Live `/proc/meminfo` sample: MemFree 435,834,880 B (~416 MiB), MemAvailable 1,939,689,472 B (~1.81 GiB), estimated reclaimable 1,503,854,592 B (~1.40 GiB). With a 2 GiB reserve, candidate is 0 MiB. External-process scope is plan-only; no parent RAM was reserved.

## Backend transfer counters in benchmark results

The CPU/Vulkan/OpenCL benchmark now reads adapter-level host payload transfer counters after warmup, resetting them before timed repeats. For the current 1,024-element vector-add sample (2 warmups / 5 host-timed repeats): CPU median 0.7929 ms; Vulkan GPU median 1.9820 ms; both parity pass, CPU ranked first. GPU host payload transfer is 15 calls / 61,440 bytes (2 input uploads + 1 result readback per host-timed repeat). Separate 5-repeat timestamp-query run reports compute-pass median 6,667 ns. The transfer counts exclude dispatch parameters and driver-internal movement. CPU reports transfers as not applicable; OpenCL is unavailable because no platform is exposed. Submission-to-device-start latency and utilization remain unavailable. Report: `reports/backend_benchmark_timestamped_20261109.json`.

## Android compute capability probe

`src/foundations/compute/capability_probe.py` now enumerates NNAPI devices through the public C API, filters candidates to shared libraries, and checks QNN/SNPE client runtime loadability separately from vendor service/stub/skeleton files. Live Termux probe:

- CPU: available; 8 logical CPUs.
- OpenCL: `clinfo` platform count 0 (`no_platform`).
- NNAPI: one `nnapi-reference` CPU device, driver `SCG38KDU1BZI9`, feature level `1000008`; accelerator count 0.
- QNN/HTP: 7 vendor candidate `.so` files; none of the four checked client runtime libraries is loadable.
- Android `getprop` remains blocked from this Termux execution context.

`src/foundations/compute/nnapi_executor.py` now provides exact-device NNAPI vector execution for add/sub/mul/div/min/max, with compiled graph caching and no silent CPU fallback when an accelerator is requested. The reference CPU path passes numerical parity tests, but this is not NPU acceleration. Backend comparison now emits an explicit unavailable NNAPI accelerator row when no accelerator is exposed.

Reports: `reports/compute_capability_live_20261109.json` and `reports/backend_benchmark_nnapi_20261109.json`.

## Model-weight residency control through llama.cpp

The Qwen profile now carries a validated `runtime.load_mode` and the runner passes it through as `--load-mode`; the running server status reports the selected mode. Supported values match the installed llama-server 0.8.0 CLI: `auto`, `none`, `mmap`, `mlock`, `mmap+mlock`, and `dio`. The checked-in Qwen profile defaults to `auto` to preserve existing behavior. `mlock`/`mmap+mlock` request that llama.cpp keep model pages resident; they are not a separate preallocation arena and can fail or pressure system RAM on constrained devices. A profile may opt into them after checking available RAM. Profile validation and command construction are covered by tests. The configured Qwen3.5 0.8B IQ4_XS GGUF is present under `/storage/emulated/0/Download/AI_models/` (516,777,472 bytes), and the actual llama-server inference path has been started for live context/memory validation. A separate live `mlock` startup was exercised on this exact GGUF: llama-server attempted to lock 494,850,048 bytes but failed with `Out of memory`; `/proc/<server-pid>/status` reported `VmLck: 0 kB`. The Termux soft/hard `RLIMIT_MEMLOCK` is only 64 KiB, so model-page residency is not achievable under the current process limit. The server continued in `mlock` mode, but no residency benefit is claimed.

## Direct multimodal image input path

Implemented an opt-in raw image path from provider chat request through `DCM01MemoryRuntime.respond(images=...)` into llama-server's OpenAI-compatible multimodal message content:

- Profile must set `runtime.vision_enabled=true`, a local `runtime.mmproj_path`, and matching `runtime.mmproj_sha256`; `load_model_profile` verifies the projector SHA before session creation.
- Provider passes the verified projector to `LlamaServerRunner`, which starts llama-server with `--mmproj` and includes projector SHA in opaque slot-state compatibility metadata.
- User image payload is supplied as `{mime_type, data_base64}`; supported types PNG/JPEG/WebP/GIF, maximum 4 images, 8 MiB decoded per image. It is converted to a base64 data URL in the same user message as text.
- Remote image URLs are rejected (no server-side URL fetch/SSRF path). Raw image bytes are not saved in history/snapshot; only count, MIME types, and decoded byte count are persisted.
- Profile defaults vision off because no matching mmproj projector artifact is present in `/storage/emulated/0/Download/AI_models/`; the GGUF's source architecture has vision tensors, but the configured quantized inference artifact has no verified projector binding. The route is unit-tested with fake chat, not verified against actual Qwen3.5 mmproj/model execution.

The llama.cpp official multimodal documentation describes image input through `libmtmd` and the OpenAI-compatible `/chat/completions` endpoint, with a matching projector supplied via `--mmproj`: [upstream multimodal docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md).

## Token-aware context and live recall validation

- `LlamaServerRunner.count_chat_tokens()` asks the active llama-server to apply its actual chat template and tokenize the rendered prompt; it does not substitute a generic tokenizer. `DCM01MemoryRuntime` uses this exact counter to reserve output + safety tokens and binary-search the amount of retrieved memory that fits. Vision input adds a bounded per-image reserve and is marked approximate because the projector's image token count is server/model-specific.
- The configured profile context is 4096 tokens. Live Qwen3.5 0.8B IQ4_XS, CPU-only, `reasoning=off`, completed a two-turn memory recall: turn 1 stored the supplied `ALPHA-731`; turn 2 omitted the identifier and asked for the remembered test value. The model selected `memory.search`, the runtime executed one allowlisted tool call, and the final answer was exactly `ALPHA-731`. Both input token counts were reported exact (1894 and 1950 in this live sample); model-generated tokens were 28, 37, and 7 across the first response, tool request, and final response. This is a live small-model functional check, not a broad quality score.
- The live test found a genuine Japanese mixed-token retrieval bug: `731に関する...` was being treated as one token, giving the exact-ID recall query an overlap score below the fixed threshold. `lexical_terms` now splits mixed alphanumeric/CJK runs and forms CJK bigrams; recall-intent prompts use a lower but bounded overlap threshold (0.15 vs 0.30 for ordinary context) while keeping candidate scan and result count bounded. Unit tests cover retrieval without repeating the identifier.
- A separate live run showed the model copying the persistent task-tree JSON into a workbench proposal and hitting the generation cap. The policy now prohibits task-tree serialization and asks for no metadata block for simple recall. The raw task tree remains in DC-M01's internal state; the LLM context receives the typed workbench but not the full task tree on each turn. The live no-identifier recall test passed after this context separation and tokenizer correction. A separate live remember-intent smoke test now also returned `ALPHA-731 は保持されます。` and committed one history/memory record, rather than claiming the value was absent from the workbench.

## Model-decided bounded tool loop

DCM01MemoryRuntime now supports a strict `<dcm_tool_call>{...}</dcm_tool_call>` protocol inside its generation flow. The model can decide to request a tool, receive the bounded result as a labeled untrusted-reference message, then continue generating its final answer. Profile options: `memory.tool_calls_enabled` (default `true`) and `memory.max_tool_calls` (default 3, range 1–4).

Allowlist only:

- `memory.search(query, limit, include_answer)`: current RAM tiers plus bounded persistent COLD scan; assistant answers are returned only when the user's prompt explicitly asks for a prior answer.
- `memory.read(key)`: read a stored interaction by logical turn key.
- `compute.arithmetic(expression)`: deterministic `safe_calculate` execution.

The protocol validates one terminal JSON block, payload size, exact fields, duplicate JSON keys, numeric finiteness, and tool argument limits. Shell, arbitrary filesystem/network access, model-weight changes, and arbitrary code execution are not exposed. Malformed calls and exhausting the call limit prevent turn commit. Focused tests cover memory retrieval + continuation, safe arithmetic, deny-by-default tool names, strict parsing, and bounded-loop behavior. Live Qwen3.5 testing exposed an over-decomposition failure: for a simple memory recall prompt the model emitted a large workbench/task-tree JSON proposal and hit the output token cap, so the turn correctly remained uncommitted. The system policy was tightened to prohibit workbench/task-tree serialization and to omit metadata entirely for simple recall; this policy has unit coverage and is being revalidated on the live model. This is a model-selected external execution loop, not a claim that tools are embedded into the learned weight computation itself.

## Physical HOT/WARM/COLD storage tiering

Added `DiskBackedTieredCognitiveMemory` in `src/foundations/memory/disk_backed_tiered_store.py` as a separate physical-storage adapter over the logical tier contract:

- HOT and WARM payloads remain in RAM.
- COLD payloads are atomically written as JSON files under a hashed key path; only metadata/ref remains in the index.
- COLD reads are transient by default; `promote=True` moves the payload into HOT RAM and removes its persisted payload file.
- Capacity enforcement cascades HOT → WARM → COLD and actually offloads COLD payload bytes.
- Cold index survives process restart; device handles are not serialized.
- JSON-only cold payload policy and root path containment are enforced.

Five new tests verify cold persistence/restart, promotion, cascade demotion, invalid payload rollback, path traversal rejection, and deletion/re-tiering cleanup. The adapter is now wired into DCM01MemoryRuntime as its cognitive-memory archive. As the bounded conversational window advances, removed interaction turns are moved to COLD instead of deleted; a bounded scan (up to 512 recently accessed COLD records) uses the runtime lexical overlap scorer to retrieve relevant archived memories into context. A runtime-restart test confirms durable archive retrieval. This remains lexical relevance, not embedding-based semantic retrieval; scan bound and simple token overlap are explicit limits.

## Repeatable symbolic-memory layout benchmark

Added `tools/bench_memory_layout_runtime.py`, which replays the checked-in 12-case fixture for all nine layouts, reports p50/p95/mean, scanned facts and proof hops, and checks three-valued results against a separately implemented bounded BFS oracle. Run it with:

```bash
python tools/bench_memory_layout_runtime.py --repeats 100 --warmup 10 --read-budget 3
```

A 100-repeat / 10-warmup run on the current environment produced 100% oracle parity for every layout. Labeled accuracy ranged from 50.0% (`reverse_order`) and 58.3% (`input_order`, `rare_relation_first`, `relation_grouped`) to 100% for `source_chain`, `target_chain`, `high_degree_first`, `bidirectional_chain`, and `conflict_adjacent`. Median latency ranged around 0.087–0.117 ms. Fixture is 12 small symbolic cases; this does not demonstrate general language-model reasoning improvement. The oracle checks the selected layout order/read budget independently, but the placement ordering is supplied by the reasoner being benchmarked.

## Startup preallocation live-path check

DCM01MemoryRuntime was instantiated with `memory.preallocation.enabled=true` on the current Android/Linux host. Live `/proc/meminfo` reported MemFree 435,834,880 B, MemAvailable 1,939,689,472 B, estimated reclaimable 1,503,854,592 B. With the configured 2 GiB reserve and 512 MiB floor, candidate was 0 B (`no_candidate`), no arena was allocated, and startup continued. The profile defaults to disabled; opt-in path is tested with injected observations/allocators, including allocation failure and release.

## Resident command batching (2026-11-09)

Added `resident_execute_batch` in Rust/WGPU and Python FFI. A batch contains 1–64 typed resident binary operations, each retaining its own compute pass and intermediate buffers, but all passes are encoded into one command encoder and one queue submit. This is distinct from the one-dispatch fused primitive. Buffer owner/capacity/op-code validation and explicit host readback are retained.

At 16,384 elements, 3 warmups / 10 repeats (latest sample):

| Path | Completion median | Completion p95 | Host enqueue median | Queue submits per 2-op chain | Host uploads during measured repeats | Readbacks |
|---|---:|---:|---:|---:|---:|---:|
| Host roundtrip | 50.002 ms | 72.300 ms | n/a | 2 | 40 / 2,621,440 B | 20 / 1,310,720 B |
| Resident, separate dispatches | 5.491 ms | 6.149 ms | 0.809 ms | 2 | 0 / 0 B | 10 / 655,360 B |
| Resident, batched command buffer | 5.008 ms | 5.659 ms | 0.491 ms | 1 | 0 / 0 B | 10 / 655,360 B |
| Resident, fused single dispatch | 4.770 ms | 5.162 ms | 0.372 ms | 1 | 0 / 0 B | 10 / 655,360 B |

All paths passed f32 parity. In this sample batching reduced completion median by about 8.8% vs separate resident submits; fused reduced it by about 13.1%. Earlier samples differed, so this is not a stable performance promise. `host_enqueue_latency` measures CPU-side API encoding/issue time before readback; it is **not** the GPU's actual execution-start latency. The vector path now measures compute-pass begin/end device duration via optional timestamp queries, but that is not submission-to-device-start latency and is not yet implemented for resident command batches. Driver-internal transfer counts are not inferred.

## Two-op GPU dispatch fusion (2026-11-09)

Added a separate WGSL fused kernel and Rust/Python FFI for `op2(op1(lhs[i], rhs[i]), rhs[i])`. This is a deliberately explicit two-operation primitive: one dispatch, no intermediate buffer, and one requested output readback. Sequential resident execution remains available for comparison. Release build, native tests, and real Vulkan parity tests passed.

At 16,384 elements, 3 warmups / 10 repeats, current Android Vulkan host-call-to-result medians:

| Path | Median | p95 | Host payload uploads during measured repeats | Readbacks |
|---|---:|---:|---:|---:|
| Host roundtrip (2 operations) | 68.237 ms | 73.843 ms | 40 / 2,621,440 B | 20 / 1,310,720 B |
| Resident, 2 dispatches | 6.764 ms | 9.293 ms | 0 / 0 B | 10 / 655,360 B |
| Resident, fused 1 dispatch | 6.512 ms | 9.397 ms | 0 / 0 B | 10 / 655,360 B |

Fused median was about 3.7% below the two-dispatch resident path in this sample, while both substantially beat host roundtrip. p95 did not improve; do not infer stable model inference speed from this. Data payload metrics exclude dispatch parameters and internal driver transfers. The fused formula is specialized to elementwise chains sharing the same RHS; it is not a general graph fusion planner.

## GPU-resident chaining measurement (2026-11-09)

The new Rust/WGPU resident-buffer API was compiled in debug and release modes and exercised on the actual Vulkan GPU. A matched two-operation chain (`add` then `mul`) compared repeated host roundtrips against persistent GPU input/intermediate/output buffers, with explicit final readback. Seven measured repetitions after two warmups; input upload was outside steady-state resident timing and separately counted. Both routes passed f32 parity.

| Vector size | Host roundtrip median / mean | Resident-chain median / mean | Host uploads (host route) | Resident setup uploads | Steady-state resident uploads | Readbacks (host / resident) |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 3.869 / 3.817 ms | 1.717 / 1.747 ms | 28 / 114,688 B | 2 / 8,192 B | 0 / 0 B | 14 / 7 |
| 16,384 | 68.751 / 69.427 ms | 9.825 / 9.259 ms | 28 / 1,835,008 B | 2 / 131,072 B | 0 / 0 B | 14 / 7 |

This observed approximately 2.2x lower median at 1,024 elements and 7.0x at 16,384 for this two-op workload, with lower host payload transfer count/bytes. This is a GPU microbenchmark on this device/driver, not a model inference claim. The initial chaining API submits each operation separately; a later generic one-submit batch and fused2 path are measured in the sections above. Device compute-pass duration is measured for the vector path when supported; exact submission-to-device-start latency, utilization, and driver-internal transfer accounting remain unavailable.

## Re-run of the checked-in symbolic fixture

`tests/fixtures/memory_layout_benchmark_cases.json` (12 labeled cases, read budget 3) was rerun after the tier integration:

| Layout | Accuracy | Mean reasoner latency | Mean facts scanned | Mean moved cells |
|---|---:|---:|---:|---:|
| input_order | 58.3% | 0.03303 ms | 3 | 0 |
| source_chain | 100% | 0.03229 ms | 3 | 2.17 |
| target_chain | 100% | 0.03369 ms | 3 | 2.17 |
| reverse_order | 50.0% | 0.03241 ms | 3 | 4.67 |

This confirms the earlier symbolic accuracy result, but does not establish a reliable speed win: the measured differences are about 1 ms over all 12 cases and are below meaningful noise control. It remains a symbolic graph task, not Qwen/LLM inference.

## Paired generic-interpreter benchmark

The benchmark runner now executes the equivalent task through the actual declarative `MemoryComputeSpace` interpreter (JSON triple cells, `repack_region`, `path_search`, and `verify_path`) alongside the specialized typed-memory runtime. Both are compared to the independent bounded BFS oracle under the same layout and read budget. A deterministic corpus of 128 synthetic 64-fact cases was added to the existing 12 fixtures (140 total), using 1 warmup and 3 measured repeats per case/layout. Both paths achieved 100% oracle parity across all nine layouts. Specialized median latency ranged 0.3404–0.7908 ms; generic interpreter median ranged 1.5903–3.0143 ms in this sample. Expected-positive accuracy is distribution/layout-sensitive because read budget=3 only exposes a subset of 64 facts. This is symbolic CPU/Python benchmarking, not LLM inference or physical PIM. Report: `reports/memory_layout_generic_vs_specialized_20261109.json`.

## Still open; do not mark complete

- Connect memory-defined cognition to Qwen internal forward/state transitions; current memory archive/tool loop does not rewrite learned weight computation.
- General graph fusion/planning and model-level persistent weight/state residency remain open. The generic resident batch API (1–64 operations in one submit) and specialized 2-op fused dispatch are implemented and benchmarked; these do not expose Qwen weight/KV/GDN buffers.
- The typed vector contract now has CPU, Vulkan, OpenCL, and exact-device NNAPI adapters; NNAPI is execution-verified only on the reference CPU. Kotlin/JNI, WebGPU-JS, and a loadable QNN client/NPU route remain unintegrated; this host exposes no NNAPI accelerator or QNN client runtime.
- Startup preallocation is now profile-wired with fail-open reporting and release lifecycle. `external_model_process` scope only reports a plan and does not reserve parent RAM; same-process arena allocation is opt-in. Keep disabled until device memory-pressure/OOM/GC/physical residency/cold-start are measured. It is not the llama.cpp model allocator.
- Exact submission-to-device-start timestamps, utilization/driver counters, peak model memory, and model-level fallback/recovery remain unmeasured. Device compute-pass duration is now measured where Vulkan timestamp queries are supported; host call-to-result completion latency and host enqueue latency remain separate metrics.
- Latest full Python validation: `python -m unittest discover -s tests -q` — 972 passed, 1 skipped; `python -m compileall -q src tests` passed; Ruff passed on all 31 changed Python files. Full-repository Ruff still reports pre-existing diagnostics outside this work; no unrelated broad cleanup was applied. Native Rust unit tests: 5 passed. `rustfmt --check --edition 2024 native/dc_m01_core/src/wgpu_backend.rs` passed. Live llama-server execution was completed on the verified 516,777,472-byte Qwen3.5 0.8B IQ4_XS GGUF: two-turn memory retrieval and remember-intent acknowledgement both passed. `mlock` was attempted and failed under the measured 64 KiB memlock limit; MMproj and NPU execution remain unavailable as detailed above.


## Resume validation (2026-11-10)

- Read-only web search security gate was rechecked from its persisted evidence. The active feature policy has `web.search.readonly` enabled, while generic `web.http` remains hard-frozen. A live one-shot query was executed through the constrained transport: fixed search provider, GET, zero redirects, no result-destination fetch; response was bounded to 3 result previews. This validates query-only search access, not arbitrary browsing or page interaction. YouTube comments/replies, form submits, arbitrary URLs, cookies, and arbitrary HTTP methods remain denied.
- Qwen checklist reflection was exercised on the actual local Qwen3.5 0.8B IQ4_XS path and persisted at `runtime/qwen-checklist-reflection.json`. It described utility in terms of fixed-host/no-cookie/no-auto-fetch controls, but generation ended at the token limit; therefore this is a bounded first reflection, not a full qualitative evaluation or proof of reliable checklist use.
- Fixed provider exception scoping: an inner import of `FeatureFrozenError` made it a local variable across `_handle`, causing `UnboundLocalError` in a separate host state-management branch. It now uses the module-level import.
- Updated tests that assumed read-only web search was still globally frozen: they now inject a fresh frozen policy, preserving test isolation from the intentionally enabled runtime policy. The provider rejects client-supplied bandwidth metadata as an unexpected field; it supplies a fixed internal bandwidth ceiling.
- Compression comparison report: `reports/context_compression_comparison_20261110.json`. For the checked-in mixed-language sample, prompt text candidates ranked `dedup_plus_query_budget` (0.804 byte ratio, 100% required lexical fact retention, ~0.685 ms transform), `exact_paragraph_dedup` (0.909, 100%, ~0.125 ms), `lossless_cleanup` (0.998, 100%, ~0.037 ms), then raw. This is a sample-specific ranking; the query-budget trim is lossy and lexical retention does not establish semantic equivalence. zlib/bz2/lzma are lossless archive encoders, not prompt compression candidates.
- Current Termux does not have `ffmpeg` installed and no local video fixture was found in the scanned Downloads locations. GIF generation supports adjustable lookback/FPS/width/palette and is unit-tested through a mocked subprocess, but actual codec decode/encode on this device remains unverified. `termux-open` exists. No decoder was installed as part of this resume.
- Validation after fixes: full Python suite 999 passed, 1 skipped; `compileall` passed. Ruff is clean on the touched provider/tests after final lint correction.


## 2026-11-10 follow-up verification

- The `media.snapshot` feature gate is now enabled after successful decoder/ffprobe validation; the runtime CLI path was smoke-tested end to end. This does not enable arbitrary network media, screen capture, or semantic video understanding.
- Vulkan GRU parity test no longer assumes an Adreno-specific device string. It verifies a non-empty runtime-reported Vulkan device identifier plus exact greedy parity. The current reported device is `llvmpipe (LLVM 21.1.8, 128 bits)`, a software Vulkan implementation; this must not be represented as physical GPU acceleration.

- Qwen3.5 quantization: added `assess_iq4_tensor_layout()` to the read-only Safetensors manifest path. Actual source inventory re-hashed to `fd1e42acdd118ac1b300d37500fd2885e75f5a09de3a33010d802bf7f737b553`; all 246 matrices pass both IQ4_NL (32-wide) and IQ4_XS (256-wide) width preflight. This does not measure quantization quality. No local pinned Safetensors converter or Qwen-specific paired quality test exists, so the BF16 source remains unchanged and the already verified IQ4_XS inference artifact stays active. Details: `docs/2026-11-10_qwen35-quantization-assessment.md`.
- Media: Termux ffmpeg/ffprobe 9.0.2 are present. A fresh local synthetic 320x180/12fps MP4 was converted through `generate_recent_gif()` to an 8-frame GIF (59,402 bytes) in 245.366 ms; ffprobe confirmed dimensions/codec/frame count, and the input size remained unchanged. All prior `cache/media-live` synthetic outputs from earlier validation were removed. This remains synthetic-file validation, not screen capture or validation on user video.
- Runtime availability: `llama-cli --list-devices` reports no devices; active Qwen route remains CPU. Existing Android NPU/NNAPI/FastRPC/QNN/SNPE restrictions and actual allocator/llama.cpp state integration are still blockers; no simulated NPU execution is claimed.
- Final verification after the code changes: `python -m unittest discover -s tests -q` — 1001 tests, 7 skipped, 0 failures; `python -m compileall -q src tests` passed; Ruff passed on all changed Python source/test files. The first suite attempt exposed three stale Adreno-name expectations; after making the Vulkan device identity assertion portable, the full rerun passed.


## Final live integration and closure (2026-11-10)

- IQ4_NL source-derived artifact and F16 projector SHA verification passed in the real provider factory/session.
- Live image request answered: “The green square is centered on the red background.” Image payload was 801 bytes; observed total request latency about 59.8 s on CPU with a 2,050-token prompt.
- MTP speculative path was enabled with draft max 3; live logs recorded 5 accepted tokens of 15 generated (mean draft length 2.00) in the observed request.
- Live memory recall initially failed because “What was my project codename?” had lexical overlap 0.25 and did not match recall-intent detection. The bounded recall threshold is now selected for this question form; a live two-turn test retrieved one memory and returned “Blue Orbit 731” exactly.
- Live arithmetic prompt 17 × 19 returned the DC-M01 verified result 323.
- Paired PPL diagnostic on 6,782 local project-doc tokens: IQ4_NL windows 42.2732 and 39.1286; paired IQ4_XS 43.2129 and 39.6247. This favors IQ4_NL in the small same-source sample, not a held-out quality claim.
- Current native Qwen KV/GDN ownership, llama.cpp allocator, semantic embeddings, and hardware NPU integration remain separate terminal goals. Current Termux has no NNAPI accelerator/QNN client and model-sized mlock is denied by the 64 KiB RLIMIT.
- Final validation after changes: 1005 tests, 7 skipped, no failures; compileall and changed-file Ruff passed.
