> **Historical baseline note (2026-11-08):** the current active Qwen provider has since been promoted to IQ4_NL GGUF + F16 mmproj with MTP and live DC-M01 vision/memory validation. See docs/ACTIVE_PATH.md.

# DC-M01: Web search, chat UI, and direct logical memory operations

Date: 2026-11-08

## Implemented

### Chat and admin interface split
- `dashboard/index.html` is now the compact main chat interface; the previous test/experiment dashboard is served from `dashboard/admin.html` at `/admin`.
- The main UI supports text chat, arbitrary file selection, queued messages while an earlier response is pending, and optional web search with a preview shown before the chat request is sent.
- Chat API: `POST /api/chat` routes to the resident DC-M service through its local Unix socket protocol.
- Uploads are stored under `data/chat_uploads/` with generated safe IDs. Individual files are limited to 8 MiB, up to eight files, and 16 MiB total.
- UTF-8 text formats receive a bounded excerpt in the model's observed state. Other formats (including images, GIFs, and videos) are stored and surfaced as metadata; the current Qwen text-only path does not decode or visually/audio analyze binary media.
- Search API: `POST /api/web-search`. The UI displays a coarse preview immediately after search returns, then sends up to four bounded result records as untrusted reference context with the chat request.

### Variable context length
- The chat UI offers 512 / 1024 / 2048 / 4096 / 8192 context sizes.
- `LlamaServerRunner.set_context_size` restarts the llama-server process with the requested bound and rolls back to the prior context if startup fails.
- The selected context size is persisted to `configs/model_profiles/qwen35-memory.json` after successful restart. The API only accepts the listed discrete sizes.
- Opaque slot snapshots remain bound to the context size in their metadata; snapshots from a different context size will not restore as compatible.
- The restart and rollback logic has focused unit tests, but a live model/server context transition under actual device memory pressure has not yet been verified.

### Lightweight web search
- `src/ai/native/lightweight_web_search.py` uses DuckDuckGo Lite HTML search, parses bounded result links/snippets, and returns separate `preview` and `results` collections.
- Result destinations are returned as data only; no result pages are automatically crawled.
- The production HTTP path byte-paces the response against a caller-supplied measured Wi-Fi capacity, with a hard ceiling of 20%. Search response is capped at 512 KiB and requests time out.
- `src/ai/native/web_search_policy.py` computes a rounded reward breakdown: usefulness reward, latency penalty, excess-bandwidth penalty, and sustained near-cap penalty. Work-product units scale useful reward, allowing a useful larger deliverable to exceed baseline penalties.
- `ExternalProviderSession` exposes `web_search` and `web_search_score`; the dashboard exposes `web_search_score` and records its event.

### Direct logical memory operations
- Qwen's `DCM01MemoryRuntime` exposes `memory_list`, `memory_edit`, and `memory_forget` for bounded retained interaction records.
- The external provider routes those actions to the DC-M01 memory runtime. They do not call the model or alter weights.
- Edits and forgets persist atomically through `MemoryStore`; the monotonic turn count remains intact when a retained memory row is forgotten.
- Provider contract advertises `direct_logical_memory_management` for the Qwen route. This is DC-M01 logical memory, not direct access to GRU hidden state or physical relocation of llama.cpp recurrent/KV state.

## Verification so far
- `test_web_search_policy.py`: 6 tests passed.
- `test_web_search_dashboard.py`: 2 tests passed.
- `test_lightweight_web_search.py`: 5 tests passed, including the live DuckDuckGo Lite markup pattern and provider action dispatch.
- `test_qwen35_memory_operations.py`: 3 tests passed.
- Existing Qwen memory/state tests: 16 passed.
- `test_dashboard_chat.py`: 5 tests passed for upload handling, context boundaries, and context API validation.
- `test_dashboard_http_routes.py`: 2 tests passed for chat POST routing and separate `/` vs `/admin` pages.
- `test_llama_context_reconfigure.py`: 3 tests passed for bounded restart, no-op, and rollback logic.
- `test_external_provider_context.py`: 2 tests passed for profile persistence and rollback.
- Live network search succeeded for 3 results. This smoke test used a supplied capacity of 1,000,000 bytes/s (not a device-measured Wi-Fi benchmark); the observed search response was 24,593 bytes, paced at approximately 21,482 bytes/s, under the calculated 200,000 bytes/s ceiling.
- Main dashboard inline JavaScript passed `node --check`; modified Python modules passed `compileall`.

## Not yet complete / constraints
- Wi-Fi capacity must be measured/supplied by the caller. Android Wi-Fi PHY link speed is not assumed to equal actual usable throughput.
- Web search is manually toggled in the UI; the current model is not yet trained to autonomously decide when to invoke tools. The provider action is available, but an automatic model/tool orchestration loop is not implemented.
- Reward is returned as a separate policy result; it has not yet been integrated into a task-learning objective/ledger because correctness, usefulness, and operating cost must remain distinct signals.
- Binary media is stored but not multimodally processed by the current model path. A future vision/audio model or extraction stage is needed for content analysis.
- BF16 safetensors remains the verified source master; current llama.cpp execution still uses IQ4_XS GGUF. No compatible direct BF16 execution/conversion path has been validated yet, so the active profile was intentionally not changed.
- Full regression suite after context reconfiguration: `python -m unittest discover -s tests -p 'test_*.py' -v` — 764 tests, 1 skipped, no failures (36.501 s).
