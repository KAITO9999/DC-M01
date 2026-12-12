# DC-M01: memory, batching, and generation diagnostics (2026-11-14)

## Scope and safety

- The active SFT worker `train-20261114-222807-adfc9ee3` was left running. Its config, checkpoint, optimizer, and training process were not modified or restarted.
- The active job was started before generation-diagnostic logging was added, so its original `train_history.jsonl` cannot provide historical raw outputs.
- Candidate checkpoints are never promoted by this work.

## Concrete generation failure

A read-only snapshot of the epoch-14 candidate checkpoint was evaluated on one existing validation row (the shortest completion in the split). The prompt was 614 characters / 704 UTF-8 bytes; expected completion was 177 characters; generated output was 97 characters.

- Expected prefix: `r(Exception):\n    pass...`
- Actual prefix: `ant sestaterontingeses tes te state...`
- Exact match: 0/1
- Four-character repeated-ngram fraction: 0.737
- Maximum repeated four-gram count: 7
- Unique-character ratio: 0.122

The earlier epoch-12 best checkpoint on the same row was more collapsed: 0.926 repeated-ngram fraction and 0.045 unique-character ratio. This is a single-row diagnostic, not a full validation estimate.

The existing `repeat_penalty` tracks repeated wrong outputs across repeated evaluations of the same prompt; it does not measure repetition inside one generated answer. A separate intra-output diagnostic is now written for future runs.

Diagnostic snapshots:
- `learning/diagnostics/train-20261114-222807-adfc9ee3-one-sample.jsonl`
- `learning/diagnostics/train-20261114-222807-adfc9ee3-latest-sample.jsonl`

New training runs write sampled/full generation records to `logs/generation_diagnostics.jsonl`, including prompt, expected, actual, first mismatch, and intra-output repetition.

## Model-led logical memory actions

`src/foundations/memory/model_actions.py` defines the bounded `<dcm_memory_actions>` protocol.

- Model output is parsed as an optional structured block and removed from user-visible text.
- Only `inspect_state`, `reconfigure_layout`, `write_slot` to `plan`/`scratch`, and `clear_scratch` are accepted.
- Mutations require justification, evidence, and expected effect, and pass through `MemoryReallocationController` with `actor="model"`.
- Host-validated results are returned to the model for one continuation turn; further action rounds are rejected to prevent loops.
- No OS RAM, shell, filesystem, network, or arbitrary tool access is exposed.
- Runtime config requests the feature, but provider activation is gated on tokenizer coverage. The current 26-token active checkpoint cannot express the protocol and remains disabled; a byte-tokenizer model can receive the protocol instruction.

## Batch and overlap path

`PersistentAgentRuntime.respond_many()` accepts independent requests, prepares per-turn memory contexts, batches model inference through an optional `infer_batch` callback, and prepares the next memory chunk in a worker thread while the current inference batch runs. If batching is absent or fails, it falls back to the established single-inference route.

The native provider only wires the Vulkan batch callback for GRU-only, non-MoE models with an output cap supported by the batch backend (currently 128 tokens). The current experiment uses `attention_io_mode=true` and a 1024-token draft budget, so it is not eligible; no claim is made that the active model now uses GPU batching.

## Lossless shared-prefix patching

`src/foundations/execution/prompt_patching.py` factors a common text/token prefix into one shared segment. The Vulkan batch protocol v2 processes that prefix once, copies its GRU hidden state to each batch member, and processes each suffix independently. For a batch of B prompts with common prefix P and maximum suffix S, recurrent work changes from approximately `B*(P+S)` to `P+B*S`; the saved padded recurrent steps are `(B-1)*P`.

This is exact for the supported GRU-only model because each request has identical weights and an identical initial hidden state for the shared prefix. It is not valid for `attention_io_mode` or latent MoE, and those configurations are rejected. The Python wire-format tests pass; C++/shader build and device output parity remain pending.

## Memory-history scaling

The Markdown history cache now stores ranking metadata and active file sizes in SQLite, ranks candidates in SQL, caches the parsed manifest by size/mtime, and avoids rescanning for each unchanged lookup. Automatic consolidation is throttled to stage changes, 16 new sessions, or one hour. Canonical Markdown files remain authoritative; the SQLite index is derivative and rebuildable.

## Further high-value experiments (not yet implemented)

1. Byte-patch GRU input: current byte-token recurrent sequence lengths are long; a learned 4-byte patch encoder/decoder could reduce recurrent steps by roughly 4x, but requires a separate architecture/checkpoint and quality ablation.
2. Train the memory-action protocol: the runtime channel exists, but a byte-token model needs explicit supervised examples and a separate experiment to learn when to emit an action block.
3. Benchmark prefix-state reuse on supported GRU-only hardware: compare output parity, median latency, throughput, GPU busy, and peak memory against legacy batch execution. Do not infer speedup from recurrent-step counts alone.
4. Test data/prompt simplification: the sample's prompt contains 704 bytes for a 177-character target; remove redundant boilerplate only after verifying the task semantics and validation split remain intact.

## First Vulkan A/B result (synthetic GRU-only)

The C++/SPIR-V backend built successfully. The focused regression run passed 38 tests. A synthetic GRU-only model (hidden size 64, byte tokenizer), batch size 8, 16 generated tokens, and 277 shared prefix tokens produced identical outputs in legacy and patched modes.

The device-identifying rerun selected `llvmpipe (LLVM 21.1.8, 128 bits)`, a CPU software Vulkan implementation—not the Adreno GPU. The device-aware run measured:

| Mode | Median latency | Recurrent prompt steps |
|---|---:|---:|
| Legacy batch | 373.487 ms | 2,480 |
| Shared-prefix reuse | 189.717 ms | 541 |

- Software-Vulkan speedup in this synthetic run: **1.969×**
- Padded recurrent prompt-step reduction: **78.19%**
- Output parity: **exact**
- Hardware GPU validation: **not performed**

The C++ selector now prefers integrated/discrete GPUs when present and reports the selected device type. The provider requires a hardware GPU for its GPU-batch callback; it will not silently treat llvmpipe as GPU execution. This is a software-backend microbenchmark, not a claim about the active attention-enabled checkpoint.

## Follow-up: code-target mismatch found and isolated (2026-11-15)

The original derived Stage A dataset was not suitable as a code-only next-token target without changing the task contract:

- All 595/595 train rows and 284/284 validation rows had a prompt containing `コードだけを出力` while the SFT completion appended `Visible language targets` and `Language proportions` after the code suffix.
- The curriculum builder intentionally retains the unaugmented `task_prompt` and `task_completion` alongside the augmented `prompt`/`completion`. The source pair is the appropriate target for a code-only experiment.
- A separate dataset was generated at `data/curriculum/stage_a_code_only_v2/`; the original source and previous derived dataset were not modified.
- The new dataset uses `task_prompt`/`task_completion`, retains source/language metadata, adds `target_mode=code_only`, and re-runs exact-pair deduplication with validation precedence.
- Result: 595 train / 284 validation rows, no duplicate removals or cross-split overlaps.

Mean UTF-8 bytes per row:

| Split | Old prompt | New prompt | Old completion | New completion |
|---|---:|---:|---:|---:|
| Train | 1,020.1 | 390.3 | 333.3 | 240.7 |
| Validation | 1,007.4 | 383.9 | 326.7 | 234.3 |

Combined prompt+completion bytes decrease by about 53% on both splits. This should reduce recurrent sequence work substantially; it is not yet a measured training speedup or quality improvement.

A separate candidate config is `configs/experiments/stage_a_code_only_v2.json`. It has not been trained. The failed epoch-20 candidate remains unpromoted.

## Model-led memory route status

The configured runtime provider is `qwen35-memory`. Its provider factory loads `configs/model_profiles/qwen35-memory.json` and constructs `DCM01MemoryRuntime`, which owns persistent-memory retrieval, bounded model tool calls, continuation after tool results, and verified answer commit. The focused runtime suite covers persistent-memory search/continuation, strict tool parsing, tool-call limits, and rejection of non-allowlisted tools.

The Native TinyCharGRU `<dcm_memory_actions>` channel is a distinct path: it is host-validated and audited, but its availability is tokenizer-gated. The currently active 26-token checkpoint cannot express the protocol and remains disabled. The byte-tokenizer candidate can represent the protocol, but it has not been trained on memory-action examples; do not treat that as learned behavior. The Qwen memory route is implemented in code and unit-tested, but a live-device model/tool round trip has not been performed in this verification pass.

## Follow-up: post-training evaluation reuse

The learning-job worker previously re-ran full candidate evaluation after SFT even though the final training-history row already recorded the candidate's full validation loss and exact-match count. The job manager now reuses that record only when all of these match: current train+validation dataset fingerprint, candidate checkpoint dataset fingerprint, checkpoint epoch, and full-validation row count. If any check is absent or mismatched, it falls back to the existing checkpoint evaluation path. The initial active checkpoint is still independently evaluated, and promotion remains a separate explicit operation.

This removes one redundant full generation pass from successful jobs. It does not eliminate the required baseline evaluation, and it does not prove the previous SIGKILL was caused by duplicated evaluation; the prior job's error only establishes that it was killed during post-run comparison.

## Follow-up: rebuilt Vulkan prefix-patch benchmark (2026-11-15)

The first resumed benchmark attempt exposed a stale `build/vulkan_gru_batch_infer` executable: its argument contract predated the new hardware-GPU flag. The source and launcher agree on the new contract; rebuilding with `bash scripts/build_vulkan_batch_backend.sh` resolved the mismatch.

A repeat synthetic GRU-only run (batch 8, 16 new tokens, shared prefix 298 tokens, 3 measured repetitions after warm-up) produced:

| Mode | Median latency | Recurrent prompt steps |
|---|---:|---:|
| Legacy batch | 528.166 ms | 2,648 |
| Shared-prefix reuse | 226.137 ms | 562 |

- Speedup: **2.336×**
- Recurrent prompt-step reduction: **78.78%** (2,086 steps)
- Output parity: exact
- Selected device: `llvmpipe (LLVM 21.1.8, 128 bits)`; hardware GPU flag: 0

This is a repeated software-Vulkan result, not Adreno GPU performance. The backend's `require_hardware_gpu` gate remains necessary so this path cannot be mistaken for real GPU execution.

## Follow-up: hybrid byte tokenizer for multilingual warm-start

The initial active checkpoint had 26 vocabulary entries. Plain byte migration reused only 15 source rows (the 4 special tokens plus 11 ASCII characters); 11 Japanese characters were unmapped. The new `HybridByteTokenizer` preserves the original 260 byte IDs and appends retained non-ASCII source characters, while all other Unicode remains byte-fallback encoded.

The Stage A code-only experiment additionally selects up to 32 non-ASCII characters appearing at least 20 times in the training split. Selection is frequency-ranked with a deterministic codepoint tie-break; validation text is never used to fit the vocabulary. On the real initial checkpoint and code-only train split:

- Target vocabulary: 303 entries (260 byte/special + 11 retained source chars + 32 frequent corpus chars)
- Source rows reused: 26/26; unmapped source tokens: 0
- New rows: 277
- Token count reduction versus plain UTF-8 byte encoding: train 14.28%, validation 14.53%
- Original `ByteTokenizer` IDs and checkpoints remain unchanged; hybrid checkpoints round-trip through `CharTokenizer.from_vocab`.

This is a measured token-count reduction and verified weight-row transfer, not yet a measured training speedup or quality improvement. Both code-only experiment configs use the same deterministic tokenizer policy.

Against the original augmented dataset, the code-only + hybrid-tokenizer path reduces total input+target token counts by **59.97% on train** (806,505 → 322,848) and **60.32% on validation** (379,469 → 150,570). This combines removal of the conflicting metadata target with the hybrid Unicode tokens. For a genuinely quadratic full-sequence attention component, the token-length ratio implies a theoretical attention-pair reduction near 84%; actual runtime/peak-memory effects still require training benchmarks.

A tokenizer ablation config, `configs/experiments/stage_a_code_only_v2_no_freq_tokens_ablation.json`, keeps only the original source Unicode tokens (frequency-added tokens disabled). This isolates the value of the 32 frequent corpus characters from the code-only target correction. The attention-on config separately isolates the attention stage.

## Actual generation mismatch samples

Read-only generation from saved candidate checkpoints is preserved in `learning/diagnostics/`:

- Epoch 12: first character mismatch (`a` vs expected `r`); output begins `ant lent lent...`; 4-gram repeated fraction 92.61%, unique-character ratio 4.47%.
- Epoch 14: first character mismatch (`a` vs expected `r`); output begins `ant sestaterontingeses tes te state...`; 4-gram repeated fraction 73.68%, unique-character ratio 12.24%.

The later sample is less collapsed than epoch 12, but still does not reproduce the required code. The prompt says code only, while its old completion also appends language-target/proportion metadata. Full sample records include prompt, expected, actual, first mismatch, and repetition statistics.

## Verification at resume checkpoint

204 focused unit tests passed across memory runtime/actions, batching/patching, history scaling, resident memory, training diagnostics, checkpoint migration, job management, provider selection, and context budgets. Ruff, compileall, JSON validation, and `git diff --check` passed. No new training run was launched; all new experiment configs remain candidates only.
