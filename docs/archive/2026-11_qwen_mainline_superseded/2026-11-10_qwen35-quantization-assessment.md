# Qwen3.5-0.8B quantization decision — 2026-11-10

## Decision and current active artifact

**IQ4_NL is now the active DC-M01 inference artifact.** It was built from the immutable BF16 Safetensors master through an architecture-aware BF16 GGUF intermediate, not by requantizing the old IQ4_XS file. The IQ4_XS comparator was not selected and its rollback copy has since been removed. The immutable Safetensors source is unchanged; the paired measurements below remain as historical evidence.

- Active text/MTP GGUF: /storage/emulated/0/Download/AI_models/Qwen3.5-0.8B-weight-space-programming.IQ4_NL.gguf
- Active vision projector: /storage/emulated/0/Download/AI_models/Qwen3.5-0.8B-weight-space-programming.mmproj-F16.gguf
- Active profile: configs/model_profiles/qwen35-memory.json
- Model SHA-256: f2a562044067cff305142aeb6c4bb81e1c83b8abc04cb858b576a680f633cf90
- mmproj SHA-256: ee91e09b90e1f6674fc05f43862fc206950f2d5b192def8400ff2da816f8ed76
- Immutable source SHA-256: fd1e42acdd118ac1b300d37500fd2885e75f5a09de3a33010d802bf7f737b553

## IQ4_NL and IQ4_XS are structurally different

Both belong to the IQ4 nonlinear codebook family; the suffixes are not interchangeable.

| Property | IQ4_NL | IQ4_XS |
|---|---|---|
| Base values | 32 per block | 32-value subblocks |
| Scale layout | FP16 scale per 32-value block | 6-bit relative scale per 32-value subblock, grouped into a 256-value superblock |
| Nominal bits/weight | 4.50 | 4.25 |
| Main trade-off | More independent/local scale precision | Slightly smaller encoding with scale information grouped/compressed across a larger superblock |

Design references: [IQ4_NL PR #5590](https://github.com/ggml-org/llama.cpp/pull/5590) and [IQ4_XS PR #5747](https://github.com/ggml-org/llama.cpp/pull/5747). Nominal bpw alone does not predict model-specific quality.

## Direct conversion and source preservation

- Source: model.safetensors-00001-of-00001.safetensors, BF16, 1,746,943,032 bytes, 488 tensors (452 BF16 / 36 F32), source SHA above.
- Conversion retained Qwen3.5 hybrid architecture, MTP tensor group blk.24.nextn.*, and separate Vision/mmproj tensors.
- Text conversion emitted 335 tensors; separate F16 mmproj emitted 154 tensors.
- The BF16 GGUF intermediate was quantized independently to IQ4_NL and IQ4_XS for paired comparison. The previous IQ4_XS artifact was not used as conversion input.
- The quantizer keeps selected tensors at Q5_K/F32/BF16. The suffix is a target policy, not a claim every tensor has that type.
- Architecture-aware converter source: markaalonzo/ik_llama.cpp at pinned commit 4dacfe8facfa6f193f065d8e7081c2bbced463ad (clean worktree at conversion). Tokenizer was checked against the 0.8B source: 248,320 tokens, 247,587 merges, full base-vocab/added-token/merge-list agreement.

## Paired PPL diagnostic

Same-input comparison with llama-perplexity:

| Metric | IQ4_NL | IQ4_XS comparator |
|---|---:|---:|
| File bytes | 528,968,032 | 516,776,288 |
| Quantizer-reported bpw | 5.36 | 5.24 |
| Window 1 PPL | 42.2732 | 43.2129 |
| Window 2 PPL | 39.1286 | 39.6247 |
| Simple mean of window scores | 40.7009 | 41.4188 |

IQ4_NL PPL was lower in both windows: −2.174% in the first and −1.252% in the second; the simple mean of window scores is 1.733% lower. It is 11.62 MiB larger in this build (2.359% relative to the paired IQ4_XS artifact).

**Evaluation boundary:** corpus is 6,782 tokens from local DC-M01 project-document excerpts, two PPL windows, effective context 1,280, batch 128, stride 512. This is a same-source diagnostic, not a held-out general-language set, statistical-significance result, or broad behavioral ranking. It does not establish a universal IQ4_NL advantage, but shows no large observed quality loss that would justify keeping the previous artifact active.

## DC-M01 integration smoke tests

The active profile was verified through the actual provider/session route:

- IQ4_NL model and F16 mmproj load with SHA verification.
- MTP speculative decoding is enabled (draft-mtp, maximum draft 3); live server logs show accepted draft tokens.
- A synthetic image (red background, centered green square) was passed through DC-M01 chat and correctly described: “The green square is centered on the red background.”
- Live memory test stored Blue Orbit 731; the follow-up “What was my project codename?” retrieved one record and returned the exact value after a recall-intent fix.
- Safe arithmetic returned the verified result for 17 × 19.
- These are functional smoke tests, not comprehensive model-quality evidence. Active backend remains CPU.

## Remaining architecture boundary

This conversion does not transfer Qwen's full forward pass, KV/Gated DeltaNet recurrent state ownership, or NPU dispatch into DC-M01. llama.cpp still owns those model-internal states. The active model is DC-M01-integrated through provider, memory, tool, multimodal input, and commit paths; it is not a native DC-M01 model rewrite.

## References

1. [llama.cpp IQ4_NL design](https://github.com/ggml-org/llama.cpp/pull/5590)
2. [llama.cpp IQ4_XS design](https://github.com/ggml-org/llama.cpp/pull/5747)
3. [Qwen3.5-0.8B pinned config](https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/e2ef7817335642e36630277239ea21d48f4e9fb4/config.json)
4. [Qwen3.5 converter support investigation](https://github.com/ikawrakow/ik_llama.cpp/issues/1654)

Machine-readable evidence: reports/qwen35-quantization-comparison-20261110.json.
