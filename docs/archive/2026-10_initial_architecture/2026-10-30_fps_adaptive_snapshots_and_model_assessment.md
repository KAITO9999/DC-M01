# FPS-adaptive snapshot selection and DC-M01 model assessment

Date: 2026-10-30

## FPS-adaptive snapshot selection

`npx DC-M media inspect PATH` now defaults to FPS-adaptive selection for animated GIF and video metadata. The policy estimates the source frame count and selects approximately one snapshot per 30 source frames, clamped to a user-selected range. The default range is 12..120. The count is distributed evenly across the complete clip, including first and last frame.

For video, ffprobe provides decoded frame count, duration, average frame rate and nominal frame rate. Effective FPS is `frame_count / duration` when duration is available; the source metadata values are also retained. For GIF, frame delays are read from Graphic Control Extensions; no image pixel decode is required for FPS calculation. Still PNG/JPEG inputs remain one image and do not pretend to have a frame rate.

Selection formula:

`selected = clamp(ceil(frame_count / frames_per_snapshot), min_count, max_count)`

Default `frames_per_snapshot=30`; configurable from 1 to 10,000. The output reports detected FPS, frame count, selection mode, selected count, actual count, and sampled frame indices/timestamps. If the media has fewer frames than the selected target, actual sample count is capped at the number of unique frames. Existing explicit `--snapshot-count` remains available as a fixed override.

Examples:

```bash
# Auto, default 12..120 range
npx DC-M media inspect clip.mp4

# Auto, user-selected bounds
npx DC-M media inspect clip.mp4 --snapshot-range 24:96

# Fixed count override
npx DC-M media inspect clip.mp4 --snapshot-count 48

# Denser sampling: one snapshot per 15 frames
npx DC-M media inspect clip.mp4 --snapshot-range 12:120 --frames-per-snapshot 15
```

`state-response --snapshot-count` remains a state-response snapshot setting, not a media FPS setting. Media auto-selection is currently in the media inspection route. This route still reports metadata/sample indices; it does not yet extract decoded video pixels or connect them to a vision model.

## Current model vs low-cost language models

### DC-M01 measured state (local runtime snapshot)

- Architecture: `TinyCharGRU`, autoregressive character-level GRU with greedy argmax decoding; approximately 21k parameters and a 26-character task vocabulary in the current checkpoint.
- Training/evaluation scope: 80 numeric training tasks and 20 validation tasks; not a general text corpus or instruction-tuned conversational model.
- Runtime status observed during this review: 4,067 tasks, 1,975 correct, 2,092 incorrect (48.6% cumulative exact match); recent 100-task exact match 44% at the final status read.
- Reward ledger at a later status read: balance -5,840; learning weight at the 0.25 floor. This indicates persistent losses are still dominating, not that the new reward policy has proven accuracy improvement.
- Tool/action path: deterministic host-side allow-listed APIs and policy routing. TinyCharGRU does not autonomously emit structured tool calls or choose these actions.
- Speed: prior local microbenchmark measured cached GRU inference around 0.916 ms vs 1.203 ms full-prefix CPU for a tiny smoke prompt; Vulkan was much slower on that tiny workload. A previous one-second loop counted 2,846 runs but all outputs were wrong. These are microbenchmark loop counts, not comparable token/s or useful-task throughput.

### Reference low-cost models

- Qwen3-0.6B: 600M parameters, 28 Transformer layers, GQA (16 query / 8 KV heads), 32,768-token context, pretrained and post-trained, with thinking/non-thinking modes, multilingual instruction following and agent/tool-use claims in its model card. This is roughly 28,000 times the parameter count of the current 21k DC-M01 model.
- Gemma 3 270M: 270M parameters and an instruction-tuned variant; its official model card reports instruction-following and general benchmark results. The 1B instruction-tuned version reports IFEval 80.2 and BIG-Bench Hard 39.1, illustrating that even a small, broadly pretrained transformer has a much broader evaluation regime than the DC-M01 numeric task loop.
- SmolLM2 family: 135M, 360M and 1.7B dense models trained on large curated corpora. Hugging Face describes GQA-based compact architecture for the smaller models and broad common-sense/knowledge evaluation. Even the 135M/360M versions are thousands to tens of thousands times larger than DC-M01's current model.

### Rating

| Dimension | Rating | Reason |
|---|---|---|
| Inference capability | Poor | ~49–51% exact match on a narrow numeric pool; no demonstrated general-language, instruction, reasoning or held-out generalization capability. |
| Inference principle | Poor as an LLM; fair as a systems prototype | The model itself is a small character GRU with greedy decoding, not a pretrained Transformer. The surrounding memory, routing and capability-gate architecture is useful scaffolding, but those host policies are not model-learned reasoning. |
| Reward/learning | Fair as telemetry; poor as learned policy optimization | Persistent P/L, exact verification, replay and bounded online SGD are useful control/measurement primitives. There is no trained reward model, critic, PPO/GRPO, or demonstrated policy-gradient improvement in the resident loop. The 0.25 weight floor and negative balance show the current learning loop has not stabilized into reliable gains. |
| Speed | Fair / not directly comparable | Tiny CPU inference is cheap and cached prefix reuse helps. However the reported run counts are not token/s, and no same-device Qwen/Gemma/SmolLM benchmark exists. Vulkan was slower on the tested tiny workload. |

Overall: **not competitive with existing low-cost language models as an AI assistant**. DC-M01 is better characterized as a small experimental controller/runtime and continual-learning research scaffold. Its strongest work is host-side instrumentation, safe action boundaries, persistent reward accounting and the pattern/memory execution prototype—not current language inference quality.

## Evaluation constraints

The comparisons are architectural and evidence-based, not a head-to-head benchmark. To claim speed superiority or a quality gap in numeric tasks, run the same prompt set, tokenizer/output budget, hardware, runtime, precision, warm-up and repetitions against the exact selected reference models. Compare exact match, held-out accuracy, tokens/s, first-token latency, peak memory and energy separately.


## Reference sources

- Qwen3-0.6B official model card: https://huggingface.co/Qwen/Qwen3-0.6B
- Gemma 3 official model card: https://ai.google.dev/gemma/docs/core/model_card_3
- Hugging Face SmolLM technical blog: https://github.com/huggingface/blog/blob/main/smollm.md
