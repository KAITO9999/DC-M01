> **Naming update (2026-12-09):** The former NCM-inspired heuristic is now named `IterativeRefinementPlanner`. It is not the learned HMDLM model. See `docs/2026-12-09_hmdlm-integration.md` for the active hierarchy-generation plan.

# DC-M01: Shared-Model Duplex + Generic Iterative-Refinement Path

Date: 2026-11-11

## Goal

Record the Shizuku-Duplex-style asynchronous interaction and the initial generic iterative-refinement experiment without loading a second language model. The `IterativeRefinementPlanner` described here is a heuristic runtime refinement adapter, not the complete learned NCM architecture. The later HMDLM implementation route is specified in `docs/2026-12-09_hmdlm-integration.md`.

## Runtime architecture — historical fixed-role implementation snapshot

> The following section records the earlier bounded foreground/delegated-worker implementation. Its role names and fixed worker relationship are historical implementation details, not the current target architecture. The peer-slot target is defined in the 2026-11-21 migration section below.

- One `LlamaServerRunner` process loads the model once.
- `runtime.parallel_slots` controls independent inference slots backed by that same loaded model.
- The active Qwen profile uses two slots. `--kv-unified-per-slot 4096` preserves a 4096-token context allowance per slot; this avoids halving the configured per-conversation context when enabling parallel slots.
- `DCM01MemoryRuntime` owns a bounded `DuplexTaskManager`. Its worker count is `parallel_slots - 1`, leaving one slot for the foreground conversation.
- The model can call `reasoning.defer(task, context)` to enqueue a bounded background task and continue the foreground turn. `reasoning.status(task_id)` retrieves its state/result.
- Background jobs call the same injected `chat` callable and cannot call tools or execute host actions. Completed results are eligible for injection into a later related turn.
- The queue is bounded by `runtime.duplex.max_pending`; active profile default is 4.

## NCM-inspired inference path

`NCMInferencePath` selects a bounded route from request complexity:

- Simple request: coarse single-pass path.
- Medium request: coarse -> structure -> detail.
- Complex request: coarse -> structure -> detail -> verification.

The current external Qwen runtime executes the selected stages as separate calls to the same model: coarse draft -> structural revision -> evidence/detail revision -> optional final verification. Each pass receives the previous user-facing draft as untrusted working context. The tool interface remains bounded and available at every stage; image payloads are sent on the first pass and subsequent passes operate on the resulting draft. Only the last pass is committed. Easy prompts remain single-pass. The plan also adjusts retrieved-context limits and context budget.

This is an adaptive iterative-refinement adapter inspired by coarse-to-fine methods, not a reproduction of the learned Next-Concept Modeling algorithm. The published NCM method (arXiv:2610.14162; https://arxiv.org/abs/2610.14162; https://github.com/HazyResearch/ncm) trains a multiscale residual VQ-VAE tokenizer and a transformer that predicts one hierarchical code level at a time, with positions within a level generated in parallel. It needs a compatible learned tokenizer and generator; those are not present in the current DC-M01 checkpoints. MAgICoRe (EMNLP 2025; https://aclanthology.org/2025.emnlp-main.1660/) is a closer reference for iterative refinement, but its multi-agent and step-wise reward-model localization are not implemented here.

The complexity heuristic counts distinct task-intent signals and clause structure. Retrieved-memory volume no longer increases task difficulty; it only constrains context selection. Routing-context construction excludes the already-present original prompt and distributes its byte budget across the selected structural/detail/verification sections so an early long item cannot erase every later section.

## Dynamic MoE input

The native `TinyCharGRU` path can now accept a separate `routing_context_ids` stream. The same embedding and GRU weights encode that stream. It is now prepended to the autoregressive input sequence as conditioning text, and is also supplied as the separate `LatentExpertPool` routing input when MoE is enabled. Thus the conditioning information affects the generated hidden states even when the expert pool is disabled.

- No additional model or learned parameters are created.
- Existing checkpoints retain their parameter layout.
- `generate_cached` uses incremental GRU updates and retains mixed historical states for causal attention. The attention+MoE path no longer falls back to full-prefix recomputation; the expert pool is applied per prefix/token in evaluation mode.
- The cached-prefix key includes both conditioning and routing contexts.
- `generate_refined` executes the selected coarse-to-fine stages as separate cached calls to the same GRU. Each stage receives the original prompt, its stage instruction, the structural/detail context, and the previous draft. Its result metadata records planned and actually executed stages.

## Important model-identity constraint

The configured Qwen3.5-0.8B active model declares dense feed-forward layers and `moe_routing_eligible=false`. That immutable metadata remains unchanged. Therefore:

- Qwen3.5 uses shared-model duplex slots and the NCM-inspired inference path.
- The dynamic MoE router input is implemented in DC-M01's native MoE-capable `TinyCharGRU` path.
- The current dense Qwen checkpoint is not misrepresented as an MoE model. A future actual MoE checkpoint can consume the same dynamic-routing-context interface.

## Configuration

Active Qwen profile:

```json
{
  "runtime": {
    "context_size": 4096,
    "parallel_slots": 2,
    "duplex": {
      "enabled": true,
      "max_pending": 4
    }
  }
}
```

The profile validator rejects `duplex.enabled=true` when fewer than two server slots are configured.

## Validation

New tests cover:

- bounded asynchronous task submission, completion, collection, and one shared model callable;
- NCM-inspired single-pass and coarse-to-fine route selection, including Japanese reasoning requests and context-volume invariance;
- true multi-call coarse-to-fine execution, draft handoff, final verification, and bounded tool use at each stage;
- dynamic conditioning context through `TinyCharGRU`, with or without `LatentExpertPool`;
- cached Attention+MoE token generation parity against full generation without repeated-prefix GRU calls;
- foreground delegation, background completion, status retrieval, and next-turn result injection;
- two-slot llama-server command construction and per-slot context sizing;
- profile validation for shared-model duplex.

## Runtime caveats

- The two-slot setting takes effect when the provider starts/restarts its llama-server process. The currently running process was not restarted during this implementation.
- The configured Qwen F16 multimodal projector is now present and SHA-verified at `/storage/emulated/0/Download/AI_models/Qwen3.5-0.8B-weight-space-programming.mmproj-F16.gguf`. A live synthetic image passed with MTP enabled; one image produced 6 recurrent non-consecutive-position warnings, so multi-image/long-session stability remains unverified.
- No Git repository metadata was present in `~/DC-M01`; pre-change copies were saved under `backups/20261111-pre-duplex-ncm/`.

## Validation outcome

- `python -m compileall -q src tests`: passed.
- `ruff check` on all changed Python source and test files: passed.
- `python -m unittest discover -s tests -q`: 1275 tests passed, 7 skipped (2026-11-14).
- Existing non-fatal Android linker warnings for unavailable `libSNPE.so` and the Python 3.14 multiprocessing-fork deprecation warning appeared during the full suite.


## 2026-11-14 implementation audit and corrections

- The earlier implementation selected `coarse`, `structure`, `detail`, and `verification` labels but made only one main Qwen generation call. The external runtime now invokes the selected stages sequentially and records `executed_stages`/`generation_passes` separately from the plan.
- Memory/background counts no longer inflate the complexity score. The planner counts distinct intent signals rather than repeated occurrences of the same keyword.
- `build_routing_context` no longer duplicates the original prompt and allocates byte budget across the available sections.
- In the native path, the multiscale context is part of the GRU input prefix, rather than an unused routing side-channel when MoE is disabled. Native `generate_ncm` now performs the same difficulty-gated iterative stage handoff as the external runtime.
- Attention+MoE generation now uses the same incremental GRU/cache path as attention without MoE. The expert output is included in the retained attention history. Regression tests compare cached and full-sequence output exactly.
- External refinement is iterative inference-time compute and adds latency proportional to the selected number of passes. It is not parallel NCM code-level generation, and no quality gain is claimed without benchmark evaluation on representative DC-M01 tasks.


## 2026-11-14 follow-up validation

- The model-facing workbench context/output switches are profile-controlled. The Qwen3.5-0.8B profile disables both because this model repeatedly serialized internal workbench state or refused multi-step prompts; host-side memory, task state, and persistence remain enabled.
- A malformed internal workbench block is now stripped before presentation. If it is the entire answer, the runtime makes one bounded plain-answer repair attempt; it never commits raw malformed metadata.
- The Qwen model's explicit “cannot remember” response is corrected only when the user explicitly asks to save a supplied fact and the runtime commits that turn.
- NCM structure/detail stage prompts no longer contradict the runtime tool policy: bounded tools may be used when their results materially help. Verification remains model self-check, not an independent verifier.
- The Qwen profile's image content order is image-first, followed by text, matching an upstream-reported workaround for long-text-before-image position-offset failures. A one-image MTP smoke test passed; recurrent-position warnings still appeared.
- The normal TinyCharGRU CLI training path now creates detached candidate jobs. Worker training no longer requests `--promote-best`; promotion is a separate gated action after candidate evaluation.

## 2026-11-21 clarification — runtime NCM-inspired path vs learned NCM

This document describes the existing duplex runtime and heuristic inference-time refinement adapter. It is not the specification for the newly planned P1-NCM learning branch.

- `NCMInferencePath` is a bounded stage planner; `generate_ncm` performs iterative prompt/context refinement through the same GRU. It does not encode a learned residual-VQ hierarchy or predict hierarchical codebooks.
- The P1-NCM candidate branch separately learns a multiscale codec and a generator over hierarchical codes, then investigates model-directed corruption/scale control. See `docs/2026-11-15_ncm-semantic-tokenizer-integration.md`.
- The current NCM-inspired inference adapter may remain as a baseline or fallback during the transition. It must not be renamed or described as trained NCM merely because the P1 branch is added.
- The shared-model duplex mechanism can later host bounded foreground/background NCM candidate exploration, but this does not imply policy learning or autonomous background execution is currently connected.

## 2026-11-21 target migration note — peer slots and learning
The existing worker implementation is a bounded fixed-size pool and does not expose model-controlled dynamic slot creation, occupancy control, a minimum-two-ready-slot guarantee, or a typed inbox. Those are future build items, not current capabilities.

Build order and learning order are separated in master plan §19.4. Implement slot identity/lifecycle/resource accounting before teaching expansion. Offline task partition/merge learning and trace preparation may proceed alongside P1 code/NCM once shared evaluation and provenance prerequisites exist. Online slot-count/occupancy/inbox policy waits for actual bounded APIs and independent evaluator traces.

The model may insert information for later use into any peer slot's typed inbox; background is not a permanent role or storage class. The model later decides whether and when to consume it. Received context cannot bypass host authorization or evidence validation.

## 2026-11-21 clarification — minimum idle capacity and peer-slot target
The minimum of two means **two unassigned idle slots in addition to active slots**, not merely two slots total. When active concurrency increases, the pool must expand enough to preserve two idle slots, subject to host resource limits. If the limit prevents that, the host must throttle new admission and safely drain; the model cannot override the limit.

The earlier fixed-role runtime section above is retained as a historical implementation snapshot only. The target is the peer-slot architecture described here and in master plan §19.
