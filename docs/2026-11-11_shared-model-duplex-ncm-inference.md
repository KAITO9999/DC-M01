# DC-M01: Shared-Model Duplex + NCM-Inspired Inference Path

Date: 2026-11-11

## Goal

Adopt Shizuku-Duplex-style asynchronous interaction without loading a second language model, and use Next-Concept Modeling (NCM) as an inference-path improvement rather than a persistent concept-memory subsystem.

## Runtime architecture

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

The plan adjusts retrieved-context count and context budget, and adds a compact inference-path instruction to the model system policy. This is an inference-time routing policy, not a claim that the learned multiscale residual-VQ codebooks or Next-Concept Generator from the NCM paper have been reproduced.

## Dynamic MoE input

The native `TinyCharGRU` path can now accept a separate `routing_context_ids` stream. The same embedding and GRU weights encode that stream; the resulting state is added to the current token state only for the existing `LatentExpertPool` router input. Expert execution still consumes the current token state.

- No additional model or learned parameters are created.
- Existing checkpoints retain their parameter layout.
- `generate_cached` now routes through `LatentExpertPool` when enabled; its cache key includes the routing context.
- `generate_ncm` builds the multiscale routing context and feeds it to the same MoE router.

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
- NCM single-pass and coarse-to-fine route selection, including Japanese reasoning requests;
- dynamic routing context through `LatentExpertPool` and `TinyCharGRU`;
- `generate_ncm` routing context;
- foreground delegation, background completion, status retrieval, and next-turn result injection;
- two-slot llama-server command construction and per-slot context sizing;
- profile validation for shared-model duplex.

## Runtime caveats

- The two-slot setting takes effect when the provider starts/restarts its llama-server process. The currently running process was not restarted during this implementation.
- Full active-profile startup could not be validated because the configured Qwen multimodal projector file is absent at `/storage/emulated/0/Download/AI_models/Qwen3.5-0.8B-weight-space-programming.mmproj-F16.gguf`. The existing vision configuration was left intact rather than silently disabling vision or changing the artifact path.
- No Git repository metadata was present in `~/DC-M01`; pre-change copies were saved under `backups/20261111-pre-duplex-ncm/`.

## Validation outcome

- `python -m compileall -q src tests`: passed.
- `ruff check` on all changed Python source and test files: passed.
- `python -m unittest discover -s tests -q`: 1017 tests passed, 7 skipped.
- Existing non-fatal Android linker warnings for unavailable `libSNPE.so` and the Python 3.14 multiprocessing-fork deprecation warning appeared during the full suite.
