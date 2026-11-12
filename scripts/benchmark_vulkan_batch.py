"""Compare the service's CPU cached inference with the batched Vulkan path."""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch

from src.adaptive_core import KVStateCache
from src.canonical_weights import CanonicalWeightStore
from src.model import CharTokenizer, TinyCharGRU
from src.vulkan_gru_batch_backend import generate_batch

ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZES = (4, 8, 16, 32, 64, 80, 128)
MAX_NEW_TOKENS = 48
REPEATS = 2


def load_runtime():
    checkpoint_path = ROOT / "checkpoints" / "dc_m01_tiny.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
    model = TinyCharGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    torch.set_num_threads(1)
    return model, tokenizer, CanonicalWeightStore(model)


def load_prompts() -> list[str]:
    path = ROOT / "data" / "train.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    prompts = [str(row["prompt"]) for row in rows]
    if len(prompts) != 80:
        raise RuntimeError(f"expected 80 train prompts, found {len(prompts)}")
    return prompts


def main() -> int:
    prompts = load_prompts()
    model, tokenizer, canonical = load_runtime()
    cache = KVStateCache(capacity=128)

    # Warm both routes before collecting the timed CPU baseline.
    model.generate_cached(prompts[0], tokenizer, MAX_NEW_TOKENS, cache)
    generate_batch(
        prompts[:2], MAX_NEW_TOKENS,
        canonical_store=canonical, tokenizer=tokenizer,
    )

    cpu_samples = []
    cpu_answers = None
    for _ in range(REPEATS):
        start = time.perf_counter()
        answers = [
            model.generate_cached(prompt, tokenizer, MAX_NEW_TOKENS, cache)
            for prompt in prompts
        ]
        cpu_samples.append(time.perf_counter() - start)
        if cpu_answers is None:
            cpu_answers = answers
        elif answers != cpu_answers:
            raise RuntimeError("CPU cached inference was not deterministic across repeats")
    cpu_seconds = statistics.median(cpu_samples)
    print(json.dumps({
        "phase": "cpu_baseline",
        "prompts": len(prompts),
        "max_new_tokens": MAX_NEW_TOKENS,
        "median_seconds": cpu_seconds,
        "requests_per_second": len(prompts) / cpu_seconds,
    }, ensure_ascii=False), flush=True)

    for batch_size in BATCH_SIZES:
        gpu_samples = []
        parity = True
        errors = []
        for repeat in range(REPEATS):
            generated = []
            try:
                start = time.perf_counter()
                for offset in range(0, len(prompts), batch_size):
                    chunk = prompts[offset:offset + batch_size]
                    results = generate_batch(
                        chunk, MAX_NEW_TOKENS,
                        canonical_store=canonical, tokenizer=tokenizer,
                    )
                    generated.extend(answer for answer, _ in results)
                gpu_samples.append(time.perf_counter() - start)
                if generated != cpu_answers:
                    parity = False
                    mismatch = next(
                        (i for i, (left, right) in enumerate(zip(generated, cpu_answers))
                         if left != right),
                        min(len(generated), len(cpu_answers)),
                    )
                    errors.append(f"output_mismatch_at={mismatch}")
            except Exception as exc:  # noqa: BLE001 -- benchmark records backend execution failures as parity errors.
                parity = False
                errors.append(f"{type(exc).__name__}: {exc}")
                break

        if gpu_samples:
            gpu_seconds = statistics.median(gpu_samples)
            result = {
                "phase": "gpu_batch",
                "batch_size": batch_size,
                "batches_per_cycle": (len(prompts) + batch_size - 1) // batch_size,
                "prompts": len(prompts),
                "median_seconds": gpu_seconds,
                "requests_per_second": len(prompts) / gpu_seconds,
                "speedup_vs_cpu": cpu_seconds / gpu_seconds,
                "parity": parity,
                "repeats": len(gpu_samples),
                "errors": errors,
            }
        else:
            result = {
                "phase": "gpu_batch",
                "batch_size": batch_size,
                "parity": False,
                "errors": errors,
            }
        print(json.dumps(result, ensure_ascii=False), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
