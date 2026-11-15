"""Compare legacy batch encoding with lossless shared-GRU-prefix reuse."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ai.native.model import ByteTokenizer, TinyCharGRU
from src.canonical_weights import CanonicalWeightStore
from src.vulkan_gru_backend import _load_model
from src.vulkan_gru_batch_backend import generate_batch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prefix-chars", type=int, default=256)
    parser.add_argument("--synthetic", action="store_true", help="use a random GRU-only model to test kernel parity independently of the active checkpoint")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 128 or not 1 <= args.new_tokens <= 128 or args.repeats < 1:
        parser.error("batch-size/new-tokens must be 1..128 and repeats must be positive")
    if args.prefix_chars < 8:
        parser.error("prefix-chars must be at least 8 to exercise prefix reuse")

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if args.synthetic:
        torch.manual_seed(17)
        tokenizer = ByteTokenizer()
        model = TinyCharGRU(
            vocab_size=tokenizer.vocab_size,
            embedding_dim=32,
            hidden_dim=64,
            attention_io_mode=False,
        )
    else:
        _, tokenizer, model = _load_model()
        if model.attention_io_mode or getattr(model, "latent_moe_enabled", False):
            raise SystemExit("Active checkpoint is not compatible; use --synthetic to validate the GRU-only kernel")
    model.eval()

    prefix = "Shared benchmark context: " + ("context data for prefix reuse. " * (args.prefix_chars // 30 + 1))
    prefix = prefix[:args.prefix_chars]
    prompts = [f"{prefix}\nIndependent request {index}: produce a short continuation." for index in range(args.batch_size)]
    canonical = CanonicalWeightStore(model)
    expected = [
        model.generate_cached(prompt, tokenizer, max_new_tokens=args.new_tokens)
        for prompt in prompts
    ]

    results = {}
    device_name = "unknown"
    hardware_gpu = "unknown"
    for patched in (False, True):
        latencies = []
        details = None
        for iteration in range(args.repeats + 1):
            started = time.perf_counter()
            rows = generate_batch(
                prompts,
                max_new_tokens=args.new_tokens,
                canonical_store=canonical,
                tokenizer=tokenizer,
                use_prefix_patch=patched,
            )
            elapsed = (time.perf_counter() - started) * 1000.0
            outputs = [answer for answer, _ in rows]
            if outputs != expected:
                mismatches = [index for index, (actual, target) in enumerate(zip(outputs, expected)) if actual != target]
                raise SystemExit(f"output parity failed for patched={patched}; mismatches={mismatches}")
            details = json.loads(rows[0][1].get("prefix_patch", "{}"))
            device_name = rows[0][1].get("device", "unknown")
            hardware_gpu = rows[0][1].get("hardware_gpu", "unknown")
            if iteration:
                latencies.append(elapsed)
        results["prefix_reuse" if patched else "legacy"] = {
            "median_latency_ms": round(statistics.median(latencies), 3),
            "latencies_ms": [round(value, 3) for value in latencies],
            "prefix_patch": details,
        }

    legacy = results["legacy"]["median_latency_ms"]
    patched = results["prefix_reuse"]["median_latency_ms"]
    results["speedup"] = round(legacy / patched, 3) if patched else None
    results["device"] = device_name
    results["hardware_gpu"] = hardware_gpu
    results["batch_size"] = args.batch_size
    results["new_tokens"] = args.new_tokens
    results["output_parity"] = True
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
