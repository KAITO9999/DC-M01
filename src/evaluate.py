"""Evaluate a saved DC-M01 checkpoint on the validation set."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ai.native.model import CharTokenizer, TinyCharGRU
from src.ai.native.train_sft import evaluate_loss, read_jsonl


def resolve_data_path(config_path: str | Path, explicit_data: str | None) -> Path:
    if explicit_data:
        return Path(explicit_data)
    path = Path(config_path)
    if not path.is_absolute():
        path = ROOT / path
    config = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    configured = Path(config.get("valid_data", "data/valid.jsonl"))
    return configured if configured.is_absolute() else ROOT / configured

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "dc_m01_tiny.pt"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiment.json"))
    parser.add_argument("--data", default=None, help="explicit validation file; defaults to valid_data in --config")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Run src/train_sft.py first.")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
    model = TinyCharGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    data_path = resolve_data_path(args.config, args.data)
    rows = read_jsonl(data_path)
    loss = evaluate_loss(model, rows, tokenizer, batch_size=2)

    correct = 0
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Completion loss: {loss:.4f}")
    print("=== Predictions ===")
    for row in rows:
        prediction = model.generate(row["prompt"], tokenizer, args.max_new_tokens).strip()
        expected = row["completion"].strip()
        match = prediction == expected
        correct += int(match)
        print(f"prompt: {row['prompt']}")
        print(f"expected: {expected!r} | predicted: {prediction!r} | exact_match: {match}")
    print(f"Exact match: {correct}/{len(rows)} ({100.0 * correct / len(rows):.1f}%)")
    print("Note: the initial dataset is tiny; this score is a pipeline check, not evidence of general reasoning.")


if __name__ == "__main__":
    main()
