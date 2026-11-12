"""Fast train-and-fire evaluation loop with per-stage/per-answer error capture."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ai.native.model import CharTokenizer, TinyCharGRU
from src.ai.native.train_sft import read_jsonl


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-train", action="store_true", help="Evaluate the existing checkpoint only")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs and batch-size must be positive; learning-rate must be > 0")

    data_path = ROOT / "data" / "all_1_100.jsonl"
    checkpoint_path = ROOT / "checkpoints" / "dc_m01_tiny.pt"
    logs_dir = ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    result_path = logs_dir / "rapid_answers.jsonl"
    error_path = logs_dir / "rapid_errors.jsonl"
    errors: list[dict] = []
    results: list[dict] = []
    started = time.perf_counter()
    torch.set_num_threads(1)

    if not data_path.exists():
        print("Dataset 1-100 missing; generating it now.")
        from src.numeric_data import write_numeric_dataset
        write_numeric_dataset(ROOT / "data/train.jsonl", ROOT / "data/valid.jsonl", data_path)

    if not args.skip_train:
        command = [
            sys.executable, str(ROOT / "src" / "train_sft.py"),
            "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
            "--learning-rate", str(args.learning_rate), "--seed", str(args.seed),
        ]
        print("FAST TRAIN:", " ".join(command))
        try:
            train = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=900, check=False)
            if train.stdout:
                print(train.stdout, end="" if train.stdout.endswith("\n") else "\n")
            if train.stderr:
                print(train.stderr, file=sys.stderr, end="" if train.stderr.endswith("\n") else "\n")
            if train.returncode != 0:
                errors.append({"stage": "training", "returncode": train.returncode, "stderr": train.stderr[-4000:]})
                write_jsonl(error_path, errors)
                print(f"Training failed; details: {error_path}")
                return train.returncode or 1
        except subprocess.TimeoutExpired as exc:
            errors.append({"stage": "training", "error": "timeout", "timeout_seconds": 900, "detail": str(exc)})
            write_jsonl(error_path, errors)
            print(f"Training timed out; details: {error_path}")
            return 2
        except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            errors.append({"stage": "training", "error": type(exc).__name__, "detail": str(exc), "traceback": traceback.format_exc()})
            write_jsonl(error_path, errors)
            print(f"Training exception captured; details: {error_path}")
            return 2

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
        model = TinyCharGRU(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
    except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
        errors.append({"stage": "checkpoint_load", "error": type(exc).__name__, "detail": str(exc), "traceback": traceback.format_exc()})
        write_jsonl(error_path, errors)
        print(f"Checkpoint load failed; details: {error_path}")
        return 3

    rows = read_jsonl(data_path)
    correct = 0
    for index, row in enumerate(rows, 1):
        try:
            prediction = model.generate(row["prompt"], tokenizer, max_new_tokens=8).strip()
            expected = row["completion"].strip()
            matched = prediction == expected
            correct += int(matched)
            results.append({"index": index, "prompt": row["prompt"], "expected": expected, "predicted": prediction, "exact_match": matched, "error": None if matched else "exact_match_mismatch"})
            if not matched:
                errors.append({"stage": "evaluation", "index": index, "prompt": row["prompt"], "expected": expected, "predicted": prediction, "error": "exact_match_mismatch"})
        except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            error = {"stage": "inference", "index": index, "prompt": row.get("prompt"), "error": type(exc).__name__, "detail": str(exc), "traceback": traceback.format_exc()}
            errors.append(error)
            results.append({"index": index, "prompt": row.get("prompt"), "expected": row.get("completion"), "predicted": None, "exact_match": False, "error": f"{type(exc).__name__}: {exc}"})
        if index % 10 == 0 or index == len(rows):
            print(f"Answers processed: {index}/{len(rows)} | exact-match so far: {correct}/{index} | errors: {len(errors)}")

    write_jsonl(result_path, results)
    write_jsonl(error_path, errors)
    elapsed = time.perf_counter() - started
    print(f"\nRapid loop complete: {len(results)} prompts in {elapsed:.2f}s ({len(results)/max(elapsed, 1e-9):.2f} prompts/s wall-clock)")
    print(f"Exact match: {correct}/{len(results)} ({100.0*correct/max(len(results), 1):.1f}%)")
    print(f"Captured errors: {len(errors)}")
    print(f"Answer log: {result_path}")
    print(f"Error log: {error_path}")
    print("Note: caught exceptions are logged; wrong answers are recorded as evaluation failures, not Python exceptions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
