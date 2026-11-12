"""Compare uniform replay, fast source-evidence weights, and verified-proxy meta weights.

This is a controlled synthetic source-quality stress test over the project's
random numeric split. Source histories are simulated independently of current
labels. The benchmark never writes to the active model checkpoint or source data.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.ai.native.model import EOS_ID, SEP_ID, CharTokenizer, TinyCharGRU
from src.ai.native.online_learning import OnlineLearningController
from src.foundations.learning.evidence_weighting import (
    SourceReliabilityLedger,
    estimate_fast_evidence_weights,
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError(f"empty dataset: {path}")
    return rows


def encode_batch(rows: list[dict[str, str]], tokenizer: CharTokenizer):
    encoded = []
    for row in rows:
        prefix = tokenizer.encode(row["prompt"]) + [SEP_ID]
        completion = tokenizer.encode(row["completion"]) + [EOS_ID]
        sequence = prefix + completion
        encoded.append((sequence[:-1], sequence[1:], len(prefix) - 1))
    width = max(len(item[0]) for item in encoded)
    inputs = torch.zeros((len(encoded), width), dtype=torch.long)
    targets = torch.zeros((len(encoded), width), dtype=torch.long)
    mask = torch.zeros((len(encoded), width), dtype=torch.bool)
    for index, (input_ids, target_ids, first_target) in enumerate(encoded):
        inputs[index, :len(input_ids)] = torch.tensor(input_ids)
        targets[index, :len(target_ids)] = torch.tensor(target_ids)
        mask[index, first_target:len(input_ids)] = True
    return inputs, targets, mask


def evaluate(model, rows, tokenizer) -> dict[str, float | int]:
    model.eval()
    inputs, targets, mask = encode_batch(rows, tokenizer)
    with torch.no_grad():
        logits = model(inputs)
        token_losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).reshape_as(targets)
        loss = float(
            ((token_losses * mask).sum() / mask.sum().clamp_min(1)).item()
        )
        predictions = [
            model.generate(row["prompt"], tokenizer, max_new_tokens=8).strip()
            for row in rows
        ]
    exact = sum(
        prediction == row["completion"]
        for prediction, row in zip(predictions, rows)
    )
    return {
        "loss": loss,
        "exact": exact,
        "count": len(rows),
        "accuracy": exact / len(rows),
    }


def make_ledger() -> SourceReliabilityLedger:
    ledger = SourceReliabilityLedger()
    # Simulated prior reviews, independent from the benchmark's corrupted rows.
    for index in range(40):
        ledger.observe(
            "teacher-a::v1",
            f"history-a-{index}",
            correct=index < 38,
            verifier_id="synthetic-independent-review",
        )
        ledger.observe(
            "teacher-b::v1",
            f"history-b-{index}",
            correct=index < 22,
            verifier_id="synthetic-independent-review",
        )
    return ledger


def make_source_grouped_training(
    clean_rows: list[dict[str, str]],
    seed: int,
) -> tuple[list[dict], dict[str, dict[str, int]]]:
    rng = random.Random(seed)
    rows = copy.deepcopy(clean_rows)
    counts = {
        "teacher-a": {"rows": 0, "corrupted": 0},
        "teacher-b": {"rows": 0, "corrupted": 0},
    }
    for index, row in enumerate(rows):
        source = "teacher-a" if index % 2 == 0 else "teacher-b"
        rate = 0.05 if source == "teacher-a" else 0.45
        counts[source]["rows"] += 1
        if rng.random() < rate:
            value = int(row["completion"])
            row["completion"] = str(((value + 36) % 100) + 1)
            counts[source]["corrupted"] += 1
        row["evidence"] = [{
            "evidence_id": f"benchmark-{seed}-{index}",
            "source_id": f"{source}::v1",
            "correlation_group": source,
            "support": 1,
        }]
    return rows, counts


def run_variant(
    *,
    seed: int,
    steps: int,
    train_rows: list[dict],
    proxy_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    tokenizer: CharTokenizer,
    initial_state: dict[str, torch.Tensor],
    ledger: SourceReliabilityLedger,
    variant: str,
) -> dict:
    model = TinyCharGRU(tokenizer.vocab_size, embedding_dim=32, hidden_dim=64)
    model.load_state_dict(copy.deepcopy(initial_state))
    model.eval()
    initial = evaluate(model, test_rows, tokenizer)
    ordered = list(train_rows)
    random.Random(seed).shuffle(ordered)

    def update_once(index: int):
        current = ordered[index]
        replay = [
            ordered[(index + offset) % len(ordered)]
            for offset in range(1, min(9, len(ordered)))
        ]
        kwargs = {
            "replay_examples": [
                {"prompt": row["prompt"], "completion": row["completion"]}
                for row in replay
            ]
        }
        if variant == "fast_evidence":
            weighting = estimate_fast_evidence_weights(
                [current, *replay], ledger
            )
            kwargs["evidence_weights"] = weighting["weights"]
        elif variant == "verified_meta":
            kwargs["verified_meta_examples"] = proxy_rows
        return current, kwargs

    with tempfile.TemporaryDirectory(prefix="dcm-source-ab-") as directory:
        checkpoint = Path(directory) / "candidate.pt"

        def save_initial():
            torch.save({
                "format_version": 1,
                "model_type": "tiny_char_gru",
                "model_config": {
                    "vocab_size": tokenizer.vocab_size,
                    "embedding_dim": 32,
                    "hidden_dim": 64,
                    "attention_io_mode": False,
                },
                "tokenizer_vocab": tokenizer.id_to_char,
                "model_state_dict": model.state_dict(),
                "metrics": {"source": "evidence_weighting_source_ab_benchmark"},
            }, checkpoint)

        save_initial()
        learner = OnlineLearningController(
            model, tokenizer, checkpoint, learning_rate=1e-3
        )

        # Warm each route once, restore the same initial parameters, and exclude
        # startup/first-kernel cost from the measured update interval.
        warm_current, warm_kwargs = update_once(0)
        learner.learn(warm_current["prompt"], warm_current["completion"], **warm_kwargs)
        model.load_state_dict(copy.deepcopy(initial_state))
        learner.updates = 0
        model.eval()
        save_initial()

        accepted = 0
        spreads = []
        started = time.perf_counter()
        for step in range(steps):
            index = step % len(ordered)
            current, kwargs = update_once(index)
            result = learner.learn(
                current["prompt"], current["completion"], **kwargs
            )
            weighting = result.get("sample_weighting", {})
            accepted += int(bool(weighting.get("used")))
            weights = weighting.get("weights") or []
            if weights:
                spreads.append(max(weights) - min(weights))
        elapsed = time.perf_counter() - started
        final = evaluate(model, test_rows, tokenizer)

    return {
        "variant": variant,
        "seed": seed,
        "steps": steps,
        "initial": initial,
        "final": final,
        "accepted_weight_updates": accepted,
        "mean_weight_spread": statistics.fmean(spreads) if spreads else 0.0,
        "elapsed_seconds": elapsed,
        "test_loss_improvement_per_second": (
            (initial["loss"] - final["loss"]) / elapsed if elapsed > 0 else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument(
        "--output",
        default="reports/evidence_weighting_source_ab_2026-11-06.json",
    )
    args = parser.parse_args()
    if not 1 <= args.seeds <= 10 or not 1 <= args.steps <= 100:
        raise ValueError("seeds must be 1-10 and steps must be 1-100")

    torch.set_num_threads(1)
    clean_train = read_rows(ROOT / "data/train_random_holdout.jsonl")
    holdout = read_rows(ROOT / "data/valid_random_holdout.jsonl")
    proxy_rows, test_rows = holdout[::2], holdout[1::2]
    if not proxy_rows or not test_rows:
        raise ValueError("holdout must split into separate proxy and test rows")
    tokenizer = CharTokenizer.from_texts(
        row["prompt"] + row["completion"]
        for row in clean_train + holdout
    )
    ledger = make_ledger()
    outputs = []
    source_quality = {
        "teacher-a": ledger.snapshot("teacher-a::v1"),
        "teacher-b": ledger.snapshot("teacher-b::v1"),
    }

    for seed in range(20261110, 20261110 + args.seeds):
        train_rows, corruption = make_source_grouped_training(clean_train, seed)
        torch.manual_seed(seed)
        initial_model = TinyCharGRU(
            tokenizer.vocab_size, embedding_dim=32, hidden_dim=64
        )
        initial_state = copy.deepcopy(initial_model.state_dict())
        for variant in ("uniform_replay", "fast_evidence", "verified_meta"):
            result = run_variant(
                seed=seed,
                steps=args.steps,
                train_rows=train_rows,
                proxy_rows=proxy_rows,
                test_rows=test_rows,
                tokenizer=tokenizer,
                initial_state=initial_state,
                ledger=ledger,
                variant=variant,
            )
            outputs.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)

    aggregates = {}
    for variant in ("uniform_replay", "fast_evidence", "verified_meta"):
        rows = [item for item in outputs if item["variant"] == variant]
        aggregates[variant] = {
            "mean_final_test_loss": statistics.fmean(
                item["final"]["loss"] for item in rows
            ),
            "mean_final_test_accuracy": statistics.fmean(
                item["final"]["accuracy"] for item in rows
            ),
            "mean_elapsed_seconds": statistics.fmean(
                item["elapsed_seconds"] for item in rows
            ),
            "mean_loss_improvement_per_second": statistics.fmean(
                item["test_loss_improvement_per_second"] for item in rows
            ),
            "mean_accepted_weight_updates": statistics.fmean(
                item["accepted_weight_updates"] for item in rows
            ),
        }
    result = {
        "dataset": {
            "train_rows": len(clean_train),
            "proxy_rows": len(proxy_rows),
            "untouched_test_rows": len(test_rows),
            "source_quality_history": source_quality,
            "synthetic_corruption_by_source": corruption,
        },
        "outputs": outputs,
        "aggregates": aggregates,
        "interpretation": (
            "Synthetic source-grouped noisy-label stress test only. Historical "
            "source quality is simulated and must not be treated as real teacher "
            "reliability. The result does not establish general learning speed."
        ),
    }
    output_path = ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(output_path),
        "aggregates": aggregates,
        "synthetic_corruption_by_source": corruption,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
