"""Train a small non-autoregressive policy head over a frozen TinyCharGRU encoder."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ai.native.generation_policy_head import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    GenerationPolicyHead,
    encode_policy_label,
    policy_head_metadata,
)
from src.ai.native.model import SEP_ID, CharTokenizer, TinyCharGRU


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_split(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number} must be a JSON object")  # noqa: TRY004 -- keep dataset validation error API.
        prompt = row.get("prompt")
        label = row.get("target_mode")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path}:{line_number} has an empty prompt")
        if len(prompt) > 32768:
            raise ValueError(f"{path}:{line_number} prompt exceeds 32 KiB")
        encode_policy_label(label)
        task_family = row.get("task_family")
        if not isinstance(task_family, str) or not task_family.strip():
            raise ValueError(f"{path}:{line_number} has no task_family")
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError(f"{path}:{line_number} has no sample_id")
        rows.append({
            "prompt": prompt,
            "label": label,
            "sample_id": sample_id,
            "task_family": task_family,
        })
    if not rows:
        raise ValueError(f"dataset split is empty: {path}")
    sample_ids = [row["sample_id"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"duplicate sample_id in dataset split: {path}")
    if {row["label"] for row in rows} != {"allow_repetition", "prefer_progress"}:
        raise ValueError(f"dataset split must contain both generation policy classes: {path}")
    return rows


def _encode_features(
    model: TinyCharGRU,
    head: GenerationPolicyHead,
    tokenizer: CharTokenizer,
    rows: list[dict[str, Any]],
    *,
    batch_size: int,
    max_input_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    sequences = []
    labels = []
    for row in rows:
        token_ids = tokenizer.encode(row["prompt"]) + [SEP_ID]
        if len(token_ids) > max_input_tokens:
            raise ValueError(
                f"sample {row.get('sample_id')} uses {len(token_ids)} tokens; "
                f"max_input_tokens={max_input_tokens}"
            )
        sequences.append(torch.tensor(token_ids, dtype=torch.long))
        labels.append(encode_policy_label(row["label"]))

    feature_batches = []
    model.eval()
    head.eval()
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch = pad_sequence(
                sequences[start:start + batch_size],
                batch_first=True,
                padding_value=0,
            )
            features = head.encode_shared_features(model, batch)
            feature_batches.append(features.cpu())
    return torch.cat(feature_batches, dim=0), torch.tensor(labels, dtype=torch.long)


def _metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict[str, Any]:
    predictions = logits.argmax(dim=1)
    confusion = torch.zeros((2, 2), dtype=torch.int64)
    for target, prediction in zip(targets.tolist(), predictions.tolist(), strict=True):
        confusion[target, prediction] += 1
    per_class = []
    for index in range(2):
        true_positive = int(confusion[index, index])
        false_positive = int(confusion[:, index].sum() - true_positive)
        false_negative = int(confusion[index, :].sum() - true_positive)
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        per_class.append({"precision": precision, "recall": recall, "f1": f1})
    return {
        "accuracy": float((predictions == targets).float().mean().item()),
        "macro_f1": sum(item["f1"] for item in per_class) / 2,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "examples": int(targets.numel()),
    }


def _evaluate(head: GenerationPolicyHead, features: torch.Tensor, targets: torch.Tensor) -> tuple[float, dict[str, Any]]:
    head.eval()
    with torch.no_grad():
        logits = head.forward_features(features)
        loss = float(F.cross_entropy(logits, targets).item())
    return loss, _metrics(logits, targets)


def train(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    def resolve_path(value: str) -> Path:
        path = Path(value).expanduser()
        return path.resolve() if path.is_absolute() else (ROOT / path).resolve()

    base_path = resolve_path(args.base_checkpoint)
    dataset_dir = resolve_path(args.dataset_dir)
    output_path = resolve_path(args.output)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite candidate head: {output_path}")
    if not base_path.is_file():
        raise FileNotFoundError(base_path)

    checkpoint = torch.load(base_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("model_type") != "tiny_char_gru":
        raise ValueError("base checkpoint must be a TinyCharGRU checkpoint")
    tokenizer_vocab = checkpoint.get("tokenizer_vocab")
    model_config = checkpoint.get("model_config")
    if not isinstance(tokenizer_vocab, list) or not isinstance(model_config, dict):
        raise ValueError("base checkpoint is missing tokenizer/model configuration")  # noqa: TRY004 -- invalid checkpoint contract.
    tokenizer = CharTokenizer.from_vocab(tokenizer_vocab)
    model = TinyCharGRU(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.requires_grad_(False)
    model.eval()

    rows = {
        split: _read_split(dataset_dir / f"{split}.jsonl")
        for split in ("train", "valid", "test")
    }
    family_sets = {
        split: {row.get("task_family") for row in rows[split] if row.get("task_family") is not None}
        for split in rows
    }
    if family_sets["train"] & family_sets["valid"] or family_sets["train"] & family_sets["test"] or family_sets["valid"] & family_sets["test"]:
        raise ValueError("task families leak across train/valid/test splits")

    head = GenerationPolicyHead(
        hidden_dim=model.gru.hidden_size,
        confidence_threshold=args.confidence_threshold,
    )
    features = {}
    targets = {}
    for split in ("train", "valid", "test"):
        features[split], targets[split] = _encode_features(
            model,
            head,
            tokenizer,
            rows[split],
            batch_size=args.batch_size,
            max_input_tokens=args.max_input_tokens,
        )

    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    generator = torch.Generator().manual_seed(args.seed)
    best_state = None
    best_key = (-1.0, float("inf"))
    best_epoch = 0
    stale_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        head.train()
        permutation = torch.randperm(len(targets["train"]), generator=generator)
        loss_sum = 0.0
        examples = 0
        for start in range(0, len(permutation), args.batch_size):
            indices = permutation[start:start + args.batch_size]
            batch_features = features["train"][indices]
            batch_targets = targets["train"][indices]
            optimizer.zero_grad(set_to_none=True)
            logits = head.forward_features(batch_features)
            loss = F.cross_entropy(logits, batch_targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(indices)
            examples += len(indices)

        valid_loss, valid_metrics = _evaluate(head, features["valid"], targets["valid"])
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(1, examples),
            "valid_loss": valid_loss,
            "valid_accuracy": valid_metrics["accuracy"],
            "valid_macro_f1": valid_metrics["macro_f1"],
        }
        history.append(row)
        key = (valid_metrics["accuracy"], -valid_loss)
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in head.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("policy-head training did not produce a checkpoint")
    head.load_state_dict(best_state)
    test_loss, test_metrics = _evaluate(head, features["test"], targets["test"])
    valid_loss, valid_metrics = _evaluate(head, features["valid"], targets["valid"])

    base_hash = _sha256(base_path)
    metadata = policy_head_metadata(
        base_checkpoint_sha256=base_hash,
        tokenizer_vocab=tokenizer_vocab,
    )
    metadata["confidence_threshold"] = args.confidence_threshold
    metadata["dataset_fingerprints"] = {
        split: _sha256(dataset_dir / f"{split}.jsonl")
        for split in ("train", "valid", "test")
    }
    metadata["base_checkpoint_path"] = str(base_path)
    metadata["feature_extraction"] = "frozen_shared_gru_once_per_split"
    metadata["promotion_status"] = "candidate_only"

    artifact = {
        "model_type": "tiny_char_gru_generation_policy_head",
        "metadata": metadata,
        "head_config": {
            "hidden_dim": model.gru.hidden_size,
            "confidence_threshold": args.confidence_threshold,
        },
        "head_state_dict": head.state_dict(),
        "metrics": {
            "best_epoch": best_epoch,
            "validation_loss": valid_loss,
            "validation": valid_metrics,
            "test_loss": test_loss,
            "test": test_metrics,
        },
        "training": {
            "epochs_requested": args.epochs,
            "epochs_completed": len(history),
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "early_stopping_patience": args.patience,
            "history": history,
            "split_rows": {split: len(rows[split]) for split in rows},
            "split_task_families": {split: sorted(family_sets[split]) for split in rows},
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(artifact, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, output_path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)

    return {
        "candidate_path": str(output_path),
        "base_model_mutated": False,
        "promotion_status": "candidate_only",
        "best_epoch": best_epoch,
        "validation": valid_metrics,
        "test": test_metrics,
        "metadata": metadata,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--base-checkpoint", default=None)
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-input-tokens", type=int, default=None)
    parser.add_argument("--confidence-threshold", type=float, default=None)
    args = parser.parse_args()

    defaults = {
        "dataset_dir": "data/demonstrations/generation_policy_v1",
        "output": "learning/candidates/generation_policy_head_v1.pt",
        "epochs": 100,
        "batch_size": 32,
        "learning_rate": 0.005,
        "weight_decay": 0.0001,
        "patience": 12,
        "seed": 20261115,
        "max_input_tokens": 4096,
        "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
    }
    configured = {}
    if args.config:
        config_path = Path(args.config).expanduser()
        if not config_path.is_absolute():
            config_path = ROOT / config_path
        configured = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(configured, dict):
            parser.error("experiment config must be a JSON object")
        allowed = {"base_checkpoint", *defaults}
        unknown = set(configured) - allowed
        if unknown:
            parser.error(f"unsupported experiment config fields: {sorted(unknown)}")
    for name, default in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, configured.get(name, default))
    if args.base_checkpoint is None:
        args.base_checkpoint = configured.get("base_checkpoint")
    if not isinstance(args.base_checkpoint, str) or not args.base_checkpoint.strip():
        parser.error("--base-checkpoint or config.base_checkpoint is required")
    for name, minimum in (("epochs", 1), ("batch_size", 1), ("patience", 1), ("max_input_tokens", 1)):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            parser.error(f"{name} must be an integer >= {minimum}")
    if not 0.0 < args.learning_rate <= 1.0 or not 0.0 <= args.weight_decay <= 1.0:
        parser.error("learning rate and weight decay are outside supported bounds")
    if not 0.5 < args.confidence_threshold < 1.0:
        parser.error("--confidence-threshold must be between 0.5 and 1.0")
    result = train(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
