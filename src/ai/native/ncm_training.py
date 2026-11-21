"""Reproducible two-stage NCM candidate training with family-held-out data gates.

This module never promotes checkpoints or mutates the default model. It writes
only candidate artifacts under the user-selected experiment directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_

from src.ai.native.model import EOS_ID, PAD_ID, ByteTokenizer
from src.ai.native.ncm_data import validate_ncm_splits
from src.ai.native.ncm_models import (
    DEFAULT_LEVEL_FRACTIONS,
    MultiscaleResidualVQCodec,
    SharedGRUHierarchicalGenerator,
    byte_tokenizer_identity,
    corrupt_discrete_codes,
    hierarchical_code_loss,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(dict(payload), stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(dict(payload), temporary)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _set_seeds(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    if not isinstance(state, Mapping) or "python" not in state or "torch_cpu" not in state:
        raise ValueError("checkpoint RNG state is incomplete")
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _code_revision(args: argparse.Namespace) -> str:
    value = getattr(args, "code_revision", None)
    if not isinstance(value, str) or not value.strip() or value == "working-tree-unrecorded":
        raise ValueError("an explicit immutable --code-revision is required for NCM training")
    if len(value) > 128:
        raise ValueError("code_revision must be at most 128 characters")
    return value.strip()


def _step_limit(args: argparse.Namespace) -> int | None:
    value = getattr(args, "max_steps", None)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("max_steps must be a positive integer when provided")
    return value


def _validate_training_options(config: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(config)
    for name, default in (
        ("sequence_length", 512), ("batch_size", 4), ("epochs", 1),
        ("seed", 42), ("checkpoint_interval_steps", 1),
    ):
        raw = value.get(name, default)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
            raise ValueError(f"{name} must be a positive integer")
        value[name] = raw
    for name, default in (("learning_rate", 0.001), ("weight_decay", 0.01), ("max_grad_norm", 1.0)):
        raw = value.get(name, default)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)) or raw < 0:
            raise ValueError(f"{name} must be finite and non-negative")
        value[name] = float(raw)
    if value["learning_rate"] <= 0 or value["max_grad_norm"] <= 0:
        raise ValueError("learning_rate and max_grad_norm must be > 0")
    if value["sequence_length"] < 32:
        raise ValueError("sequence_length must be at least 32 bytes for multiscale encoding")
    return value


def _encode_rows(
    rows: Sequence[Mapping[str, Any]], *, sequence_length: int,
    tokenizer: ByteTokenizer,
) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.full((len(rows), sequence_length), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(rows), sequence_length), dtype=torch.bool)
    for index, row in enumerate(rows):
        encoded = tokenizer.encode(str(row["text"]))
        if len(encoded) < sequence_length:
            encoded.append(EOS_ID)
        encoded = encoded[:sequence_length]
        if not encoded:
            raise ValueError("NCM rows cannot encode to an empty byte sequence")
        ids[index, :len(encoded)] = torch.tensor(encoded, dtype=torch.long)
        mask[index, :len(encoded)] = True
    return ids, mask


def _batches(
    tensors: tuple[torch.Tensor, torch.Tensor], *, batch_size: int,
    indices: Sequence[int], device: torch.device,
):
    ids, mask = tensors
    for offset in range(0, len(indices), batch_size):
        batch = torch.tensor(indices[offset:offset + batch_size], dtype=torch.long)
        yield ids.index_select(0, batch).to(device), mask.index_select(0, batch).to(device)


def _load_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read NCM config: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("NCM config must be a JSON object")
    return value


def _codec_config(config: Mapping[str, Any], *, sequence_length: int) -> dict[str, Any]:
    values = dict(config.get("codec", {}))
    values.setdefault("vocab_size", ByteTokenizer().vocab_size)
    values.setdefault("latent_dim", 128)
    values.setdefault("codebook_sizes", 512)
    values.setdefault("level_fractions", list(DEFAULT_LEVEL_FRACTIONS))
    values.setdefault("compression_factor", 4)
    values.setdefault("commitment_beta", 0.25)
    values.setdefault("nested_dropout", True)
    values.setdefault("pad_id", PAD_ID)
    values.setdefault("max_sequence_length", sequence_length)
    if (isinstance(values["max_sequence_length"], bool)
            or not isinstance(values["max_sequence_length"], int)
            or values["max_sequence_length"] < sequence_length):
        raise ValueError("codec.max_sequence_length must be >= training sequence_length")
    values["level_fractions"] = tuple(values["level_fractions"])
    return values


def _model_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _load_splits(args: argparse.Namespace):
    return validate_ncm_splits(args.train_jsonl, args.valid_jsonl, args.test_jsonl)


def _prepare_dataset(rows: Mapping[str, list[dict[str, Any]]], sequence_length: int):
    tokenizer = ByteTokenizer()
    tensors = {
        split: _encode_rows(split_rows, sequence_length=sequence_length, tokenizer=tokenizer)
        for split, split_rows in rows.items()
    }
    return tokenizer, tensors


def _evaluate_codec(
    model: MultiscaleResidualVQCodec,
    tensors: tuple[torch.Tensor, torch.Tensor],
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_reconstruction = 0.0
    total_tokens = 0
    correct_tokens = 0
    batches = 0
    with torch.no_grad():
        indices = list(range(tensors[0].shape[0]))
        for ids, mask in _batches(tensors, batch_size=batch_size, indices=indices, device=device):
            result = model(ids, attention_mask=mask, level_cutoff=model.level_count)
            valid = mask
            predicted = result["logits"].argmax(dim=-1)
            correct_tokens += int(((predicted == ids) & valid).sum().item())
            total_tokens += int(valid.sum().item())
            total_loss += float(result["loss"].item())
            total_reconstruction += float(result["reconstruction_loss"].item())
            batches += 1
    return {
        "loss": total_loss / max(1, batches),
        "reconstruction_loss": total_reconstruction / max(1, batches),
        "token_accuracy": correct_tokens / max(1, total_tokens),
        "evaluated_tokens": float(total_tokens),
    }


def _save_training_state(
    path: Path,
    *,
    phase: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: Mapping[str, Any],
    corpus_manifest: Mapping[str, Any],
    epoch: int,
    batch_cursor: int,
    permutation: Sequence[int],
    global_step: int,
    metrics: Sequence[Mapping[str, Any]],
    extra: Mapping[str, Any] | None = None,
) -> None:
    state = {
        "schema_version": 1,
        "phase": phase,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": dict(config),
        "corpus_fingerprint": corpus_manifest["corpus_fingerprint"],
        "corpus_manifest": dict(corpus_manifest),
        "epoch": epoch,
        "batch_cursor": batch_cursor,
        "permutation": list(permutation),
        "global_step": global_step,
        "metrics": list(metrics),
        "rng_state": _rng_state(),
        "extra": dict(extra or {}),
        "saved_at": time.time(),
    }
    _atomic_torch_save(path, state)


def _restore_training_state(
    path: Path,
    *,
    expected_phase: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    expected_config: Mapping[str, Any],
    corpus_manifest: Mapping[str, Any],
    map_location: torch.device,
) -> dict[str, Any]:
    try:
        state = torch.load(path, map_location=map_location, weights_only=False)
    except Exception as exc:  # noqa: BLE001 - corrupt state must be reported before any update.
        raise ValueError(f"cannot load NCM resume checkpoint: {exc}") from exc
    if not isinstance(state, dict) or state.get("schema_version") != 1:
        raise ValueError("unsupported NCM training checkpoint schema")
    if state.get("phase") != expected_phase:
        raise ValueError("NCM checkpoint phase does not match requested training stage")
    if state.get("corpus_fingerprint") != corpus_manifest["corpus_fingerprint"]:
        raise ValueError("NCM checkpoint corpus fingerprint changed; refusing mismatched resume")
    if state.get("config") != dict(expected_config):
        raise ValueError("NCM training config changed; refusing non-equivalent resume")
    if not isinstance(state.get("permutation"), list) or not isinstance(state.get("metrics"), list):
        raise ValueError("NCM checkpoint sampler/metrics state is invalid")
    if state.get("epoch") < 0 or state.get("batch_cursor") < 0 or state.get("global_step") < 0:
        raise ValueError("NCM checkpoint counters are invalid")
    model.load_state_dict(state["model_state"], strict=True)
    optimizer.load_state_dict(state["optimizer_state"])
    _restore_rng_state(state["rng_state"])
    return state


def train_codec(
    args: argparse.Namespace,
    *,
    raw_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    splits, corpus_manifest = _load_splits(args)
    config = _validate_training_options({**dict(raw_config or {}), **vars(args).get("training_overrides", {})})
    code_revision = _code_revision(args)
    max_steps = _step_limit(args)
    tokenizer, tensors = _prepare_dataset(splits, config["sequence_length"])
    codec_cfg = _codec_config(raw_config or {}, sequence_length=config["sequence_length"])
    if codec_cfg["vocab_size"] != tokenizer.vocab_size:
        raise ValueError("NCM codec vocab_size must match the immutable ByteTokenizer vocabulary")
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_signature = {
        "training": config,
        "codec": {**codec_cfg, "level_fractions": list(codec_cfg["level_fractions"])},
        "tokenizer": byte_tokenizer_identity(),
        "corpus_fingerprint": corpus_manifest["corpus_fingerprint"],
        "code_revision": code_revision,
        "phase": "codec",
    }
    _set_seeds(config["seed"])
    codec = MultiscaleResidualVQCodec(**codec_cfg).to(device)
    optimizer = torch.optim.AdamW(
        codec.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    latest_path = output_dir / "checkpoint_latest.pt"
    start_epoch, cursor, permutation, global_step, metrics = 0, 0, [], 0, []
    if args.resume:
        restored = _restore_training_state(
            latest_path, expected_phase="codec", model=codec, optimizer=optimizer,
            expected_config=config_signature, corpus_manifest=corpus_manifest,
            map_location=device,
        )
        start_epoch = int(restored["epoch"])
        cursor = int(restored["batch_cursor"])
        permutation = list(restored["permutation"])
        global_step = int(restored["global_step"])
        metrics = list(restored["metrics"])

    train_count = len(splits["train"])
    for epoch in range(start_epoch, config["epochs"]):
        codec.train()
        if not permutation:
            order_rng = torch.Generator().manual_seed(config["seed"] + epoch)
            permutation = torch.randperm(train_count, generator=order_rng).tolist()
            cursor = 0
        if len(permutation) != train_count or sorted(permutation) != list(range(train_count)):
            raise ValueError("NCM codec resume sampler permutation is invalid")
        while cursor < train_count:
            selected = permutation[cursor:cursor + config["batch_size"]]
            batch_cursor = cursor + len(selected)
            ids, mask = next(_batches(
                tensors["train"], batch_size=len(selected), indices=selected, device=device
            ))
            step_rng = torch.Generator(device=device).manual_seed(config["seed"] + global_step)
            optimizer.zero_grad(set_to_none=True)
            result = codec(ids, attention_mask=mask, generator=step_rng)
            result["loss"].backward()
            clip_grad_norm_(codec.parameters(), config["max_grad_norm"])
            optimizer.step()
            global_step += 1
            cursor = batch_cursor
            if global_step % config["checkpoint_interval_steps"] == 0 or cursor >= train_count:
                _save_training_state(
                    latest_path, phase="codec", model=codec, optimizer=optimizer,
                    config=config_signature, corpus_manifest=corpus_manifest,
                    epoch=epoch, batch_cursor=cursor, permutation=permutation,
                    global_step=global_step, metrics=metrics,
                )
            if max_steps is not None and global_step >= max_steps:
                _save_training_state(
                    latest_path, phase="codec", model=codec, optimizer=optimizer,
                    config=config_signature, corpus_manifest=corpus_manifest,
                    epoch=epoch, batch_cursor=cursor, permutation=permutation,
                    global_step=global_step, metrics=metrics,
                )
                return {"status": "interrupted", "phase": "codec",
                        "checkpoint": str(latest_path), "global_step": global_step,
                        "candidate_ready": False, "resumable": True}
        validation = _evaluate_codec(
            codec, tensors["valid"], batch_size=config["batch_size"], device=device
        )
        metrics.append({"epoch": epoch + 1, "global_step": global_step, "validation": validation})
        cursor, permutation = 0, []
        _save_training_state(
            latest_path, phase="codec", model=codec, optimizer=optimizer,
            config=config_signature, corpus_manifest=corpus_manifest,
            epoch=epoch + 1, batch_cursor=0, permutation=[],
            global_step=global_step, metrics=metrics,
        )
    codec_path = output_dir / "codec_candidate.pt"
    _atomic_torch_save(codec_path, {
        "schema_version": 1,
        "phase": "codec_candidate",
        "codec_config": config_signature["codec"],
        "codec_state": codec.state_dict(),
        "tokenizer": config_signature["tokenizer"],
        "corpus_fingerprint": corpus_manifest["corpus_fingerprint"],
        "corpus_manifest": corpus_manifest,
        "code_revision": code_revision,
        "metrics": metrics,
        "global_step": global_step,
    })
    manifest = {
        "schema_version": 1,
        "phase": "codec_candidate",
        "checkpoint": codec_path.name,
        "checkpoint_sha256": _sha256(codec_path),
        "codec_config": config_signature["codec"],
        "tokenizer": config_signature["tokenizer"],
        "corpus_fingerprint": corpus_manifest["corpus_fingerprint"],
        "corpus_manifest": corpus_manifest,
        "code_revision": code_revision,
        "training_config": config,
        "metrics": metrics,
        "candidate_only": True,
        "promoted": False,
    }
    _atomic_json(output_dir / "run_manifest.json", manifest)
    return {"checkpoint": str(codec_path), "global_step": global_step, "metrics": metrics,
            "candidate_only": True, "code_revision": code_revision,
            "corpus_fingerprint": corpus_manifest["corpus_fingerprint"]}


def _load_frozen_codec(path: Path, *, device: torch.device):
    state = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(state, dict) or state.get("phase") != "codec_candidate" or state.get("schema_version") != 1:
        raise ValueError("codec checkpoint is not a supported NCM candidate")
    if state.get("tokenizer") != byte_tokenizer_identity():
        raise ValueError("codec checkpoint ByteTokenizer identity does not match current tokenizer")
    config = dict(state["codec_config"])
    codec = MultiscaleResidualVQCodec(**config).to(device)
    codec.load_state_dict(state["codec_state"], strict=True)
    codec.freeze()
    return codec, state, _sha256(path)


@torch.no_grad()
def _evaluate_generator(
    generator: SharedGRUHierarchicalGenerator,
    codec: MultiscaleResidualVQCodec,
    tensors: tuple[torch.Tensor, torch.Tensor],
    *,
    batch_size: int,
    device: torch.device,
    corruption_rates: Sequence[float],
    corruption_mode: str,
    seed: int,
    alpha: float,
) -> dict[str, Any]:
    generator.eval()
    total_clean, total_corrupt, batches = 0.0, 0.0, 0
    token_correct, token_count, exact_sequences = 0, 0, 0
    sequence_count = 0
    indices = list(range(tensors[0].shape[0]))
    for batch_idx, (ids, mask) in enumerate(
        _batches(tensors, batch_size=batch_size, indices=indices, device=device)
    ):
        clean_codes = codec.encode_codes(ids, attention_mask=mask)
        clean_logits = generator(clean_codes, codec=codec, sequence_length=ids.shape[1])
        clean_loss, _ = hierarchical_code_loss(clean_logits, clean_codes, alpha=alpha)
        corrupted, _ = corrupt_discrete_codes(
            clean_codes, codebook_sizes=codec.codebook_sizes,
            corruption_rates=corruption_rates, seed=seed + batch_idx,
            mode=corruption_mode,
        )
        corrupted_logits = generator(corrupted, codec=codec, sequence_length=ids.shape[1])
        corrupted_loss, _ = hierarchical_code_loss(corrupted_logits, clean_codes, alpha=alpha)
        generated = generator.generate(
            codec=codec, sequence_length=ids.shape[1], batch_size=ids.shape[0],
            temperature=0.0,
        )
        predicted_tokens = generated["token_ids"]
        token_correct += int(((predicted_tokens == ids) & mask).sum().item())
        token_count += int(mask.sum().item())
        sequence_match = ((predicted_tokens == ids) | ~mask).all(dim=1)
        exact_sequences += int(sequence_match.sum().item())
        sequence_count += int(ids.shape[0])
        total_clean += float(clean_loss.item())
        total_corrupt += float(corrupted_loss.item())
        batches += 1
    return {
        "clean_condition_loss": total_clean / max(1, batches),
        "fixed_corruption_loss": total_corrupt / max(1, batches),
        "generated_token_accuracy": token_correct / max(1, token_count),
        "generated_exact_sequence_accuracy": exact_sequences / max(1, sequence_count),
        "generated_sequences": sequence_count,
        "batches": batches,
    }


def train_generator(
    args: argparse.Namespace,
    *,
    raw_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    splits, corpus_manifest = _load_splits(args)
    config = _validate_training_options({**dict(raw_config or {}), **vars(args).get("training_overrides", {})})
    code_revision = _code_revision(args)
    max_steps = _step_limit(args)
    tokenizer, tensors = _prepare_dataset(splits, config["sequence_length"])
    if tokenizer.vocab_size != ByteTokenizer().vocab_size:
        raise ValueError("generator training requires the immutable ByteTokenizer base path")
    device = torch.device(args.device)
    codec_path = Path(args.codec_checkpoint)
    codec, codec_state, codec_sha = _load_frozen_codec(codec_path, device=device)
    if codec_state["corpus_fingerprint"] != corpus_manifest["corpus_fingerprint"]:
        raise ValueError("generator corpus split must match the frozen codec training lineage")
    ncm_config = dict(raw_config or {})
    generator_cfg = dict(ncm_config.get("generator", {}))
    generator_cfg.setdefault("hidden_dim", 128)
    generator_cfg.setdefault("max_positions", max(codec.code_lengths(config["sequence_length"])))
    generator_cfg.setdefault("position_mode", "parallel")
    position_mode = generator_cfg["position_mode"]
    if position_mode not in {"parallel", "sequential"}:
        raise ValueError("generator.position_mode must be parallel or sequential")
    corruption_rates = generator_cfg.get("corruption_rates", [0.1] * codec.level_count)
    if len(corruption_rates) != codec.level_count:
        raise ValueError("generator corruption_rates must match codec level count")
    corruption_mode = generator_cfg.get("corruption_mode", "replace")
    if corruption_mode not in {"replace", "mask"}:
        raise ValueError("corruption_mode must be replace or mask")
    alpha = float(generator_cfg.get("level_loss_alpha", 1.0))
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("level_loss_alpha must be finite and non-negative")
    if any(not isinstance(rate, (int, float)) or not 0 <= float(rate) <= 1 for rate in corruption_rates):
        raise ValueError("each corruption rate must be within [0, 1]")
    signature = {
        "training": config,
        "generator": {
            **generator_cfg,
            "corruption_rates": [float(x) for x in corruption_rates],
            "corruption_mode": corruption_mode,
            "level_loss_alpha": alpha,
        },
        "codec_sha256": codec_sha,
        "corpus_fingerprint": corpus_manifest["corpus_fingerprint"],
        "tokenizer": byte_tokenizer_identity(),
        "code_revision": code_revision,
        "phase": "generator",
    }
    _set_seeds(config["seed"])
    generator = SharedGRUHierarchicalGenerator(
        latent_dim=codec.latent_dim,
        hidden_dim=int(generator_cfg["hidden_dim"]),
        codebook_sizes=codec.codebook_sizes,
        max_positions=int(generator_cfg["max_positions"]),
        position_mode=position_mode,
    ).to(device)
    optimizer = torch.optim.AdamW(
        generator.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_path = output_dir / "checkpoint_latest.pt"
    start_epoch, cursor, permutation, global_step, metrics = 0, 0, [], 0, []
    if args.resume:
        restored = _restore_training_state(
            latest_path, expected_phase="generator", model=generator, optimizer=optimizer,
            expected_config=signature, corpus_manifest=corpus_manifest,
            map_location=device,
        )
        if restored.get("extra", {}).get("codec_sha256") != codec_sha:
            raise ValueError("frozen codec checkpoint changed since generator resume")
        start_epoch = int(restored["epoch"])
        cursor = int(restored["batch_cursor"])
        permutation = list(restored["permutation"])
        global_step = int(restored["global_step"])
        metrics = list(restored["metrics"])

    train_count = len(splits["train"])
    for epoch in range(start_epoch, config["epochs"]):
        generator.train()
        if not permutation:
            order_rng = torch.Generator().manual_seed(config["seed"] + epoch)
            permutation = torch.randperm(train_count, generator=order_rng).tolist()
            cursor = 0
        if len(permutation) != train_count or sorted(permutation) != list(range(train_count)):
            raise ValueError("NCM generator resume sampler permutation is invalid")
        while cursor < train_count:
            selected = permutation[cursor:cursor + config["batch_size"]]
            batch_cursor = cursor + len(selected)
            ids, mask = next(_batches(
                tensors["train"], batch_size=len(selected), indices=selected, device=device
            ))
            with torch.no_grad():
                clean_codes = codec.encode_codes(ids, attention_mask=mask)
                corrupted_codes, corruption_trace = corrupt_discrete_codes(
                    clean_codes, codebook_sizes=codec.codebook_sizes,
                    corruption_rates=corruption_rates,
                    seed=config["seed"] + global_step, mode=corruption_mode,
                )
            optimizer.zero_grad(set_to_none=True)
            logits = generator(
                corrupted_codes, codec=codec, sequence_length=ids.shape[1]
            )
            loss, loss_detail = hierarchical_code_loss(logits, clean_codes, alpha=alpha)
            loss.backward()
            clip_grad_norm_(generator.parameters(), config["max_grad_norm"])
            optimizer.step()
            global_step += 1
            cursor = batch_cursor
            if global_step % config["checkpoint_interval_steps"] == 0 or cursor >= train_count:
                _save_training_state(
                    latest_path, phase="generator", model=generator, optimizer=optimizer,
                    config=signature, corpus_manifest=corpus_manifest,
                    epoch=epoch, batch_cursor=cursor, permutation=permutation,
                    global_step=global_step, metrics=metrics,
                    extra={"codec_sha256": codec_sha, "last_corruption": corruption_trace,
                           "last_loss_detail": loss_detail},
                )
            if max_steps is not None and global_step >= max_steps:
                _save_training_state(
                    latest_path, phase="generator", model=generator, optimizer=optimizer,
                    config=signature, corpus_manifest=corpus_manifest,
                    epoch=epoch, batch_cursor=cursor, permutation=permutation,
                    global_step=global_step, metrics=metrics,
                    extra={"codec_sha256": codec_sha, "last_corruption": corruption_trace,
                           "last_loss_detail": loss_detail},
                )
                return {"status": "interrupted", "phase": "generator",
                        "checkpoint": str(latest_path), "global_step": global_step,
                        "candidate_ready": False, "resumable": True}
        validation = _evaluate_generator(
            generator, codec, tensors["valid"], batch_size=config["batch_size"],
            device=device, corruption_rates=corruption_rates,
            corruption_mode=corruption_mode, seed=config["seed"] + 1_000_000,
            alpha=alpha,
        )
        metrics.append({"epoch": epoch + 1, "global_step": global_step, "validation": validation})
        cursor, permutation = 0, []
        _save_training_state(
            latest_path, phase="generator", model=generator, optimizer=optimizer,
            config=signature, corpus_manifest=corpus_manifest,
            epoch=epoch + 1, batch_cursor=0, permutation=[],
            global_step=global_step, metrics=metrics,
            extra={"codec_sha256": codec_sha},
        )
    generator_path = output_dir / "generator_candidate.pt"
    _atomic_torch_save(generator_path, {
        "schema_version": 1,
        "phase": "generator_candidate",
        "generator_config": generator.architecture_config(),
        "generator_state": generator.state_dict(),
        "codec_sha256": codec_sha,
        "codec_checkpoint": str(codec_path.resolve()),
        "codec_code_revision": codec_state["code_revision"],
        "code_revision": code_revision,
        "corpus_fingerprint": corpus_manifest["corpus_fingerprint"],
        "corpus_manifest": corpus_manifest,
        "metrics": metrics,
        "global_step": global_step,
        "corruption_policy": signature["generator"],
    })
    manifest = {
        "schema_version": 1,
        "phase": "generator_candidate",
        "checkpoint": generator_path.name,
        "checkpoint_sha256": _sha256(generator_path),
        "codec_sha256": codec_sha,
        "codec_code_revision": codec_state["code_revision"],
        "code_revision": code_revision,
        "corpus_fingerprint": corpus_manifest["corpus_fingerprint"],
        "corpus_manifest": corpus_manifest,
        "training_config": config,
        "generator_config": signature["generator"],
        "metrics": metrics,
        "candidate_only": True,
        "promoted": False,
    }
    _atomic_json(output_dir / "run_manifest.json", manifest)
    return {"checkpoint": str(generator_path), "global_step": global_step, "metrics": metrics,
            "candidate_only": True, "code_revision": code_revision, "codec_sha256": codec_sha}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train NCM byte codec or frozen-codec shared-GRU generator")
    sub = parser.add_subparsers(dest="phase", required=True)
    for phase in ("codec", "generator"):
        command = sub.add_parser(phase)
        command.add_argument("--train-jsonl", required=True)
        command.add_argument("--valid-jsonl", required=True)
        command.add_argument("--test-jsonl", required=True)
        command.add_argument("--output-dir", required=True)
        command.add_argument("--config")
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        command.add_argument("--resume", action="store_true")
        command.add_argument("--codec-checkpoint", required=(phase == "generator"))
        command.add_argument("--code-revision", default=os.environ.get("DCM_CODE_REVISION"),
                             help="required immutable source commit/revision for artifact provenance")
        command.add_argument("--max-steps", type=int, default=None,
                             help="optional per-invocation interruption point; resume with the same config")
        command.set_defaults(training_overrides={})
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = _load_config(args.config)
    result = train_codec(args, raw_config=config) if args.phase == "codec" else train_generator(args, raw_config=config)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
