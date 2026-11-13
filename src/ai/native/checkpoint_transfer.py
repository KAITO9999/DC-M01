"""Vocabulary-safe transfer of TinyCharGRU checkpoints into expanded char vocabularies."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch

from src.ai.native.model import SPECIAL_COUNT, ByteTokenizer, CharTokenizer
from src.foundations.runtime.feature_freeze import FeatureFreezeController


def extend_tokenizer(
    train_rows: list[dict[str, Any]],
    previous_vocab: list[str],
) -> CharTokenizer:
    if not isinstance(previous_vocab, list) or previous_vocab[:SPECIAL_COUNT] != [
        "<pad>", "<eos>", "<sep>", "<unk>"
    ]:
        raise ValueError("initial checkpoint has an incompatible tokenizer vocabulary")
    texts = [text for row in train_rows for text in (row["prompt"], row["completion"])]
    texts.extend(previous_vocab[SPECIAL_COUNT:])
    return CharTokenizer.from_texts(texts)


def transfer_checkpoint(
    model,
    tokenizer: CharTokenizer | ByteTokenizer,
    checkpoint_path: str | Path,
    *,
    expected_attention_io_mode: bool | None = None,
    freeze_policy: FeatureFreezeController | None = None,
) -> dict[str, Any]:
    policy = freeze_policy or FeatureFreezeController()
    policy.require_enabled("model.student_training")
    policy.require_enabled("model.weight_mutation")
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"initial checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("model_type") != "tiny_char_gru":
        raise ValueError("initial checkpoint is not a TinyCharGRU model")
    old_config = checkpoint.get("model_config")
    old_vocab = checkpoint.get("tokenizer_vocab")
    old_state = checkpoint.get("model_state_dict")
    if not isinstance(old_config, dict) or not isinstance(old_vocab, list) or not isinstance(old_state, dict):
        raise ValueError("initial checkpoint is missing model_config, tokenizer_vocab or state_dict")  # noqa: TRY004 -- malformed checkpoint is a value-validation failure.
    if old_vocab[:SPECIAL_COUNT] != ["<pad>", "<eos>", "<sep>", "<unk>"]:
        raise ValueError("initial checkpoint has an incompatible special-token layout")
    if int(old_config.get("embedding_dim", -1)) != int(model.embedding.embedding_dim):
        raise ValueError("embedding_dim differs from the active checkpoint")
    if int(old_config.get("hidden_dim", -1)) != int(model.gru.hidden_size):
        raise ValueError("hidden_dim differs from the active checkpoint")
    old_attention = bool(old_config.get("attention_io_mode", False))
    if expected_attention_io_mode is not None and old_attention != expected_attention_io_mode:
        raise ValueError("attention_io_mode differs from the active checkpoint")
    if bool(model.attention_io_mode) != old_attention:
        raise ValueError("new model attention_io_mode differs from the active checkpoint")
    old_moe_enabled = bool(old_config.get("latent_moe_enabled", False))
    new_moe_enabled = bool(getattr(model, "latent_moe_enabled", False))
    if old_moe_enabled and not new_moe_enabled:
        raise ValueError("cannot silently drop trained latent experts during checkpoint transfer")

    target_state = model.state_dict()
    copied_parameters = []
    newly_initialized_parameters = []
    old_map = {char: index for index, char in enumerate(old_vocab)}
    new_map = tokenizer.char_to_id
    if isinstance(tokenizer, ByteTokenizer):
        token_pairs = [(token, token_id) for token, token_id in old_map.items() if token in new_map]
        for token, old_id in old_map.items():
            if old_id < SPECIAL_COUNT:
                continue
            encoded = token.encode("utf-8")
            if len(encoded) == 1:
                byte_token = f"<0x{encoded[0]:02X}>"
                if byte_token in new_map:
                    token_pairs.append((byte_token, old_id))
        token_pairs = list(dict.fromkeys(token_pairs))
        mapped_source_tokens = {old_id for _, old_id in token_pairs}
        unmapped_source_tokens = [token for token, old_id in old_map.items()
                                  if old_id >= SPECIAL_COUNT and old_id not in mapped_source_tokens]
        transfer_mode = "char_to_utf8_byte"
    else:
        token_pairs = [(token, old_map[token]) for token in sorted(set(old_map).intersection(new_map))]
        unmapped_source_tokens = []
        transfer_mode = "character_vocab"
    with torch.no_grad():
        for name, target in target_state.items():
            if name in {"embedding.weight", "output.weight", "output.bias"}:
                continue
            source = old_state.get(name)
            if source is None and name.startswith("expert_pool.") and new_moe_enabled:
                newly_initialized_parameters.append(name)
                continue
            if not isinstance(source, torch.Tensor) or source.shape != target.shape:
                raise ValueError(f"initial checkpoint tensor mismatch: {name}")
            target.copy_(source)
            copied_parameters.append(name)
        for token, old_id in token_pairs:
            new_id = new_map[token]
            model.embedding.weight[new_id].copy_(old_state["embedding.weight"][old_id])
            model.output.weight[new_id].copy_(old_state["output.weight"][old_id])
            model.output.bias[new_id].copy_(old_state["output.bias"][old_id])

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "initialized_from": str(path.resolve()),
        "source_checkpoint_sha256": digest,
        "source_vocab_size": len(old_vocab),
        "target_vocab_size": tokenizer.vocab_size,
        "shared_token_count": len(token_pairs),
        "new_token_count": tokenizer.vocab_size - len({new_map[token] for token, _ in token_pairs}),
        "unmapped_source_tokens": unmapped_source_tokens,
        "tokenizer_transfer_mode": transfer_mode,
        "copied_parameter_tensors": copied_parameters,
        "architecture": {
            "embedding_dim": int(model.embedding.embedding_dim),
            "hidden_dim": int(model.gru.hidden_size),
            "attention_io_mode": bool(model.attention_io_mode),
            "latent_moe_enabled": new_moe_enabled,
            "expert_count": getattr(getattr(model, "expert_pool", None), "num_experts", 0),
            "expert_top_k": getattr(getattr(model, "expert_pool", None), "top_k", 0),
        },
        "newly_initialized_expert_parameters": newly_initialized_parameters,
        "mode": (
            ("UTF-8 byte checkpoint migration with ASCII row reuse" if transfer_mode == "char_to_utf8_byte"
             else "character-aware checkpoint continuation with vocabulary expansion")
            + (" and optional new experts" if newly_initialized_parameters else "")
        ),
    }
