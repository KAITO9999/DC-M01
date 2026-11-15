"""Vocabulary-safe transfer of TinyCharGRU checkpoints into expanded char vocabularies."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch

from src.ai.native.model import (
    SPECIAL_COUNT,
    ByteTokenizer,
    CharTokenizer,
    HybridByteTokenizer,
)
from src.foundations.runtime.feature_freeze import FeatureFreezeController


def extend_tokenizer(
    train_rows: list[dict[str, Any]],
    previous_vocab: list[str],
    *,
    additional_tokens: list[str] | None = None,
) -> CharTokenizer:
    if not isinstance(previous_vocab, list) or previous_vocab[:SPECIAL_COUNT] != [
        "<pad>", "<eos>", "<sep>", "<unk>"
    ]:
        raise ValueError("initial checkpoint has an incompatible tokenizer vocabulary")
    if additional_tokens is None:
        additional_tokens = []
    if not isinstance(additional_tokens, list) or any(not isinstance(token, str) for token in additional_tokens):
        raise TypeError("additional_tokens must be a list of strings")
    texts = [text for row in train_rows for text in (row["prompt"], row["completion"])]
    # Preserve the old vocabulary's token IDs and append only new characters/pieces.
    new_characters = sorted({char for text in texts for char in text} - set(previous_vocab))
    extras = sorted(set(additional_tokens) - set(previous_vocab) - set(new_characters), key=lambda token: (-len(token), token))
    vocabulary = list(previous_vocab) + new_characters + extras
    return CharTokenizer.from_vocab(vocabulary)


def _copy_expanded_gru_state(
    model: Any,
    old_state: dict[str, Any],
    *,
    old_embedding_dim: int,
    old_hidden_dim: int,
) -> list[str]:
    """Copy the old GRU subspace while leaving newly added units trainable.

    The old hidden rows are copied gate-by-gate. Connections from newly added
    input/hidden dimensions into those old rows are zeroed, so the original
    recurrent subspace remains numerically stable while new rows retain their
    fresh initialization and can learn.
    """
    if model.gru.num_layers != 1 or model.gru.bidirectional:
        raise ValueError("width expansion currently supports one-layer unidirectional GRU only")
    target_state = model.state_dict()
    copied: list[str] = []
    new_hidden = int(model.gru.hidden_size)
    new_embedding = int(model.embedding.embedding_dim)
    old_keys = {key for key in old_state if key.startswith("gru.")}
    target_keys = {key for key in target_state if key.startswith("gru.")}
    if old_keys != target_keys:
        raise ValueError("source and target GRU parameter sets are incompatible")

    with torch.no_grad():
        for name in sorted(target_keys):
            source = old_state[name]
            target = target_state[name]
            if not isinstance(source, torch.Tensor):
                raise TypeError(f"initial checkpoint tensor is invalid: {name}")
            if name == "gru.weight_ih_l0":
                expected_source = (3 * old_hidden_dim, old_embedding_dim)
                expected_target = (3 * new_hidden, new_embedding)
                if tuple(source.shape) != expected_source or tuple(target.shape) != expected_target:
                    raise ValueError(f"GRU input-weight shape is incompatible: {name}")
                for gate in range(3):
                    target_rows = slice(gate * new_hidden, gate * new_hidden + old_hidden_dim)
                    source_rows = slice(gate * old_hidden_dim, (gate + 1) * old_hidden_dim)
                    target[target_rows, :old_embedding_dim].copy_(source[source_rows])
                    if new_embedding > old_embedding_dim:
                        target[target_rows, old_embedding_dim:].zero_()
            elif name == "gru.weight_hh_l0":
                expected_source = (3 * old_hidden_dim, old_hidden_dim)
                expected_target = (3 * new_hidden, new_hidden)
                if tuple(source.shape) != expected_source or tuple(target.shape) != expected_target:
                    raise ValueError(f"GRU recurrent-weight shape is incompatible: {name}")
                for gate in range(3):
                    target_rows = slice(gate * new_hidden, gate * new_hidden + old_hidden_dim)
                    source_rows = slice(gate * old_hidden_dim, (gate + 1) * old_hidden_dim)
                    target[target_rows, :old_hidden_dim].copy_(source[source_rows])
                    if new_hidden > old_hidden_dim:
                        target[target_rows, old_hidden_dim:].zero_()
            elif name in {"gru.bias_ih_l0", "gru.bias_hh_l0"}:
                if tuple(source.shape) != (3 * old_hidden_dim,) or tuple(target.shape) != (3 * new_hidden,):
                    raise ValueError(f"GRU bias shape is incompatible: {name}")
                for gate in range(3):
                    target_slice = slice(gate * new_hidden, gate * new_hidden + old_hidden_dim)
                    source_slice = slice(gate * old_hidden_dim, (gate + 1) * old_hidden_dim)
                    target[target_slice].copy_(source[source_slice])
            else:
                raise ValueError(f"unsupported GRU expansion tensor: {name}")
            copied.append(name)
    return copied


def transfer_checkpoint(
    model,
    tokenizer: CharTokenizer | ByteTokenizer,
    checkpoint_path: str | Path,
    *,
    expected_attention_io_mode: bool | None = None,
    allow_width_expansion: bool = False,
    allow_attention_disable: bool = False,
    freeze_policy: FeatureFreezeController | None = None,
) -> dict[str, Any]:
    """Transfer a TinyCharGRU checkpoint into a compatible model/tokenizer.

    Width expansion and removal of the optional full-sequence attention stage
    are intentionally opt-in. Existing token rows and the original GRU hidden
    subspace are retained; newly added dimensions keep their initialization.
    """
    if not isinstance(allow_width_expansion, bool) or not isinstance(allow_attention_disable, bool):
        raise TypeError("checkpoint transfer opt-in flags must be booleans")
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
        raise ValueError("initial checkpoint is missing model_config, tokenizer_vocab or state_dict")  # noqa: TRY004 -- malformed checkpoint structure is a value-validation failure.
    if old_vocab[:SPECIAL_COUNT] != ["<pad>", "<eos>", "<sep>", "<unk>"]:
        raise ValueError("initial checkpoint has an incompatible special-token layout")

    old_embedding_dim = int(old_config.get("embedding_dim", -1))
    old_hidden_dim = int(old_config.get("hidden_dim", -1))
    new_embedding_dim = int(model.embedding.embedding_dim)
    new_hidden_dim = int(model.gru.hidden_size)
    if min(old_embedding_dim, old_hidden_dim, new_embedding_dim, new_hidden_dim) < 1:
        raise ValueError("checkpoint embedding/hidden dimensions are invalid")
    dimensions_changed = (old_embedding_dim, old_hidden_dim) != (new_embedding_dim, new_hidden_dim)
    if dimensions_changed:
        if new_embedding_dim < old_embedding_dim or new_hidden_dim < old_hidden_dim:
            raise ValueError("cannot shrink model dimensions during checkpoint transfer")
        if not allow_width_expansion:
            raise ValueError("embedding_dim/hidden_dim width expansion requires explicit opt-in")
        if bool(old_config.get("multimodal_enabled", False)) or bool(getattr(model, "multimodal_enabled", False)):
            raise ValueError("width expansion with multimodal adapters is not supported")
        if bool(old_config.get("latent_moe_enabled", False)) or bool(getattr(model, "latent_moe_enabled", False)):
            raise ValueError("width expansion with latent experts is not supported")

    old_attention = bool(old_config.get("attention_io_mode", False))
    new_attention = bool(model.attention_io_mode)
    if expected_attention_io_mode is not None and old_attention != expected_attention_io_mode:
        raise ValueError("attention_io_mode differs from the expected source checkpoint")
    attention_disabled = old_attention and not new_attention
    if old_attention != new_attention and not (attention_disabled and allow_attention_disable):
        if attention_disabled:
            raise ValueError("attention removal requires explicit opt-in")
        raise ValueError("enabling attention during checkpoint transfer is not supported")

    old_moe_enabled = bool(old_config.get("latent_moe_enabled", False))
    new_moe_enabled = bool(getattr(model, "latent_moe_enabled", False))
    if old_moe_enabled and not new_moe_enabled:
        raise ValueError("cannot silently drop trained latent experts during checkpoint transfer")

    target_state = model.state_dict()
    old_map = {old_token: old_id for old_id, old_token in enumerate(old_vocab)}
    new_map = tokenizer.char_to_id
    if isinstance(tokenizer, ByteTokenizer) or bool(getattr(tokenizer, "byte_fallback", False)):
        token_pairs = [(token, token_id) for token, token_id in old_map.items() if token in new_map]
        byte_base = ByteTokenizer().id_to_char
        source_is_byte = old_vocab[:len(byte_base)] == byte_base
        if not source_is_byte:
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
        if bool(getattr(tokenizer, "byte_fallback", False)):
            transfer_mode = "byte_subword_checkpoint_resume" if source_is_byte else "char_to_byte_subword"
        else:
            transfer_mode = (
                "char_to_hybrid_utf8_byte"
                if isinstance(tokenizer, HybridByteTokenizer)
                else "char_to_utf8_byte"
            )
    else:
        token_pairs = [(token, old_map[token]) for token in sorted(set(old_map).intersection(new_map))]
        unmapped_source_tokens = []
        transfer_mode = "character_vocab"

    special_target_names = {"embedding.weight", "output.weight", "output.bias"}
    # Validate every non-special tensor before mutating the candidate model.
    for name, target in target_state.items():
        if name in special_target_names or (dimensions_changed and name.startswith("gru.")):
            continue
        source = old_state.get(name)
        if source is None and name.startswith("expert_pool.") and new_moe_enabled:
            continue
        if not isinstance(source, torch.Tensor) or source.shape != target.shape:
            raise ValueError(f"initial checkpoint tensor mismatch: {name}")

    copied_parameters: list[str] = []
    newly_initialized_parameters: list[str] = []
    with torch.no_grad():
        if dimensions_changed:
            copied_parameters.extend(_copy_expanded_gru_state(
                model, old_state,
                old_embedding_dim=old_embedding_dim,
                old_hidden_dim=old_hidden_dim,
            ))
        for name, target in target_state.items():
            if name in special_target_names or (dimensions_changed and name.startswith("gru.")):
                continue
            source = old_state.get(name)
            if source is None and name.startswith("expert_pool.") and new_moe_enabled:
                newly_initialized_parameters.append(name)
                continue
            target.copy_(source)
            copied_parameters.append(name)
        for token, old_id in token_pairs:
            new_id = new_map[token]
            model.embedding.weight[new_id].zero_()
            model.embedding.weight[new_id, :old_embedding_dim].copy_(old_state["embedding.weight"][old_id])
            model.output.weight[new_id].zero_()
            model.output.weight[new_id, :old_hidden_dim].copy_(old_state["output.weight"][old_id])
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
            "embedding_dim": new_embedding_dim,
            "hidden_dim": new_hidden_dim,
            "attention_io_mode": new_attention,
            "latent_moe_enabled": new_moe_enabled,
            "expert_count": getattr(getattr(model, "expert_pool", None), "num_experts", 0),
            "expert_top_k": getattr(getattr(model, "expert_pool", None), "top_k", 0),
        },
        "architecture_transfer": {
            "source_embedding_dim": old_embedding_dim,
            "target_embedding_dim": new_embedding_dim,
            "source_hidden_dim": old_hidden_dim,
            "target_hidden_dim": new_hidden_dim,
            "width_expanded": dimensions_changed,
            "attention_disabled": attention_disabled,
            "preserved_gru_subspace": dimensions_changed,
        },
        "newly_initialized_expert_parameters": newly_initialized_parameters,
        "mode": (
            ("UTF-8 byte checkpoint migration with retained source-character rows"
             if transfer_mode == "char_to_hybrid_utf8_byte"
             else "UTF-8 byte checkpoint migration with ASCII row reuse"
             if transfer_mode == "char_to_utf8_byte"
             else "character-aware checkpoint continuation with vocabulary expansion")
            + (" with gated GRU width expansion" if dimensions_changed else "")
            + (" and parameter-free attention disabled" if attention_disabled else "")
            + (" and optional new experts" if newly_initialized_parameters else "")
        ),
    }
