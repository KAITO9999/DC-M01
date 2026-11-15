"""Typed, non-autoregressive task decision heads over the shared TinyCharGRU state."""
from __future__ import annotations

import hashlib
import json

import torch
from torch import nn

from src.ai.native.model import PAD_ID, TinyCharGRU

POLICY_LABELS = ("allow_repetition", "prefer_progress")
FALLBACK_POLICY = "balanced"
DEFAULT_CONFIDENCE_THRESHOLD = 0.95
_POLICY_TO_ID = {label: index for index, label in enumerate(POLICY_LABELS)}


def encode_policy_label(label: str) -> int:
    if not isinstance(label, str) or label not in _POLICY_TO_ID:
        raise ValueError(f"unsupported generation policy label: {label!r}")
    return _POLICY_TO_ID[label]


def decode_policy_logits(
    logits: torch.Tensor,
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, object]:
    if not isinstance(logits, torch.Tensor) or logits.ndim not in {1, 2}:
        raise TypeError("policy logits must be a [2] or [batch, 2] tensor")
    if logits.ndim == 2:
        if logits.shape[0] != 1:
            raise ValueError("decode_policy_logits accepts exactly one prediction")
        logits = logits[0]
    if logits.shape[0] != len(POLICY_LABELS):
        raise ValueError("policy logits must contain exactly two classes")
    if not bool(torch.isfinite(logits).all().item()):
        raise ValueError("policy logits must be finite")
    if (
        isinstance(confidence_threshold, bool)
        or not isinstance(confidence_threshold, (int, float))
        or not 0.5 < float(confidence_threshold) < 1.0
    ):
        raise ValueError("confidence_threshold must be between 0.5 and 1.0")
    probabilities = torch.softmax(logits.float(), dim=-1)
    index = int(torch.argmax(probabilities).item())
    confidence = float(probabilities[index].item())
    raw_mode = POLICY_LABELS[index]
    fallback_used = confidence < float(confidence_threshold)
    return {
        "mode": FALLBACK_POLICY if fallback_used else raw_mode,
        "raw_mode": raw_mode,
        "confidence": confidence,
        "confidence_threshold": float(confidence_threshold),
        "fallback_used": fallback_used,
        "probabilities": {
            label: float(probabilities[position].item())
            for position, label in enumerate(POLICY_LABELS)
        },
    }


class GenerationPolicyHead(nn.Module):
    """Classify the next-turn generation policy without emitting a text action block.

    The shared GRU is the only recurrent core. This module adds only a small
    LayerNorm + linear output head and never changes the base model weights.
    Ambiguous classifications return the neutral balanced policy.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ):
        super().__init__()
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError("hidden_dim must be a positive integer")
        if (
            isinstance(confidence_threshold, bool)
            or not isinstance(confidence_threshold, (int, float))
            or not 0.5 < float(confidence_threshold) < 1.0
        ):
            raise ValueError("confidence_threshold must be between 0.5 and 1.0")
        self.hidden_dim = hidden_dim
        self.confidence_threshold = float(confidence_threshold)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, len(POLICY_LABELS))

    def encode_shared_features(self, model: TinyCharGRU, input_ids: torch.Tensor) -> torch.Tensor:
        if not isinstance(model, TinyCharGRU):
            raise TypeError("model must be a TinyCharGRU")
        if not isinstance(input_ids, torch.Tensor) or input_ids.dtype != torch.long:
            raise TypeError("input_ids must be a torch.long tensor")
        if input_ids.ndim != 2 or input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must be a non-empty [batch, sequence] tensor")
        if input_ids.device != model.embedding.weight.device:
            raise ValueError("input_ids must be on the shared model device")
        if input_ids.numel() and (
            int(input_ids.min().item()) < 0
            or int(input_ids.max().item()) >= model.embedding.num_embeddings
        ):
            raise ValueError("input_ids contains tokens outside the model vocabulary")
        if model.gru.hidden_size != self.hidden_dim:
            raise ValueError("decision head hidden_dim does not match the shared GRU")

        valid_mask = input_ids.ne(PAD_ID)
        lengths = valid_mask.sum(dim=1)
        if bool((lengths < 1).any().item()):
            raise ValueError("every task-decision input must contain at least one non-padding token")

        states = model.encode_inputs(input_ids)
        if model.expert_pool is not None:
            expert_states, auxiliary_loss, stats = model.expert_pool(
                states,
                valid_mask=valid_mask,
                routing_context=None,
            )
            states = states + expert_states
            model.last_auxiliary_loss = auxiliary_loss
            model.last_expert_stats = stats
        if model.attention_io_mode and states.shape[1] > 1:
            states = model._attention_mix(states, states, causal=True)

        batch_indices = torch.arange(input_ids.shape[0], device=input_ids.device)
        return states[batch_indices, lengths - 1]

    def forward_features(self, features: torch.Tensor) -> torch.Tensor:
        if not isinstance(features, torch.Tensor) or features.ndim != 2:
            raise TypeError("features must be a [batch, hidden_dim] tensor")
        if features.shape[1] != self.hidden_dim or features.shape[0] < 1:
            raise ValueError("features must have a non-empty batch and matching hidden_dim")
        if not bool(torch.isfinite(features).all().item()):
            raise ValueError("features must be finite")
        return self.classifier(self.norm(features))

    def forward(self, model: TinyCharGRU, input_ids: torch.Tensor) -> torch.Tensor:
        return self.forward_features(self.encode_shared_features(model, input_ids))

    @torch.no_grad()
    def predict(self, model: TinyCharGRU, input_ids: torch.Tensor) -> dict[str, object]:
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("predict expects exactly one [1, sequence] input")
        model_training = model.training
        head_training = self.training
        model.eval()
        self.eval()
        try:
            return decode_policy_logits(
                self(model, input_ids),
                confidence_threshold=self.confidence_threshold,
            )
        finally:
            model.train(model_training)
            self.train(head_training)


def policy_head_metadata(*, base_checkpoint_sha256: str, tokenizer_vocab: list[str]) -> dict[str, object]:
    if not isinstance(base_checkpoint_sha256, str) or len(base_checkpoint_sha256) != 64:
        raise ValueError("base_checkpoint_sha256 must be a SHA-256 hex digest")
    if any(character not in "0123456789abcdef" for character in base_checkpoint_sha256.lower()):
        raise ValueError("base_checkpoint_sha256 must be a SHA-256 hex digest")
    if not isinstance(tokenizer_vocab, list) or not tokenizer_vocab or any(
        not isinstance(token, str) for token in tokenizer_vocab
    ):
        raise TypeError("tokenizer_vocab must be a non-empty list of strings")
    encoded = json.dumps(tokenizer_vocab, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return {
        "schema_version": 1,
        "head_type": "generation_policy_classification",
        "labels": list(POLICY_LABELS),
        "fallback_policy": FALLBACK_POLICY,
        "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
        "base_checkpoint_sha256": base_checkpoint_sha256.lower(),
        "tokenizer_vocab_sha256": hashlib.sha256(encoded).hexdigest(),
        "base_model_mutated": False,
        "output_representation": "two_class_logits_with_neutral_fallback",
    }


__all__ = [
    "FALLBACK_POLICY",
    "POLICY_LABELS",
    "GenerationPolicyHead",
    "decode_policy_logits",
    "encode_policy_label",
    "policy_head_metadata",
]
