"""CPU-oriented H-Net-inspired hierarchical byte sequence model.

This is a DC-M adaptation, not a line-for-line port of the upstream H-Net
Mamba2 implementation. It preserves the main computational idea:
causal local encoding -> learned content-dependent chunk boundaries ->
recurrent chunk processing -> causal dechunking -> byte prediction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from src.ai.native.model import EOS_ID, PAD_ID, SEP_ID


@dataclass
class HNetLiteOutput:
    logits: torch.Tensor
    boundary_probabilities: torch.Tensor
    boundary_mask: torch.Tensor
    chunk_lengths: torch.Tensor
    auxiliary_loss: torch.Tensor
    compression_ratio: float


@dataclass
class HNetLiteState:
    encoder_hidden: torch.Tensor | None
    previous_local: torch.Tensor | None
    upper_hidden: torch.Tensor | None
    last_chunk_output: torch.Tensor | None
    dechunk_value: torch.Tensor | None
    decoder_hidden: torch.Tensor | None
    token_count: int = 0
    chunk_count: int = 0


class _StraightThroughOne(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(value)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        return (gradient,)


def _straight_through_one(value: torch.Tensor) -> torch.Tensor:
    return _StraightThroughOne.apply(value)


class DynamicBoundaryRouter(nn.Module):
    """Adjacent-state cosine router adapted from H-Net's DC routing module."""

    def __init__(self, hidden_dim: int, *, threshold: float = 0.5):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be within (0, 1)")
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        with torch.no_grad():
            self.q_proj.weight.copy_(torch.eye(hidden_dim))
            self.k_proj.weight.copy_(torch.eye(hidden_dim))
        self.threshold = float(threshold)

    def _probability(self, previous: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        query = F.normalize(self.q_proj(previous), dim=-1, eps=1e-6)
        key = F.normalize(self.k_proj(current), dim=-1, eps=1e-6)
        cosine = (query * key).sum(dim=-1)
        return ((1.0 - cosine) * 0.5).clamp_(0.0, 1.0)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, _ = hidden_states.shape
        probabilities = hidden_states.new_zeros((batch, length))
        if length > 1:
            probabilities[:, 1:] = self._probability(
                hidden_states[:, :-1], hidden_states[:, 1:]
            )
        probabilities[:, 0] = 1.0
        probabilities = probabilities * attention_mask.to(probabilities.dtype)
        boundary_mask = (probabilities >= self.threshold) & attention_mask
        boundary_mask[:, 0] = attention_mask[:, 0]
        return probabilities, boundary_mask

    def step(
        self,
        previous: torch.Tensor | None,
        current: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if previous is None:
            probability = current.new_ones((current.shape[0],))
        else:
            probability = self._probability(previous, current)
        return probability, probability >= self.threshold


class HNetLite(nn.Module):
    """Byte-level H-Net adaptation using one shared recurrent core.

    The shared GRU is reused for the local encoder, compressed main sequence,
    and full-resolution decoder. Chunk boundaries are content-dependent; the
    dechunk path is the causal EMA used by upstream H-Net rather than a second
    learned recurrent network. This keeps DC-M's single-GRU invariant.
    """

    def __init__(
        self,
        vocab_size: int = 260,
        embedding_dim: int = 48,
        hidden_dim: int = 64,
        *,
        boundary_threshold: float = 0.5,
        boundary_target_density: float = 0.18,
        boundary_aux_coefficient: float = 0.05,
    ):
        super().__init__()
        for name, value in (("vocab_size", vocab_size), ("embedding_dim", embedding_dim),
                            ("hidden_dim", hidden_dim)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 4:
                raise ValueError(f"{name} must be an integer >= 4")
        if not 0.01 <= boundary_target_density <= 0.95:
            raise ValueError("boundary_target_density must be within [0.01, 0.95]")
        if boundary_aux_coefficient < 0:
            raise ValueError("boundary_aux_coefficient must be non-negative")
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.attention_io_mode = False
        self.latent_moe_enabled = False
        self.last_generation_stop_reason: dict[str, Any] | None = None
        self.boundary_target_density = float(boundary_target_density)
        self.boundary_aux_coefficient = float(boundary_aux_coefficient)

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.input_projection = (
            nn.Identity() if embedding_dim == hidden_dim
            else nn.Linear(embedding_dim, hidden_dim, bias=False)
        )
        # Exactly one recurrent parameter set is shared across all H-Net stages.
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.router = DynamicBoundaryRouter(hidden_dim, threshold=boundary_threshold)
        self.residual_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.residual_proj.weight)
        self.output = nn.Linear(hidden_dim, vocab_size)

    @staticmethod
    def _normalize_mask(input_ids: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
        if attention_mask is None:
            mask = input_ids.ne(PAD_ID)
        else:
            if not isinstance(attention_mask, torch.Tensor) or attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must have the same shape as input_ids")
            if attention_mask.dtype != torch.bool:
                raise TypeError("attention_mask must be torch.bool")
            mask = attention_mask
        if input_ids.shape[1] < 1 or not bool(mask[:, 0].all().item()):
            raise ValueError("every sequence must begin with a non-padding token")
        if bool((mask.sum(dim=1) < 1).any().item()):
            raise ValueError("empty sequences are not supported")
        return mask

    def _collect_chunks(
        self,
        hidden_states: torch.Tensor,
        boundary_mask: torch.Tensor,
        boundary_probabilities: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, _length, hidden = hidden_states.shape
        positions = [
            torch.nonzero(boundary_mask[row], as_tuple=False).flatten()
            for row in range(batch)
        ]
        lengths = torch.tensor(
            [item.numel() for item in positions],
            device=hidden_states.device,
            dtype=torch.long,
        )
        max_chunks = int(lengths.max().item())
        chunks = hidden_states.new_zeros((batch, max_chunks, hidden))
        chunk_probabilities = boundary_probabilities.new_zeros((batch, max_chunks))
        for row, indices in enumerate(positions):
            count = int(indices.numel())
            chunks[row, :count] = hidden_states[row].index_select(0, indices)
            chunk_probabilities[row, :count] = boundary_probabilities[row].index_select(0, indices)
        chunk_index = boundary_mask.long().cumsum(dim=1).sub(1).clamp_min(0)
        return chunks, lengths, chunk_index, chunk_probabilities

    @staticmethod
    def _ema_dechunk(
        chunk_states: torch.Tensor,
        chunk_lengths: torch.Tensor,
        chunk_probabilities: torch.Tensor,
    ) -> torch.Tensor:
        """Apply H-Net's causal EMA over selected chunks, preserving gradients."""
        rows = []
        batch, max_chunks, hidden = chunk_states.shape
        for row in range(batch):
            count = int(chunk_lengths[row].item())
            value = chunk_states.new_zeros((hidden,))
            outputs = []
            for index in range(count):
                probability = chunk_probabilities[row, index].float().clamp(1e-4, 1.0 - 1e-4)
                current = chunk_states[row, index]
                value = probability.to(current.dtype) * current + (
                    1.0 - probability.to(current.dtype)
                ) * value
                outputs.append(value)
            if count < max_chunks:
                outputs.extend(
                    chunk_states.new_zeros((hidden,))
                    for _ in range(max_chunks - count)
                )
            rows.append(torch.stack(outputs, dim=0))
        return torch.stack(rows, dim=0)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
    ) -> HNetLiteOutput:
        if not isinstance(input_ids, torch.Tensor) or input_ids.dtype != torch.long or input_ids.ndim != 2:
            raise TypeError("input_ids must be a two-dimensional torch.long tensor")
        if input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must be non-empty")
        if bool((input_ids < 0).any().item()) or bool((input_ids >= self.vocab_size).any().item()):
            raise ValueError("input_ids contains values outside the byte vocabulary")
        mask = self._normalize_mask(input_ids, attention_mask)

        embedded = self.input_projection(self.embedding(input_ids))
        local, _ = self.gru(embedded)
        probabilities, boundary_mask = self.router(local, mask)
        chunks, chunk_lengths, chunk_index, chunk_probabilities = self._collect_chunks(
            local, boundary_mask, probabilities
        )
        chunk_states, _ = self.gru(chunks)
        dechunked_chunks = self._ema_dechunk(
            chunk_states, chunk_lengths, chunk_probabilities
        )
        expanded = torch.gather(
            dechunked_chunks,
            dim=1,
            index=chunk_index.unsqueeze(-1).expand(-1, -1, self.hidden_dim),
        )
        selected_probabilities = torch.where(
            boundary_mask, probabilities, 1.0 - probabilities
        )
        dechunked = expanded * _straight_through_one(
            selected_probabilities.unsqueeze(-1)
        )
        decoded_input = dechunked + self.residual_proj(local)
        decoded, _ = self.gru(decoded_input)
        logits = self.output(decoded)

        valid = mask.to(probabilities.dtype)
        valid_count = valid.sum().clamp_min(1.0)
        selected_fraction = (boundary_mask.to(probabilities.dtype) * valid).sum() / valid_count
        mean_boundary_probability = (probabilities * valid).sum() / valid_count
        downsampling_target = 1.0 / self.boundary_target_density
        ratio_loss = (downsampling_target / (downsampling_target - 1.0)) * (
            (downsampling_target - 1.0)
            * selected_fraction
            * mean_boundary_probability
            + (1.0 - selected_fraction)
            * (1.0 - mean_boundary_probability)
        )
        auxiliary_loss = ratio_loss * self.boundary_aux_coefficient
        total_tokens = int(mask.sum().item())
        total_chunks = int(chunk_lengths.sum().item())
        compression_ratio = total_tokens / max(total_chunks, 1)
        return HNetLiteOutput(
            logits=logits,
            boundary_probabilities=probabilities,
            boundary_mask=boundary_mask,
            chunk_lengths=chunk_lengths,
            auxiliary_loss=auxiliary_loss,
            compression_ratio=float(compression_ratio),
        )

    def step(
        self,
        input_ids: torch.Tensor,
        state: HNetLiteState | None = None,
    ) -> tuple[torch.Tensor, HNetLiteState]:
        """One-token causal path; batch size one, with independent stage states."""
        if not isinstance(input_ids, torch.Tensor) or input_ids.dtype != torch.long:
            raise TypeError("input_ids must be a torch.long tensor")
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(1)
        if input_ids.ndim != 2 or tuple(input_ids.shape) != (1, 1):
            raise ValueError("streaming step currently requires input shape [1, 1]")
        if bool((input_ids < 0).any().item()) or bool((input_ids >= self.vocab_size).any().item()):
            raise ValueError("input_ids contains values outside the byte vocabulary")

        embedded = self.input_projection(self.embedding(input_ids))
        local, encoder_hidden = self.gru(
            embedded, None if state is None else state.encoder_hidden
        )
        current_local = local[:, 0, :]
        previous_local = None if state is None else state.previous_local
        probability, boundary = self.router.step(previous_local, current_local)
        boundary_flag = bool(boundary[0].item())

        upper_hidden = None if state is None else state.upper_hidden
        last_chunk_output = None if state is None else state.last_chunk_output
        dechunk_value = None if state is None else state.dechunk_value
        chunk_count = 0 if state is None else state.chunk_count
        if boundary_flag:
            chunk_output, upper_hidden = self.gru(
                current_local.unsqueeze(1), upper_hidden
            )
            last_chunk_output = chunk_output
            current_probability = probability.float().clamp(1e-4, 1.0 - 1e-4).view(1, 1, 1).to(chunk_output.dtype)
            previous_value = (
                torch.zeros_like(chunk_output)
                if dechunk_value is None else dechunk_value
            )
            dechunk_value = (
                current_probability * chunk_output
                + (1.0 - current_probability) * previous_value
            )
            chunk_count += 1
        elif last_chunk_output is None or dechunk_value is None:
            raise RuntimeError("the first stream token must establish a chunk")

        selected_probability = probability if boundary_flag else 1.0 - probability
        decoded_input = (
            dechunk_value * _straight_through_one(
                selected_probability.view(1, 1, 1)
            )
            + self.residual_proj(current_local).unsqueeze(1)
        )
        decoded, decoder_hidden = self.gru(
            decoded_input,
            None if state is None else state.decoder_hidden,
        )
        logits = self.output(decoded[:, 0, :])
        new_state = HNetLiteState(
            encoder_hidden=encoder_hidden,
            previous_local=current_local,
            upper_hidden=upper_hidden,
            last_chunk_output=last_chunk_output,
            dechunk_value=dechunk_value,
            decoder_hidden=decoder_hidden,
            token_count=(0 if state is None else state.token_count) + 1,
            chunk_count=chunk_count,
        )
        return logits, new_state

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        tokenizer: Any,
        *,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        state_observer: Any | None = None,
    ) -> str:
        if not isinstance(prompt, str):
            raise TypeError("prompt must be text")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be within [0, 2]")
        device = self.embedding.weight.device
        prefix = [*tokenizer.encode(prompt), SEP_ID]
        state = None
        logits = None
        for token in prefix:
            current = torch.tensor([[token]], dtype=torch.long, device=device)
            logits, state = self.step(current, state)
            if state_observer is not None and state.encoder_hidden is not None:
                state_observer(state.encoder_hidden)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            if logits is None:
                break
            if temperature > 0:
                next_id = int(torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1).item())
            else:
                next_id = int(torch.argmax(logits, dim=-1).item())
            if next_id == EOS_ID:
                break
            generated.append(next_id)
            current = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, state = self.step(current, state)
            if state_observer is not None and state.encoder_hidden is not None:
                state_observer(state.encoder_hidden)
        return tokenizer.decode(generated)

    @torch.no_grad()
    def generate_cached(
        self,
        prompt: str,
        tokenizer: Any,
        *,
        max_new_tokens: int = 96,
        state_cache: Any | None = None,
        state_observer: Any | None = None,
    ) -> str:
        """Provider-compatible streaming entry.

        H-Net state is hierarchical rather than a single KV/GRU cache entry, so
        the legacy KVStateCache is deliberately not used for this architecture.
        """
        del state_cache
        return self.generate(
            prompt,
            tokenizer,
            max_new_tokens=max_new_tokens,
            state_observer=state_observer,
        )


def build_training_example(row: dict[str, Any], tokenizer: Any) -> dict[str, list[int]]:
    """Build byte next-token supervision with completion-only loss."""
    if not isinstance(row, dict):
        raise TypeError("training row must be an object")
    prompt, completion = row.get("prompt"), row.get("completion")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("training prompt must be non-empty text")
    if not isinstance(completion, str) or not completion:
        raise ValueError("training completion must be non-empty text")
    prompt_ids = tokenizer.encode(prompt)
    completion_ids = tokenizer.encode(completion)
    sequence = [*prompt_ids, SEP_ID, *completion_ids, EOS_ID]
    input_ids = sequence[:-1]
    targets = sequence[1:]
    completion_target_start = len(prompt_ids) + 1
    loss_mask = [index + 1 >= completion_target_start for index in range(len(targets))]
    return {
        "input_ids": input_ids,
        "targets": targets,
        "loss_mask": loss_mask,
    }


def collate_examples(
    rows: list[dict[str, list[int]]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list")
    lengths = []
    for row in rows:
        if not isinstance(row, dict) or not all(key in row for key in ("input_ids", "targets", "loss_mask")):
            raise ValueError("training example fields are invalid")
        if not (len(row["input_ids"]) == len(row["targets"]) == len(row["loss_mask"])) or not row["input_ids"]:
            raise ValueError("training example sequences must be non-empty and aligned")
        lengths.append(len(row["input_ids"]))
    maximum = max(lengths)
    batch = len(rows)
    inputs = torch.full((batch, maximum), PAD_ID, dtype=torch.long)
    targets = torch.full((batch, maximum), PAD_ID, dtype=torch.long)
    loss_mask = torch.zeros((batch, maximum), dtype=torch.bool)
    for index, row in enumerate(rows):
        length = lengths[index]
        inputs[index, :length] = torch.tensor(row["input_ids"], dtype=torch.long)
        targets[index, :length] = torch.tensor(row["targets"], dtype=torch.long)
        loss_mask[index, :length] = torch.tensor(row["loss_mask"], dtype=torch.bool)
    return inputs, targets, loss_mask, torch.tensor(lengths, dtype=torch.long)


__all__ = [
    "DynamicBoundaryRouter",
    "HNetLite",
    "HNetLiteOutput",
    "HNetLiteState",
    "build_training_example",
    "collate_examples",
]
