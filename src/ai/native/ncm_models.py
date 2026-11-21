"""NCM candidate primitives adapted to the DC-M single-shared-GRU constraint.

Stage A learns a multiscale residual VQ byte codec with nested level dropout.
Stage B freezes that codec and predicts discrete code levels coarse-to-fine.
The GRUCell is shared across every level and every within-level position; positions
within a level are evaluated in one batched call. This is not the NCM paper's
Transformer and must be treated as a distinct architecture ablation.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from src.ai.native.model import ByteTokenizer


DEFAULT_LEVEL_FRACTIONS = (
    1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0,
)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_float(value: Any, name: str, *, minimum: float | None = None,
                  maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return result


def _codebook_sizes(value: int | Sequence[int], level_count: int) -> tuple[int, ...]:
    if isinstance(value, bool):
        raise TypeError("codebook_sizes cannot be boolean")
    if isinstance(value, int):
        sizes = (value,) * level_count
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        sizes = tuple(value)
    else:
        raise TypeError("codebook_sizes must be an integer or sequence of integers")
    if len(sizes) != level_count:
        raise ValueError("codebook_sizes length must match level_fractions")
    for index, size in enumerate(sizes):
        _positive_int(size, f"codebook_sizes[{index}]")
        if size < 2:
            raise ValueError("each codebook must contain at least two entries")
    return tuple(int(size) for size in sizes)


class MultiscaleResidualVQCodec(nn.Module):
    """Byte-ID codec with coarse-to-fine residual codebooks.

    The input token sequence is encoded to a shorter latent sequence. Each VQ
    level pools the remaining latent residual to a progressively finer length,
    quantizes it using its own codebook, then upsamples the code contribution
    back to the latent length. Nested dropout trains random prefix subsets of
    levels so early/coarse partial reconstructions remain useful.
    """

    def __init__(
        self,
        *,
        vocab_size: int = 260,
        latent_dim: int = 128,
        codebook_sizes: int | Sequence[int] = 512,
        level_fractions: Sequence[float] = DEFAULT_LEVEL_FRACTIONS,
        compression_factor: int = 4,
        commitment_beta: float = 0.25,
        nested_dropout: bool = True,
        pad_id: int = 0,
        max_sequence_length: int = 2048,
    ) -> None:
        super().__init__()
        self.vocab_size = _positive_int(vocab_size, "vocab_size")
        self.latent_dim = _positive_int(latent_dim, "latent_dim")
        self.compression_factor = _positive_int(compression_factor, "compression_factor")
        self.max_sequence_length = _positive_int(max_sequence_length, "max_sequence_length")
        self.commitment_beta = _finite_float(commitment_beta, "commitment_beta", minimum=0.0)
        if isinstance(pad_id, bool) or not isinstance(pad_id, int) or not 0 <= pad_id < self.vocab_size:
            raise ValueError("pad_id must be within the token vocabulary")
        self.pad_id = pad_id
        if not isinstance(nested_dropout, bool):
            raise TypeError("nested_dropout must be boolean")
        self.nested_dropout = nested_dropout
        fractions = tuple(_finite_float(x, f"level_fractions[{i}]", minimum=0.0, maximum=1.0)
                          for i, x in enumerate(level_fractions))
        if not fractions or fractions[-1] != 1.0:
            raise ValueError("level_fractions must be non-empty and end with 1.0")
        if any(a >= b for a, b in zip(fractions, fractions[1:])):
            raise ValueError("level_fractions must be strictly increasing")
        self.level_fractions = fractions
        self.codebook_sizes = _codebook_sizes(codebook_sizes, len(fractions))

        self.token_embedding = nn.Embedding(self.vocab_size, self.latent_dim, padding_idx=self.pad_id)
        self.encoder_down = nn.Conv1d(
            self.latent_dim, self.latent_dim,
            kernel_size=self.compression_factor, stride=self.compression_factor,
        )
        self.encoder_refine = nn.Sequential(
            nn.Conv1d(self.latent_dim, self.latent_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(self.latent_dim, self.latent_dim, kernel_size=3, padding=1),
        )
        self.codebooks = nn.ModuleList([
            nn.Embedding(size, self.latent_dim) for size in self.codebook_sizes
        ])
        self.decoder_refine = nn.Sequential(
            nn.Conv1d(self.latent_dim, self.latent_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(self.latent_dim, self.latent_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.output_projection = nn.Linear(self.latent_dim, self.vocab_size)

        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_embedding.weight[self.pad_id].zero_()
            for codebook in self.codebooks:
                nn.init.uniform_(codebook.weight, -1.0 / self.latent_dim, 1.0 / self.latent_dim)

    @property
    def level_count(self) -> int:
        return len(self.level_fractions)

    def latent_length(self, sequence_length: int) -> int:
        length = _positive_int(sequence_length, "sequence_length")
        return (length + self.compression_factor - 1) // self.compression_factor

    def code_lengths(self, sequence_length: int) -> tuple[int, ...]:
        latent_length = self.latent_length(sequence_length)
        lengths: list[int] = []
        previous = 0
        for index, fraction in enumerate(self.level_fractions):
            current = max(1, int(round(latent_length * fraction)))
            if current <= previous:
                raise ValueError(
                    f"sequence_length={sequence_length} is too short for "
                    f"{self.level_count} distinct multiscale levels (level {index})"
                )
            lengths.append(current)
            previous = current
        return tuple(lengths)

    def architecture_config(self) -> dict[str, Any]:
        return {
            "kind": "multiscale_residual_vq_byte_codec",
            "vocab_size": self.vocab_size,
            "latent_dim": self.latent_dim,
            "codebook_sizes": list(self.codebook_sizes),
            "level_fractions": list(self.level_fractions),
            "compression_factor": self.compression_factor,
            "commitment_beta": self.commitment_beta,
            "nested_dropout": self.nested_dropout,
            "pad_id": self.pad_id,
            "max_sequence_length": self.max_sequence_length,
        }

    def _encode_latent(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a rank-2 torch.long tensor")
        batch, length = input_ids.shape
        if batch < 1 or length < 1 or length > self.max_sequence_length:
            raise ValueError("input_ids batch or sequence length is outside configured limits")
        if input_ids.numel() and (int(input_ids.min()) < 0 or int(input_ids.max()) >= self.vocab_size):
            raise ValueError("input token ID is outside the byte vocabulary")
        mask = None
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must match input_ids shape")
            mask = attention_mask.to(device=input_ids.device, dtype=torch.bool)
        embedded = self.token_embedding(input_ids)
        if mask is not None:
            embedded = embedded * mask.unsqueeze(-1)
        remainder = (-length) % self.compression_factor
        if remainder:
            embedded = F.pad(embedded, (0, 0, 0, remainder))
        latent = self.encoder_down(embedded.transpose(1, 2))
        latent = latent + self.encoder_refine(latent)
        latent = latent.transpose(1, 2).contiguous()
        if mask is not None:
            latent_mask = F.interpolate(
                mask.float().unsqueeze(1), size=latent.shape[1], mode="nearest"
            ).transpose(1, 2)
            latent = latent * latent_mask
        return latent, mask

    @staticmethod
    def _nearest_codes(vectors: torch.Tensor, codebook: nn.Embedding) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, width = vectors.shape
        flat = vectors.reshape(-1, width).float()
        weights = codebook.weight.float()
        distances = (
            flat.square().sum(dim=1, keepdim=True)
            + weights.square().sum(dim=1).unsqueeze(0)
            - 2.0 * flat @ weights.transpose(0, 1)
        )
        ids = distances.argmin(dim=1).reshape(batch, length)
        nearest = F.embedding(ids, codebook.weight)
        return ids, nearest

    def _resolve_cutoff(
        self, level_cutoff: int | None, generator: torch.Generator | None,
    ) -> int:
        if level_cutoff is not None:
            if isinstance(level_cutoff, bool) or not isinstance(level_cutoff, int):
                raise TypeError("level_cutoff must be an integer")
            if not 1 <= level_cutoff <= self.level_count:
                raise ValueError("level_cutoff must be in [1, level_count]")
            return level_cutoff
        if self.training and self.nested_dropout:
            return int(torch.randint(1, self.level_count + 1, (), generator=generator).item())
        return self.level_count

    def _quantize(
        self, latent: torch.Tensor, *, cutoff: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        batch, latent_len, width = latent.shape
        residual = latent
        cumulative_ste = latent.new_zeros(latent.shape)
        cumulative_codebook = latent.new_zeros(latent.shape)
        codes: list[torch.Tensor] = []
        code_usage: list[dict[str, Any]] = []
        for level in range(cutoff):
            target_len = max(1, int(round(latent_len * self.level_fractions[level])))
            downsampled = F.interpolate(
                residual.transpose(1, 2), size=target_len, mode="area"
            ).transpose(1, 2).contiguous()
            indices, nearest = self._nearest_codes(downsampled, self.codebooks[level])
            # Straight-through path sends reconstruction gradients to the encoder.
            quantized_ste = downsampled + (nearest - downsampled).detach()
            up_ste = F.interpolate(
                quantized_ste.transpose(1, 2), size=latent_len, mode="linear", align_corners=False
            ).transpose(1, 2)
            up_codebook = F.interpolate(
                nearest.transpose(1, 2), size=latent_len, mode="linear", align_corners=False
            ).transpose(1, 2)
            cumulative_ste = cumulative_ste + up_ste
            cumulative_codebook = cumulative_codebook + up_codebook
            residual = latent - cumulative_codebook.detach()
            codes.append(indices)
            used = torch.unique(indices).numel()
            code_usage.append({
                "level": level,
                "sequence_length": target_len,
                "unique_codes": int(used),
                "codebook_size": self.codebook_sizes[level],
                "utilization": float(used / self.codebook_sizes[level]),
            })
        codebook_loss = F.mse_loss(cumulative_codebook, latent.detach())
        commitment_loss = self.commitment_beta * F.mse_loss(latent, cumulative_ste.detach())
        return cumulative_ste, codes, codebook_loss, commitment_loss, code_usage

    def decode_latent(self, latent: torch.Tensor, sequence_length: int) -> torch.Tensor:
        sequence_length = _positive_int(sequence_length, "sequence_length")
        decoded = F.interpolate(
            latent.transpose(1, 2), size=sequence_length, mode="linear", align_corners=False
        )
        decoded = self.decoder_refine(decoded).transpose(1, 2)
        return self.output_projection(decoded)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        level_cutoff: int | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        latent, mask = self._encode_latent(input_ids, attention_mask)
        cutoff = self._resolve_cutoff(level_cutoff, generator)
        quantized, codes, codebook_loss, commitment_loss, usage = self._quantize(
            latent, cutoff=cutoff
        )
        logits = self.decode_latent(quantized, input_ids.shape[1])
        labels = input_ids if mask is None else input_ids.masked_fill(~mask, self.pad_id)
        reconstruction_loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size), labels.reshape(-1),
            ignore_index=self.pad_id,
        )
        total_loss = reconstruction_loss + codebook_loss + commitment_loss
        return {
            "loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "codebook_loss": codebook_loss,
            "commitment_loss": commitment_loss,
            "logits": logits,
            "codes": codes,
            "levels_used": cutoff,
            "code_lengths": [int(code.shape[1]) for code in codes],
            "code_usage": usage,
            "latent": quantized,
        }

    @torch.no_grad()
    def encode_codes(
        self, input_ids: torch.Tensor, *, attention_mask: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        latent, _ = self._encode_latent(input_ids, attention_mask)
        _, codes, _, _, _ = self._quantize(latent, cutoff=self.level_count)
        return codes

    @torch.no_grad()
    def decode_codes(
        self, codes: Sequence[torch.Tensor], *, sequence_length: int,
    ) -> torch.Tensor:
        if not isinstance(codes, Sequence) or isinstance(codes, (str, bytes)):
            raise TypeError("codes must be a sequence of per-level tensors")
        if not 1 <= len(codes) <= self.level_count:
            raise ValueError("codes must contain one or more leading levels")
        latent_len = self.latent_length(sequence_length)
        batch_size: int | None = None
        cumulative: torch.Tensor | None = None
        for level, ids in enumerate(codes):
            if ids.ndim != 2 or ids.dtype != torch.long:
                raise ValueError("each code level must be a rank-2 torch.long tensor")
            expected_len = self.code_lengths(sequence_length)[level]
            if ids.shape[1] != expected_len:
                raise ValueError(f"code level {level} length does not match codec level contract")
            if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= self.codebook_sizes[level]):
                raise ValueError(f"code index outside level {level} codebook")
            if batch_size is None:
                batch_size = ids.shape[0]
                cumulative = self.codebooks[level].weight.new_zeros(
                    batch_size, latent_len, self.latent_dim
                )
            elif ids.shape[0] != batch_size:
                raise ValueError("all code levels must have the same batch size")
            assert cumulative is not None
            values = self.codebooks[level](ids)
            upsampled = F.interpolate(
                values.transpose(1, 2), size=latent_len, mode="linear", align_corners=False
            ).transpose(1, 2)
            cumulative = cumulative + upsampled
        assert cumulative is not None
        return self.decode_latent(cumulative, sequence_length)

    def freeze(self) -> None:
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)


class SharedGRUHierarchicalGenerator(nn.Module):
    """One shared GRUCell predicts every NCM code level coarse-to-fine.

    For each level, all positions are expanded into one batch and passed through
    the same GRUCell simultaneously. A pooled level summary updates the shared
    recurrent state before the next, finer level. There are per-level output
    heads but no separate recurrent core or resident Transformer.
    """

    def __init__(
        self,
        *,
        latent_dim: int,
        hidden_dim: int,
        codebook_sizes: Sequence[int],
        max_positions: int = 1024,
        position_mode: str = "parallel",
    ) -> None:
        super().__init__()
        self.latent_dim = _positive_int(latent_dim, "latent_dim")
        self.hidden_dim = _positive_int(hidden_dim, "hidden_dim")
        self.max_positions = _positive_int(max_positions, "max_positions")
        if position_mode not in {"parallel", "sequential"}:
            raise ValueError("position_mode must be parallel or sequential")
        self.position_mode = position_mode
        if not isinstance(codebook_sizes, Sequence) or isinstance(codebook_sizes, (str, bytes)) or not codebook_sizes:
            raise ValueError("codebook_sizes must be a non-empty sequence")
        self.codebook_sizes = tuple(_positive_int(v, f"codebook_sizes[{i}]") for i, v in enumerate(codebook_sizes))
        if any(v < 2 for v in self.codebook_sizes):
            raise ValueError("each codebook must contain at least two entries")
        self.level_count = len(self.codebook_sizes)
        self.context_projection = nn.Linear(self.latent_dim, self.hidden_dim)
        self.position_embedding = nn.Embedding(self.max_positions, self.hidden_dim)
        self.level_embedding = nn.Embedding(self.level_count, self.hidden_dim)
        self.shared_core = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.initial_state = nn.Parameter(torch.zeros(1, self.hidden_dim))
        self.mask_latents = nn.Parameter(torch.zeros(self.level_count, self.latent_dim))
        self.output_heads = nn.ModuleList([
            nn.Linear(self.hidden_dim, vocab_size) for vocab_size in self.codebook_sizes
        ])

    def architecture_config(self) -> dict[str, Any]:
        return {
            "kind": "single_shared_gru_hierarchical_code_generator",
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "codebook_sizes": list(self.codebook_sizes),
            "max_positions": self.max_positions,
            "position_mode": self.position_mode,
            "recurrent_core_count": 1,
            "within_level_parallel_positions": self.position_mode == "parallel",
            "parallelism_semantics": (
                "batched_gru_cell_not_transformer_equivalent"
                if self.position_mode == "parallel" else "shared_gru_cell_sequential_position_unroll"
            ),
        }

    def _frozen_codec_guard(self, codec: MultiscaleResidualVQCodec) -> None:
        if not isinstance(codec, MultiscaleResidualVQCodec):
            raise TypeError("codec must be MultiscaleResidualVQCodec")
        if codec.level_count != self.level_count or codec.codebook_sizes != self.codebook_sizes:
            raise ValueError("generator and frozen codec level/codebook contracts differ")
        if codec.latent_dim != self.latent_dim:
            raise ValueError("generator latent_dim does not match codec")
        if any(parameter.requires_grad for parameter in codec.parameters()):
            raise ValueError("codec must be frozen before hierarchical-generator training")

    def _predict_level(
        self,
        cumulative: torch.Tensor,
        state: torch.Tensor,
        *,
        level: int,
        level_length: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, _ = cumulative.shape
        context = F.interpolate(
            cumulative.transpose(1, 2), size=level_length,
            mode="linear", align_corners=False,
        ).transpose(1, 2)
        positions = torch.arange(level_length, device=cumulative.device)
        if level_length > self.max_positions:
            raise ValueError("level length exceeds generator max_positions")
        inputs = (
            self.context_projection(context)
            + self.position_embedding(positions).unsqueeze(0)
            + self.level_embedding.weight[level].view(1, 1, -1)
        )
        if self.position_mode == "parallel":
            expanded_state = state.unsqueeze(1).expand(-1, level_length, -1).reshape(
                batch * level_length, self.hidden_dim
            )
            hidden = self.shared_core(
                inputs.reshape(batch * level_length, self.hidden_dim), expanded_state
            ).reshape(batch, level_length, self.hidden_dim)
        else:
            recurrent_state = state
            positions_hidden = []
            for position in range(level_length):
                recurrent_state = self.shared_core(inputs[:, position, :], recurrent_state)
                positions_hidden.append(recurrent_state)
            hidden = torch.stack(positions_hidden, dim=1)
        return self.output_heads[level](hidden), hidden

    def _add_conditioning_codes(
        self,
        cumulative: torch.Tensor,
        ids: torch.Tensor,
        codec: MultiscaleResidualVQCodec,
        *,
        level: int,
    ) -> torch.Tensor:
        vocab_size = self.codebook_sizes[level]
        if ids.ndim != 2 or ids.dtype != torch.long:
            raise ValueError("conditioning codes must be rank-2 torch.long tensors")
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) > vocab_size):
            raise ValueError("conditioning code is outside the codebook/mask-token range")
        is_mask = ids.eq(vocab_size)
        values = codec.codebooks[level](ids.clamp(max=vocab_size - 1))
        values = torch.where(is_mask.unsqueeze(-1), self.mask_latents[level].view(1, 1, -1), values)
        upsampled = F.interpolate(
            values.transpose(1, 2), size=cumulative.shape[1],
            mode="linear", align_corners=False,
        ).transpose(1, 2)
        return cumulative + upsampled

    def forward(
        self,
        corrupted_codes: Sequence[torch.Tensor],
        *,
        codec: MultiscaleResidualVQCodec,
        sequence_length: int,
    ) -> list[torch.Tensor]:
        self._frozen_codec_guard(codec)
        if len(corrupted_codes) != self.level_count:
            raise ValueError("corrupted_codes must contain every codec level")
        lengths = codec.code_lengths(sequence_length)
        batch_size = corrupted_codes[0].shape[0]
        device = corrupted_codes[0].device
        cumulative = torch.zeros(
            batch_size, codec.latent_length(sequence_length), codec.latent_dim,
            device=device, dtype=codec.codebooks[0].weight.dtype,
        )
        state = self.initial_state.expand(batch_size, -1)
        logits_by_level: list[torch.Tensor] = []
        for level, ids in enumerate(corrupted_codes):
            if not isinstance(ids, torch.Tensor) or ids.dtype != torch.long or ids.ndim != 2:
                raise ValueError(f"corrupted code level {level} must be a rank-2 torch.long tensor")
            if ids.shape != (batch_size, lengths[level]):
                raise ValueError(f"corrupted code shape does not match level {level} contract")
            # The current level's noisy/masked codes are conditioning input, while
            # clean_codes remain the separate target passed to hierarchical_code_loss.
            conditioned = self._add_conditioning_codes(
                cumulative, ids, codec, level=level
            )
            logits, hidden = self._predict_level(
                conditioned, state, level=level, level_length=lengths[level]
            )
            logits_by_level.append(logits)
            summary = hidden.mean(dim=1)
            state = self.shared_core(summary, state)
            cumulative = conditioned
        return logits_by_level

    @torch.no_grad()
    def generate_codes(
        self,
        *,
        codec: MultiscaleResidualVQCodec,
        sequence_length: int,
        batch_size: int = 1,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> list[torch.Tensor]:
        self._frozen_codec_guard(codec)
        batch = _positive_int(batch_size, "batch_size")
        temp = _finite_float(temperature, "temperature", minimum=0.0)
        lengths = codec.code_lengths(sequence_length)
        device = self.initial_state.device
        cumulative = torch.zeros(
            batch, codec.latent_length(sequence_length), codec.latent_dim,
            device=device, dtype=codec.codebooks[0].weight.dtype,
        )
        state = self.initial_state.expand(batch, -1)
        generated: list[torch.Tensor] = []
        for level, level_length in enumerate(lengths):
            # Inference has no observed same-level codes, so condition on a
            # full mask state rather than silently omitting the noisy-input path.
            mask_ids = torch.full(
                (batch, level_length), self.codebook_sizes[level],
                dtype=torch.long, device=device,
            )
            conditioned = self._add_conditioning_codes(
                cumulative, mask_ids, codec, level=level
            )
            logits, hidden = self._predict_level(
                conditioned, state, level=level, level_length=level_length
            )
            if temp == 0.0:
                ids = logits.argmax(dim=-1)
            else:
                probs = torch.softmax(logits / temp, dim=-1)
                ids = torch.multinomial(
                    probs.reshape(-1, probs.shape[-1]), 1, generator=generator
                ).reshape(batch, level_length)
            generated.append(ids)
            state = self.shared_core(hidden.mean(dim=1), state)
            cumulative = self._add_conditioning_codes(cumulative, ids, codec, level=level)
        return generated

    @torch.no_grad()
    def generate(
        self,
        *,
        codec: MultiscaleResidualVQCodec,
        sequence_length: int,
        batch_size: int = 1,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        codes = self.generate_codes(
            codec=codec, sequence_length=sequence_length, batch_size=batch_size,
            temperature=temperature, generator=generator,
        )
        logits = codec.decode_codes(codes, sequence_length=sequence_length)
        return {
            "codes": codes,
            "token_ids": logits.argmax(dim=-1),
            "logits": logits,
            "generation_mode": "coarse_to_fine_shared_gru_parallel_within_level",
        }


def corrupt_discrete_codes(
    clean_codes: Sequence[torch.Tensor],
    *,
    codebook_sizes: Sequence[int],
    corruption_rates: Sequence[float],
    seed: int,
    mode: str = "replace",
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Deterministically mask or replace conditioning codes; targets stay clean."""
    if not isinstance(clean_codes, Sequence) or not clean_codes:
        raise ValueError("clean_codes must be a non-empty sequence")
    if len(clean_codes) != len(codebook_sizes) or len(clean_codes) != len(corruption_rates):
        raise ValueError("code, vocabulary and corruption-rate counts must match")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if mode not in {"replace", "mask"}:
        raise ValueError("mode must be replace or mask")
    device = clean_codes[0].device
    if any(c.device != device for c in clean_codes):
        raise ValueError("all code levels must be on the same device")
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    outputs: list[torch.Tensor] = []
    details = []
    for level, (clean, vocab_size, rate) in enumerate(zip(clean_codes, codebook_sizes, corruption_rates)):
        _positive_int(vocab_size, f"codebook_sizes[{level}]")
        if vocab_size < 2:
            raise ValueError("each codebook must contain at least two entries for replacement corruption")
        probability = _finite_float(rate, f"corruption_rates[{level}]", minimum=0.0, maximum=1.0)
        if clean.ndim != 2 or clean.dtype != torch.long:
            raise ValueError("each clean code level must be rank-2 torch.long")
        if clean.numel() and (int(clean.min()) < 0 or int(clean.max()) >= vocab_size):
            raise ValueError(f"clean code index outside level {level} codebook")
        selected = torch.rand(clean.shape, device=device, generator=rng) < probability
        noisy = clean.clone()
        count = int(selected.sum().item())
        if count and mode == "mask":
            noisy[selected] = int(vocab_size)
        elif count and mode == "replace":
            replacements = torch.randint(
                vocab_size - 1, clean.shape, device=device, generator=rng
            )
            current = clean
            replacements = replacements + (replacements >= current).long()
            noisy[selected] = replacements[selected]
        outputs.append(noisy)
        details.append({
            "level": level,
            "rate": probability,
            "selected_positions": count,
            "total_positions": int(clean.numel()),
            "actual_rate": float(count / max(1, clean.numel())),
            "mode": mode,
            "mask_token_id": int(vocab_size) if mode == "mask" else None,
        })
    return outputs, {
        "seed": seed,
        "algorithm": "torch_generator_rand_mask_then_same_codebook_replacement_v1",
        "mode": mode,
        "levels": details,
    }


def hierarchical_code_loss(
    logits_by_level: Sequence[torch.Tensor],
    clean_codes: Sequence[torch.Tensor],
    *,
    alpha: float = 1.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """NCM level loss; alpha=0 weights every code equally, alpha=1 each level equally."""
    if not logits_by_level or len(logits_by_level) != len(clean_codes):
        raise ValueError("logit and target level counts must be equal and non-empty")
    exponent = _finite_float(alpha, "alpha", minimum=0.0)
    lengths = [int(target.shape[1]) for target in clean_codes]
    if any(length < 1 for length in lengths):
        raise ValueError("target code levels must not be empty")
    normalizer = sum(length ** (1.0 - exponent) for length in lengths)
    level_weights = [length ** (-exponent) / normalizer for length in lengths]
    losses = []
    total = logits_by_level[0].new_zeros(())
    for level, (logits, targets, weight) in enumerate(zip(logits_by_level, clean_codes, level_weights)):
        if logits.ndim != 3 or targets.ndim != 2 or logits.shape[:2] != targets.shape:
            raise ValueError(f"logit/target shapes differ at level {level}")
        if targets.dtype != torch.long:
            raise ValueError("target codes must use torch.long")
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        losses.append(float(loss.detach().cpu()))
        total = total + float(weight) * loss
    return total, {
        "alpha": exponent,
        "level_weights": level_weights,
        "level_losses": losses,
        "code_lengths": lengths,
    }


def byte_tokenizer_identity() -> dict[str, Any]:
    tokenizer = ByteTokenizer()
    return {
        "kind": "ByteTokenizer",
        "vocab_size": tokenizer.vocab_size,
        "id_to_char_sha256": __import__("hashlib").sha256(
            "\n".join(tokenizer.id_to_char).encode("utf-8")
        ).hexdigest(),
    }


__all__ = [
    "DEFAULT_LEVEL_FRACTIONS",
    "MultiscaleResidualVQCodec",
    "SharedGRUHierarchicalGenerator",
    "byte_tokenizer_identity",
    "corrupt_discrete_codes",
    "hierarchical_code_loss",
]
