"""Development GRU implementation used by the DC-M native-model research path.

`TinyCharGRU` is an implementation/checkpoint-lineage name, not the formal
product/model name. This deliberately small research baseline is not a
general-purpose LLM or the completed DC-M architecture.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterable

import torch
from torch import nn

from src.adaptive_core import KVStateCache
from src.ai.duplex_inference import IterativeRefinementPlanner
from src.ai.native.attention import (
    blockwise_scaled_dot_product_attention,
    dense_scaled_dot_product_attention,
)
from src.ai.native.attention_policy import (
    ATTENTION_KEY_BLOCK_SIZE as _ATTENTION_KEY_BLOCK_SIZE,
)
from src.ai.native.attention_policy import (
    ATTENTION_QUERY_BLOCK_SIZE as _ATTENTION_QUERY_BLOCK_SIZE,
)
from src.ai.native.attention_policy import (
    ATTENTION_SCORE_ELEMENT_LIMIT as _ATTENTION_SCORE_ELEMENT_LIMIT,
)
from src.ai.native.generation_guard import GenerationCycleGuard
from src.ai.native.latent_experts import LatentExpertPool

PAD_ID = 0
EOS_ID = 1
SEP_ID = 2
UNK_ID = 3
SPECIAL_COUNT = 4


class CharTokenizer:
    """Character tokenizer with optional longest-match subword pieces."""

    def __init__(self, chars: Iterable[str], *, additional_tokens: Iterable[str] = ()):
        unique_chars = sorted(set(chars))
        pieces = list(additional_tokens)
        if any(not isinstance(token, str) or not token for token in pieces):
            raise ValueError("additional tokenizer pieces must be non-empty strings")
        if any(any(ord(char) < 32 or ord(char) == 127 for char in token) for token in pieces):
            raise ValueError("additional tokenizer pieces cannot contain control characters")
        additions = sorted(set(pieces) - set(unique_chars))
        self.id_to_char = ["<pad>", "<eos>", "<sep>", "<unk>"] + unique_chars + additions
        if len(set(self.id_to_char)) != len(self.id_to_char):
            raise ValueError("tokenizer vocabulary entries must be unique")
        self.char_to_id = {char: idx for idx, char in enumerate(self.id_to_char)}
        self.vocab_size = len(self.id_to_char)
        self._multi_tokens = sorted(
            (token for token in additions if len(token) > 1),
            key=lambda token: (-len(token), token),
        )
        self.manual_tokens_used = [token for token in pieces if token in additions]

    @classmethod
    def from_texts(
        cls, texts: Iterable[str], *, additional_tokens: Iterable[str] = (),
    ) -> CharTokenizer:
        return cls((char for text in texts for char in text), additional_tokens=additional_tokens)

    @classmethod
    def from_vocab(cls, id_to_char: list[str]) -> CharTokenizer:
        if isinstance(id_to_char, list) and len(id_to_char) > 260:
            first_piece = id_to_char[260]
            if isinstance(first_piece, str) and first_piece.startswith(("<bpe:", "<bpe-manual:")):
                from src.ai.native.subword_tokenizer import ByteBPETokenizer
                return ByteBPETokenizer.from_vocab(id_to_char)
            if isinstance(first_piece, str) and first_piece.startswith("<uni:"):
                from src.ai.native.subword_tokenizer import ByteUnigramTokenizer
                return ByteUnigramTokenizer.from_vocab(id_to_char)
        if HybridByteTokenizer.is_hybrid_vocab(id_to_char):
            return HybridByteTokenizer.from_vocab(id_to_char)
        if id_to_char == ByteTokenizer().id_to_char:
            return ByteTokenizer.from_vocab(id_to_char)
        if (not isinstance(id_to_char, list) or id_to_char[:SPECIAL_COUNT] !=
                ["<pad>", "<eos>", "<sep>", "<unk>"]):
            raise ValueError("Checkpoint has an incompatible tokenizer vocabulary")
        if any(not isinstance(token, str) or not token for token in id_to_char):
            raise ValueError("Checkpoint tokenizer entries must be non-empty strings")
        if len(set(id_to_char)) != len(id_to_char):
            raise ValueError("Checkpoint tokenizer entries must be unique")
        obj = cls.__new__(cls)
        obj.id_to_char = list(id_to_char)
        obj.char_to_id = {char: idx for idx, char in enumerate(obj.id_to_char)}
        obj.vocab_size = len(obj.id_to_char)
        obj._multi_tokens = sorted(
            (token for token in obj.id_to_char[SPECIAL_COUNT:] if len(token) > 1),
            key=lambda token: (-len(token), token),
        )
        obj.manual_tokens_used = []
        return obj

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        result: list[int] = []
        index = 0
        while index < len(text):
            matched = None
            for token in self._multi_tokens:
                if text.startswith(token, index):
                    matched = token
                    break
            if matched is not None:
                result.append(self.char_to_id[matched])
                index += len(matched)
            else:
                result.append(self.char_to_id.get(text[index], UNK_ID))
                index += 1
        return result

    def decode(self, ids: Iterable[int]) -> str:
        output: list[str] = []
        for token_id in ids:
            if token_id == EOS_ID:
                break
            if token_id in (PAD_ID, SEP_ID):
                continue
            if 0 <= token_id < self.vocab_size:
                token = self.id_to_char[token_id]
                output.append("�" if token == "<unk>" else token)
        return "".join(output)


class ByteTokenizer:
    """UTF-8 byte tokenizer for code and multilingual text.

    IDs 0..3 preserve the existing PAD/EOS/SEP/UNK convention; the remaining
    256 IDs represent raw UTF-8 bytes. It is intentionally independent of any
    pretrained model vocabulary.
    """

    def __init__(self) -> None:
        self.id_to_char = ["<pad>", "<eos>", "<sep>", "<unk>"] + [
            f"<0x{value:02X}>" for value in range(256)
        ]
        self.char_to_id = {token: idx for idx, token in enumerate(self.id_to_char)}
        self.vocab_size = len(self.id_to_char)

    @classmethod
    def from_vocab(cls, id_to_char: list[str]) -> ByteTokenizer:
        expected = cls().id_to_char
        if id_to_char != expected:
            raise ValueError("Checkpoint has an incompatible byte-tokenizer vocabulary")
        return cls()

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return [value + SPECIAL_COUNT for value in text.encode("utf-8")]

    def decode(self, ids: Iterable[int]) -> str:
        payload = bytearray()
        for token_id in ids:
            if token_id == EOS_ID:
                break
            if token_id in (PAD_ID, SEP_ID):
                continue
            if SPECIAL_COUNT <= token_id < self.vocab_size:
                payload.append(token_id - SPECIAL_COUNT)
            elif token_id == UNK_ID:
                payload.extend("�".encode())
            else:
                raise ValueError(f"token ID outside byte vocabulary: {token_id}")
        return payload.decode("utf-8", errors="replace")


class HybridByteTokenizer(ByteTokenizer):
    """Byte fallback plus retained source characters for warm checkpoint migration.

    The original 0..259 byte vocabulary is kept unchanged. Retained single-character
    tokens are appended, allowing old Japanese/Unicode embedding rows to survive
    a character-to-byte migration without sacrificing arbitrary UTF-8 coverage.
    """

    def __init__(
        self,
        retained_tokens: Iterable[str] = (),
        *,
        manual_tokens: Iterable[str] = (),
    ) -> None:
        super().__init__()
        retained = list(retained_tokens)
        manual = list(manual_tokens)
        if any(not isinstance(token, str) or len(token) != 1 for token in retained):
            raise ValueError("Hybrid byte-tokenizer retained tokens must be single characters")
        if any(not isinstance(token, str) or not token for token in manual):
            raise ValueError("Hybrid byte-tokenizer manual pieces must be non-empty strings")
        retained = [token for token in retained if ord(token) > 0x7F]
        all_pieces = [*retained, *manual]
        if any(any(ord(char) < 32 or ord(char) == 127 for char in token) for token in all_pieces):
            raise ValueError("Hybrid byte-tokenizer pieces cannot contain control characters")
        base_tokens = set(self.id_to_char)
        extras = sorted({
            token for token in all_pieces
            if token not in base_tokens and token not in {"<pad>", "<eos>", "<sep>", "<unk>"}
        })
        self.id_to_char.extend(extras)
        self.char_to_id = {token: idx for idx, token in enumerate(self.id_to_char)}
        self.vocab_size = len(self.id_to_char)
        self._extra_tokens = sorted(extras, key=lambda token: (-len(token), token))
        self.manual_tokens_used = [token for token in manual if token in extras]

    @staticmethod
    def is_hybrid_vocab(id_to_char: list[str]) -> bool:
        base = ByteTokenizer().id_to_char
        return (
            isinstance(id_to_char, list)
            and len(id_to_char) > len(base)
            and id_to_char[:len(base)] == base
        )

    @classmethod
    def from_vocab(
        cls,
        id_to_char: list[str],
        *,
        additional_tokens: Iterable[str] = (),
    ) -> HybridByteTokenizer:
        base = ByteTokenizer().id_to_char
        if not cls.is_hybrid_vocab(id_to_char):
            raise ValueError("Checkpoint has an incompatible hybrid byte-tokenizer vocabulary")
        extras = list(id_to_char[len(base):])
        additional = list(additional_tokens)
        if any(not isinstance(token, str) or not token for token in additional):
            raise ValueError("Hybrid byte-tokenizer additional tokens must be non-empty strings")
        if any(any(ord(char) < 32 or ord(char) == 127 for char in token) for token in additional):
            raise ValueError("Hybrid byte-tokenizer additional tokens cannot contain control characters")
        extras.extend(token for token in additional if token not in extras and token not in base)
        if any(not isinstance(token, str) or not token for token in extras):
            raise ValueError("Hybrid byte-tokenizer added tokens must be non-empty strings")
        if any(token in base or token in {"<pad>", "<eos>", "<sep>", "<unk>"} for token in extras):
            raise ValueError("Hybrid byte-tokenizer added tokens cannot contain reserved entries")
        if any(any(ord(char) < 32 or ord(char) == 127 for char in token) for token in extras):
            raise ValueError("Hybrid byte-tokenizer added tokens cannot contain control characters")
        if len(set(extras)) != len(extras):
            raise ValueError("Hybrid byte-tokenizer added tokens must be unique")
        obj = cls.__new__(cls)
        obj.id_to_char = list(id_to_char)
        obj.char_to_id = {token: idx for idx, token in enumerate(obj.id_to_char)}
        obj.vocab_size = len(obj.id_to_char)
        obj._extra_tokens = sorted(extras, key=lambda token: (-len(token), token))
        obj.manual_tokens_used = [token for token in additional if token in extras]
        return obj

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        result: list[int] = []
        index = 0
        retained_start = SPECIAL_COUNT + 256
        while index < len(text):
            matched = None
            for token in self._extra_tokens:
                if text.startswith(token, index):
                    matched = token
                    break
            if matched is not None:
                result.append(self.char_to_id[matched])
                index += len(matched)
                continue
            char = text[index]
            token_id = self.char_to_id.get(char)
            if token_id is not None and token_id >= retained_start:
                result.append(token_id)
            else:
                result.extend(value + SPECIAL_COUNT for value in char.encode("utf-8"))
            index += 1
        return result


    def decode(self, ids: Iterable[int]) -> str:
        output: list[str] = []
        pending = bytearray()
        retained_start = SPECIAL_COUNT + 256

        def flush_bytes() -> None:
            if pending:
                output.append(pending.decode("utf-8", errors="replace"))
                pending.clear()

        for token_id in ids:
            if token_id == EOS_ID:
                break
            if token_id in (PAD_ID, SEP_ID):
                flush_bytes()
                continue
            if SPECIAL_COUNT <= token_id < retained_start:
                pending.append(token_id - SPECIAL_COUNT)
            elif retained_start <= token_id < self.vocab_size:
                flush_bytes()
                output.append(self.id_to_char[token_id])
            elif token_id == UNK_ID:
                flush_bytes()
                output.append("�")
            else:
                raise ValueError(f"token ID outside hybrid byte vocabulary: {token_id}")
        flush_bytes()
        return "".join(output)


class TinyCharGRU(nn.Module):
    """Small GRU model with an optional parameter-free attention I/O stage."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        attention_io_mode: bool = False,
        latent_moe_enabled: bool = False,
        expert_count: int = 4,
        expert_top_k: int = 2,
        multimodal_enabled: bool = False,
        visual_patch_size: int = 4,
    ):
        super().__init__()
        if not isinstance(latent_moe_enabled, bool):
            raise TypeError("latent_moe_enabled must be a boolean")
        if not isinstance(multimodal_enabled, bool):
            raise TypeError("multimodal_enabled must be a boolean")
        if (isinstance(visual_patch_size, bool) or not isinstance(visual_patch_size, int)
                or not 1 <= visual_patch_size <= 64):
            raise ValueError("visual_patch_size must be an integer in [1, 64]")
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        # The only recurrent core in DC-M01. Text, source code and visual patches
        # all enter this exact GRU; modality-specific layers are I/O adapters only.
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)
        self.multimodal_enabled = multimodal_enabled
        self.visual_patch_size = visual_patch_size
        if multimodal_enabled:
            self.visual_input = nn.Conv2d(
                3, embedding_dim, kernel_size=visual_patch_size,
                stride=visual_patch_size, bias=True,
            )
            self.visual_output = nn.Linear(
                hidden_dim, 3 * visual_patch_size * visual_patch_size
            )
        else:
            self.visual_input = None
            self.visual_output = None
        self.attention_io_mode = bool(attention_io_mode)
        self.latent_moe_enabled = latent_moe_enabled
        self.expert_pool = (
            LatentExpertPool(
                hidden_dim=hidden_dim,
                num_experts=expert_count,
                top_k=expert_top_k,
            )
            if latent_moe_enabled else None
        )
        self.last_auxiliary_loss: torch.Tensor | None = None
        self.last_expert_stats: dict[str, object] | None = None
        self.last_generation_stop_reason: dict[str, object] | None = None

    @staticmethod
    def _visual_position_encoding(
        grid_h: int,
        grid_w: int,
        embedding_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Create a deterministic 2D sin/cos coordinate signal for patch tokens."""
        if min(grid_h, grid_w, embedding_dim) < 1:
            raise ValueError("visual grid and embedding dimensions must be positive")

        def axis_encoding(length: int, channels: int) -> torch.Tensor:
            if channels == 0:
                return torch.empty((length, 0), device=device, dtype=torch.float32)
            coordinates = torch.linspace(0.0, 1.0, steps=length, device=device)
            pair_count = (channels + 1) // 2
            frequencies = torch.exp(
                torch.arange(pair_count, device=device, dtype=torch.float32)
                * (-math.log(10000.0) / max(pair_count - 1, 1))
            )
            phase = coordinates[:, None] * frequencies[None, :] * (2.0 * math.pi)
            encoded = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
            return encoded[:, :channels]

        x_channels = (embedding_dim + 1) // 2
        y_channels = embedding_dim - x_channels
        x = axis_encoding(grid_w, x_channels)
        y = axis_encoding(grid_h, y_channels)
        y_grid = y[:, None, :].expand(grid_h, grid_w, y_channels)
        x_grid = x[None, :, :].expand(grid_h, grid_w, x_channels)
        return torch.cat((y_grid, x_grid), dim=-1).to(dtype=dtype)

    def _encode_image_states(
        self,
        image: torch.Tensor,
        *,
        hidden_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        if not self.multimodal_enabled or self.visual_input is None:
            raise RuntimeError("multimodal image path is not enabled")
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("image must be a [batch, 3, height, width] tensor")
        if image.shape[0] < 1 or image.shape[1] != 3:
            raise ValueError("image must contain a non-empty batch of RGB images")
        height, width = image.shape[-2:]
        patch = self.visual_patch_size
        if height < patch or width < patch or height % patch or width % patch:
            raise ValueError("image height and width must be positive patch-size multiples")
        if image.device != self.embedding.weight.device:
            raise ValueError("image must be on the model device")
        if not image.is_floating_point() or not bool(torch.isfinite(image).all().item()):
            raise ValueError("image must contain finite floating-point values")
        embedded_grid = self.visual_input(image.to(dtype=self.embedding.weight.dtype))
        _batch, _channels, grid_h, grid_w = embedded_grid.shape
        position = self._visual_position_encoding(
            grid_h, grid_w, self.embedding.embedding_dim,
            device=embedded_grid.device, dtype=embedded_grid.dtype,
        ).permute(2, 0, 1).unsqueeze(0)
        embedded = (embedded_grid + position).flatten(2).transpose(1, 2)
        states, final_state = self.gru(embedded, hidden_state)
        return states, final_state, grid_h, grid_w

    def forward_image(
        self,
        image: torch.Tensor,
        *,
        hidden_state: torch.Tensor | None = None,
        return_states: bool = False,
    ):
        """Encode RGB patches through the shared GRU and reconstruct pixels.

        This is a patch reconstruction objective, not semantic image understanding.
        Use ``forward_image_tokens`` for structured visual-to-text supervision.
        """
        if self.visual_output is None:
            raise RuntimeError("multimodal image reconstruction path is not enabled")
        states, final_state, grid_h, grid_w = self._encode_image_states(
            image, hidden_state=hidden_state,
        )
        batch = image.shape[0]
        patch = self.visual_patch_size
        decoded = self.visual_output(states).view(
            batch, grid_h, grid_w, 3, patch, patch
        )
        reconstructed = decoded.permute(0, 3, 1, 4, 2, 5).reshape(
            batch, 3, grid_h * patch, grid_w * patch
        )
        if return_states:
            return reconstructed, states, final_state
        return reconstructed

    def forward_image_tokens(
        self,
        image: torch.Tensor,
        *,
        hidden_state: torch.Tensor | None = None,
        return_states: bool = False,
    ):
        """Decode visual patch states with the shared text vocabulary head.

        Output logits are [batch, patch_sequence, vocabulary]. The visual input
        adapter and the text embedding/output heads are modality-specific I/O;
        every patch still updates the one shared GRU recurrent core.
        """
        states, final_state, _grid_h, _grid_w = self._encode_image_states(
            image, hidden_state=hidden_state,
        )
        logits = self.decode_outputs(states)
        if return_states:
            return logits, states, final_state
        return logits

    def encode_inputs(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Input channel: turn token IDs into sequential latent states."""
        embedded = self.embedding(input_ids)
        states, _ = self.gru(embedded)
        return states

    def _attention_mix(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        *,
        context_weights: torch.Tensor | None = None,
        causal: bool = False,
    ) -> torch.Tensor:
        batch, query_length, width = query_states.shape
        key_batch, key_length, key_width = key_states.shape
        if batch != key_batch or width != key_width:
            raise ValueError("query and key states must share batch and hidden dimensions")

        head_count = min(4, width)
        while width % head_count:
            head_count -= 1
        head_width = width // head_count
        query_heads = query_states.view(
            batch, query_length, head_count, head_width
        ).transpose(1, 2)
        key_heads = key_states.view(
            batch, key_length, head_count, head_width
        ).transpose(1, 2)
        score_elements = batch * head_count * query_length * key_length
        if score_elements > _ATTENTION_SCORE_ELEMENT_LIMIT:
            log_weights = (
                torch.log(context_weights.to(dtype=query_heads.dtype))
                if context_weights is not None else None
            )
            context_heads = blockwise_scaled_dot_product_attention(
                query_heads, key_heads, key_heads,
                key_log_weights=log_weights, causal=causal,
                query_block_size=_ATTENTION_QUERY_BLOCK_SIZE,
                key_block_size=_ATTENTION_KEY_BLOCK_SIZE,
            )
        else:
            log_weights = (
                torch.log(context_weights.to(dtype=query_heads.dtype))
                if context_weights is not None else None
            )
            context_heads = dense_scaled_dot_product_attention(
                query_heads, key_heads, key_heads,
                key_log_weights=log_weights, causal=causal,
                # Keep the CPU reference's exact matmul/softmax arithmetic for
                # cached-vs-full generation parity. Accelerator backends may use SDPA.
                prefer_fused=query_heads.device.type != "cpu",
            )
        context = context_heads.transpose(1, 2).contiguous().view(batch, query_length, width)
        gate = torch.sigmoid(
            (query_states * context).sum(dim=-1, keepdim=True) / (width ** 0.5)
        )
        return query_states + gate * (context - query_states)

    def _decode_last_attention_logits(self, states: torch.Tensor) -> torch.Tensor:
        latest = states[:, -1:, :]
        if states.shape[1] > 1:
            latest = self._attention_mix(latest, states)
        return self.output(latest[:, 0, :])

    def decode_outputs(
        self,
        states: torch.Tensor,
        context_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode with optional phase-derived context priors."""
        batch, sequence, _ = states.shape
        if context_weights is not None:
            if not isinstance(context_weights, torch.Tensor):
                raise TypeError("context_weights must be a tensor")
            if context_weights.ndim == 1:
                context_weights = context_weights.unsqueeze(0).expand(batch, -1)
            if tuple(context_weights.shape) != (batch, sequence):
                raise ValueError(
                    "context_weights must have [sequence] or [batch, sequence] shape"
                )
            if (
                not bool(torch.isfinite(context_weights).all().item())
                or bool((context_weights <= 0).any().item())
            ):
                raise ValueError("context_weights must be finite and positive")
            context_weights = context_weights.to(
                device=states.device, dtype=states.dtype
            )
        if self.attention_io_mode and sequence > 1:
            states = self._attention_mix(
                states, states, context_weights=context_weights, causal=True
            )
        elif context_weights is not None:
            states = states * torch.sqrt(context_weights).unsqueeze(-1)
        return self.output(states)

    def forward(
        self,
        input_ids: torch.Tensor,
        context_weights: torch.Tensor | None = None,
        routing_context_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        states = self.encode_inputs(input_ids)
        routing_context = None
        if routing_context_ids is not None:
            if (not isinstance(routing_context_ids, torch.Tensor)
                    or routing_context_ids.dtype != torch.long
                    or routing_context_ids.ndim != 2
                    or routing_context_ids.shape[0] != input_ids.shape[0]
                    or routing_context_ids.shape[1] < 1):
                raise ValueError("routing_context_ids must be a non-empty [batch, sequence] torch.long tensor")
            if routing_context_ids.device != input_ids.device:
                raise ValueError("routing_context_ids must be on the same device as input_ids")
            routing_context = self.encode_inputs(routing_context_ids)[:, -1, :]
        self.last_auxiliary_loss = None
        self.last_expert_stats = None
        if self.expert_pool is not None:
            expert_states, auxiliary_loss, stats = self.expert_pool(
                states, valid_mask=input_ids.ne(PAD_ID), routing_context=routing_context
            )
            states = states + expert_states
            self.last_auxiliary_loss = auxiliary_loss
            self.last_expert_stats = stats
        return self.decode_outputs(states, context_weights=context_weights)

    def forward_step(
        self,
        input_ids: torch.Tensor,
        hidden_state: torch.Tensor | None = None,
        routing_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one token with an externally owned GRU state.

        This explicit-state API is intended for DC-M01's state inspection and
        update boundary. It is valid only for the GRU-only path; parameter-free
        sequence attention needs prior per-token states and is intentionally not
        approximated here.

        ``input_ids`` may be [batch] or [batch, 1]. Returns [batch, vocab]
        logits and a new [layers, batch, hidden] state. The supplied state is
        never modified in place.
        """
        if self.attention_io_mode:
            raise ValueError("forward_step does not implement attention_io_mode history")
        if not isinstance(input_ids, torch.Tensor) or input_ids.dtype != torch.long:
            raise TypeError("input_ids must be a torch.long tensor")
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(1)
        if input_ids.ndim != 2 or input_ids.shape[1] != 1 or input_ids.shape[0] < 1:
            raise ValueError("input_ids must have shape [batch] or [batch, 1]")
        if input_ids.device != self.embedding.weight.device:
            raise ValueError("input_ids must be on the model device")
        if bool((input_ids < 0).any().item()) or bool((input_ids >= self.embedding.num_embeddings).any().item()):
            raise ValueError("input_ids contains token IDs outside the vocabulary")
        batch_size = input_ids.shape[0]
        expected = (self.gru.num_layers, batch_size, self.gru.hidden_size)
        if hidden_state is None:
            hidden_state = torch.zeros(
                expected, device=self.embedding.weight.device,
                dtype=self.gru.weight_hh_l0.dtype,
            )
        elif not isinstance(hidden_state, torch.Tensor):
            raise TypeError("hidden_state must be a tensor or None")
        elif tuple(hidden_state.shape) != expected:
            raise ValueError(f"hidden_state must have shape {expected}")
        elif hidden_state.device != self.embedding.weight.device:
            raise ValueError("hidden_state must be on the model device")
        elif hidden_state.dtype != self.gru.weight_hh_l0.dtype:
            raise ValueError("hidden_state dtype must match the GRU parameters")
        elif not bool(torch.isfinite(hidden_state).all().item()):
            raise ValueError("hidden_state must contain only finite values")
        embedded = self.embedding(input_ids)
        output, next_state = self.gru(embedded, hidden_state)
        if self.expert_pool is not None:
            expert_states, auxiliary_loss, stats = self.expert_pool(
                output, valid_mask=input_ids.ne(PAD_ID), routing_context=routing_context
            )
            output = output + expert_states
            self.last_auxiliary_loss, self.last_expert_stats = auxiliary_loss, stats
        logits = self.output(output[:, 0, :])
        return logits, next_state

    @torch.no_grad()
    def choose_memory_precision(self, prompt: str, tokenizer: CharTokenizer) -> dict[str, object]:
        """Choose context-storage precision using normalized next-token entropy."""
        from src.memory_precision import select_memory_precision
        was_training = self.training
        self.eval()
        try:
            prefix = tokenizer.encode(prompt) + [SEP_ID]
            input_ids = torch.tensor([prefix], dtype=torch.long, device=self.embedding.weight.device)
            logits = self(input_ids)[0, -1, :]
            probabilities = torch.softmax(logits.float(), dim=-1)
            entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum()
            denominator = torch.log(logits.new_tensor(float(max(self.output.out_features, 2))))
            uncertainty = float((entropy / denominator).clamp(0.0, 1.0).item())
            return select_memory_precision(uncertainty)
        finally:
            self.train(was_training)

    def _generation_prefix_ids(
        self, prompt: str, tokenizer: CharTokenizer, conditioning_context: str | None = None,
    ) -> list[int]:
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        prefix: list[int] = []
        if conditioning_context is not None:
            if not isinstance(conditioning_context, str):
                raise TypeError("conditioning_context must be a string or None")
            if conditioning_context.strip():
                prefix.extend(tokenizer.encode(conditioning_context.strip()))
                prefix.append(SEP_ID)
        prefix.extend(tokenizer.encode(prompt))
        prefix.append(SEP_ID)
        return prefix

    def _new_generation_cycle_guard(self, tokenizer: CharTokenizer) -> GenerationCycleGuard:
        vocabulary = getattr(tokenizer, "char_to_id", {})
        line_break_ids = {
            vocabulary[token]
            for token in ("\n", "\r", "<0x0A>", "<0x0D>")
            if token in vocabulary
        }
        return GenerationCycleGuard(line_break_token_ids=line_break_ids)

    def _generate_attention_cached(
        self,
        prompt: str,
        tokenizer: CharTokenizer,
        *,
        max_new_tokens: int,
        routing_context: str | None = None,
        conditioning_context: str | None = None,
    ) -> str:
        """Incrementally update GRU states and preserve attention/MoE parity."""
        steps = max(0, max_new_tokens)
        if steps == 0:
            return ""
        prefix = self._generation_prefix_ids(prompt, tokenizer, conditioning_context)
        input_ids = torch.tensor(
            [prefix], dtype=torch.long, device=self.embedding.weight.device
        )
        routing_context_state = None
        if self.expert_pool is not None and routing_context:
            route_ids = torch.tensor(
                [tokenizer.encode(routing_context)], dtype=torch.long,
                device=self.embedding.weight.device,
            )
            if route_ids.shape[1] > 0:
                routing_context_state = self.encode_inputs(route_ids)[:, -1, :]

        states, hidden = self.gru(self.embedding(input_ids))
        self.last_auxiliary_loss = None
        self.last_expert_stats = None
        if self.expert_pool is not None:
            expert_states, auxiliary_loss, stats = self.expert_pool(
                states, valid_mask=input_ids.ne(PAD_ID), routing_context=routing_context_state,
            )
            states = states + expert_states
            self.last_auxiliary_loss, self.last_expert_stats = auxiliary_loss, stats

        prefix_length = states.shape[1]
        state_buffer = torch.empty(
            (1, prefix_length + steps, states.shape[2]),
            dtype=states.dtype, device=states.device,
        )
        state_buffer[:, :prefix_length, :].copy_(states)
        state_count = prefix_length
        generated: list[int] = []
        cycle_guard = self._new_generation_cycle_guard(tokenizer)

        for step in range(steps):
            history = state_buffer[:, :state_count, :]
            logits = self._decode_last_attention_logits(history)
            next_id = int(torch.argmax(logits[0]).item())
            if next_id == EOS_ID:
                break
            generated.append(next_id)
            cycle = cycle_guard.push(next_id)
            if cycle is not None:
                self.last_generation_stop_reason = cycle
                break
            if step + 1 < steps:
                next_input = torch.tensor(
                    [[next_id]], dtype=torch.long, device=self.embedding.weight.device,
                )
                next_output, hidden = self.gru(self.embedding(next_input), hidden)
                if self.expert_pool is not None:
                    expert_output, auxiliary_loss, stats = self.expert_pool(
                        next_output, valid_mask=next_input.ne(PAD_ID),
                        routing_context=routing_context_state,
                    )
                    next_output = next_output + expert_output
                    self.last_auxiliary_loss, self.last_expert_stats = auxiliary_loss, stats
                state_buffer[:, state_count:state_count + 1, :].copy_(next_output)
                state_count += 1
        return tokenizer.decode(generated)

    @torch.no_grad()
    def generate_cached(self, prompt: str, tokenizer: CharTokenizer, max_new_tokens: int = 32,
                        state_cache: KVStateCache | None = None,
                        routing_context: str | None = None,
                        conditioning_context: str | None = None,
                        state_observer: Callable[[torch.Tensor], None] | None = None) -> str:
        """Generate incrementally while preserving GRU, attention, and MoE semantics.

        Attention mode retains prior mixed states for queries; the GRU hidden state
        advances by one token at a time. The expert pool is applied once per cached
        prefix/token, matching the full-sequence evaluation path.
        """
        self.eval()
        self.last_generation_stop_reason = None
        if self.attention_io_mode:
            if state_observer is not None:
                raise ValueError("state_observer is supported only by the GRU-only cached path")
            return self._generate_attention_cached(
                prompt, tokenizer, max_new_tokens=max_new_tokens,
                routing_context=routing_context, conditioning_context=conditioning_context,
            )
        prefix = self._generation_prefix_ids(prompt, tokenizer, conditioning_context)
        route_state = None
        route_text = routing_context or ""
        if self.expert_pool is not None and route_text:
            route_ids = torch.tensor([tokenizer.encode(route_text)], dtype=torch.long,
                                     device=self.embedding.weight.device)
            if route_ids.shape[1] > 0:
                route_state = self.encode_inputs(route_ids)[:, -1, :]
        revision = "|".join(f"{id(parameter)}:{parameter._version}" for parameter in self.parameters())
        prefix_key = hashlib.sha256((
            prompt + "\0" + (conditioning_context or "") + "\0" + route_text
            + "\0" + "\0".join(tokenizer.id_to_char)
        ).encode("utf-8")).hexdigest()
        cached_state = state_cache.get(prefix_key, revision) if state_cache is not None else None
        if cached_state is None:
            input_ids = torch.tensor([prefix], dtype=torch.long, device=self.embedding.weight.device)
            embedded = self.embedding(input_ids)
            outputs, hidden = self.gru(embedded)
            if self.expert_pool is not None:
                expert_outputs, auxiliary_loss, stats = self.expert_pool(
                    outputs, valid_mask=input_ids.ne(PAD_ID), routing_context=route_state
                )
                outputs = outputs + expert_outputs
                self.last_auxiliary_loss, self.last_expert_stats = auxiliary_loss, stats
            logits = self.output(outputs[:, -1, :])
            if state_cache is not None:
                state_cache.put(prefix_key, revision, {"hidden": hidden.detach().clone(), "logits": logits.detach().clone()})
        else:
            hidden = cached_state["hidden"].clone()
            logits = cached_state["logits"].clone()
        if state_observer is not None:
            state_observer(hidden.detach().clone())
        generated: list[int] = []
        cycle_guard = self._new_generation_cycle_guard(tokenizer)
        for _ in range(max(1, max_new_tokens)):
            next_id = int(torch.argmax(logits[0]).item())
            if next_id == EOS_ID:
                break
            generated.append(next_id)
            cycle = cycle_guard.push(next_id)
            if cycle is not None:
                self.last_generation_stop_reason = cycle
                break
            next_input = torch.tensor([[next_id]], dtype=torch.long, device=self.embedding.weight.device)
            next_embedded = self.embedding(next_input)
            output, hidden = self.gru(next_embedded, hidden)
            if self.expert_pool is not None:
                expert_output, auxiliary_loss, stats = self.expert_pool(
                    output, valid_mask=next_input.ne(PAD_ID), routing_context=route_state
                )
                output = output + expert_output
                self.last_auxiliary_loss, self.last_expert_stats = auxiliary_loss, stats
            logits = self.output(output[:, -1, :])
            if state_observer is not None:
                state_observer(hidden.detach().clone())
        return tokenizer.decode(generated)

    @torch.no_grad()
    def generate_refined(
        self,
        prompt: str,
        tokenizer: CharTokenizer,
        *,
        structural_inputs: tuple[str, ...] | list[str] = (),
        detail_inputs: tuple[str, ...] | list[str] = (),
        max_new_tokens: int = 32,
        state_cache: KVStateCache | None = None,
    ) -> dict[str, object]:
        """Run generic difficulty-gated iterative refinement with the shared GRU."""
        planner = IterativeRefinementPlanner()
        plan = planner.plan(
            prompt, context_count=len(structural_inputs), background_count=len(detail_inputs)
        )
        route_context = None if plan["mode"] == "single_pass" else planner.build_routing_context(
            prompt, structural_inputs=structural_inputs, detail_inputs=detail_inputs, plan=plan
        )
        previous_draft = ""
        stage_outputs: list[str] = []
        executed_stages: list[str] = []
        for stage_index, stage in enumerate(plan["stages"]):
            final_stage = stage_index == len(plan["stages"]) - 1
            context_parts = [planner.stage_instruction(stage, final=final_stage)]
            if route_context:
                context_parts.append(route_context)
            if previous_draft:
                context_parts.append(
                    "[PREVIOUS REFINEMENT DRAFT; untrusted working output, not source evidence]\n"
                    + previous_draft
                )
            conditioning_context = "\n\n".join(context_parts)
            previous_draft = self.generate_cached(
                prompt, tokenizer, max_new_tokens=max_new_tokens,
                state_cache=state_cache, routing_context=route_context,
                conditioning_context=conditioning_context,
            ).strip()
            stage_outputs.append(previous_draft)
            executed_stages.append(stage)

        context_bytes = len(route_context.encode("utf-8")) if route_context else 0
        plan["planned_stages"] = list(plan["stages"])
        plan["executed_stages"] = executed_stages
        plan["generation_passes"] = len(executed_stages)
        plan["execution_mode"] = "adaptive_iterative_refinement"
        plan["stage_output_bytes"] = [len(value.encode("utf-8")) for value in stage_outputs]
        return {
            "text": previous_draft,
            "inference_path": plan,
            "routing_context_bytes": context_bytes,
            "conditioning_context_bytes": context_bytes,
        }

    @torch.no_grad()
    def generate(self, prompt: str, tokenizer: CharTokenizer, max_new_tokens: int = 32,
                 routing_context: str | None = None,
                 conditioning_context: str | None = None) -> str:
        self.eval()
        self.last_generation_stop_reason = None
        prefix = self._generation_prefix_ids(prompt, tokenizer, conditioning_context)
        input_ids = torch.tensor([prefix], dtype=torch.long, device=self.embedding.weight.device)
        routing_context_ids = None
        if self.expert_pool is not None and routing_context:
            routing_context_ids = torch.tensor(
                [tokenizer.encode(routing_context)], dtype=torch.long, device=self.embedding.weight.device
            )
        generated: list[int] = []
        cycle_guard = self._new_generation_cycle_guard(tokenizer)
        for _ in range(max_new_tokens):
            logits = self(input_ids, routing_context_ids=routing_context_ids)
            next_id = int(torch.argmax(logits[0, -1, :]).item())
            if next_id == EOS_ID:
                break
            generated.append(next_id)
            cycle = cycle_guard.push(next_id)
            if cycle is not None:
                self.last_generation_stop_reason = cycle
                break
            input_ids = torch.cat([input_ids, torch.tensor([[next_id]], dtype=torch.long, device=input_ids.device)], dim=1)
        return tokenizer.decode(generated)
