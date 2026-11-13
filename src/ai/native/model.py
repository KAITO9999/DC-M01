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
from src.ai.duplex_inference import NCMInferencePath
from src.ai.native.latent_experts import LatentExpertPool

PAD_ID = 0
EOS_ID = 1
SEP_ID = 2
UNK_ID = 3
SPECIAL_COUNT = 4


class CharTokenizer:
    """Deterministic character tokenizer with explicit separator/EOS tokens."""

    def __init__(self, chars: Iterable[str]):
        unique_chars = sorted(set(chars))
        self.id_to_char = ["<pad>", "<eos>", "<sep>", "<unk>"] + unique_chars
        self.char_to_id = {char: idx for idx, char in enumerate(self.id_to_char)}
        self.vocab_size = len(self.id_to_char)

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> CharTokenizer:
        return cls(char for text in texts for char in text)

    @classmethod
    def from_vocab(cls, id_to_char: list[str]) -> CharTokenizer:
        if id_to_char == ByteTokenizer().id_to_char:
            return ByteTokenizer.from_vocab(id_to_char)
        if id_to_char[:SPECIAL_COUNT] != ["<pad>", "<eos>", "<sep>", "<unk>"]:
            raise ValueError("Checkpoint has an incompatible tokenizer vocabulary")
        obj = cls.__new__(cls)
        obj.id_to_char = list(id_to_char)
        obj.char_to_id = {char: idx for idx, char in enumerate(obj.id_to_char)}
        obj.vocab_size = len(obj.id_to_char)
        return obj

    def encode(self, text: str) -> list[int]:
        return [self.char_to_id.get(char, UNK_ID) for char in text]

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

    def decode_outputs(
        self,
        states: torch.Tensor,
        context_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode with optional phase-derived context priors."""
        batch, sequence, width = states.shape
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
            head_count = min(4, width)
            while width % head_count:
                head_count -= 1
            head_width = width // head_count
            heads = states.view(
                batch, sequence, head_count, head_width
            ).transpose(1, 2)
            scores = torch.matmul(
                heads, heads.transpose(-1, -2)
            ) / (head_width ** 0.5)
            if context_weights is not None:
                key_bias = torch.log(context_weights.to(dtype=scores.dtype))
                scores = scores + key_bias[:, None, None, :]
            causal_mask = torch.triu(
                torch.ones(
                    sequence, sequence, dtype=torch.bool, device=states.device
                ),
                diagonal=1,
            )
            scores = scores.masked_fill(
                causal_mask.view(1, 1, sequence, sequence), float("-inf")
            )
            attention = torch.softmax(scores, dim=-1)
            context = torch.matmul(attention, heads).transpose(1, 2).contiguous().view(
                batch, sequence, width
            )
            gate = torch.sigmoid(
                (states * context).sum(dim=-1, keepdim=True) / (width ** 0.5)
            )
            states = states + gate * (context - states)
        elif context_weights is not None:
            # Non-attention legacy checkpoints still get a direct, bounded
            # per-position prior; sqrt limits its dynamic range.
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

    @torch.no_grad()
    def generate_cached(self, prompt: str, tokenizer: CharTokenizer, max_new_tokens: int = 32,
                        state_cache: KVStateCache | None = None,
                        routing_context: str | None = None,
                        state_observer: Callable[[torch.Tensor], None] | None = None) -> str:
        """Use cached GRU prefix state, or the full causal decoder when attention is active.

        The GRU-only cache cannot reproduce sequence attention unless all previous
        states are retained. Falling back preserves semantic parity in attention mode.
        """
        self.eval()
        if self.attention_io_mode:
            if state_observer is not None:
                raise ValueError("state_observer is supported only by the GRU-only cached path")
            return self.generate(prompt, tokenizer, max_new_tokens=max_new_tokens,
                                 routing_context=routing_context)
        prefix = tokenizer.encode(prompt) + [SEP_ID]
        route_state = None
        route_text = routing_context or ""
        if route_text:
            route_ids = torch.tensor([tokenizer.encode(route_text)], dtype=torch.long,
                                     device=self.embedding.weight.device)
            if route_ids.shape[1] > 0:
                route_state = self.encode_inputs(route_ids)[:, -1, :]
        revision = "|".join(f"{id(parameter)}:{parameter._version}" for parameter in self.parameters())
        prefix_key = hashlib.sha256((prompt + "\0" + route_text + "\0" + "\0".join(tokenizer.id_to_char)).encode("utf-8")).hexdigest()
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
        for _ in range(max(1, max_new_tokens)):
            next_id = int(torch.argmax(logits[0]).item())
            if next_id == EOS_ID:
                break
            generated.append(next_id)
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
    def generate_ncm(
        self,
        prompt: str,
        tokenizer: CharTokenizer,
        *,
        structural_inputs: tuple[str, ...] | list[str] = (),
        detail_inputs: tuple[str, ...] | list[str] = (),
        max_new_tokens: int = 32,
        state_cache: KVStateCache | None = None,
    ) -> dict[str, object]:
        """Route multiscale context into the existing shared MoE router."""
        planner = NCMInferencePath()
        plan = planner.plan(prompt, context_count=len(structural_inputs), background_count=len(detail_inputs))
        route_context = None if plan["mode"] == "single_pass" else planner.build_routing_context(
            prompt, structural_inputs=structural_inputs, detail_inputs=detail_inputs, plan=plan
        )
        answer = self.generate_cached(
            prompt, tokenizer, max_new_tokens=max_new_tokens,
            state_cache=state_cache, routing_context=route_context,
        )
        return {"text": answer, "inference_path": plan,
                "routing_context_bytes": len(route_context.encode("utf-8")) if route_context else 0}

    @torch.no_grad()
    def generate(self, prompt: str, tokenizer: CharTokenizer, max_new_tokens: int = 32,
                 routing_context: str | None = None) -> str:
        self.eval()
        prefix = tokenizer.encode(prompt) + [SEP_ID]
        input_ids = torch.tensor([prefix], dtype=torch.long, device=self.embedding.weight.device)
        routing_context_ids = None
        if routing_context:
            routing_context_ids = torch.tensor(
                [tokenizer.encode(routing_context)], dtype=torch.long, device=self.embedding.weight.device
            )
        generated: list[int] = []
        for _ in range(max_new_tokens):
            logits = self(input_ids, routing_context_ids=routing_context_ids)
            next_id = int(torch.argmax(logits[0, -1, :]).item())
            if next_id == EOS_ID:
                break
            generated.append(next_id)
            input_ids = torch.cat([input_ids, torch.tensor([[next_id]], dtype=torch.long, device=input_ids.device)], dim=1)
        return tokenizer.decode(generated)
