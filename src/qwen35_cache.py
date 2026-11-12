"""Qwen3.5 hybrid-attention recurrent/KV state lifecycle.

This module owns model-session state only; it does not execute model layers.
It separates linear-attention recurrent+convolution state from full-attention
KV state and provides deterministic snapshots/fingerprints and transactions.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from src.qwen35_state import (
    append_attention_kv_state,
    causal_conv1d_step,
    gated_delta_step,
)


@dataclass
class Qwen35LayerState:
    kind: str
    recurrent: np.ndarray | None = None
    conv_history: np.ndarray | None = None
    key_cache: np.ndarray | None = None
    value_cache: np.ndarray | None = None

    def clone(self) -> Qwen35LayerState:
        return Qwen35LayerState(
            kind=self.kind,
            recurrent=None if self.recurrent is None else self.recurrent.copy(),
            conv_history=None if self.conv_history is None else self.conv_history.copy(),
            key_cache=None if self.key_cache is None else self.key_cache.copy(),
            value_cache=None if self.value_cache is None else self.value_cache.copy(),
        )


class Qwen35StateCache:
    """State container for a configured Qwen3.5 text decoder session.

    Tensor layouts:
      recurrent: [batch, value_heads, key_dim, value_dim]
      conv_history: [batch, conv_channels, kernel_size - 1]
      KV cache: [batch, sequence, kv_heads, head_dim]

    The caller passes layer_types from the model config; the cache does not
    infer architecture patterns from layer index arithmetic.
    """

    _KINDS: ClassVar[frozenset[str]] = frozenset({"linear_attention", "full_attention"})

    def __init__(
        self,
        layer_types: Sequence[str],
        batch_size: int,
        num_value_heads: int,
        key_dim: int,
        value_dim: int,
        conv_channels: int,
        conv_kernel_size: int,
        kv_heads: int,
        kv_key_dim: int,
        kv_value_dim: int,
        *,
        num_key_heads: int | None = None,
        model_fingerprint: str | None = None,
    ) -> None:
        if num_key_heads is None:
            num_key_heads = num_value_heads
        dims = {
            "batch_size": batch_size,
            "num_key_heads": num_key_heads,
            "num_value_heads": num_value_heads,
            "key_dim": key_dim,
            "value_dim": value_dim,
            "conv_channels": conv_channels,
            "conv_kernel_size": conv_kernel_size,
            "kv_heads": kv_heads,
            "kv_key_dim": kv_key_dim,
            "kv_value_dim": kv_value_dim,
        }
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in dims.values()):
            raise ValueError("all cache dimensions must be positive integers")
        kinds = tuple(layer_types)
        if not kinds:
            raise ValueError("layer_types must contain at least one layer")
        unknown = set(kinds) - self._KINDS
        if unknown:
            raise ValueError(f"unsupported layer type(s): {sorted(unknown)}")

        if model_fingerprint is not None and (
            not isinstance(model_fingerprint, str)
            or not re.fullmatch(r"[a-f0-9]{64}", model_fingerprint)
        ):
            raise ValueError("model_fingerprint must be None or a lowercase SHA-256")
        self.layer_types = kinds
        self.model_fingerprint = model_fingerprint
        self.config = {
            "dimensions": dims, "layer_types": list(kinds), "dtype": "float32",
            "model_fingerprint": model_fingerprint,
        }
        self._lock = threading.RLock()
        self._layers: list[Qwen35LayerState] = []
        for kind in kinds:
            if kind == "linear_attention":
                state = Qwen35LayerState(
                    kind=kind,
                    recurrent=np.zeros(
                        (batch_size, num_value_heads, key_dim, value_dim), dtype=np.float32
                    ),
                    conv_history=np.zeros(
                        (batch_size, conv_channels, conv_kernel_size - 1), dtype=np.float32
                    ),
                )
            else:
                state = Qwen35LayerState(
                    kind=kind,
                    key_cache=np.zeros((batch_size, 0, kv_heads, kv_key_dim), dtype=np.float32),
                    value_cache=np.zeros((batch_size, 0, kv_heads, kv_value_dim), dtype=np.float32),
                )
            self._layers.append(state)

    @classmethod
    def from_conversion_manifest(
        cls,
        manifest: dict[str, object],
        *,
        text_config: dict[str, object],
        batch_size: int = 1,
        model_fingerprint: str | None = None,
    ) -> Qwen35StateCache:
        """Build the typed cache from a validated source tensor-layer manifest.

        When no active-artifact fingerprint is supplied, the source checkpoint
        hash is used. For a derived GGUF/quantized runtime, callers should pass
        that exact artifact's SHA-256 so opaque state cannot cross model files.
        """
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
            raise ValueError("conversion manifest has an unsupported schema")
        source_hash = manifest.get("source_sha256")
        layer_types = manifest.get("layer_types")
        layer_count = manifest.get("layer_count")
        if not isinstance(source_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", source_hash):
            raise ValueError("conversion manifest source_sha256 is invalid")
        if not isinstance(layer_types, list) or not layer_types or any(
            value not in cls._KINDS for value in layer_types
        ):
            raise ValueError("conversion manifest layer_types are invalid or unsupported")
        if isinstance(layer_count, bool) or not isinstance(layer_count, int) or layer_count != len(layer_types):
            raise ValueError("conversion manifest layer_count does not match layer_types")
        records = manifest.get("layers")
        if not isinstance(records, list) or len(records) != len(layer_types):
            raise ValueError("conversion manifest per-layer records do not match layer_types")
        for index, record in enumerate(records):
            if not isinstance(record, dict) or record.get("layer") != index:
                raise ValueError("conversion manifest layer indices are not contiguous")
            expected_type = layer_types[index]
            linear = record.get("linear_attention", 0)
            full = record.get("full_attention", 0)
            if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in (linear, full)):
                raise ValueError(f"conversion manifest attention counts are invalid for layer {index}")
            if (expected_type == "linear_attention" and (linear <= 0 or full != 0)) or (
                expected_type == "full_attention" and (full <= 0 or linear != 0)
            ):
                raise ValueError(f"conversion manifest layer family mismatch at index {index}")
        from src.ai.native.recurrent_conversion import derive_qwen35_cache_dimensions
        dimensions = derive_qwen35_cache_dimensions(
            manifest, text_config=text_config, batch_size=batch_size,
        )
        return cls(
            layer_types, **dimensions,
            model_fingerprint=source_hash if model_fingerprint is None else model_fingerprint,
        )

    def __len__(self) -> int:
        return len(self._layers)

    def layer_state(self, index: int, expected_kind: str | None = None) -> Qwen35LayerState:
        if not isinstance(index, int) or index < 0 or index >= len(self._layers):
            raise IndexError(f"layer index out of range: {index}")
        state = self._layers[index]
        if expected_kind is not None and state.kind != expected_kind:
            raise ValueError(
                f"layer {index} is {state.kind}, not requested {expected_kind}"
            )
        return state

    @contextmanager
    def _layer_transaction(self, index: int) -> Iterator[Qwen35StateCache]:
        with self._lock:
            original = self.layer_state(index).clone()
            try:
                yield self
            except BaseException:
                self._layers[index] = original
                raise

    def apply_linear_attention_step(
        self,
        index: int,
        query: object,
        key: object,
        value: object,
        log_decay: object,
        beta: object,
    ) -> np.ndarray:
        with self._lock:
            return self._apply_linear_attention_step_unlocked(
                index, query, key, value, log_decay, beta,
            )

    def _apply_linear_attention_step_unlocked(
        self,
        index: int,
        query: object,
        key: object,
        value: object,
        log_decay: object,
        beta: object,
    ) -> np.ndarray:
        """Apply one explicit Gated Delta Rule token update to a linear layer.

        Inputs are [batch, heads, dim], or [heads, dim] for batch size one.
        The method stages all batch updates before committing the new state.
        It does not perform projections, normalization or feed-forward blocks.
        """
        state = self.layer_state(index, expected_kind="linear_attention")
        assert state.recurrent is not None
        dimensions = self.config["dimensions"]
        batch_size = dimensions["batch_size"]

        def batched(value_array: object, name: str, *, rank: int) -> np.ndarray:
            array = np.asarray(value_array, dtype=np.float32)
            if batch_size == 1 and array.ndim == rank - 1:
                array = array[None, ...]
            if array.ndim != rank or array.shape[0] != batch_size:
                raise ValueError(f"{name} must have batch dimension {batch_size}")
            if not np.isfinite(array).all():
                raise ValueError(f"{name} must contain only finite values")
            return array

        q = batched(query, "query", rank=3)
        k = batched(key, "key", rank=3)
        v = batched(value, "value", rank=3)
        if q.shape != k.shape or q.shape[1:] != state.recurrent.shape[1:3]:
            raise ValueError("query/key dimensions do not match the configured recurrent state")
        if v.shape[:2] != q.shape[:2] or v.shape[2] != state.recurrent.shape[3]:
            raise ValueError("value dimensions do not match the configured recurrent state")

        def controls(raw: object, name: str) -> np.ndarray:
            array = np.asarray(raw, dtype=np.float32)
            if array.ndim == 0:
                array = np.full((batch_size, q.shape[1]), array.item(), dtype=np.float32)
            elif array.shape == (q.shape[1],):
                array = np.broadcast_to(array, (batch_size, q.shape[1])).copy()
            elif array.shape == (batch_size, q.shape[1], 1):
                array = array[..., 0]
            if array.shape != (batch_size, q.shape[1]) or not np.isfinite(array).all():
                raise ValueError(f"{name} must be scalar, [heads], or [batch, heads]")
            return array

        decay = controls(log_decay, "log_decay")
        mix = controls(beta, "beta")
        outputs = []
        next_states = []
        for batch_index in range(batch_size):
            output, next_state = gated_delta_step(
                q[batch_index], k[batch_index], v[batch_index],
                decay[batch_index], mix[batch_index], state.recurrent[batch_index],
            )
            outputs.append(output)
            next_states.append(next_state)
        updated = np.stack(next_states, axis=0)
        candidate = Qwen35LayerState(kind=state.kind, recurrent=updated,
                                     conv_history=state.conv_history.copy() if state.conv_history is not None else None)
        self._validate_layer_state(index, candidate)
        state.recurrent = updated
        return np.stack(outputs, axis=0)

    def apply_linear_attention_block_step(
        self,
        index: int,
        *,
        current: object,
        kernel_weights: object,
        project_qkv: Callable[[np.ndarray], tuple[object, object, object]],
        log_decay: object,
        beta: object,
        bias: object | None = None,
        activation: str = "silu",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Atomically update causal-convolution history and GDN recurrent state.

        This primitive combines only the causal-convolution state transition and
        an injected Q/K/V projection with the existing Gated Delta Rule update.
        It does not implement Qwen projections, normalization, output gating,
        FFN, residuals, attention mixing or logits.
        """
        state = self.layer_state(index, expected_kind="linear_attention")
        dimensions = self.config["dimensions"]
        batch_size = dimensions["batch_size"]
        channels = dimensions["conv_channels"]
        kernel_size = dimensions["conv_kernel_size"]
        current_array = np.asarray(current, dtype=np.float32)
        if batch_size == 1 and current_array.ndim == 1:
            current_array = current_array[None, :]
        if current_array.shape != (batch_size, channels):
            raise ValueError(f"current must have shape {(batch_size, channels)}")
        if not np.isfinite(current_array).all():
            raise ValueError("current must contain only finite values")
        weights = np.asarray(kernel_weights, dtype=np.float32)
        if weights.shape != (channels, kernel_size):
            raise ValueError(f"kernel_weights must have shape {(channels, kernel_size)}")
        if not np.isfinite(weights).all():
            raise ValueError("kernel_weights must contain only finite values")
        bias_array = None if bias is None else np.asarray(bias, dtype=np.float32)
        if bias_array is not None and (bias_array.shape != (channels,) or not np.isfinite(bias_array).all()):
            raise ValueError(f"bias must be finite with shape {(channels,)}")
        if not callable(project_qkv):
            raise TypeError("project_qkv must be a callable host-supplied projection")
        if state.conv_history is None or state.recurrent is None:
            raise ValueError("linear-attention layer state is incomplete")

        with self._layer_transaction(index):
            conv_rows: list[np.ndarray] = []
            history_rows: list[np.ndarray] = []
            for batch_index in range(batch_size):
                conv_output, next_history = causal_conv1d_step(
                    current_array[batch_index], weights,
                    state.conv_history[batch_index], bias_array,
                    activation=activation,
                )
                conv_rows.append(conv_output)
                history_rows.append(next_history)
            conv_batch = np.stack(conv_rows, axis=0)
            next_conv_history = np.stack(history_rows, axis=0)
            if not np.isfinite(conv_batch).all() or not np.isfinite(next_conv_history).all():
                raise ValueError("causal convolution produced non-finite state")
            state.conv_history = next_conv_history

            projected = project_qkv(conv_batch)
            if not isinstance(projected, (tuple, list)) or len(projected) != 3:
                raise ValueError("project_qkv must return exactly (query, key, value)")
            query, key, value = projected
            query_array = np.asarray(query, dtype=np.float32)
            key_array = np.asarray(key, dtype=np.float32)
            value_array = np.asarray(value, dtype=np.float32)
            batch_heads = int(self.config["dimensions"]["batch_size"])
            key_heads = int(self.config["dimensions"]["num_key_heads"])
            value_heads = int(self.config["dimensions"]["num_value_heads"])
            if batch_heads == 1 and query_array.ndim == 2:
                query_array = query_array[None, ...]
            if batch_heads == 1 and key_array.ndim == 2:
                key_array = key_array[None, ...]
            if query_array.ndim != 3 or key_array.ndim != 3 or value_array.ndim != 3:
                raise ValueError("project_qkv must return [batch, heads, dim] arrays")
            if query_array.shape[1] != key_heads or key_array.shape[1] != key_heads:
                raise ValueError("project_qkv query/key head counts do not match configured key heads")
            if value_array.shape[1] != value_heads:
                raise ValueError("project_qkv value head count does not match configured value heads")
            if key_heads != value_heads:
                if value_heads % key_heads:
                    raise ValueError("value head count must be divisible by key head count")
                repeat_factor = value_heads // key_heads
                query_array = np.repeat(query_array, repeat_factor, axis=1)
                key_array = np.repeat(key_array, repeat_factor, axis=1)
            output = self._apply_linear_attention_step_unlocked(
                index, query=query_array, key=key_array, value=value_array,
                log_decay=log_decay, beta=beta,
            )
            return output, conv_batch

    def append_full_attention_kv(
        self,
        index: int,
        new_key: object,
        new_value: object,
        *,
        max_seq_len: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Append projected key/value sequence data to a full-attention layer."""
        with self._layer_transaction(index):
            state = self.layer_state(index, expected_kind="full_attention")
            assert state.key_cache is not None and state.value_cache is not None
            keys, values = append_attention_kv_state(
                state.key_cache, state.value_cache, new_key, new_value, max_seq_len=max_seq_len,
            )
            candidate = Qwen35LayerState(kind=state.kind, key_cache=keys, value_cache=values)
            self._validate_layer_state(index, candidate)
            state.key_cache, state.value_cache = keys, values
            return keys.copy(), values.copy()

    def inspect_layer_state(self, index: int) -> dict[str, object]:
        """Return state ownership and shape metadata without copying tensor values."""
        state = self.layer_state(index)
        fields = ("recurrent", "conv_history", "key_cache", "value_cache")
        return {
            "layer_index": index,
            "kind": state.kind,
            "state": {
                name: None if getattr(state, name) is None else {
                    "shape": list(getattr(state, name).shape),
                    "dtype": str(getattr(state, name).dtype),
                    "elements": int(getattr(state, name).size),
                }
                for name in fields
            },
            "owner": "dcm_qwen35_state_cache",
            "model_fingerprint": self.model_fingerprint,
            "state_values_included": False,
        }

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "config": json.loads(json.dumps(self.config, sort_keys=True)),
                "layers": [state.clone() for state in self._layers],
            }

    def restore(self, snapshot: object) -> None:
        with self._lock:
            if not isinstance(snapshot, dict) or snapshot.get("config") != self.config:
                raise ValueError("snapshot configuration does not match this cache")
            states = snapshot.get("layers")
            if not isinstance(states, list) or len(states) != len(self._layers):
                raise ValueError("snapshot layer count does not match this cache")
            cloned: list[Qwen35LayerState] = []
            for index, state in enumerate(states):
                if not isinstance(state, Qwen35LayerState) or state.kind != self.layer_types[index]:
                    raise ValueError(f"snapshot layer {index} has incompatible state kind")
                candidate = state.clone()
                self._validate_layer_state(index, candidate)
                cloned.append(candidate)
            self._layers = cloned

    def _validate_layer_state(self, index: int, state: Qwen35LayerState) -> None:
        dims = self.config["dimensions"]
        assert isinstance(dims, dict)
        if state.kind == "linear_attention":
            expected_recurrent = (
                dims["batch_size"], dims["num_value_heads"], dims["key_dim"], dims["value_dim"]
            )
            expected_conv = (
                dims["batch_size"], dims["conv_channels"], dims["conv_kernel_size"] - 1
            )
            if state.recurrent is None or state.recurrent.shape != expected_recurrent:
                raise ValueError(f"snapshot layer {index} recurrent shape mismatch")
            if state.conv_history is None or state.conv_history.shape != expected_conv:
                raise ValueError(f"snapshot layer {index} convolution state shape mismatch")
            if state.key_cache is not None or state.value_cache is not None:
                raise ValueError(f"snapshot layer {index} has unexpected attention KV state")
            arrays = (state.recurrent, state.conv_history)
        else:
            if state.recurrent is not None or state.conv_history is not None:
                raise ValueError(f"snapshot layer {index} has unexpected recurrent state")
            if state.key_cache is None or state.key_cache.ndim != 4:
                raise ValueError(f"snapshot layer {index} key cache rank mismatch")
            if state.value_cache is None or state.value_cache.ndim != 4:
                raise ValueError(f"snapshot layer {index} value cache rank mismatch")
            expected_key = (
                dims["batch_size"], state.key_cache.shape[1],
                dims["kv_heads"], dims["kv_key_dim"],
            )
            expected_value = (
                dims["batch_size"], state.value_cache.shape[1],
                dims["kv_heads"], dims["kv_value_dim"],
            )
            if state.key_cache.shape != expected_key:
                raise ValueError(f"snapshot layer {index} key cache shape mismatch")
            if state.value_cache.shape != expected_value:
                raise ValueError(f"snapshot layer {index} value cache shape mismatch")
            if state.key_cache.shape[1] != state.value_cache.shape[1]:
                raise ValueError(f"snapshot layer {index} KV sequence length mismatch")
            arrays = (state.key_cache, state.value_cache)
        if any(array.dtype != np.dtype(self.config["dtype"]) for array in arrays):
            raise ValueError(f"snapshot layer {index} dtype does not match cache dtype")
        if any(not np.isfinite(array).all() for array in arrays):
            raise ValueError(f"snapshot layer {index} contains non-finite state")

    def fingerprint(self) -> str:
        with self._lock:
            digest = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode("utf-8"))
            for index, state in enumerate(self._layers):
                digest.update(f"{index}:{state.kind}".encode("ascii"))
                for name in ("recurrent", "conv_history", "key_cache", "value_cache"):
                    array = getattr(state, name)
                    if array is None:
                        digest.update(f"{name}:none".encode("ascii"))
                    else:
                        contiguous = np.ascontiguousarray(array)
                        digest.update(name.encode("ascii"))
                        digest.update(str(contiguous.shape).encode("ascii"))
                        digest.update(contiguous.dtype.str.encode("ascii"))
                        digest.update(contiguous.tobytes())
            return digest.hexdigest()

    @contextmanager
    def transaction(self) -> Iterator[Qwen35StateCache]:
        """Rollback all layer state if the enclosed multi-layer update raises."""
        with self._lock:
            before = self.snapshot()
            try:
                yield self
            except BaseException:
                self.restore(before)
                raise
