"""Single in-process source of truth for model weights held in host RAM."""
from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from src.weight_delta import WeightDeltaStore


@dataclass(frozen=True)
class CanonicalWeightSnapshot:
    model_id: str
    revision: int
    fingerprint: str
    device: str
    model_config: dict[str, Any]
    state_schema: dict[str, dict[str, Any]]
    state_dict: dict[str, torch.Tensor]

class CanonicalWeightStore:
    """Owns canonical live CPU tensors; backends consume derived snapshots."""
    def __init__(self, model: Any, model_id: str = "tiny-char-gru"):
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        self.model, self.model_id = model, model_id
        self._lock = threading.RLock()
        self._listeners: list[Callable[[int], Any]] = []
        self._revision = 0
        self._validate_host_ram_model()
        initial_state = self.model.state_dict()
        self._fingerprint = WeightDeltaStore.fingerprint(initial_state)
        self._tensor_versions = self._version_signature(initial_state)

    def _validate_host_ram_model(self) -> None:
        devices = {str(p.device) for p in self.model.parameters()}
        if not devices:
            raise ValueError("canonical model must expose parameters")
        if devices != {"cpu"}:
            raise ValueError("canonical weights must remain in CPU RAM; device buffers are derived copies")

    def _config(self) -> dict[str, Any]:
        try:
            embedding = self.model.embedding.weight
            return {"vocab_size": int(embedding.shape[0]), "embedding_dim": int(embedding.shape[1]),
                    "hidden_dim": int(self.model.gru.hidden_size),
                    "attention_io_mode": bool(getattr(self.model, "attention_io_mode", False))}
        except (AttributeError, IndexError, TypeError) as exc:
            raise ValueError("unsupported canonical model architecture") from exc

    @staticmethod
    def _schema(state: Mapping[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
        return {name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in sorted(state.items())}

    @staticmethod
    def _version_signature(state: Mapping[str, torch.Tensor]) -> tuple[tuple[Any, ...], ...] | None:
        signature = []
        for name, value in sorted(state.items()):
            version = getattr(value, "_version", None)
            if isinstance(version, bool) or not isinstance(version, int):
                return None
            signature.append((name, version, tuple(value.shape), str(value.dtype), str(value.device)))
        return tuple(signature)

    def _refresh_locked(self, *, force: bool = False) -> bool:
        self._validate_host_ram_model()
        state = self.model.state_dict()
        versions = self._version_signature(state)
        if not force and versions is not None and versions == self._tensor_versions:
            return False
        fingerprint = WeightDeltaStore.fingerprint(state)
        self._tensor_versions = versions
        if fingerprint == self._fingerprint:
            return False
        self._fingerprint = fingerprint
        self._revision += 1
        for listener in tuple(self._listeners): listener(self._revision)
        return True

    def refresh(self, *, force: bool = False) -> dict[str, Any]:
        if not isinstance(force, bool):
            raise TypeError("force must be a boolean")
        with self._lock:
            changed = self._refresh_locked(force=force)
            return {"changed": changed, "revision": self._revision, "fingerprint": self._fingerprint}

    def snapshot(self) -> CanonicalWeightSnapshot:
        with self._lock:
            self._refresh_locked()
            copied = {name: value.detach().to(device="cpu").clone() for name, value in self.model.state_dict().items()}
            fingerprint = WeightDeltaStore.fingerprint(copied)
            if fingerprint != self._fingerprint:
                self._fingerprint = fingerprint; self._revision += 1
                for listener in tuple(self._listeners): listener(self._revision)
                copied = {name: value.detach().to(device="cpu").clone() for name, value in self.model.state_dict().items()}
                fingerprint = WeightDeltaStore.fingerprint(copied); self._fingerprint = fingerprint
                self._tensor_versions = self._version_signature(self.model.state_dict())
            return CanonicalWeightSnapshot(self.model_id, self._revision, fingerprint, "cpu", self._config(), self._schema(copied), copied)

    def add_invalidation_listener(self, listener: Callable[[int], Any]) -> None:
        if not callable(listener): raise TypeError("listener must be callable")
        with self._lock:
            if listener not in self._listeners: self._listeners.append(listener)

    def remove_invalidation_listener(self, listener: Callable[[int], Any]) -> bool:
        with self._lock:
            if listener not in self._listeners: return False
            self._listeners.remove(listener); return True

    def apply_delta(self, delta_id: str, delta_store: WeightDeltaStore) -> dict[str, Any]:
        if not isinstance(delta_store, WeightDeltaStore): raise TypeError("delta_store must be a WeightDeltaStore")
        with self._lock:
            result = delta_store.apply_delta(delta_id, self.model)
            changed = self._refresh_locked()
            result.update({"canonical_revision": self._revision, "canonical_changed": changed})
            return result

    def inspect(self) -> dict[str, Any]:
        snapshot = self.snapshot()
        return {"model_id": snapshot.model_id, "revision": snapshot.revision,
                "fingerprint": snapshot.fingerprint, "device": snapshot.device,
                "source_of_truth": "live_cpu_ram_model_tensors",
                "parameter_values": sum(v.numel() for v in snapshot.state_dict.values()),
                "tensor_bytes": sum(v.numel() * v.element_size() for v in snapshot.state_dict.values()),
                "model_config": dict(snapshot.model_config), "state_schema": snapshot.state_schema}
