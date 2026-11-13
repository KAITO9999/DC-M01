"""Typed bridge between Native GRU recurrent state and Effective Neuron memory.

The two state domains deliberately remain separate. Model proposals are inert
until an explicit host approval is issued and then revalidated at execution.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.foundations.compute.effective_neuron_runtime import EffectiveNeuronRuntime


class NativeMemoryStateBridge:
    SCHEMA_VERSION = 1
    MAX_PENDING_APPROVALS = 128
    MUTATIONS = frozenset({"activate", "suppress", "unsuppress", "connect", "reweight"})
    OPERATIONS = MUTATIONS | {"read"}

    def __init__(self, model: Any, runtime: EffectiveNeuronRuntime) -> None:
        if not isinstance(runtime, EffectiveNeuronRuntime):
            raise TypeError("runtime must be an EffectiveNeuronRuntime")
        if not hasattr(model, "forward_step") or not hasattr(model, "gru"):
            raise TypeError("model must expose TinyCharGRU-compatible forward_step and gru")
        self.model = model
        self.runtime = runtime
        self.gru_hidden_state: torch.Tensor | None = None
        self._approvals: dict[str, str] = {}

    def _model_signature(self) -> str:
        expert_pool = getattr(self.model, "expert_pool", None)
        payload = {
            "model_type": type(self.model).__qualname__,
            "vocab_size": int(self.model.embedding.num_embeddings),
            "embedding_dim": int(self.model.embedding.embedding_dim),
            "hidden_dim": int(self.model.gru.hidden_size),
            "num_layers": int(self.model.gru.num_layers),
            "attention_io_mode": bool(getattr(self.model, "attention_io_mode", False)),
            "multimodal_enabled": bool(getattr(self.model, "multimodal_enabled", False)),
            "latent_moe_enabled": bool(getattr(self.model, "latent_moe_enabled", False)),
            "expert_count": int(getattr(expert_pool, "num_experts", 0)),
            "expert_top_k": int(getattr(expert_pool, "top_k", 0)),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def observe_gru_hidden(self, hidden_state: torch.Tensor) -> None:
        """Capture recurrent state emitted by the normal cached generation path."""
        if not isinstance(hidden_state, torch.Tensor) or hidden_state.ndim != 3:
            raise ValueError("observed GRU hidden state must be a rank-3 tensor")
        if (hidden_state.shape[0] != self.model.gru.num_layers or hidden_state.shape[1] < 1
                or hidden_state.shape[2] != self.model.gru.hidden_size):
            raise ValueError("observed GRU hidden state shape is incompatible")
        if hidden_state.device != self.model.embedding.weight.device:
            raise ValueError("observed GRU hidden state must be on the model device")
        if hidden_state.dtype != self.model.gru.weight_hh_l0.dtype or not bool(torch.isfinite(hidden_state).all().item()):
            raise ValueError("observed GRU hidden state dtype/values are invalid")
        self.gru_hidden_state = hidden_state.detach().clone()

    def forward_step(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance the GRU state without implicitly mutating Effective Neuron memory."""
        logits, next_state = self.model.forward_step(input_ids, self.gru_hidden_state)
        self.gru_hidden_state = next_state.detach().clone()
        return logits, self.gru_hidden_state.clone()

    def propose_memory_operation(self, operation: str, *, neuron_ids: list[int] | None = None,
                                 values: list[float] | None = None, source: int | None = None,
                                 target: int | None = None, weight: float | None = None) -> dict[str, Any]:
        if not isinstance(operation, str) or operation not in self.OPERATIONS:
            raise ValueError("unsupported memory operation")
        ids = [] if neuron_ids is None else list(neuron_ids)
        if any(isinstance(item, bool) or not isinstance(item, int) for item in ids):
            raise TypeError("neuron_ids must contain integer IDs")
        if len(set(ids)) != len(ids) or any(item < 0 or item >= self.runtime.neuron_count for item in ids):
            raise ValueError("neuron_ids must be unique and within the logical address space")
        proposal: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION, "proposal_id": uuid.uuid4().hex,
            "operation": operation, "neuron_ids": ids,
            "values": None if values is None else list(values),
            "source": source, "target": target, "weight": weight,
            "expected_topology_version": int(self.runtime.topology_version),
            "expected_state_version": int(self.runtime.state_version), "status": "pending",
        }
        self._validate_proposal(proposal)
        return proposal

    def _validate_proposal(self, proposal: Mapping[str, Any]) -> dict[str, Any]:
        fields = {"schema_version", "proposal_id", "operation", "neuron_ids", "values", "source", "target", "weight", "expected_topology_version", "expected_state_version", "status"}
        if not isinstance(proposal, Mapping) or set(proposal) != fields:
            raise ValueError("memory proposal fields are invalid")
        if isinstance(proposal["schema_version"], bool) or proposal["schema_version"] != self.SCHEMA_VERSION:
            raise ValueError("unsupported memory proposal schema")
        if not isinstance(proposal["proposal_id"], str) or not proposal["proposal_id"]:
            raise ValueError("proposal_id is invalid")
        operation = proposal["operation"]
        if not isinstance(operation, str) or operation not in self.OPERATIONS or proposal["status"] != "pending":
            raise ValueError("memory proposal operation/status is invalid")
        ids = proposal["neuron_ids"]
        if not isinstance(ids, list) or any(isinstance(item, bool) or not isinstance(item, int) or not 0 <= item < self.runtime.neuron_count for item in ids) or len(set(ids)) != len(ids):
            raise ValueError("memory proposal neuron_ids are invalid")
        for key in ("expected_topology_version", "expected_state_version"):
            value = proposal[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{key} is invalid")
        values = proposal["values"]
        if operation == "activate":
            if not isinstance(values, list) or len(values) != len(ids) or not ids:
                raise ValueError("activate requires one value per neuron ID")
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in values):
                raise ValueError("activation values must be finite numbers")
        elif values is not None:
            raise ValueError("values are only valid for activate")
        if operation in {"connect", "reweight"}:
            source, target, weight = proposal["source"], proposal["target"], proposal["weight"]
            if any(isinstance(item, bool) or not isinstance(item, int) for item in (source, target)):
                raise ValueError("topology operations require integer source and target IDs")
            if not 0 <= source < self.runtime.neuron_count or not 0 <= target < self.runtime.neuron_count:
                raise ValueError("topology operation endpoint is out of range")
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(float(weight)):
                raise ValueError("topology operation weight must be finite")
        elif any(proposal[key] is not None for key in ("source", "target", "weight")):
            raise ValueError("source/target/weight are only valid for topology operations")
        if operation in {"read", "suppress", "unsuppress", "activate"} and not ids:
            raise ValueError(f"{operation} requires at least one neuron ID")
        return dict(proposal)

    @staticmethod
    def _fingerprint(proposal: Mapping[str, Any]) -> str:
        payload = json.dumps(dict(proposal), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def approve_proposal(self, proposal: Mapping[str, Any], *, max_neurons: int) -> str:
        normalized = self._validate_proposal(proposal)
        if normalized["operation"] == "read":
            raise ValueError("read proposals do not require mutation approval")
        if isinstance(max_neurons, bool) or not isinstance(max_neurons, int) or max_neurons < 1:
            raise ValueError("max_neurons must be an integer >= 1")
        touched = len(normalized["neuron_ids"]) if normalized["neuron_ids"] else 2
        if touched > max_neurons:
            raise ValueError("proposal exceeds host-approved neuron budget")
        if (normalized["expected_topology_version"] != self.runtime.topology_version
                or normalized["expected_state_version"] != self.runtime.state_version):
            raise ValueError("stale memory proposal cannot be approved")
        if len(self._approvals) >= self.MAX_PENDING_APPROVALS:
            raise RuntimeError("pending host approval capacity reached")
        token = uuid.uuid4().hex
        self._approvals[token] = self._fingerprint(normalized)
        return token

    def execute_read(self, proposal: Mapping[str, Any]) -> dict[str, Any]:
        normalized = self._validate_proposal(proposal)
        if normalized["operation"] != "read":
            raise ValueError("execute_read accepts only read proposals")
        if (normalized["expected_topology_version"] != self.runtime.topology_version
                or normalized["expected_state_version"] != self.runtime.state_version):
            raise ValueError("stale read proposal cannot be executed")
        activations, potentials, states = self.runtime.activations(), self.runtime.potentials(), self.runtime.states()
        return {"operation": "read", "topology_version": self.runtime.topology_version,
                "state_version": self.runtime.state_version,
                "neurons": [{"neuron_id": index, "activation": float(activations[index]),
                             "potential": float(potentials[index]), "state": int(states[index])}
                            for index in normalized["neuron_ids"]]}

    def connection_rows(self) -> list[tuple[int, int, float]]:
        offsets, targets, weights = self.runtime.edge_offsets, self.runtime.edge_targets, self.runtime.edge_weights
        return [(source, int(targets[index]), float(weights[index]))
                for source in range(self.runtime.neuron_count)
                for index in range(int(offsets[source]), int(offsets[source + 1]))]

    def execute_approved(self, proposal: Mapping[str, Any], approval: str) -> dict[str, Any]:
        normalized = self._validate_proposal(proposal)
        if not isinstance(approval, str) or self._approvals.get(approval) != self._fingerprint(normalized):
            raise ValueError("missing, invalid or mismatched host approval")
        self._approvals.pop(approval, None)
        if (normalized["expected_topology_version"] != self.runtime.topology_version
                or normalized["expected_state_version"] != self.runtime.state_version):
            raise ValueError("stale memory proposal cannot be executed")
        before = self.runtime.state_dict()
        operation = normalized["operation"]
        try:
            if operation == "activate":
                self.runtime.run(dict(zip(normalized["neuron_ids"], normalized["values"], strict=True)), scheduler="event", reset_state=False)
            elif operation == "suppress":
                self.runtime.suppress(normalized["neuron_ids"])
            elif operation == "unsuppress":
                self.runtime.unsuppress(normalized["neuron_ids"])
            elif operation in {"connect", "reweight"}:
                rows = self.connection_rows()
                edge = (normalized["source"], normalized["target"])
                matches = [index for index, row in enumerate(rows) if row[:2] == edge]
                if operation == "connect":
                    if matches:
                        raise ValueError("connection already exists")
                    rows.append((edge[0], edge[1], float(normalized["weight"])))
                else:
                    if len(matches) != 1:
                        raise ValueError("reweight requires exactly one existing connection")
                    rows[matches[0]] = (edge[0], edge[1], float(normalized["weight"]))
                self.runtime.set_connections(rows)
            else:
                raise ValueError("read operation cannot be mutation-approved")
        except BaseException:
            self.runtime.load_state_dict(before)
            raise
        return {"status": "applied", "operation": operation,
                "topology_version": self.runtime.topology_version,
                "state_version": self.runtime.state_version, "rollback_available": True}

    def state_dict(self) -> dict[str, Any]:
        hidden = None if self.gru_hidden_state is None else self.gru_hidden_state.detach().to("cpu").clone()
        return {"schema_version": self.SCHEMA_VERSION, "model_signature": self._model_signature(),
                "runtime_state": self.runtime.state_dict(), "gru_hidden_state": hidden,
                "state_domains": {"gru_hidden": "model_recurrent_state", "effective_neuron": "logical_memory_graph"},
                "restore_order": ["model_checkpoint", "tokenizer", "effective_neuron_topology", "effective_neuron_state", "gru_hidden_state"]}

    def load_state_dict(self, snapshot: Mapping[str, Any]) -> None:
        if not isinstance(snapshot, Mapping) or isinstance(snapshot.get("schema_version"), bool) or snapshot.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("unsupported native memory bridge snapshot schema")
        if snapshot.get("model_signature") != self._model_signature():
            raise ValueError("snapshot model architecture is incompatible with this model")
        if snapshot.get("state_domains") != {"gru_hidden": "model_recurrent_state", "effective_neuron": "logical_memory_graph"}:
            raise ValueError("snapshot state domain declarations are invalid")
        expected_order = ["model_checkpoint", "tokenizer", "effective_neuron_topology", "effective_neuron_state", "gru_hidden_state"]
        if snapshot.get("restore_order") != expected_order:
            raise ValueError("snapshot restore order is invalid")
        hidden = snapshot.get("gru_hidden_state")
        if hidden is not None:
            if not isinstance(hidden, torch.Tensor):
                raise ValueError("GRU hidden state must be a tensor or None")
            if hidden.ndim != 3 or hidden.shape[0] != self.model.gru.num_layers or hidden.shape[1] < 1 or hidden.shape[2] != self.model.gru.hidden_size or hidden.dtype != self.model.gru.weight_hh_l0.dtype:
                raise ValueError("GRU hidden state shape/dtype is incompatible")
            if not bool(torch.isfinite(hidden).all().item()):
                raise ValueError("GRU hidden state must be finite")
            hidden = hidden.detach().to(device=self.model.embedding.weight.device).clone()
        runtime_state = snapshot.get("runtime_state")
        if not isinstance(runtime_state, Mapping):
            raise TypeError("snapshot runtime_state must be a mapping")
        # EffectiveNeuronRuntime validates every field before mutating its own live state.
        self.runtime.load_state_dict(runtime_state)
        self.gru_hidden_state = hidden
        self._approvals.clear()

    def save_snapshot(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        """Atomically persist bridge state in a non-pickle NPZ archive."""
        target = Path(path).expanduser().resolve()
        if not target.parent.is_dir():
            raise FileNotFoundError(target.parent)
        snapshot = self.state_dict()
        runtime_state = snapshot["runtime_state"]
        hidden = snapshot["gru_hidden_state"]
        if hidden is not None and hidden.dtype not in {torch.float16, torch.float32, torch.float64}:
            raise ValueError("persistent GRU hidden state supports float16/float32/float64 only")
        metadata = {
            "schema_version": snapshot["schema_version"],
            "model_signature": snapshot["model_signature"],
            "state_domains": snapshot["state_domains"],
            "restore_order": snapshot["restore_order"],
            "runtime_state": {key: value for key, value in runtime_state.items()
                              if not isinstance(value, np.ndarray)},
            "hidden_present": hidden is not None,
        }
        arrays = {key: runtime_state[key] for key in (
            "activations", "potentials", "states", "suppressed_mask", "suppressed_ids", "pending_frontier"
        )}
        arrays["gru_hidden_state"] = (
            hidden.numpy() if hidden is not None else np.empty((0,), dtype=np.float32)
        )
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(
                    stream,
                    metadata=np.asarray(json.dumps(metadata, sort_keys=True, separators=(",", ":"))),
                    **arrays,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
        return {"status": "saved", "path": str(target), "format": "npz_no_pickle"}

    def load_snapshot(self, path: str | os.PathLike[str]) -> None:
        """Load a non-pickle bridge snapshot after validating the complete archive."""
        expected_arrays = {
            "activations", "potentials", "states", "suppressed_mask", "suppressed_ids",
            "pending_frontier", "gru_hidden_state",
        }
        with np.load(Path(path).expanduser(), allow_pickle=False) as archive:
            if set(archive.files) != expected_arrays | {"metadata"}:
                raise ValueError("native bridge snapshot archive fields are invalid")
            metadata = json.loads(str(archive["metadata"].item()))
            if not isinstance(metadata, dict) or set(metadata) != {
                "schema_version", "model_signature", "state_domains", "restore_order",
                "runtime_state", "hidden_present",
            }:
                raise ValueError("native bridge snapshot metadata is invalid")
            runtime_metadata = metadata["runtime_state"]
            if not isinstance(runtime_metadata, dict) or set(runtime_metadata) != {
                "schema_version", "topology_fingerprint", "topology_version", "state_version",
            }:
                raise ValueError("native bridge runtime metadata is invalid")
            runtime_state = dict(runtime_metadata)
            for name in expected_arrays - {"gru_hidden_state"}:
                runtime_state[name] = archive[name].copy()
            hidden_array = archive["gru_hidden_state"].copy()
            if not isinstance(metadata["hidden_present"], bool):
                raise TypeError("native bridge hidden-state flag must be boolean")
            if metadata["hidden_present"]:
                if hidden_array.ndim != 3 or hidden_array.dtype not in (np.float16, np.float32, np.float64):
                    raise ValueError("native bridge GRU hidden-state array is invalid")
                hidden = torch.from_numpy(hidden_array)
            else:
                if hidden_array.shape != (0,):
                    raise ValueError("absent native bridge hidden state must use an empty array")
                hidden = None
            snapshot = {
                "schema_version": metadata["schema_version"],
                "model_signature": metadata["model_signature"],
                "state_domains": metadata["state_domains"],
                "restore_order": metadata["restore_order"],
                "runtime_state": runtime_state,
                "gru_hidden_state": hidden,
            }
        self.load_state_dict(snapshot)

    def describe(self) -> dict[str, Any]:
        return {"state_ownership": {"gru_hidden": "torch_tensor", "effective_neuron": "cpu_soa_csr"},
                "state_domains_are_distinct": True,
                "gru_hidden_shape": None if self.gru_hidden_state is None else list(self.gru_hidden_state.shape),
                "effective_neuron": self.runtime.describe(), "model_signature": self._model_signature(),
                "accelerator_dispatch_verified": False}


__all__ = ["NativeMemoryStateBridge"]
