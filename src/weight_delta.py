"""Sparse, integrity-checked patches for model state held in live RAM tensors.

The patch stores changed target values and their flat indices, not a second full
checkpoint. Applying a patch requires an exact base fingerprint and validates the
result before mutating the live model. This is application-level tensor state
editing; it does not relocate physical RAM pages or imply autonomous learning.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from src.foundations.runtime.feature_freeze import FeatureFreezeController


class WeightDeltaStore:
    SCHEMA_VERSION = 1
    _ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$")

    def __init__(self, root: str | Path, *, freeze_policy: FeatureFreezeController | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.freeze_policy = freeze_policy or FeatureFreezeController()

    @classmethod
    def _validate_id(cls, delta_id: str) -> str:
        if not isinstance(delta_id, str) or not cls._ID_PATTERN.fullmatch(delta_id):
            raise ValueError("delta_id must be 1-96 safe ASCII letters, digits, '_' or '-'")
        return delta_id

    @staticmethod
    def _tensor_bytes(value: torch.Tensor) -> bytes:
        return value.detach().to(device="cpu").contiguous().view(torch.uint8).numpy().tobytes()

    @classmethod
    def fingerprint(cls, state: Mapping[str, torch.Tensor]) -> str:
        digest = hashlib.sha256()
        for name in sorted(state):
            value = state[name]
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"state entry {name!r} is not a tensor")
            meta = json.dumps(
                {"name": name, "shape": list(value.shape), "dtype": str(value.dtype)},
                sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
            digest.update(len(meta).to_bytes(8, "big"))
            digest.update(meta)
            raw = cls._tensor_bytes(value)
            digest.update(len(raw).to_bytes(8, "big"))
            digest.update(raw)
        return digest.hexdigest()

    @classmethod
    def _patch_fingerprint(cls, payload: Mapping[str, Any]) -> str:
        digest = hashlib.sha256()
        metadata = {
            key: payload[key]
            for key in ("schema_version", "delta_id", "base_fingerprint", "target_fingerprint", "state_schema", "changed_value_count")
        }
        digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        for name in sorted(payload["patches"]):
            patch = payload["patches"][name]
            digest.update(name.encode("utf-8"))
            for key in ("indices", "values"):
                tensor = patch[key].detach().to(device="cpu").contiguous()
                digest.update(str(tensor.dtype).encode("ascii"))
                digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
                raw = cls._tensor_bytes(tensor)
                digest.update(len(raw).to_bytes(8, "big"))
                digest.update(raw)
        return digest.hexdigest()

    @staticmethod
    def _state_schema(state: Mapping[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
        return {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in sorted(state.items())
        }

    def save_delta(self, delta_id: str, before: Mapping[str, torch.Tensor],
                   after: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        delta_id = self._validate_id(delta_id)
        if set(before) != set(after):
            raise ValueError("before and after state keys differ")
        patches: dict[str, dict[str, torch.Tensor]] = {}
        changed_count = 0
        for name in sorted(before):
            old, new = before[name].detach().to(device="cpu"), after[name].detach().to(device="cpu")
            if old.shape != new.shape or old.dtype != new.dtype:
                raise ValueError(f"state shape/dtype changed for {name!r}")
            old_flat, new_flat = old.contiguous().view(-1), new.contiguous().view(-1)
            indices = torch.nonzero(old_flat != new_flat, as_tuple=False).flatten().to(torch.int64)
            if indices.numel():
                patches[name] = {"indices": indices, "values": new_flat.index_select(0, indices).clone()}
                changed_count += int(indices.numel())
        payload: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "delta_id": delta_id,
            "base_fingerprint": self.fingerprint(before),
            "target_fingerprint": self.fingerprint(after),
            "state_schema": self._state_schema(before),
            "changed_value_count": changed_count,
            "patches": patches,
        }
        payload["patch_fingerprint"] = self._patch_fingerprint(payload)
        path = self.root / f"{delta_id}.pt"
        temporary = path.with_suffix(".pt.tmp")
        torch.save(payload, temporary)
        os.replace(temporary, path)
        return {
            "delta_id": delta_id,
            "path": str(path),
            "base_fingerprint": payload["base_fingerprint"],
            "target_fingerprint": payload["target_fingerprint"],
            "changed_value_count": changed_count,
            "state_value_count": sum(value.numel() for value in before.values()),
            "patch_fingerprint": payload["patch_fingerprint"],
        }

    def apply_delta(self, delta_id: str, model: Any) -> dict[str, Any]:
        delta_id = self._validate_id(delta_id)
        path = self.root / f"{delta_id}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("unsupported weight delta schema")
        if payload.get("delta_id") != delta_id:
            raise ValueError("delta id mismatch")
        expected_patch_fingerprint = payload.get("patch_fingerprint")
        if not isinstance(expected_patch_fingerprint, str) or self._patch_fingerprint(payload) != expected_patch_fingerprint:
            raise ValueError("patch fingerprint mismatch")

        current = model.state_dict()
        current_cpu = {name: value.detach().to(device="cpu").clone() for name, value in current.items()}
        if self.fingerprint(current_cpu) != payload.get("base_fingerprint"):
            raise ValueError("base fingerprint mismatch; refusing to apply delta")
        if self._state_schema(current_cpu) != payload.get("state_schema"):
            raise ValueError("base state schema mismatch")

        candidate = {name: value.clone() for name, value in current.items()}
        for name, patch in payload["patches"].items():
            if name not in candidate:
                raise ValueError(f"patch refers to unknown state entry {name!r}")
            flat = candidate[name].view(-1)
            indices = patch["indices"].to(device=flat.device, dtype=torch.long)
            values = patch["values"].to(device=flat.device, dtype=flat.dtype)
            if indices.ndim != 1 or values.ndim != 1 or indices.numel() != values.numel():
                raise ValueError(f"malformed patch for {name!r}")
            if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= flat.numel()):
                raise ValueError(f"patch index out of range for {name!r}")
            if indices.numel() != torch.unique(indices).numel():
                raise ValueError(f"duplicate patch indices for {name!r}")
            flat.index_copy_(0, indices, values)

        candidate_cpu = {name: value.detach().to(device="cpu") for name, value in candidate.items()}
        if self.fingerprint(candidate_cpu) != payload.get("target_fingerprint"):
            raise ValueError("target fingerprint mismatch; refusing to mutate model")
        self.freeze_policy.require_enabled("model.weight_mutation")
        backup = {name: value.detach().clone() for name, value in current.items()}
        try:
            model.load_state_dict(candidate, strict=True)
        except Exception:
            model.load_state_dict(backup, strict=True)
            raise
        return {
            "status": "applied",
            "delta_id": delta_id,
            "changed_value_count": int(payload["changed_value_count"]),
            "base_fingerprint": payload["base_fingerprint"],
            "target_fingerprint": payload["target_fingerprint"],
            "live_fingerprint": self.fingerprint(model.state_dict()),
        }
