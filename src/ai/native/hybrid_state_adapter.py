"""Expose Qwen3.5 hybrid recurrent and attention cache state as typed placements.

This adapter stores state tensors as raw, unquantized bytes and places only their
addresses/metadata in a language-independent MemoryWorkbench. It does not load
model weights or replace the model executor.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.foundations.memory.workbench import MemoryWorkbench

_STATE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_FINGERPRINT_RE = re.compile(r"^[a-f0-9]{64}$")


class HybridStateError(ValueError):
    """The cache layout or state snapshot is incompatible or incomplete."""


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".hybrid-state-", suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _tensor_metadata(value: Any) -> tuple[str, str, list[int], bytes]:
    if value is None:
        raise HybridStateError("cannot snapshot an uninitialized cache state")
    if hasattr(value, "detach") and callable(value.detach):
        import torch

        tensor = value.detach().cpu().contiguous()
        dtype = str(tensor.dtype).removeprefix("torch.")
        shape = [int(dimension) for dimension in tensor.shape]
        raw = tensor.view(torch.uint8).numpy().tobytes(order="C")
        return "torch", dtype, shape, raw
    array = np.asarray(value)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    if array.dtype.hasobject or array.dtype.kind not in "fiu":
        raise HybridStateError("only numeric cache tensors can be snapshotted")
    if not np.isfinite(array).all():
        raise HybridStateError("cache state contains non-finite values")
    return "numpy", array.dtype.str, [int(dimension) for dimension in array.shape], array.tobytes(order="C")


def _restore_tensor(record: dict[str, Any], raw: bytes, template: Any = None) -> Any:
    shape = record["shape"]
    backend = record["backend"]
    dtype = record["dtype"]
    if backend == "numpy":
        target_dtype = np.dtype(dtype)
        expected_bytes = math.prod(shape) * target_dtype.itemsize
        if expected_bytes != len(raw):
            raise HybridStateError("snapshot byte length does not match its dtype and shape")
        restored = np.frombuffer(raw, dtype=target_dtype).reshape(shape).copy()
        if template is not None:
            template_array = np.asarray(template)
            if template_array.shape != tuple(shape) or template_array.dtype != target_dtype:
                raise HybridStateError("live NumPy cache shape/dtype does not match snapshot")
        return restored
    if backend == "torch":
        import torch

        target_dtype = getattr(torch, dtype, None)
        if target_dtype is None:
            raise HybridStateError(f"unsupported torch dtype in snapshot: {dtype}")
        element_size = torch.empty((), dtype=target_dtype).element_size()
        expected_bytes = math.prod(shape) * element_size
        if expected_bytes != len(raw):
            raise HybridStateError("snapshot byte length does not match its dtype and shape")
        byte_tensor = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        restored = byte_tensor.view(target_dtype).reshape(shape)
        if template is not None:
            if tuple(template.shape) != tuple(shape) or str(template.dtype).removeprefix("torch.") != dtype:
                raise HybridStateError("live torch cache shape/dtype does not match snapshot")
            restored = restored.to(device=template.device)
        return restored.clone()
    raise HybridStateError(f"unsupported cache backend: {backend}")


class Qwen35HybridStateAdapter:
    """Map a Qwen3.5-compatible cache into memory placements and raw state files.

    layer_types comes from the model config and must match cache indices.
    A dedicated workbench is used because inference-turn scratch cleanup must not
    erase a model-session state map.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        state_root: str | Path,
        *,
        layer_types: list[str] | tuple[str, ...],
        model_fingerprint: str,
        workbench: MemoryWorkbench | None = None,
    ) -> None:
        if not isinstance(layer_types, (list, tuple)) or not layer_types:
            raise ValueError("layer_types must be a non-empty sequence")
        if any(value not in {"linear_attention", "full_attention"} for value in layer_types):
            raise ValueError("layer_types contains an unsupported Qwen3.5 layer type")
        if not isinstance(model_fingerprint, str) or not _FINGERPRINT_RE.fullmatch(model_fingerprint):
            raise ValueError("model_fingerprint must be a 64-character lowercase SHA-256")
        self.state_root = Path(state_root).expanduser().resolve()
        self.layer_types = tuple(layer_types)
        self.model_fingerprint = model_fingerprint
        self.workbench = workbench or MemoryWorkbench(dynamic_budget_bytes=1024 * 1024)

    @staticmethod
    def _slot(values: Any, label: str) -> Any:
        if isinstance(values, dict):
            if 0 not in values:
                raise HybridStateError(f"{label} is missing state_idx=0")
            return values[0]
        if isinstance(values, (list, tuple)):
            if not values:
                raise HybridStateError(f"{label} must be a non-empty cache-state sequence")
            return values[0]
        raise HybridStateError(f"{label} must be a state-indexed mapping or sequence")

    def _cache_segments(self, cache: Any) -> list[tuple[int, str, Any]]:
        layers = getattr(cache, "layers", None)
        if not isinstance(layers, (list, tuple)) or len(layers) != len(self.layer_types):
            raise HybridStateError("cache layer count does not match model layer_types")
        legacy_keys = getattr(cache, "key_cache", None)
        legacy_values = getattr(cache, "value_cache", None)
        segments: list[tuple[int, str, Any]] = []
        for index, layer_type in enumerate(self.layer_types):
            layer_cache = layers[index]
            if layer_type == "linear_attention":
                for kind, attribute in (
                    ("conv_state", "conv_states"),
                    ("recurrent_state", "recurrent_states"),
                ):
                    slots = getattr(layer_cache, attribute, None)
                    value = self._slot(slots, f"layer {index} {attribute}")
                    if value is not None:
                        segments.append((index, kind, value))
            else:
                keys = getattr(layer_cache, "keys", None)
                values = getattr(layer_cache, "values", None)
                if keys is None and isinstance(legacy_keys, (list, tuple)):
                    keys = legacy_keys[index] if index < len(legacy_keys) else None
                if values is None and isinstance(legacy_values, (list, tuple)):
                    values = legacy_values[index] if index < len(legacy_values) else None
                if keys is None or values is None:
                    raise HybridStateError(f"full-attention KV cache is not initialized for layer {index}")
                segments.append((index, "key_cache", keys))
                segments.append((index, "value_cache", values))
        if not segments:
            raise HybridStateError("cache contains no initialized model states")
        return segments

    def _register_placements(self, state_id: str, records: list[dict[str, Any]]) -> None:
        self.workbench.clear_dynamic()
        for record in records:
            self.workbench.put(
                {
                    "state_id": state_id,
                    "model_fingerprint": self.model_fingerprint,
                    "layer": record["layer"],
                    "layer_type": record["layer_type"],
                    "state_kind": record["state_kind"],
                    "storage": "raw_binary",
                    "file": record["file"],
                    "dtype": record["dtype"],
                    "shape": record["shape"],
                    "bytes": record["bytes"],
                    "sha256": record["sha256"],
                    "precision_policy": "exact_source_dtype_no_quantization",
                },
                kind="QWEN35_STATE_SEGMENT",
                reality="FACT",
                interpretation="ORIGINAL",
                verification="CONFIRMED",
                reusable=False,
                desk="DYNAMIC",
                source={"kind": "model_runtime_cache", "model_fingerprint": self.model_fingerprint},
            )

    def capture(self, cache: Any, *, state_id: str) -> dict[str, Any]:
        if not isinstance(state_id, str) or not _STATE_ID_RE.fullmatch(state_id):
            raise ValueError("state_id must contain 1-80 alphanumeric, underscore, or hyphen characters")
        self.state_root.mkdir(parents=True, exist_ok=True)
        destination = self.state_root / state_id
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"state snapshot already exists: {state_id}")
        segments = self._cache_segments(cache)
        records: list[dict[str, Any]] = []
        staged_files: list[tuple[str, bytes]] = []
        for layer_index, state_kind, value in segments:
            backend, dtype, shape, raw = _tensor_metadata(value)
            filename = f"layer-{layer_index:03d}-{state_kind}.bin"
            digest = hashlib.sha256(raw).hexdigest()
            staged_files.append((filename, raw))
            records.append({
                "layer": layer_index,
                "layer_type": self.layer_types[layer_index],
                "state_kind": state_kind,
                "backend": backend,
                "dtype": dtype,
                "shape": shape,
                "bytes": len(raw),
                "sha256": digest,
                "file": filename,
                "precision_policy": "exact_source_dtype_no_quantization",
            })
        manifest = {
            "schema_version": self.SCHEMA_VERSION,
            "state_id": state_id,
            "model_fingerprint": self.model_fingerprint,
            "layer_types": list(self.layer_types),
            "state_segments": records,
            "created_at": time.time(),
            "precision_policy": "exact_source_dtype_no_quantization",
        }
        encoded = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"
        stage = Path(tempfile.mkdtemp(prefix=f".{state_id}-", dir=self.state_root))
        try:
            for filename, raw in staged_files:
                _atomic_write(stage / filename, raw)
            _atomic_write(stage / "manifest.json", encoded)
            os.replace(stage, destination)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        self._register_placements(state_id, records)
        return {
            "state_id": state_id,
            "model_fingerprint": self.model_fingerprint,
            "segments": len(records),
            "raw_state_bytes": sum(record["bytes"] for record in records),
            "placement_count": len(self.workbench.list_placements(desk="DYNAMIC")),
            "manifest": str(destination / "manifest.json"),
            "precision_policy": manifest["precision_policy"],
        }

    def restore(self, cache: Any, *, state_id: str) -> dict[str, Any]:
        if not isinstance(state_id, str) or not _STATE_ID_RE.fullmatch(state_id):
            raise ValueError("state_id must contain 1-80 alphanumeric, underscore, or hyphen characters")
        directory = self.state_root / state_id
        if directory.is_symlink() or not directory.is_dir() or directory.resolve().parent != self.state_root:
            raise HybridStateError("state snapshot directory is missing or escapes the configured root")
        try:
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise HybridStateError(f"cannot read hybrid state manifest: {exc}") from exc
        if not isinstance(manifest, dict) or manifest.get("schema_version") != self.SCHEMA_VERSION:
            raise HybridStateError("unsupported hybrid state manifest")
        if manifest.get("state_id") != state_id:
            raise HybridStateError("snapshot identifier does not match requested state")
        if manifest.get("model_fingerprint") != self.model_fingerprint:
            raise HybridStateError("model fingerprint mismatch; refusing to restore state")
        if manifest.get("layer_types") != list(self.layer_types):
            raise HybridStateError("model layer layout mismatch; refusing to restore state")
        records = manifest.get("state_segments")
        if not isinstance(records, list) or not records:
            raise HybridStateError("state manifest contains no state segments")
        segments = self._cache_segments_for_restore(cache)
        by_key = {(layer, kind): (container, slot_index, template) for layer, kind, container, slot_index, template in segments}
        pending: list[tuple[Any, int | str, Any, dict[str, Any]]] = []
        seen: set[tuple[int, str]] = set()
        for record in records:
            if not isinstance(record, dict):
                raise HybridStateError("state manifest segment must be an object")
            key = (record.get("layer"), record.get("state_kind"))
            if key in seen:
                raise HybridStateError(f"duplicate state segment in manifest: {key}")
            seen.add(key)
            target = by_key.get(key)
            if target is None:
                raise HybridStateError(f"live cache does not contain state segment {key}")
            container, slot_index, template = target
            filename = record.get("file")
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise HybridStateError("invalid state file name in manifest")
            file_path = directory / filename
            if file_path.is_symlink() or file_path.resolve().parent != directory.resolve():
                raise HybridStateError("state segment file escapes the snapshot directory")
            try:
                raw = file_path.read_bytes()
            except OSError as exc:
                raise HybridStateError(f"cannot read state segment {filename}: {exc}") from exc
            if len(raw) != record.get("bytes") or hashlib.sha256(raw).hexdigest() != record.get("sha256"):
                raise HybridStateError(f"state integrity check failed for {filename}")
            value = _restore_tensor(record, raw, template)
            pending.append((container, slot_index, value, record))
        for container, slot_index, value, _record in pending:
            if isinstance(slot_index, str):
                setattr(container, slot_index, value)
            else:
                container[slot_index] = value
        self._register_placements(state_id, records)
        return {
            "state_id": state_id,
            "restored_segments": len(pending),
            "model_fingerprint": self.model_fingerprint,
            "precision_policy": manifest["precision_policy"],
        }

    def _cache_segments_for_restore(self, cache: Any) -> list[tuple[int, str, Any, int | str, Any]]:
        layers = getattr(cache, "layers", None)
        if not isinstance(layers, (list, tuple)) or len(layers) != len(self.layer_types):
            raise HybridStateError("cache layer count does not match model layer_types")
        legacy_keys = getattr(cache, "key_cache", None)
        legacy_values = getattr(cache, "value_cache", None)
        targets: list[tuple[int, str, Any, int | str, Any]] = []
        for index, layer_type in enumerate(self.layer_types):
            layer_cache = layers[index]
            if layer_type == "linear_attention":
                for kind, attribute in (
                    ("conv_state", "conv_states"),
                    ("recurrent_state", "recurrent_states"),
                ):
                    slots = getattr(layer_cache, attribute, None)
                    if isinstance(slots, dict):
                        if 0 not in slots:
                            raise HybridStateError(f"layer {index} {attribute} is missing state_idx=0")
                        targets.append((index, kind, slots, 0, slots[0]))
                    elif isinstance(slots, list) and slots:
                        targets.append((index, kind, slots, 0, slots[0]))
                    else:
                        raise HybridStateError(f"layer {index} {attribute} is not a mutable state map")
            else:
                if hasattr(layer_cache, "keys") and hasattr(layer_cache, "values"):
                    targets.append((index, "key_cache", layer_cache, "keys", layer_cache.keys))
                    targets.append((index, "value_cache", layer_cache, "values", layer_cache.values))
                elif isinstance(legacy_keys, list) and isinstance(legacy_values, list):
                    if index >= len(legacy_keys) or index >= len(legacy_values):
                        raise HybridStateError(f"full-attention cache is missing layer {index}")
                    targets.append((index, "key_cache", legacy_keys, index, legacy_keys[index]))
                    targets.append((index, "value_cache", legacy_values, index, legacy_values[index]))
                else:
                    raise HybridStateError(f"full-attention cache layer {index} has no mutable keys/values")
        return targets
