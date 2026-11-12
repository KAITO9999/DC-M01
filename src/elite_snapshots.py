"""Keep a verifiable top-K archive of checkpoints with exact validation successes.

This is model selection / evolutionary-style elitism, not a policy-gradient update.
Only candidates with at least one exact validation answer are admitted.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import torch


class EliteSnapshotPool:
    """Atomically maintain a compact, ranked archive of successful checkpoints."""

    def __init__(self, root: str | Path, capacity: int = 5):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.root = Path(root).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        self.capacity = int(capacity)
        self.manifest_path = self.root / "manifest.json"
        if not self.manifest_path.exists():
            self._write_manifest([])

    def _read_entries(self) -> list[dict[str, Any]]:
        if not self.manifest_path.exists():
            return []
        try:
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            entries = payload.get("entries", [])
            if not isinstance(entries, list):
                return []
        except (OSError, json.JSONDecodeError, AttributeError):
            return []
        valid = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
                continue
            path = self.root / entry["file"]
            if path.parent == self.root and path.is_file():
                valid.append(entry)
        return valid

    @staticmethod
    def _weight_digest(checkpoint: dict[str, Any]) -> str:
        state = checkpoint.get("model_state_dict", {})
        digest = hashlib.sha256()
        if not isinstance(state, dict):
            raise ValueError("checkpoint must contain model_state_dict")  # noqa: TRY004 -- preserve established ValueError validation API.
        for key in sorted(state):
            value = state[key]
            digest.update(str(key).encode("utf-8"))
            if isinstance(value, torch.Tensor):
                tensor = value.detach().cpu().contiguous()
                digest.update(str(tensor.dtype).encode("ascii"))
                digest.update(repr(tuple(tensor.shape)).encode("ascii"))
                digest.update(tensor.numpy().tobytes())
            else:
                digest.update(repr(value).encode("utf-8"))
        return digest.hexdigest()

    @staticmethod
    def _rank(entry: dict[str, Any]) -> tuple[float, float, float, float, int]:
        metrics = entry.get("evaluation", {})
        exact = max(0, int(metrics.get("valid_exact_matches", 0)))
        total = float(metrics.get("valid_total_reward", 0.0))
        stable = float(metrics.get("valid_smoothed_reward", total))
        loss = float(metrics.get("valid_loss", math.inf))
        epoch = max(0, int(entry.get("epoch", 0)))
        if not math.isfinite(total):
            total = -math.inf
        if not math.isfinite(stable):
            stable = -math.inf
        if not math.isfinite(loss):
            loss = math.inf
        return (-exact, -stable, -total, loss, epoch)

    def add(
        self,
        checkpoint: dict[str, Any],
        evaluation: dict[str, Any],
        *,
        source: str,
    ) -> dict[str, Any]:
        """Add only exact-success candidates; retain the most useful capacity entries."""
        exact = max(0, int(evaluation.get("valid_exact_matches", 0)))
        if exact < 1:
            return {
                "selected": False,
                "reason": "no_exact_validation_success",
                "pool_size": len(self._read_entries()),
            }

        weight_hash = self._weight_digest(checkpoint)
        entries = self._read_entries()
        existing = next((item for item in entries if item.get("weight_sha256") == weight_hash), None)
        if existing is not None:
            if self._rank({"evaluation": evaluation, "epoch": checkpoint.get("epoch", 0)}) < self._rank(existing):
                existing["evaluation"] = dict(evaluation)
                existing["source"] = source
                self._write_manifest(entries)
            return {
                "selected": True,
                "reason": "duplicate_weights_refreshed",
                "file": existing["file"],
                "pool_size": len(entries),
            }

        epoch = max(0, int(checkpoint.get("epoch", 0)))
        filename = f"elite-e{epoch:04d}-{weight_hash[:12]}.pt"
        candidate = {
            "file": filename,
            "weight_sha256": weight_hash,
            "epoch": epoch,
            "source": source,
            "evaluation": dict(evaluation),
        }
        combined = entries + [candidate]
        selected = sorted(combined, key=self._rank)[: self.capacity]
        if not any(item["weight_sha256"] == weight_hash for item in selected):
            return {
                "selected": False,
                "reason": "below_elite_cutoff",
                "pool_size": len(entries),
            }

        final_path = self.root / filename
        fd, temporary_name = tempfile.mkstemp(prefix=".elite-", suffix=".tmp", dir=self.root)
        os.close(fd)
        temporary_path = Path(temporary_name)
        try:
            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, final_path)
            self._write_manifest(selected)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            if not any(item.get("file") == filename for item in entries):
                final_path.unlink(missing_ok=True)
            raise

        keep = {item["file"] for item in selected}
        for item in combined:
            old_file = item.get("file")
            if isinstance(old_file, str) and old_file not in keep and (self.root / old_file).parent == self.root:
                (self.root / old_file).unlink(missing_ok=True)
        return {
            "selected": True,
            "reason": "elite_snapshot_saved",
            "file": filename,
            "pool_size": len(selected),
        }

    def _write_manifest(self, entries: list[dict[str, Any]]) -> None:
        payload = {
            "schema_version": 1,
            "capacity": self.capacity,
            "selection_order": [
                "valid_exact_matches descending",
                "valid_smoothed_reward descending",
                "valid_total_reward descending",
                "valid_loss ascending",
                "epoch ascending",
            ],
            "entries": sorted(entries, key=self._rank)[: self.capacity],
        }
        fd, temporary_name = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, self.manifest_path)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise

    def best_checkpoint_path(self) -> Path | None:
        entries = self._read_entries()
        if not entries:
            return None
        best = min(entries, key=self._rank)
        path = self.root / best["file"]
        expected = best.get("weight_sha256")
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            actual = self._weight_digest(checkpoint)
        except Exception:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            return None
        return path if expected == actual else None

    def summary(self) -> dict[str, Any]:
        entries = sorted(self._read_entries(), key=self._rank)
        return {
            "capacity": self.capacity,
            "count": len(entries),
            "best": entries[0] if entries else None,
            "files": [entry["file"] for entry in entries],
        }
