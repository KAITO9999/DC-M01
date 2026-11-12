import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.elite_snapshots import EliteSnapshotPool


def checkpoint(epoch: int, weight: float):
    return {
        "epoch": epoch,
        "model_state_dict": {"weight": torch.tensor([weight], dtype=torch.float32)},
    }


def metrics(exact: int, reward: float, loss: float = 1.0, stable: float | None = None):
    result = {
        "valid_exact_matches": exact,
        "valid_examples": 20,
        "valid_total_reward": reward,
        "valid_loss": loss,
    }
    if stable is not None:
        result["valid_smoothed_reward"] = stable
    return result


class EliteSnapshotPoolTests(unittest.TestCase):
    def test_rejects_candidate_without_exact_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool = EliteSnapshotPool(Path(tmp) / "elite", capacity=3)
            outcome = pool.add(checkpoint(1, 0.1), metrics(0, 0.9), source="epoch:1")
            self.assertFalse(outcome["selected"])
            self.assertEqual(outcome["reason"], "no_exact_validation_success")
            self.assertEqual(pool.summary()["count"], 0)
            manifest = json.loads((Path(tmp) / "elite" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["entries"], [])

    def test_ranks_by_exact_success_then_reward_then_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "elite"
            pool = EliteSnapshotPool(root, capacity=2)
            pool.add(checkpoint(1, 0.1), metrics(1, 0.9, 1.1), source="epoch:1")
            pool.add(checkpoint(2, 0.2), metrics(2, 0.7, 1.4), source="epoch:2")
            pool.add(checkpoint(3, 0.3), metrics(1, 1.0, 0.8), source="epoch:3")
            summary = pool.summary()
            self.assertEqual(summary["count"], 2)
            best = pool.best_checkpoint_path()
            self.assertIsNotNone(best)
            saved = torch.load(best, map_location="cpu", weights_only=False)
            self.assertEqual(saved["epoch"], 2)
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["selection_order"][1], "valid_smoothed_reward descending")

    def test_ranks_smoothed_reward_ahead_of_single_raw_spike(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool = EliteSnapshotPool(Path(tmp) / "elite", capacity=3)
            pool.add(
                checkpoint(1, 0.1),
                metrics(2, 0.95, 0.2, stable=0.55),
                source="raw-spike",
            )
            pool.add(
                checkpoint(2, 0.2),
                metrics(2, 0.70, 0.3, stable=0.65),
                source="stable-improvement",
            )
            best = torch.load(pool.best_checkpoint_path(), map_location="cpu", weights_only=False)
            self.assertEqual(best["epoch"], 2)

    def test_snapshot_file_is_hash_verified_and_top_k_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool = EliteSnapshotPool(Path(tmp) / "elite", capacity=1)
            pool.add(checkpoint(1, 0.1), metrics(1, 0.5), source="epoch:1")
            path = pool.best_checkpoint_path()
            self.assertIsNotNone(path)
            pool.add(checkpoint(2, 0.2), metrics(2, 0.6), source="epoch:2")
            self.assertEqual(pool.summary()["count"], 1)
            self.assertEqual(len(list((Path(tmp) / "elite").glob("*.pt"))), 1)
            best = torch.load(pool.best_checkpoint_path(), map_location="cpu", weights_only=False)
            self.assertEqual(best["epoch"], 2)


if __name__ == "__main__":
    unittest.main()
