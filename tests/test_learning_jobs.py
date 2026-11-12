import hashlib
import tempfile
import unittest
from pathlib import Path

import torch

from src.ai.native.learning_jobs import LearningJobManager
from src.ai.native.model import CharTokenizer, TinyCharGRU
from src.foundations.runtime.feature_freeze import FeatureFreezeController, FeatureFrozenError


class LearningJobManagerTests(unittest.TestCase):
    @staticmethod
    def _enable_training(manager):
        manager.freeze_policy.set_frozen(
            "model.student_training", False, reason="isolated unit test approval"
        )
        manager.freeze_policy.set_frozen(
            "model.weight_mutation", False, reason="isolated unit test approval"
        )

    @staticmethod
    def _enable_promotion(manager):
        manager.freeze_policy.set_frozen(
            "model.student_promotion", False, reason="isolated unit test approval"
        )
        manager.freeze_policy.set_frozen(
            "model.weight_mutation", False, reason="isolated unit test approval"
        )

    def test_training_job_start_is_blocked_by_default_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            with self.assertRaises(FeatureFrozenError):
                manager.start_job(job["id"])
            self.assertEqual(manager.get(job["id"])["state"], "queued")

    def _write_valid_checkpoint(self, path: Path) -> bytes:
        tokenizer = CharTokenizer.from_texts(["seed"])
        model = TinyCharGRU(tokenizer.vocab_size, embedding_dim=4, hidden_dim=8)
        checkpoint = {
            "model_type": "tiny_char_gru",
            "model_config": {
                "vocab_size": tokenizer.vocab_size,
                "embedding_dim": 4,
                "hidden_dim": 8,
                "attention_io_mode": False,
            },
            "tokenizer_vocab": tokenizer.id_to_char,
            "model_state_dict": model.state_dict(),
        }
        torch.save(checkpoint, path)
        return path.read_bytes()

    def test_create_jobs_keep_candidate_checkpoints_separate_from_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=2)
            self.assertEqual(job["state"], "queued")
            self.assertNotEqual(Path(job["checkpoint_dir"]), root / "checkpoints")
            self.assertFalse((root / "checkpoints").exists())
            self.assertTrue(Path(job["job_dir"]).is_dir())
            self.assertIsNone(job["initial_checkpoint_sha256"])

    def test_promotion_and_rollback_restore_the_exact_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "checkpoints" / "dc_m01_tiny.pt"
            active.parent.mkdir(parents=True)
            previous_bytes = self._write_valid_checkpoint(active)
            manager = LearningJobManager(root)
            self._enable_promotion(manager)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            initial_snapshot = Path(job["initial_checkpoint"])
            self.assertTrue(initial_snapshot.is_file())
            self.assertEqual(hashlib.sha256(initial_snapshot.read_bytes()).hexdigest(), job["initial_checkpoint_sha256"])
            candidate = Path(job["checkpoint_dir"]) / "dc_m01_tiny.pt"
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(b"candidate checkpoint v2")
            manager.update_job(job["id"], state="evaluated", evaluation={"passed": True})
            promoted = manager.promote(job["id"])
            self.assertEqual(promoted["state"], "promoted")
            expected = hashlib.sha256(b"candidate checkpoint v2").hexdigest()
            self.assertEqual(promoted["promoted_sha256"], expected)
            self.assertEqual(active.read_bytes(), b"candidate checkpoint v2")
            rollback = manager.rollback(job["id"])
            self.assertEqual(rollback["state"], "rolled_back")
            self.assertEqual(active.read_bytes(), previous_bytes)

    def test_rollback_refuses_to_overwrite_a_newer_unrelated_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "checkpoints" / "dc_m01_tiny.pt"
            active.parent.mkdir(parents=True)
            self._write_valid_checkpoint(active)
            manager = LearningJobManager(root)
            self._enable_promotion(manager)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            candidate = Path(job["checkpoint_dir"]) / "dc_m01_tiny.pt"
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(b"v2")
            manager.update_job(job["id"], state="evaluated", evaluation={"passed": True})
            manager.promote(job["id"])
            active.write_bytes(b"some newer model")
            with self.assertRaisesRegex(RuntimeError, "changed after promotion"):
                manager.rollback(job["id"])
            self.assertEqual(active.read_bytes(), b"some newer model")

    def test_promotion_refuses_a_job_based_on_a_stale_active_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "checkpoints" / "dc_m01_tiny.pt"
            active.parent.mkdir(parents=True)
            self._write_valid_checkpoint(active)
            manager = LearningJobManager(root)
            self._enable_promotion(manager)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            candidate = Path(job["candidate_checkpoint"])
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(b"candidate")
            manager.update_job(job["id"], state="evaluated", evaluation={"passed": True})
            active.write_bytes(b"new active checkpoint from another job")
            with self.assertRaisesRegex(RuntimeError, "stale promotion"):
                manager.promote(job["id"])

    def test_promotion_requires_both_promotion_and_weight_mutation_grants(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            candidate = Path(job["candidate_checkpoint"])
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(b"candidate")
            manager.update_job(job["id"], state="evaluated", evaluation={"passed": True})
            manager.freeze_policy.set_frozen(
                "model.student_promotion", False, reason="explicit host grant for promotion"
            )
            with self.assertRaises(FeatureFrozenError):
                manager.promote(job["id"])
            self.assertFalse(manager.active_checkpoint.exists())

    def test_promotion_requires_a_passed_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            self._enable_promotion(manager)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            candidate = Path(job["checkpoint_dir"]) / "dc_m01_tiny.pt"
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(b"candidate")
            manager.update_job(job["id"], state="evaluated", evaluation={"passed": False})
            with self.assertRaisesRegex(ValueError, "passed evaluation"):
                manager.promote(job["id"])


if __name__ == "__main__":
    unittest.main()
