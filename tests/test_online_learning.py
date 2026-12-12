import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.ai.native.numpy_infer import export_checkpoint
from src.foundations.runtime.feature_freeze import (
    FeatureFreezeController,
    FeatureFrozenError,
)
from src.model import CharTokenizer, TinyCharGRU
from src.online_learning import OnlineLearningController
from src.qat import unpack_model_state_dict


class OnlineLearningTests(unittest.TestCase):
    def make_checkpoint(self, root: Path):
        tokenizer = CharTokenizer.from_texts(["Q: 1", "2", "3", "4"])
        model = TinyCharGRU(tokenizer.vocab_size, embedding_dim=8, hidden_dim=12)
        path = root / "active.pt"
        torch.save({
            "format_version": 1,
            "model_type": "tiny_char_gru",
            "model_config": {"vocab_size": tokenizer.vocab_size, "embedding_dim": 8, "hidden_dim": 12},
            "tokenizer_vocab": tokenizer.id_to_char,
            "model_state_dict": model.state_dict(),
            "metrics": {"source": "test"},
        }, path)
        return model, tokenizer, path

    @staticmethod
    def make_learner(root, model, tokenizer, checkpoint):
        policy = FeatureFreezeController(Path(root) / "freeze.json")
        original = policy.require_enabled

        def allow_test_training(feature):
            if feature in {"model.student_training", "model.weight_mutation"}:
                return None
            return original(feature)

        policy.require_enabled = allow_test_training
        return OnlineLearningController(model, tokenizer, checkpoint, freeze_policy=policy)

    def test_online_weight_mutation_is_frozen_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, tokenizer, checkpoint = self.make_checkpoint(root)
            learner = OnlineLearningController(model, tokenizer, checkpoint)
            before = {key: value.detach().clone() for key, value in model.state_dict().items()}
            with self.assertRaises(FeatureFrozenError):
                learner.learn("Q: 1", "2")
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(before[key], value))
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertNotIn("online_learning", saved)

    def test_correction_updates_live_model_and_atomically_persists_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, tokenizer, checkpoint = self.make_checkpoint(root)
            before = {key: value.detach().clone() for key, value in model.state_dict().items()}
            learner = self.make_learner(root, model, tokenizer, checkpoint)
            result = learner.learn("Q: 1", "2")
            self.assertTrue(result["updated"])
            self.assertTrue(torch.isfinite(torch.tensor(result["loss"])))
            self.assertTrue(any(not torch.equal(before[key], value) for key, value in model.state_dict().items()))
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual(saved["online_learning"]["updates"], 1)
            self.assertEqual(saved["tokenizer_vocab"], tokenizer.id_to_char)
            self.assertEqual(saved["tq4_state_dict"]["format_id"], "DCM01_TQ4_PROXY_V1")
            packed = unpack_model_state_dict(saved["tq4_state_dict"])
            self.assertEqual(set(packed), {key for key, value in saved["model_state_dict"].items() if value.is_floating_point()})
            for value in packed.values():
                self.assertTrue(torch.isfinite(value).all())
            self.assertFalse(list(root.glob("*.tmp")))

    def test_online_update_refreshes_existing_numpy_inference_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, tokenizer, checkpoint = self.make_checkpoint(root)
            export = export_checkpoint(checkpoint)
            learner = self.make_learner(root, model, tokenizer, checkpoint)

            result = learner.learn("Q: 1", "2")

            self.assertTrue(result["updated"])
            with np.load(export, allow_pickle=False) as data:
                metadata = json.loads(str(data["meta"]))
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            self.assertEqual(metadata["source_sha256"], digest)
            self.assertEqual(result["inference_export"]["status"], "refreshed")
            self.assertEqual(result["inference_export"]["source_sha256"], digest)

    def test_cumulative_learning_weight_scales_effective_learning_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, tokenizer, checkpoint = self.make_checkpoint(root)
            learner = self.make_learner(root, model, tokenizer, checkpoint)
            replay = [{"prompt": "Q: 2", "completion": "3"}]
            result = learner.learn("Q: 1", "2", learning_weight=1.0, replay_examples=replay)
            self.assertEqual(result["learning_weight"], 1.0)
            self.assertAlmostEqual(result["effective_learning_rate"], learner.learning_rate * 1.0)
            self.assertEqual(result["replay_examples"], 1)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual(saved["online_learning"]["last_learning_weight"], 1.0)
            self.assertEqual(saved["online_learning"]["replay_examples"], 1)

    def test_verified_meta_examples_are_excluded_and_persist_weighting_metrics(self):
        torch.manual_seed(20261106)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, tokenizer, checkpoint = self.make_checkpoint(root)
            learner = self.make_learner(root, model, tokenizer, checkpoint)
            replay = [{"prompt": "Q: 2", "completion": "3"}]
            meta = [
                {"prompt": "Q: 3", "completion": "4"},
                {"prompt": "Q: 4", "completion": "2"},
                {"prompt": "Q: 1", "completion": "2"},
            ]
            result = learner.learn(
                "Q: 1", "2", replay_examples=replay,
                verified_meta_examples=meta,
            )
            self.assertEqual(result["verified_meta_examples"], 2)
            self.assertEqual(result["sample_weighting"]["verified_meta_examples"], 2)
            self.assertTrue(result["sample_weighting"]["used"], result["sample_weighting"])
            self.assertEqual(len(result["sample_weighting"]["weights"]), 2)
            self.assertAlmostEqual(
                sum(result["sample_weighting"]["weights"]) / 2, 1.0, places=5
            )
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual(
                saved["online_learning"]["last_sample_weighting"]["verified_meta_examples"], 2
            )
            self.assertEqual(
                saved["online_learning"]["last_sample_weighting"]["method"],
                "one_step_verified_proxy_meta_update",
            )

    def test_fast_evidence_weights_skip_meta_update_and_apply_per_sample_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, tokenizer, checkpoint = self.make_checkpoint(root)
            learner = self.make_learner(root, model, tokenizer, checkpoint)
            result = learner.learn(
                "Q: 1", "2",
                replay_examples=[{"prompt": "Q: 2", "completion": "3"}],
                evidence_weights=[1.5, 0.5],
            )
            self.assertTrue(result["sample_weighting"]["used"])
            self.assertEqual(
                result["sample_weighting"]["method"],
                "fast_correlation_aware_bayesian_evidence",
            )
            self.assertEqual(result["sample_weighting"]["weights"], [1.5, 0.5])
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual(
                saved["online_learning"]["last_sample_weighting"]["weights"],
                [1.5, 0.5],
            )

    def test_fast_evidence_weight_validation_rejects_bad_batch_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, tokenizer, checkpoint = self.make_checkpoint(root)
            learner = self.make_learner(root, model, tokenizer, checkpoint)
            with self.assertRaisesRegex(ValueError, "one weight per"):
                learner.learn(
                    "Q: 1", "2",
                    replay_examples=[{"prompt": "Q: 2", "completion": "3"}],
                    evidence_weights=[1.0],
                )

    def test_learning_weight_outside_safe_bounds_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, tokenizer, checkpoint = self.make_checkpoint(root)
            learner = self.make_learner(root, model, tokenizer, checkpoint)
            with self.assertRaisesRegex(ValueError, "learning_weight"):
                learner.learn("Q: 1", "2", learning_weight=0.5)

    def test_out_of_vocabulary_correction_is_rejected_without_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, tokenizer, checkpoint = self.make_checkpoint(root)
            before = {key: value.detach().clone() for key, value in model.state_dict().items()}
            learner = self.make_learner(root, model, tokenizer, checkpoint)
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                learner.learn("Q: 1", "未登録文字")
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(before[key], value))
            saved_state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
            for key, value in before.items():
                self.assertTrue(torch.equal(saved_state[key], value))


if __name__ == "__main__":
    unittest.main()
