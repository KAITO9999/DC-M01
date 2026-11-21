import json
import unittest
from pathlib import Path

from src.foundations.runtime.feature_freeze import FeatureFreezeController, FeatureFrozenError

ROOT = Path(__file__).resolve().parents[1]


class CandidateTrainingProfileTests(unittest.TestCase):
    def test_profile_only_unfreezes_candidate_training_permissions(self):
        default = json.loads((ROOT / "configs/feature_freeze.json").read_text(encoding="utf-8"))
        candidate = json.loads((ROOT / "configs/feature_freeze_candidate_training.json").read_text(encoding="utf-8"))
        default_features = default["features"]
        candidate_features = candidate["features"]
        self.assertEqual(set(default_features), set(candidate_features))
        newly_enabled = {
            name for name, record in candidate_features.items()
            if default_features[name]["frozen"] and not record["frozen"]
        }
        self.assertEqual(newly_enabled, {"model.student_training", "model.weight_mutation"})

    def test_candidate_controller_allows_training_but_not_promotion(self):
        controller = FeatureFreezeController(ROOT / "configs/feature_freeze_candidate_training.json")
        controller.require_enabled("model.student_training")
        controller.require_enabled("model.weight_mutation")
        with self.assertRaises(FeatureFrozenError):
            controller.require_enabled("model.student_promotion")
        with self.assertRaises(FeatureFrozenError):
            controller.require_enabled("agent.autonomous_tools")

    def test_default_policy_still_blocks_training(self):
        controller = FeatureFreezeController(ROOT / "configs/feature_freeze.json")
        with self.assertRaises(FeatureFrozenError):
            controller.require_enabled("model.student_training")
        with self.assertRaises(FeatureFrozenError):
            controller.require_enabled("model.weight_mutation")

    def test_hard_network_freeze_is_preserved(self):
        candidate = json.loads((ROOT / "configs/feature_freeze_candidate_training.json").read_text(encoding="utf-8"))
        self.assertTrue(candidate["features"]["web.http"]["frozen"])
        self.assertTrue(candidate["features"]["web.http"]["hard"])


if __name__ == "__main__":
    unittest.main()
