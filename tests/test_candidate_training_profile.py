import json
import unittest
from pathlib import Path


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

    def test_promotion_autonomous_tools_and_hard_features_remain_frozen(self):
        candidate = json.loads((ROOT / "configs/feature_freeze_candidate_training.json").read_text(encoding="utf-8"))
        features = candidate["features"]
        self.assertTrue(features["model.student_promotion"]["frozen"])
        self.assertTrue(features["agent.autonomous_tools"]["frozen"])
        self.assertTrue(features["web.http"]["frozen"])
        self.assertTrue(features["web.http"]["hard"])

    def test_default_policy_is_not_modified(self):
        default = json.loads((ROOT / "configs/feature_freeze.json").read_text(encoding="utf-8"))
        self.assertTrue(default["features"]["model.student_training"]["frozen"])
        self.assertTrue(default["features"]["model.weight_mutation"]["frozen"])


if __name__ == "__main__":
    unittest.main()
