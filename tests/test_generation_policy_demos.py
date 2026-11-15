import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_generation_policy_demos import build_records, write_dataset


class GenerationPolicyDemoDatasetTests(unittest.TestCase):
    def test_dataset_has_balanced_modes_and_family_level_holdout(self):
        splits = build_records()
        self.assertEqual({name: len(rows) for name, rows in splits.items()}, {
            "train": 800, "valid": 100, "test": 100,
        })
        expected = {
            "train": {"allow_repetition": 400, "prefer_progress": 400},
            "valid": {"allow_repetition": 50, "prefer_progress": 50},
            "test": {"allow_repetition": 50, "prefer_progress": 50},
        }
        for split, rows in splits.items():
            self.assertEqual({
                mode: sum(row["target_mode"] == mode for row in rows)
                for mode in ("allow_repetition", "prefer_progress")
            }, expected[split])
        family_sets = {
            split: {row["task_family"] for row in rows}
            for split, rows in splits.items()
        }
        self.assertFalse(family_sets["train"] & family_sets["valid"])
        self.assertFalse(family_sets["train"] & family_sets["test"])
        self.assertFalse(family_sets["valid"] & family_sets["test"])

    def test_prompt_does_not_leak_template_family_or_target_label(self):
        splits = build_records()
        for rows in splits.values():
            for row in rows:
                self.assertNotIn(row["task_family"], row["prompt"])
                self.assertNotIn(row["target_mode"], row["prompt"])

    def test_completion_is_a_valid_allowlisted_model_action(self):
        splits = build_records()
        for rows in splits.values():
            for row in rows:
                self.assertIn("<dcm_memory_actions>", row["completion"])
                payload = row["completion"].split("<dcm_memory_actions>", 1)[1].split("</dcm_memory_actions>", 1)[0]
                action = json.loads(payload)["actions"][0]
                self.assertEqual(action["action"], "set_generation_policy")
                self.assertEqual(action["mode"], row["target_mode"])
                self.assertEqual(set(action), {
                    "action", "mode", "justification", "evidence", "expected_effect",
                })

    def test_dataset_writer_records_hashes_and_reproducible_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            first = write_dataset(Path(directory), seed=1234)
            train_bytes = (Path(directory) / "train.jsonl").read_bytes()
            second = write_dataset(Path(directory), seed=1234)
            self.assertEqual(first, second)
            self.assertEqual(train_bytes, (Path(directory) / "train.jsonl").read_bytes())
            self.assertEqual(first["total_examples"], 1000)
            self.assertTrue(first["no_external_source_data"])


if __name__ == "__main__":
    unittest.main()
