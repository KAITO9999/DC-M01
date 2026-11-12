import json
import tempfile
import unittest
from pathlib import Path

from src import evaluate


class EvaluateDatasetSelectionTests(unittest.TestCase):
    def test_default_validation_data_comes_from_experiment_config(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = root / "experiment.json"
            config.write_text(json.dumps({"valid_data": "data/valid_random_holdout.jsonl"}))
            previous_root = evaluate.ROOT
            try:
                evaluate.ROOT = root
                self.assertEqual(
                    evaluate.resolve_data_path(config, None),
                    root / "data" / "valid_random_holdout.jsonl",
                )
            finally:
                evaluate.ROOT = previous_root

    def test_explicit_validation_path_overrides_config(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = root / "experiment.json"
            config.write_text(json.dumps({"valid_data": "data/default.jsonl"}))
            previous_root = evaluate.ROOT
            try:
                evaluate.ROOT = root
                self.assertEqual(
                    evaluate.resolve_data_path(config, "data/custom.jsonl"),
                    Path("data/custom.jsonl"),
                )
            finally:
                evaluate.ROOT = previous_root


if __name__ == "__main__":
    unittest.main()
