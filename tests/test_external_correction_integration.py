"""End-to-end regression for externally verified correction targets."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.training_test_policy import training_enabled_for_test

import torch

from src.ai.native import train_sft
from src.foundations.evaluation.external_feedback import (
    ExternalFeedbackStore,
    make_subject_id,
)


class ExternalCorrectionTrainingIntegrationTests(unittest.TestCase):
    def test_correction_reaches_tokenizer_training_target_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            data_dir.mkdir()
            train_rows = [
                {"prompt": "correct this:", "completion": "wrong"},
                {"prompt": "keep this:", "completion": "valid"},
            ]
            valid_rows = [{"prompt": "validation:", "completion": "answer"}]
            (data_dir / "train.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in train_rows),
                encoding="utf-8",
            )
            (data_dir / "valid.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in valid_rows),
                encoding="utf-8",
            )

            feedback_path = data_dir / "external_feedback.jsonl"
            store = ExternalFeedbackStore(feedback_path)
            subject_id = make_subject_id(train_rows[0])
            store.append(
                subject_id=subject_id,
                kind="correction",
                source_type="human_review",
                source_id="reviewer-verified",
                evidence_ref="review:corrected-target",
                weight_level=1,
                outcome="corrected",
                correction="corrected target Z",
                verified=True,
            )

            config = {
                "experiment_name": "external-correction-integration",
                "seed": 13,
                "embedding_dim": 8,
                "hidden_dim": 12,
                "batch_size": 2,
                "learning_rate": 0.003,
                "log_interval": 1,
                "train_data": "data/train.jsonl",
                "valid_data": "data/valid.jsonl",
                "elite_snapshot_capacity": 1,
                "rl_steps": 0,
                "external_evaluation": {
                    "enabled": True,
                    "path": "data/external_feedback.jsonl",
                },
            }
            config_path = root / "experiment.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            arguments = [
                "train_sft.py",
                "--config",
                str(config_path),
                "--epochs",
                "1",
                "--rl-steps",
                "0",
            ]
            with (
                training_enabled_for_test(root),
                patch.object(train_sft, "ROOT", root),
                patch.object(sys, "argv", arguments),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train_sft.main()

            record = json.loads(
                (root / "logs" / "train_history.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )
            self.assertEqual(
                record["external_evaluation"]["corrections_applied"], 1
            )
            self.assertEqual(
                record["external_evaluation"]["correction_conflicts"], 0
            )
            corrected_rows = [
                {
                    **train_rows[0],
                    "completion": "corrected target Z",
                    "external_feedback_subject_id": subject_id,
                },
                train_rows[1],
            ]
            self.assertEqual(
                record["dataset_fingerprint"],
                train_sft._dataset_fingerprint(corrected_rows, valid_rows),
            )
            checkpoint = torch.load(
                root / "checkpoints" / "dc_m01_tiny.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertIn("Z", checkpoint["tokenizer_vocab"])
            self.assertIn("t", checkpoint["tokenizer_vocab"])


if __name__ == "__main__":
    unittest.main()
