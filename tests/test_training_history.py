import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.training_test_policy import training_enabled_for_test

from src import train_sft


class TrainingHistoryPersistenceTests(unittest.TestCase):
    def test_new_run_appends_and_preserves_prior_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            rows = [
                {"prompt": "x:", "completion": "a"},
                {"prompt": "y:", "completion": "b"},
            ]
            for name in ("train.jsonl", "valid.jsonl"):
                (root / "data" / name).write_text(
                    "".join(json.dumps(row) + "\n" for row in rows),
                    encoding="utf-8",
                )
            (root / "logs").mkdir()
            history_path = root / "logs" / "train_history.jsonl"
            history_path.write_text(
                json.dumps({"run_id": "old-run", "phase": "previous"}) + "\n",
                encoding="utf-8",
            )
            config = {
                "experiment_name": "history-append-test",
                "seed": 11,
                "embedding_dim": 4,
                "hidden_dim": 8,
                "batch_size": 2,
                "learning_rate": 0.001,
                "log_interval": 1,
                "train_data": "data/train.jsonl",
                "valid_data": "data/valid.jsonl",
                "elite_snapshot_capacity": 2,
                "rl_steps": 0,
                "qat": {"enabled": False},
            }
            config_path = root / "experiment.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            arguments = ["train_sft.py", "--config", str(config_path), "--epochs", "1"]
            with (
                training_enabled_for_test(root),
                patch.object(train_sft, "ROOT", root),
                patch.object(sys, "argv", arguments),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train_sft.main()

            records = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0], {"run_id": "old-run", "phase": "previous"})
            self.assertNotEqual(records[1]["run_id"], "old-run")
            self.assertGreaterEqual(records[1]["progress_reward"], 0.0)
            self.assertEqual(records[1]["dataset_provenance_status"], "not_provided")
            state = json.loads((root / "logs" / "reward_curve_state.json").read_text(encoding="utf-8"))
            reserve = state["progress_reserves"]["validation_loss_potential"]
            self.assertGreaterEqual(reserve["progress_reward_balance"], 0.0)


if __name__ == "__main__":
    unittest.main()
