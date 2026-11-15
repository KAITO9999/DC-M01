from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_stage_a_sft import create_scoped_training_policy, run_training
from src.foundations.runtime.feature_freeze import (
    FeatureFreezeController,
    FeatureFrozenError,
)


class RunStageASFTTests(unittest.TestCase):
    def test_scoped_policy_enables_training_only_and_preserves_global_config(self):
        source = Path(__file__).resolve().parents[1] / "configs" / "feature_freeze.json"
        original = json.loads(source.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "run-freeze.json"
            create_scoped_training_policy(source, destination)
            scoped = FeatureFreezeController(destination)
            scoped.require_enabled("model.student_training")
            scoped.require_enabled("model.weight_mutation")
            self.assertTrue(scoped.is_frozen("model.student_promotion"))
            self.assertEqual(json.loads(source.read_text(encoding="utf-8")), original)

    def test_run_training_passes_scoped_policy_to_child_and_cleans_it_up(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            temporary_path = Path(temporary)
            config = temporary_path / "config.json"
            checkpoint = temporary_path / "base.pt"
            config.write_text("{}", encoding="utf-8")
            checkpoint.write_bytes(b"checkpoint")
            observed = {}

            def fake_runner(command, *, cwd, env, check):
                observed["command"] = command
                observed["cwd"] = cwd
                observed["check"] = check
                observed["policy_path"] = Path(env["DCM01_FEATURE_FREEZE_PATH"])
                policy = FeatureFreezeController(observed["policy_path"])
                policy.require_enabled("model.student_training")
                policy.require_enabled("model.weight_mutation")
                self.assertTrue(policy.is_frozen("model.student_promotion"))
                return type("Result", (), {"returncode": 23})()

            result = run_training(
                config_path=config,
                init_checkpoint=checkpoint,
                checkpoint_dir=temporary_path / "run" / "checkpoints",
                logs_dir=temporary_path / "run" / "logs",
                freeze_config_path=root / "configs" / "feature_freeze.json",
                runner=fake_runner,
            )
            self.assertEqual(result, 23)
            self.assertFalse(observed["policy_path"].exists())
            self.assertEqual(observed["cwd"], root)
            self.assertFalse(observed["check"])
            self.assertNotIn("--promote-best", observed["command"])

    def test_scoped_policy_refuses_to_override_global_freeze(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.json"
            destination = Path(temporary) / "run-freeze.json"
            state = json.loads((Path(__file__).resolve().parents[1] / "configs" / "feature_freeze.json").read_text())
            state["global_frozen"] = True
            source.write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaisesRegex(FeatureFrozenError, "global freeze"):
                create_scoped_training_policy(source, destination)
            self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
