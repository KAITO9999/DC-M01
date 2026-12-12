from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.foundations.runtime.feature_freeze import (
    FeatureFreezeController,
    FeatureFrozenError,
    HardFrozenFeatureError,
)


class FeatureFreezeTests(unittest.TestCase):
    def test_default_soft_capabilities_are_frozen_and_read_only_are_available(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = FeatureFreezeController(Path(directory) / "freeze.json")
            state = policy.status()
            self.assertFalse(state["global_frozen"])
            self.assertTrue(state["features"]["agent.autonomous_tools"]["frozen"])
            self.assertTrue(state["features"]["tools.command.execute"]["frozen"])
            self.assertTrue(state["features"]["tools.remote.mcp"]["frozen"])
            self.assertTrue(state["features"]["learning.dataset.acquire"]["frozen"])
            self.assertFalse(state["features"]["learning.dataset.acquire"]["hard"])
            self.assertFalse(state["features"]["tools.files.read"]["frozen"])
            with self.assertRaises(FeatureFrozenError):
                policy.require_enabled("tools.command.execute")
            self.assertIsNone(policy.require_enabled("tools.files.read"))

    def test_media_pdf_generation_and_external_teacher_capabilities_start_frozen(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = FeatureFreezeController(Path(directory) / "freeze.json")
            state = policy.status()
            features = (
                "media.decode_pdf",
                "media.generate_2_5d",
                "media.generate_video",
                "media.generate_animation",
                "teacher.inference",
                "teacher.output.training_ingest",
                "evaluation.external_model",
            )
            for feature in features:
                with self.subTest(feature=feature):
                    self.assertTrue(state["features"][feature]["frozen"])
                    with self.assertRaises(FeatureFrozenError):
                        policy.require_enabled(feature)

    def test_persisted_policy_matches_registry_hard_freeze_classification(self):
        # The checked-in policy must not accidentally turn a host-approvable
        # feature into a hard freeze or weaken the external-HTTP hard freeze.
        policy = FeatureFreezeController()
        state = policy.status()
        self.assertFalse(state["features"]["model.weight_mutation"]["hard"])
        self.assertTrue(state["features"]["model.weight_mutation"]["frozen"])
        self.assertTrue(state["features"]["web.http"]["hard"])
        self.assertTrue(state["features"]["web.http"]["frozen"])
        self.assertFalse(state["features"]["learning.dataset.acquire"]["hard"])
        self.assertTrue(state["features"]["learning.dataset.acquire"]["frozen"])

    def test_soft_freeze_can_be_toggled_and_persists(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "freeze.json"
            policy = FeatureFreezeController(path)
            report = policy.set_frozen(
                "tools.command.execute", False, reason="approved bounded command test"
            )
            self.assertFalse(report["frozen"])
            policy.require_enabled("tools.command.execute")
            restored = FeatureFreezeController(path)
            self.assertFalse(restored.status()["features"]["tools.command.execute"]["frozen"])
            restored.set_frozen("tools.command.execute", True, reason="test complete")
            with self.assertRaises(FeatureFrozenError):
                restored.require_enabled("tools.command.execute")

    def test_hard_freeze_cannot_be_overridden(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = FeatureFreezeController(Path(directory) / "freeze.json")
            self.assertTrue(policy.status()["features"]["web.http"]["hard"])
            with self.assertRaises(HardFrozenFeatureError):
                policy.set_frozen("web.http", False, reason="attempt")
            with self.assertRaises(FeatureFrozenError):
                policy.require_enabled("web.http")

    def test_global_freeze_blocks_soft_capabilities_but_status_remains_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = FeatureFreezeController(Path(directory) / "freeze.json")
            policy.set_frozen("tools.files.write", False, reason="host-approved test")
            policy.set_global_frozen(True, reason="checkpoint")
            self.assertTrue(policy.status()["global_frozen"])
            with self.assertRaises(FeatureFrozenError):
                policy.require_enabled("tools.files.write")
            policy.set_global_frozen(False, reason="checkpoint released")
            policy.require_enabled("tools.files.write")

    def test_unknown_capability_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = FeatureFreezeController(Path(directory) / "freeze.json")
            with self.assertRaises(KeyError):
                policy.require_enabled("tools.future.unknown")

    def test_corrupt_policy_is_not_silently_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "freeze.json"
            path.write_text("{broken", encoding="utf-8")
            with self.assertRaises(ValueError):
                FeatureFreezeController(path).status()


if __name__ == "__main__":
    unittest.main()
