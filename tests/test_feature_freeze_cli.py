from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import runtime_cli
from src.foundations.runtime.feature_freeze import HardFrozenFeatureError


class FeatureFreezeCliTests(unittest.TestCase):
    def test_status_reports_default_policy_without_mutating_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = io.StringIO()
            with patch.object(runtime_cli, "ROOT", root), contextlib.redirect_stdout(output):
                runtime_cli.feature_freeze_command(["status"])
            state = json.loads(output.getvalue())
            self.assertTrue(state["features"]["web.http"]["hard"])
            self.assertTrue(state["features"]["agent.autonomous_tools"]["frozen"])
            self.assertFalse((root / "configs" / "feature_freeze.json").exists())

    def test_set_and_global_commands_require_reasons_and_persist(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = io.StringIO()
            with patch.object(runtime_cli, "ROOT", root), contextlib.redirect_stdout(output):
                runtime_cli.feature_freeze_command(
                    ["set", "tools.command.execute", "off", "unit-test approval"]
                )
                runtime_cli.feature_freeze_command(
                    ["global", "on", "testing full freeze"]
                )
            from src.foundations.runtime.feature_freeze import FeatureFreezeController
            state = FeatureFreezeController(root / "configs" / "feature_freeze.json").status()
            self.assertTrue(state["global_frozen"])
            self.assertFalse(state["features"]["tools.command.execute"]["frozen"])
            self.assertTrue((root / "configs" / "feature_freeze.json").exists())

    def test_cli_cannot_unfreeze_hard_frozen_http(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runtime_cli, "ROOT", Path(directory)):
                with self.assertRaises(HardFrozenFeatureError):
                    runtime_cli.feature_freeze_command(
                        ["set", "web.http", "off", "should be rejected"]
                    )

    def test_missing_reason_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runtime_cli, "ROOT", Path(directory)):
                with self.assertRaises(SystemExit):
                    runtime_cli.feature_freeze_command(["set", "tools.files.write", "off"])


if __name__ == "__main__":
    unittest.main()
