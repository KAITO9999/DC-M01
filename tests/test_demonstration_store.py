import json
import tempfile
import unittest
from pathlib import Path

from src.foundations.execution.demonstration_store import DemonstrationStore


class DemonstrationStoreTests(unittest.TestCase):
    def test_default_learning_enabled_demo_exports_next_action_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DemonstrationStore(Path(directory) / "demonstrations")
            session = store.start("Open the project settings and enable dark mode")
            self.assertTrue(session["learning_enabled"])
            session_id = session["id"]
            store.append_step(
                session_id,
                action={"tool": "open_settings", "target": "display"},
                observation="Display settings page is now visible",
                result="Display settings opened",
                evidence={"source": "user_screen_demo"},
                state_delta={"screen": "display_settings"},
            )
            store.append_step(
                session_id,
                action={"tool": "toggle", "target": "dark_mode"},
                observation="Dark mode switch is enabled",
                result="Switch changed to on",
            )
            finished = store.finish(session_id)
            self.assertEqual(finished["status"], "completed")
            pairs = store.training_pairs()
            self.assertEqual(len(pairs), 2)
            self.assertNotIn("Dark mode switch is enabled", pairs[1]["prompt"])
            self.assertIn("Display settings page is now visible", pairs[1]["prompt"])
            self.assertEqual(pairs[0]["metadata"]["learning_signal"], "NEUTRAL_DEMO")
            self.assertEqual(pairs[0]["metadata"]["evaluator_status"], "not_verified")

    def test_opt_out_demo_remains_searchable_but_is_not_exported(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DemonstrationStore(Path(directory) / "demonstrations")
            session = store.start("Find the display brightness setting", learn=False)
            store.append_step(
                session["id"],
                action="open display preferences",
                observation="Brightness slider is visible",
                result="Preferences opened",
            )
            store.finish(session["id"])
            self.assertEqual(store.training_pairs(), [])
            found = store.search("brightness slider", limit=1)
            self.assertEqual(found[0]["id"], session["id"])
            self.assertFalse(found[0]["learning_enabled"])

    def test_manual_demo_never_claims_verified_execution_or_grants_authority(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DemonstrationStore(Path(directory) / "demonstrations")
            session = store.start("Show a safe operation")
            step = store.append_step(
                session["id"], action={"name": "copy"}, observation="Copied item shown",
            )
            data = store.show(session["id"])
            self.assertEqual(data["trust"], "user_demonstrated_unverified")
            self.assertEqual(data["execution_authority"], "none")
            self.assertEqual(step["step"]["status"], "observed_unverified")

    def test_export_is_atomic_candidate_only_and_excludes_partial_demos(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DemonstrationStore(Path(directory) / "demonstrations")
            completed = store.start("Sort a list")
            store.append_step(completed["id"], action="sort ascending", observation="Sorted")
            store.finish(completed["id"])
            partial = store.start("Open a map")
            store.append_step(partial["id"], action="open map", observation="Map visible")
            store.finish(partial["id"], status="partial")
            destination = Path(directory) / "candidate.jsonl"
            report = store.export_training_candidates(destination)
            rows = [json.loads(line) for line in destination.read_text().splitlines()]
            self.assertEqual(report["rows"], 1)
            self.assertEqual(len(rows), 1)
            self.assertFalse(report["active_training_data_modified"])
            self.assertFalse(report["manual_demos_are_verified_traces"])

    def test_append_step_rejects_invalid_state_and_after_finish(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DemonstrationStore(Path(directory) / "demonstrations")
            session = store.start("Run a workflow")
            with self.assertRaises(ValueError):
                store.append_step(session["id"], action="", observation="Observation")
            store.finish(session["id"])
            with self.assertRaises(ValueError):
                store.append_step(session["id"], action="continue", observation="Too late")


if __name__ == "__main__":
    unittest.main()
