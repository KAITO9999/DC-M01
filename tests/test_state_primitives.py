import tempfile
import unittest
from pathlib import Path

from src.foundations.memory.toggle_notebook import ToggleNotebook
from src.foundations.runtime.immutable_snapshot import (
    ImmutableSnapshotStore,
    SnapshotIntegrityError,
    SnapshotRestoreRejected,
)
from src.foundations.runtime.timer import TimerController


class ToggleNotebookTests(unittest.TestCase):
    def test_disabled_note_is_not_deleted_or_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            notebook = ToggleNotebook(Path(tmp) / "notes.json")
            item = notebook.create("keep this", title="note", enabled=True)
            notebook.toggle(item["item_id"], False)
            self.assertEqual(notebook.select_for_context(), [])
            stored = notebook.get(item["item_id"])
            self.assertFalse(stored["enabled"])
            self.assertEqual(stored["content"], "keep this")
            self.assertEqual(notebook.inspect()["total_items"], 1)

    def test_toggle_and_content_survive_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notes.json"
            first = ToggleNotebook(path)
            item = first.create("initial", tags=["research"], provenance={"source": "host"})
            first.update(item["item_id"], content="revised")
            second = ToggleNotebook(path)
            self.assertEqual(second.get(item["item_id"])["content"], "revised")
            self.assertEqual(second.select_for_context()[0]["item_id"], item["item_id"])

    def test_invalid_content_and_tag_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            notebook = ToggleNotebook(Path(tmp) / "notes.json")
            with self.assertRaises(ValueError):
                notebook.create("")
            with self.assertRaises(ValueError):
                notebook.create("ok", tags=[""])


class TimerControllerTests(unittest.TestCase):
    def test_elapsed_time_uses_monotonic_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            timer = TimerController(Path(tmp) / "timers.json", session_id="boot-a")
            timer.create("duration", 10, timer_id="t", now_monotonic=100, now_wall=1000)
            self.assertAlmostEqual(timer.get("t", now_monotonic=104, now_wall=9000)["remaining_seconds"], 6)
            self.assertEqual(timer.get("t", now_monotonic=110, now_wall=8000)["state"], "completed")

    def test_pause_resume_preserves_remaining_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            timer = TimerController(Path(tmp) / "timers.json", session_id="boot-a")
            timer.create("pause", 10, timer_id="t", now_monotonic=100, now_wall=1000)
            paused = timer.pause("t", now_monotonic=104, now_wall=1004)
            self.assertEqual(paused["state"], "paused")
            self.assertAlmostEqual(paused["remaining_seconds"], 6)
            resumed = timer.resume("t", now_monotonic=200, now_wall=2000)
            self.assertEqual(resumed["state"], "running")
            self.assertAlmostEqual(timer.get("t", now_monotonic=203, now_wall=5000)["remaining_seconds"], 3)

    def test_restart_rebases_deadline_to_new_monotonic_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "timers.json"
            first = TimerController(path, session_id="boot-a")
            first.create("restart", 10, timer_id="t", now_monotonic=100, now_wall=1000)
            second = TimerController(path, session_id="boot-b", now_monotonic=5, now_wall=1004)
            restored = second.get("t", now_monotonic=8, now_wall=9000)
            self.assertEqual(restored["session_id"], "boot-b")
            self.assertAlmostEqual(restored["remaining_seconds"], 3)
            self.assertTrue(restored["reconciled_after_restart"])

    def test_expired_timer_completes_on_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "timers.json"
            first = TimerController(path, session_id="boot-a")
            first.create("expired", 2, timer_id="t", now_monotonic=10, now_wall=100)
            second = TimerController(path, session_id="boot-b", now_monotonic=1, now_wall=103)
            self.assertEqual(second.get("t")["state"], "completed")


class ImmutableSnapshotTests(unittest.TestCase):
    def test_snapshot_is_read_only_and_restore_requires_host_cas(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ImmutableSnapshotStore(Path(tmp) / "snapshots")
            state = {"counter": 2, "notes": ["a"]}
            item = store.create(
                "runtime", {"memory": state, "tasks": {"active": []}},
                component_revisions={"memory": 4, "tasks": 7},
                metadata={"checkpoint": "candidate-1"},
                snapshot_id="snap-1",
            )
            state["counter"] = 99
            loaded = store.read("snap-1")["snapshot"]
            self.assertEqual(loaded["components"]["memory"]["counter"], 2)
            with self.assertRaises(SnapshotRestoreRejected):
                store.restore(
                    "snap-1", host_authorized=False,
                    expected_current_revision=5, current_revision=5,
                    apply_compare_and_swap=lambda state, revision: True,
                )
            with self.assertRaises(SnapshotRestoreRejected):
                store.restore(
                    "snap-1", host_authorized=True,
                    expected_current_revision=4, current_revision=5,
                    apply_compare_and_swap=lambda state, revision: True,
                )
            applied = []
            result = store.restore(
                "snap-1", host_authorized=True,
                expected_current_revision=5, current_revision=5,
                apply_compare_and_swap=lambda snapshot, revision: applied.append((snapshot, revision)) or True,
            )
            self.assertTrue(result["restored"])
            self.assertEqual(applied[0][0]["memory"]["counter"], 2)
            self.assertEqual(item["sha256"], result["sha256"])

    def test_snapshot_content_hash_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "snapshots"
            store = ImmutableSnapshotStore(root)
            store.create("runtime", {"memory": {"value": 1}}, component_revisions={"memory": 1},
                         snapshot_id="tamper")
            path = root / "tamper.json"
            text = path.read_text(encoding="utf-8").replace('"value": 1', '"value": 2')
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(SnapshotIntegrityError):
                store.read("tamper")

    def test_snapshot_id_is_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ImmutableSnapshotStore(Path(tmp) / "snapshots")
            store.create("runtime", {"memory": {}}, component_revisions={"memory": 1},
                         snapshot_id="fixed")
            with self.assertRaises(FileExistsError):
                store.create("runtime", {"memory": {"x": 1}}, component_revisions={"memory": 2},
                             snapshot_id="fixed")


if __name__ == "__main__":
    unittest.main()
