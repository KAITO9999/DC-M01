import threading
import time
import unittest

from src.ai.duplex_inference import DuplexTaskManager


class DuplexPeerSlotMinimalTests(unittest.TestCase):
    def test_task_lease_records_duration_and_returns_idle_floor(self):
        started = threading.Event()
        release = threading.Event()

        def chat(messages, **settings):
            started.set()
            release.wait(2)
            return {"text": "ok"}

        manager = DuplexTaskManager(chat, max_workers=1, max_pending=2)
        try:
            task = manager.submit("subtask", parent_prompt="parent")
            self.assertTrue(started.wait(1))
            running = manager.poll(task["task_id"])
            self.assertEqual(running["status"], "running")
            self.assertTrue(running["peer_slot_id"])
            live = manager.inspect()["peer_slots"]
            self.assertEqual(live["counts"]["active"], 1)
            self.assertEqual(live["counts"]["idle"], 2)
            release.set()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                result = manager.poll(task["task_id"])
                if result["status"] != "running":
                    break
                time.sleep(0.01)
            self.assertEqual(result["status"], "completed")
            self.assertGreaterEqual(result["duration_seconds"], 0.0)
            final = manager.inspect()["peer_slots"]
            self.assertEqual(final["counts"]["active"], 0)
            self.assertGreaterEqual(final["counts"]["idle"], 2)
        finally:
            release.set()
            manager.close(wait=True)


if __name__ == "__main__":
    unittest.main()
