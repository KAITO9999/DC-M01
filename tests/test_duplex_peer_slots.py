from __future__ import annotations

import threading
import time
import unittest

from src.ai.duplex_inference import DuplexTaskManager


class DuplexPeerSlotIntegrationTests(unittest.TestCase):
    def test_duplex_manager_starts_with_two_total_slots_and_adds_execution_on_demand(self):
        started = threading.Event()
        both_active = threading.Event()
        release = threading.Event()
        lock = threading.Lock()
        active = 0
        peak_active = 0

        def chat(messages, **settings):
            nonlocal active, peak_active
            with lock:
                active += 1
                peak_active = max(peak_active, active)
                if active == 2:
                    both_active.set()
            started.set()
            release.wait(2)
            with lock:
                active -= 1
            return {"text": "ok", "finish_reason": "stop"}

        manager = DuplexTaskManager(chat, max_workers=2, max_pending=2)
        try:
            initial = manager.inspect()["slot_pool"]
            self.assertEqual(initial["slot_count"], 2)
            self.assertEqual(initial["base_roles"], {"reception": 1, "execution": 1})
            self.assertEqual(initial["execution_slot_count"], 1)

            first = manager.submit("first", parent_prompt="root")
            self.assertTrue(started.wait(1))
            second = manager.submit("second", parent_prompt="root")
            time.sleep(0.05)
            self.assertFalse(both_active.is_set())

            extra = manager.add_execution_slot()
            self.assertEqual(extra, "execution-0002")
            self.assertTrue(both_active.wait(1))
            self.assertEqual(peak_active, 2)

            second_status = manager.poll(second["task_id"])
            first_status = manager.poll(first["task_id"])
            active_rows = [
                row for row in manager.inspect()["slot_pool"]["slots"]
                if row["role"] == "execution" and row["state"] == "active"
            ]
            self.assertEqual(len(active_rows), 2)
            self.assertEqual({row["task_id"] for row in active_rows},
                             {first["task_id"], second["task_id"]})

            extra_row = next(row for row in active_rows if row["slot_id"] == extra)
            self.assertEqual(manager.remove_execution_slot(extra), "draining")
            release.set()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                if manager.poll(first["task_id"])["status"] == "completed" and manager.poll(second["task_id"])["status"] == "completed":
                    break
                time.sleep(0.01)
            final = manager.inspect()["slot_pool"]
            self.assertEqual(final["slot_count"], 2)
            self.assertEqual(final["execution_slot_count"], 1)
            self.assertEqual(manager.poll(first["task_id"])["status"], "completed")
            self.assertEqual(manager.poll(second["task_id"])["status"], "completed")
        finally:
            release.set()
            manager.close(wait=True)


if __name__ == "__main__":
    unittest.main()
