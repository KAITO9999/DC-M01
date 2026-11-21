import threading
import time
import unittest

from src.ai.duplex_inference import DuplexTaskManager


class DuplexPeerSlotMinimalTests(unittest.TestCase):
    def test_host_budgets_and_measured_usage_reach_resource_feedback(self):
        started = threading.Event()
        release = threading.Event()
        registry_holder = {}
        observed = {}

        def chat(messages, **settings):
            live = registry_holder["registry"].inspect()
            active = [slot for slot in live["slots"].values() if slot["state"] == "active"]
            self.assertEqual(active[0]["assigned_intervals"]["memory"], [0.2, 0.4])
            started.set()
            release.wait(2)
            return {"text": "ok"}

        from src.foundations.execution.peer_slots import PeerSlotRegistry
        registry = PeerSlotRegistry(max_slots=3)
        registry_holder["registry"] = registry
        manager = DuplexTaskManager(
            chat, max_workers=1, max_pending=1,
            slot_registry=registry,
            slot_resource_intervals={"memory": (0.2, 0.4)},
            resource_budgets_provider=lambda task_id, slot_id: {
                "cpu": 4.0, "wall_time": 60.0,
            },
            resource_usage_provider=lambda task_id, slot_id, duration: {
                "cpu": 2.0,
            },
        )
        try:
            task = manager.submit("subtask", parent_prompt="parent")
            self.assertTrue(started.wait(1))
            release.set()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                result = manager.poll(task["task_id"])
                if result["status"] != "running":
                    break
                time.sleep(0.01)
            feedback = result["resource_feedback"]
            self.assertEqual(feedback["verification_status"], "unverified")
            self.assertIn("cpu", feedback["observed_metrics"])
            self.assertIn("wall_time", feedback["observed_metrics"])
            self.assertAlmostEqual(feedback["usage_ratios"]["cpu"], 0.5)
            self.assertAlmostEqual(feedback["duration_seconds"], result["duration_seconds"])
        finally:
            release.set()
            manager.close(wait=True)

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
