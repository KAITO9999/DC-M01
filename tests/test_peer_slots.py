from __future__ import annotations

import threading
import unittest

from src.foundations.execution.peer_slots import PeerSlotError, PeerSlotPool


class PeerSlotPoolTests(unittest.TestCase):
    def test_base_pool_is_exactly_reception_plus_one_executor(self):
        pool = PeerSlotPool()
        state = pool.snapshot()
        self.assertEqual(state["base_pool_size"], 2)
        self.assertEqual(state["base_roles"], {"reception": 1, "execution": 1})
        self.assertEqual(state["slot_count"], 2)
        self.assertEqual(state["execution_slot_count"], 1)
        reception = next(row for row in state["slots"] if row["role"] == "reception")
        executor = next(row for row in state["slots"] if row["role"] == "execution")
        self.assertEqual(reception["state"], "idle")
        self.assertTrue(reception["protected"])
        self.assertEqual(executor["state"], "idle")
        self.assertTrue(executor["protected"])

    def test_base_execution_slot_cannot_be_removed_and_no_extra_idle_floor_exists(self):
        pool = PeerSlotPool()
        with self.assertRaisesRegex(PeerSlotError, "base execution"):
            pool.remove_execution_slot(pool.BASE_EXECUTION_SLOT_ID)
        acquired = pool.acquire("task-1", timeout=0)
        self.assertEqual(acquired["slot_id"], pool.BASE_EXECUTION_SLOT_ID)
        self.assertIsNone(pool.acquire("task-2", timeout=0))
        self.assertEqual(pool.snapshot()["slot_count"], 2)
        pool.release(acquired["slot_id"], "task-1")

    def test_additional_execution_slot_is_bounded_and_removable(self):
        pool = PeerSlotPool(max_execution_slots=2)
        extra = pool.add_execution_slot()
        self.assertEqual(extra, "execution-0002")
        self.assertEqual(pool.snapshot()["slot_count"], 3)
        with self.assertRaisesRegex(PeerSlotError, "capacity"):
            pool.add_execution_slot()
        self.assertEqual(pool.remove_execution_slot(extra), "removed")
        self.assertEqual(pool.snapshot()["slot_count"], 2)

    def test_active_slot_drains_and_is_removed_after_release(self):
        pool = PeerSlotPool(max_execution_slots=2)
        extra = pool.add_execution_slot()
        first = pool.acquire("task-1", timeout=0)
        second = pool.acquire("task-2", timeout=0)
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        extra_slot = first if first["slot_id"] == extra else second
        self.assertEqual(pool.remove_execution_slot(extra), "draining")
        self.assertEqual(pool.snapshot()["slot_count"], 3)
        pool.release(extra, extra_slot["task_id"])
        self.assertEqual(pool.snapshot()["slot_count"], 2)
        base = second if extra_slot is first else first
        pool.release(base["slot_id"], base["task_id"])

    def test_failed_slot_requires_explicit_recovery_before_reuse(self):
        pool = PeerSlotPool()
        slot = pool.acquire("task-1", timeout=0)
        pool.mark_failed(slot["slot_id"], "task-1")
        self.assertEqual(
            next(row for row in pool.snapshot()["slots"] if row["role"] == "execution")["state"],
            "failed",
        )
        with self.assertRaisesRegex(PeerSlotError, "failed execution slot"):
            pool.recover_execution_slot("unknown")
        pool.recover_execution_slot(slot["slot_id"])
        recovered = pool.acquire("task-2", timeout=0)
        self.assertEqual(recovered["slot_id"], slot["slot_id"])
        pool.release(recovered["slot_id"], "task-2")

    def test_acquire_waits_for_release_and_close_wakes_waiters(self):
        pool = PeerSlotPool()
        held = pool.acquire("task-1", timeout=0)
        acquired = []
        waiter = threading.Thread(target=lambda: acquired.append(pool.acquire("task-2", timeout=1)))
        waiter.start()
        pool.release(held["slot_id"], "task-1")
        waiter.join(1)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(acquired[0]["task_id"], "task-2")
        pool.release(acquired[0]["slot_id"], "task-2")

        held = pool.acquire("task-3", timeout=0)
        result = []
        waiter = threading.Thread(target=lambda: result.append(pool.acquire("task-4")))
        waiter.start()
        pool.close()
        waiter.join(1)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(result, [None])
        self.assertEqual(pool.snapshot()["slot_count"], 2)
        pool.release(held["slot_id"], "task-3")

    def test_snapshot_is_detached_from_live_slot_state(self):
        pool = PeerSlotPool()
        state = pool.snapshot()
        state["slots"][0]["state"] = "active"
        state["slots"].clear()
        self.assertEqual(pool.snapshot()["slot_count"], 2)
        self.assertTrue(all(row["state"] == "idle" for row in pool.snapshot()["slots"]))


if __name__ == "__main__":
    unittest.main()
