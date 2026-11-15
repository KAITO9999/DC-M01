from __future__ import annotations

import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, wait
from unittest.mock import patch

from src.foundations.execution.cpu_thread_budget import (
    CPUThreadBudget,
    cpu_thread_environment,
)


class CPUThreadBudgetTests(unittest.TestCase):
    def test_concurrent_callers_never_exceed_shared_thread_limit(self):
        budget = CPUThreadBudget(max_threads=2)
        lock = threading.Lock()
        active = 0
        peak = 0
        start_gate = threading.Barrier(8)

        def work(_):
            nonlocal active, peak
            start_gate.wait(timeout=2)
            with budget.slot():
                with lock:
                    active += 1
                    peak = max(peak, active)
                time.sleep(0.02)
                with lock:
                    active -= 1

        with ThreadPoolExecutor(max_workers=4) as first, ThreadPoolExecutor(max_workers=4) as second:
            futures = [first.submit(work, index) for index in range(8)]
            futures.extend(second.submit(work, index) for index in range(8, 16))
            wait(futures)
            for future in futures:
                future.result()

        self.assertEqual(peak, 2)
        self.assertEqual(budget.active_slots, 0)

    def test_default_budget_is_bounded_on_high_core_count_hosts(self):
        with patch("src.foundations.execution.cpu_thread_budget.os.cpu_count", return_value=512):
            budget = CPUThreadBudget()
        self.assertEqual(budget.max_threads, 256)

    def test_rejects_invalid_thread_limits(self):
        for value in (0, -1, True, 1.5, "2"):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                CPUThreadBudget(max_threads=value)

    def test_admission_limit_can_be_reduced_while_existing_slots_drain(self):
        budget = CPUThreadBudget(max_threads=2)
        entered = threading.Event()
        release = threading.Event()
        second_entered = threading.Event()

        def first():
            with budget.slot():
                entered.set()
                release.wait(timeout=2)

        def second():
            with budget.slot():
                second_entered.set()

        one = threading.Thread(target=first)
        one.start()
        self.assertTrue(entered.wait(timeout=1))
        budget.set_admission_limit(1)
        two = threading.Thread(target=second)
        two.start()
        time.sleep(0.02)
        self.assertFalse(second_entered.is_set())
        release.set()
        one.join(timeout=1)
        two.join(timeout=1)
        self.assertTrue(second_entered.is_set())
        self.assertEqual(budget.max_threads, 1)

    def test_native_thread_environment_caps_common_numeric_libraries(self):
        env = cpu_thread_environment(2)
        for key in ("DCM_CPU_THREADS", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "TBB_NUM_THREADS"):
            self.assertEqual(env[key], "2")
        self.assertEqual(env["OMP_DYNAMIC"], "TRUE")
        self.assertEqual(env["MKL_DYNAMIC"], "TRUE")

    def test_limit_can_be_changed_only_when_no_slot_is_active(self):
        budget = CPUThreadBudget(max_threads=2)
        with budget.slot(), self.assertRaises(RuntimeError):
            budget.set_limit(1)
        budget.set_limit(1)
        self.assertEqual(budget.max_threads, 1)


if __name__ == "__main__":
    unittest.main()
