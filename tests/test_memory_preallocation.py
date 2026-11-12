import unittest

from src.foundations.memory.preallocation import (
    GIB,
    MIB,
    MemoryObservation,
    PreallocationArena,
    observe_linux_memory,
    preallocation_candidate,
    storage_preallocation_default,
)


class MemoryPreallocationTests(unittest.TestCase):
    def test_memfree_and_reclaimable_are_separated(self):
        observation = observe_linux_memory(
            "MemTotal: 1000 kB\nMemFree: 100 kB\nMemAvailable: 600 kB\n"
            "Cached: 450 kB\nShmem: 50 kB\nSReclaimable: 100 kB\nSwapTotal: 500 kB\nSwapFree: 200 kB\n"
        )
        self.assertEqual(observation.free_bytes, 100 * 1024)
        self.assertEqual(observation.reclaimable_bytes, 500 * 1024)
        self.assertEqual(observation.cached_bytes, 450 * 1024)
        self.assertEqual(observation.shmem_bytes, 50 * 1024)
        self.assertEqual(observation.swap_free_bytes, 200 * 1024)

    def test_candidate_rounds_down_with_reserve_and_cap(self):
        observation = MemoryObservation(8 * GIB, 30 * GIB, 16 * GIB, "test", "ok")
        candidate = preallocation_candidate(observation, safety_reserve_bytes=1 * GIB,
                                           max_bytes=3 * GIB)
        self.assertEqual(candidate["candidate_bytes"], 3 * GIB)
        rounded = preallocation_candidate(observation, unit_bytes=512 * MIB,
                                          safety_reserve_bytes=1 * GIB, max_bytes=4 * GIB)
        self.assertEqual(rounded["candidate_bytes"], 3 * GIB)
        limited = preallocation_candidate(
            MemoryObservation(700 * MIB, 30 * GIB, 16 * GIB, "test", "ok"),
            safety_reserve_bytes=1 * GIB, max_bytes=4 * GIB,
        )
        self.assertEqual(limited["status"], "below_minimum")
        self.assertEqual(limited["candidate_bytes"], 0)

    def test_unknown_memory_does_not_guess(self):
        observation = MemoryObservation(None, None, None, "test", "unavailable")
        self.assertEqual(preallocation_candidate(observation)["status"], "unavailable")

    def test_reclaimable_budget_is_not_mistaken_for_free_ram(self):
        observation = MemoryObservation(700 * MIB, 8 * GIB, 12 * GIB, "test", "ok")
        candidate = preallocation_candidate(observation, safety_reserve_bytes=1 * GIB)
        self.assertEqual(candidate["sizing_limits"]["free_fraction_limit_bytes"], 350 * MIB)
        self.assertEqual(candidate["candidate_bytes"], 0)
        self.assertEqual(candidate["status"], "below_minimum")

    def test_arena_is_explicit_and_releasable(self):
        arena = PreallocationArena(2 * MIB)
        self.assertEqual(len(arena.buffer), 2 * MIB)
        arena.release()
        self.assertEqual(arena.size_bytes, 0)

    def test_storage_default_is_256_mib(self):
        self.assertEqual(storage_preallocation_default(), 256 * MIB)


if __name__ == "__main__":
    unittest.main()
