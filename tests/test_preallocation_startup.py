import tempfile
import unittest
from unittest.mock import patch

from src.ai.external.dcm_memory_runtime import DCM01MemoryRuntime
from src.foundations.memory.preallocation import (
    GIB,
    MIB,
    MemoryObservation,
    StartupPreallocation,
)


class _Arena:
    def __init__(self, size):
        self.size_bytes = size
        self.released = False

    def release(self):
        self.released = True
        self.size_bytes = 0


class StartupPreallocationTests(unittest.TestCase):
    def test_disabled_startup_does_not_observe_or_allocate(self):
        def forbidden_observer():
            raise AssertionError("disabled preallocation must not inspect memory")

        policy = StartupPreallocation(enabled=False, observer=forbidden_observer)
        self.assertEqual(policy.report["status"], "disabled")
        self.assertIsNone(policy.arena)

    def test_external_model_process_only_plans_and_does_not_consume_parent_ram(self):
        observation = MemoryObservation(8 * GIB, 16 * GIB, 16 * GIB, "test", "ok")
        allocations = []
        policy = StartupPreallocation(
            enabled=True,
            scope="external_model_process",
            observation=observation,
            unit_bytes=512 * MIB,
            safety_reserve_bytes=1 * GIB,
            max_bytes=2 * GIB,
            allocator=lambda size: allocations.append(size),
        )
        self.assertEqual(policy.report["status"], "planned_only")
        self.assertEqual(policy.report["candidate_bytes"], 1536 * MIB)
        self.assertEqual(policy.report["allocated_bytes"], 0)
        self.assertEqual(allocations, [])

    def test_observation_failure_fails_open(self):
        policy = StartupPreallocation(
            enabled=True,
            observer=lambda: (_ for _ in ()).throw(OSError("meminfo unavailable")),
        )
        self.assertEqual(policy.report["status"], "observation_failed")
        self.assertIsNone(policy.arena)

    def test_enabled_startup_rounds_and_allocates_with_explicit_report(self):
        observation = MemoryObservation(8 * GIB, 16 * GIB, 16 * GIB, "test", "ok")
        allocated = []

        def allocator(size):
            arena = _Arena(size)
            allocated.append(arena)
            return arena

        policy = StartupPreallocation(
            enabled=True, observer=lambda: observation, allocator=allocator,
            unit_bytes=512 * MIB, safety_reserve_bytes=1 * GIB, max_bytes=2 * GIB,
        )
        self.assertEqual(policy.report["status"], "allocated")
        self.assertEqual(policy.report["candidate_bytes"], 1536 * MIB)
        self.assertEqual(allocated[0].size_bytes, 1536 * MIB)
        policy.close()
        self.assertTrue(allocated[0].released)

    def test_runtime_passes_profile_policy_and_exposes_preallocation_report(self):
        profile = {
            "schema_version": 1,
            "model": {"id": "prealloc-test", "architecture": "qwen35", "sha256": "c" * 64,
                      "metadata_policy": {"immutable": True, "history_eligible": False,
                                          "moe_routing_eligible": False,
                                          "adaptive_transform_eligible": False,
                                          "weight_mutation_eligible": False}},
            "control": {"system_prompt": "test", "reasoning": "off"},
            "generation": {"max_tokens": 16, "temperature": 0.0, "top_p": 1.0,
                           "top_k": 1, "presence_penalty": 0.0, "seed": 1},
            "memory": {"max_history": 8, "max_context_bytes": 12000,
                       "preallocation": {"enabled": True, "unit_bytes": MIB,
                                         "minimum_bytes": MIB, "free_fraction": 1.0,
                                         "reclaimable_fraction": 1.0,
                                         "safety_reserve_bytes": 0, "max_bytes": MIB},
                       "storage_cache_bytes": 256 * MIB},
        }
        with tempfile.TemporaryDirectory() as root, patch(
            "src.ai.external.dcm_memory_runtime.StartupPreallocation"
        ) as startup:
            startup.return_value.report = {"status": "allocated", "candidate_bytes": MIB}
            runtime = DCM01MemoryRuntime(
                chat=lambda _messages, **_kwargs: {"text": "ok", "finish_reason": "stop"},
                memory_root=root, profile=profile,
            )
            startup.assert_called_once_with(
                enabled=True, scope="external_model_process", unit_bytes=MIB,
                safety_reserve_bytes=0, max_bytes=MIB, minimum_bytes=MIB,
                free_fraction=1.0, reclaimable_fraction=1.0,
            )
            self.assertEqual(runtime.inspect()["preallocation"]["status"], "allocated")
            self.assertEqual(runtime.inspect()["storage_cache_bytes"], 256 * MIB)
            runtime.close()

    def test_preallocation_sizes_reject_boolean_and_non_integer_values(self):
        observation = MemoryObservation(1 * GIB, 1 * GIB, 3 * GIB, "test", "ok")
        with self.assertRaises(TypeError):
            StartupPreallocation(enabled=True, observation=observation, unit_bytes=True)
        with self.assertRaises(TypeError):
            StartupPreallocation(enabled=True, observation=observation, max_bytes=1.5)

    def test_memory_pressure_and_allocation_failure_fall_back_without_crashing(self):
        low = MemoryObservation(100 * MIB, 100 * MIB, 200 * MIB, "test", "ok")
        no_candidate = StartupPreallocation(enabled=True, observer=lambda: low)
        self.assertEqual(no_candidate.report["status"], "below_minimum")
        self.assertIsNone(no_candidate.arena)

        high = MemoryObservation(2 * GIB, 2 * GIB, 4 * GIB, "test", "ok")
        failed = StartupPreallocation(
            enabled=True, observer=lambda: high,
            allocator=lambda _size: (_ for _ in ()).throw(MemoryError("oom")),
            unit_bytes=MIB, safety_reserve_bytes=0, max_bytes=MIB, minimum_bytes=MIB,
            free_fraction=1.0, reclaimable_fraction=1.0,
        )
        self.assertEqual(failed.report["status"], "allocation_failed")
        self.assertIsNone(failed.arena)


if __name__ == "__main__":
    unittest.main()
