import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.adaptive_core import (
    AdaptiveExpertRouter,
    AdaptiveMemory,
    AdaptiveReasoningController,
    KVStateCache,
    ModelSelfAccess,
)
from src.foundations.runtime.feature_freeze import FeatureFreezeController
from src.model import TinyCharGRU


class AdaptiveCoreTests(unittest.TestCase):
    def test_memory_inspection_and_direct_state_mutation_are_bounded(self):
        memory = AdaptiveMemory(capacity=3)
        memory.write("identity", {"mode": "numeric"}, importance=0.9, reward=0.8, work_units=12, timestamp=1)
        self.assertEqual(memory.inspect("identity")["value"], {"mode": "numeric"})
        memory.mutate("identity", {"mode": "numeric", "self_edit": 1}, timestamp=2)
        self.assertEqual(memory.read("identity"), {"mode": "numeric", "self_edit": 1})
        memory.write("old", "low", importance=0.1, reward=0.0, work_units=1, timestamp=1)
        memory.write("new", "high", importance=0.8, reward=0.9, work_units=8, timestamp=3)
        memory.write("latest", "x", importance=0.2, reward=0.1, work_units=2, timestamp=4)
        self.assertLessEqual(memory.size, 3)

    def test_memory_compresses_and_restores_old_records(self):
        memory = AdaptiveMemory(capacity=4)
        memory.write("past", {"answer": 42}, importance=0.8, reward=0.9, work_units=20, timestamp=1)
        packed = memory.compress("past")
        self.assertTrue(packed)
        self.assertIsNone(memory.read("past"))
        self.assertTrue(memory.restore("past"))
        self.assertEqual(memory.read("past"), {"answer": 42})

    def test_memory_persistence_round_trips_active_and_compressed_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adaptive_memory.json"
            memory = AdaptiveMemory(capacity=3)
            memory.write("active", {"ok": True}, importance=0.7, reward=0.5, timestamp=10)
            memory.write("archive", [1, 2, 3], importance=0.8, reward=0.9, timestamp=11)
            memory.compress("archive")
            memory.save(path)
            restored = AdaptiveMemory.load(path)
            self.assertEqual(restored.read("active"), {"ok": True})
            self.assertTrue(restored.restore("archive"))
            self.assertEqual(restored.read("archive"), [1, 2, 3])

    def test_load_accepts_legacy_empty_list_archive_and_preserves_active_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adaptive_memory.json"
            payload = {
                "schema_version": 1, "capacity": 4, "archive_capacity": 8,
                "records": [{
                    "key": "active", "value": {"answer": 42}, "timestamp": 1.0,
                    "work_units": 2, "importance": 0.8, "reward": 0.5,
                    "accesses": 0, "last_access": 1.0,
                }],
                "archive": [],
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            restored = AdaptiveMemory.load(path)
            self.assertEqual(restored.read("active"), {"answer": 42})
            self.assertEqual(restored.archive_size, 0)

    def test_load_migrates_legacy_list_archive_records_to_compressed_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adaptive_memory.json"
            archived = {
                "key": "archived", "value": {"answer": 73}, "timestamp": 2.0,
                "work_units": 3, "importance": 0.9, "reward": 0.7,
                "accesses": 1, "last_access": 2.0,
            }
            payload = {"schema_version": 1, "capacity": 4, "archive_capacity": 8,
                       "records": [], "archive": [archived]}
            path.write_text(json.dumps(payload), encoding="utf-8")
            restored = AdaptiveMemory.load(path)
            self.assertEqual(restored.archive_size, 1)
            self.assertTrue(restored.restore("archived"))
            self.assertEqual(restored.read("archived"), {"answer": 73})

    def test_corrupt_memory_file_is_not_silently_replaced_with_empty_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adaptive_memory.json"
            path.write_text("{invalid json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "failed to load adaptive memory"):
                AdaptiveMemory.load(path)

    def test_unsupported_memory_schema_is_rejected_instead_of_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adaptive_memory.json"
            path.write_text(json.dumps({"schema_version": 99, "records": [], "archive": {}}),
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported adaptive memory schema"):
                AdaptiveMemory.load(path)

    def test_kv_state_cache_returns_copies_and_invalidates_by_revision(self):
        cache = KVStateCache(capacity=2)
        cache.put("p", "rev1", {"hidden": [1, 2]})
        first = cache.get("p", "rev1")
        first["hidden"].append(3)
        self.assertEqual(cache.get("p", "rev1"), {"hidden": [1, 2]})
        self.assertIsNone(cache.get("p", "rev2"))

    def test_reasoning_controller_can_turn_reasoning_on_and_off(self):
        controller = AdaptiveReasoningController()
        self.assertTrue(controller.choose(uncertainty=0.9, recent_failures=1, budget_tokens=64)["reasoning_on"])
        self.assertFalse(controller.choose(uncertainty=0.1, recent_failures=0, budget_tokens=64)["reasoning_on"])
        self.assertFalse(controller.choose(uncertainty=0.9, recent_failures=2, budget_tokens=0)["reasoning_on"])

    def test_memory_retrieval_uses_importance_reward_workload_and_reuse_not_age(self):
        memory = AdaptiveMemory(capacity=4)
        memory.write("old_high_value", "keep", importance=1.0, reward=1.0, work_units=100, timestamp=1)
        memory.write("recent_low_value", "weak", importance=0.0, reward=0.0, work_units=0, timestamp=999)
        ranked = memory.retrieve(now=1_000, top_k=2)
        self.assertEqual(ranked[0]["key"], "old_high_value")

    def test_memory_ties_use_stable_insertion_order_not_timestamp(self):
        memory = AdaptiveMemory(capacity=4)
        memory.write("first", "same", importance=0.7, reward=0.5, work_units=4, timestamp=1_000_000)
        memory.write("second", "same", importance=0.7, reward=0.5, work_units=4, timestamp=1)
        ranked = memory.retrieve(top_k=2)
        self.assertEqual([row["key"] for row in ranked], ["first", "second"])

    def test_archive_capacity_ties_use_archive_order_not_timestamp(self):
        memory = AdaptiveMemory(capacity=4, archive_capacity=2)
        memory.write("first_archived", "same", importance=0.7, reward=0.5, work_units=4, timestamp=1_000_000)
        memory.write("second_archived", "same", importance=0.7, reward=0.5, work_units=4, timestamp=1)
        self.assertTrue(memory.compress("first_archived"))
        self.assertTrue(memory.compress("second_archived"))
        memory.archive_capacity = 1
        memory._trim_archive()
        self.assertNotIn("first_archived", memory._archive)
        self.assertIn("second_archived", memory._archive)

    def test_memory_value_does_not_decay_only_because_it_is_old(self):
        memory = AdaptiveMemory(capacity=4)
        memory.write("old", "high value", importance=0.9, reward=0.8, work_units=10, timestamp=1)
        before = memory.retrieve(now=2, top_k=1)[0]["retrieval_score"]
        after = memory.retrieve(now=10_000_000, top_k=1)[0]["retrieval_score"]
        self.assertEqual(before, after)

    def test_model_self_access_inspects_and_reversibly_edits_a_parameter(self):
        model = TinyCharGRU(vocab_size=8, embedding_dim=4, hidden_dim=6)
        with tempfile.TemporaryDirectory() as tmp:
            policy = FeatureFreezeController(Path(tmp) / "freeze.json")
            policy.set_frozen("model.weight_mutation", False, reason="isolated direct edit test")
            access = ModelSelfAccess(model, freeze_policy=policy)
            body = access.inspect_body()
            self.assertGreater(body["parameter_count"], 0)
            name = next(iter(dict(model.named_parameters())))
            before = dict(model.named_parameters())[name].detach().clone()
            result = access.nudge_parameter(name, delta=1.0, max_abs_delta=0.0001)
            self.assertTrue(result["clamped"])
            self.assertFalse(torch.equal(before, dict(model.named_parameters())[name].detach()))
            self.assertTrue(access.undo_parameter_edit(name))
            self.assertTrue(torch.equal(before, dict(model.named_parameters())[name].detach()))

    def test_expert_router_learns_from_reward_without_unbounded_scores(self):
        router = AdaptiveExpertRouter(["fast", "deliberate", "memory"])
        before = router.choose("numeric")
        router.observe(before, reward=1.0)
        after = router.choose("numeric")
        self.assertIn(after, {"fast", "deliberate", "memory"})
        for _ in range(100):
            router.observe("fast", reward=1.0)
        self.assertLessEqual(abs(router.score("numeric", "fast")), 5.0)


if __name__ == "__main__":
    unittest.main()
