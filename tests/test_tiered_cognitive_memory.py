import unittest

from src.foundations.memory.tiered_store import MemoryTier, TieredCognitiveMemory


class TieredCognitiveMemoryTests(unittest.TestCase):
    def test_tiers_are_logical_and_backend_residency_is_separate(self):
        memory = TieredCognitiveMemory()
        memory.put("thought", {"step": 1}, tier=MemoryTier.WARM, verified=True)
        memory.attach_backend_handle("thought", "GPU", "opaque-handle")
        report = memory.describe()
        self.assertEqual(report["counts"]["WARM"], 1)
        self.assertEqual(report["entries"][0]["backend_residency"], ["GPU"])
        self.assertEqual(memory.payload_state("thought"), {"available": True, "resident": True})
        self.assertTrue(report["hardware_placement_managed_separately"])

    def test_promote_and_lru_capacity_eviction(self):
        memory = TieredCognitiveMemory(hot_capacity=1, warm_capacity=2)
        memory.put("old", 1)
        memory.put("new", 2)
        self.assertEqual(memory.describe()["counts"]["HOT"], 1)
        self.assertEqual(memory.describe()["counts"]["WARM"], 1)
        self.assertEqual(memory.get("old", promote=True), 1)
        self.assertEqual(memory.describe()["counts"]["HOT"], 1)

    def test_missing_key_and_invalid_capacity(self):
        with self.assertRaises(ValueError):
            TieredCognitiveMemory(hot_capacity=0)
        self.assertIsNone(TieredCognitiveMemory().get("missing"))


if __name__ == "__main__":
    unittest.main()
