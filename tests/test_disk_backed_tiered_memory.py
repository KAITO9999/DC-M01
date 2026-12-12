import json
import tempfile
import unittest
from pathlib import Path

from src.foundations.memory.disk_backed_tiered_store import (
    DiskBackedTieredCognitiveMemory,
)
from src.foundations.memory.tiered_store import MemoryTier


class DiskBackedTieredMemoryTests(unittest.TestCase):
    def test_cold_payload_is_offloaded_and_lazily_reloaded_across_instances(self):
        with tempfile.TemporaryDirectory() as root:
            memory = DiskBackedTieredCognitiveMemory(root, hot_capacity=2, warm_capacity=2)
            value = {"facts": ["alpha", "beta"], "score": 4}
            entry = memory.put("persistent-record", value, tier=MemoryTier.COLD, verified=True)
            self.assertIsNone(entry.value)
            self.assertTrue(Path(root, entry.cold_ref).is_file())
            self.assertEqual(memory.get("persistent-record"), value)
            self.assertIsNone(memory._entries["persistent-record"].value)

            restored = DiskBackedTieredCognitiveMemory(root, hot_capacity=2, warm_capacity=2)
            self.assertEqual(restored.get("persistent-record"), value)
            self.assertEqual(restored.describe()["counts"]["COLD"], 1)
            self.assertIsNone(restored._entries["persistent-record"].value)
            self.assertEqual(restored.get("persistent-record", promote=True), value)
            self.assertEqual(restored.describe()["counts"]["HOT"], 1)
            self.assertIsNotNone(restored._entries["persistent-record"].value)
            self.assertFalse(Path(root, entry.cold_ref).exists())

    def test_capacity_demotion_cascades_ram_to_cold_and_persists(self):
        with tempfile.TemporaryDirectory() as root:
            memory = DiskBackedTieredCognitiveMemory(root, hot_capacity=1, warm_capacity=1)
            memory.put("a", {"v": "a"})
            memory.put("b", {"v": "b"})
            memory.put("c", {"v": "c"})
            self.assertEqual(memory.describe()["counts"], {"HOT": 1, "WARM": 1, "COLD": 1})
            self.assertIsNone(memory._entries["a"].value)
            self.assertEqual(memory.get("a"), {"v": "a"})
            restored = DiskBackedTieredCognitiveMemory(root, hot_capacity=1, warm_capacity=1)
            self.assertEqual(restored.get("a"), {"v": "a"})

    def test_cold_payload_rejects_non_json_without_mutating_index(self):
        with tempfile.TemporaryDirectory() as root:
            memory = DiskBackedTieredCognitiveMemory(root)
            with self.assertRaisesRegex(ValueError, "JSON-safe"):
                memory.put("bad", {"opaque": object()}, tier=MemoryTier.COLD)
            self.assertIsNone(memory.get("bad"))
            self.assertEqual(memory.describe()["counts"]["COLD"], 0)

    def test_cold_search_skips_stale_checkpoint_payloads(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = DiskBackedTieredCognitiveMemory(directory)
            memory.put("activation", {"text": "old checkpoint"}, tier=MemoryTier.COLD)
            memory.mark_payload_stale("activation")
            results = memory.search_cold(
                "old checkpoint",
                scorer=lambda text, query: 1.0 if query in text else 0.0,
            )
            self.assertEqual(results, [])

    def test_stale_cold_checkpoint_marker_survives_restart_and_requires_explicit_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = DiskBackedTieredCognitiveMemory(directory)
            memory.put("activation", [1.0, 2.0], tier=MemoryTier.COLD)
            memory.mark_payload_stale("activation")

            restored = DiskBackedTieredCognitiveMemory(directory)
            self.assertFalse(restored._entries["activation"].payload_available)
            with self.assertRaisesRegex(RuntimeError, "payload_not_current"):
                restored.get("activation")
            restored.move("activation", MemoryTier.HOT)
            self.assertEqual(restored.get("activation"), [1.0, 2.0])

    def test_cold_reference_cannot_escape_storage_root(self):
        with tempfile.TemporaryDirectory() as root:
            memory = DiskBackedTieredCognitiveMemory(root)
            memory.put("safe", {"v": 1}, tier=MemoryTier.COLD)
            memory._entries["safe"].cold_ref = "../../outside.json"
            with self.assertRaisesRegex(RuntimeError, "escapes"):
                memory.get("safe")
            with self.assertRaisesRegex(RuntimeError, "escapes"):
                memory.delete("safe")
            self.assertIn("safe", memory._entries)  # failed validation must not mutate the index

    def test_delete_and_cold_to_warm_remove_persisted_payload(self):
        with tempfile.TemporaryDirectory() as root:
            memory = DiskBackedTieredCognitiveMemory(root)
            entry = memory.put("remove", [1, 2, 3], tier=MemoryTier.COLD)
            path = Path(root, entry.cold_ref)
            self.assertTrue(path.exists())
            memory.move("remove", MemoryTier.WARM)
            self.assertFalse(path.exists())
            self.assertEqual(memory.get("remove"), [1, 2, 3])
            memory.move("remove", MemoryTier.COLD)
            path = Path(root, memory._entries["remove"].cold_ref)
            self.assertTrue(path.exists())
            memory.delete("remove")
            self.assertFalse(path.exists())
            manifest = json.loads(Path(root, "manifest.json").read_text())
            self.assertEqual(manifest["entries"], [])


if __name__ == "__main__":
    unittest.main()
