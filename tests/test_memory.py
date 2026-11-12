import tempfile
import unittest

from src.memory_store import MemoryStore


class MemoryStoreTests(unittest.TestCase):
    def test_snapshot_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(tmp)
            store.save_snapshot("state", {"step": 3, "values": [1, 2, 3]})
            self.assertEqual(store.load_snapshot("state"), {"step": 3, "values": [1, 2, 3]})

    def test_snapshot_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(tmp)
            with self.assertRaises(ValueError):
                store.save_snapshot("../escape", {"x": 1})


if __name__ == "__main__":
    unittest.main()
