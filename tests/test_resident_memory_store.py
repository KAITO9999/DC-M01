import unittest

from src.foundations.compute.resident_memory import ResidentMemoryStore
from src.foundations.memory.tiered_store import TieredCognitiveMemory


class _Buffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.values = None
        self.closed = False

    def upload(self, values):
        self.values = list(values)

    def close(self):
        self.closed = True


class _Executor:
    def __init__(self):
        self.created = []

    def create_resident_buffer(self, capacity):
        buffer = _Buffer(capacity)
        self.created.append(buffer)
        return buffer


class ResidentMemoryStoreTests(unittest.TestCase):
    def test_logical_identity_and_device_handle_are_separate_and_releasable(self):
        logical = TieredCognitiveMemory()
        logical.put("weights", {"meaning": "immutable test data"}, verified=True)
        executor = _Executor()
        store = ResidentMemoryStore(executor, logical)
        buffer = store.allocate("weights", 4, data=[1, 2, 3, 4])
        self.assertIs(store.get("weights"), buffer)
        self.assertEqual(buffer.values, [1, 2, 3, 4])
        self.assertEqual(logical.get("weights"), {"meaning": "immutable test data"})
        self.assertEqual(logical.describe()["entries"][0]["backend_residency"], ["GPU_VULKAN"])
        self.assertFalse(store.describe()["handles_persisted"])
        self.assertTrue(store.release("weights"))
        self.assertTrue(buffer.closed)
        self.assertEqual(logical.describe()["entries"][0]["backend_residency"], [])
        self.assertFalse(store.release("weights"))

    def test_same_backend_handle_cannot_be_claimed_by_a_second_store(self):
        logical = TieredCognitiveMemory()
        logical.put("shared", "logical")
        first = ResidentMemoryStore(_Executor(), logical, backend="GPU_VULKAN")
        first.allocate("shared", 4)
        second = ResidentMemoryStore(_Executor(), logical, backend="GPU_VULKAN")
        with self.assertRaisesRegex(RuntimeError, "already owned"):
            second.allocate("shared", 4)

    def test_close_releases_device_buffer_even_if_logical_record_was_deleted_first(self):
        logical = TieredCognitiveMemory()
        logical.put("gone", "logical")
        executor = _Executor()
        store = ResidentMemoryStore(executor, logical)
        buffer = store.allocate("gone", 4)
        logical.delete("gone")
        store.close()
        self.assertTrue(buffer.closed)
        self.assertEqual(store.describe()["resident_record_count"], 0)

    def test_missing_logical_record_is_not_allocated(self):
        store = ResidentMemoryStore(_Executor(), TieredCognitiveMemory())
        with self.assertRaises(KeyError):
            store.allocate("missing", 4)

    def test_failed_upload_releases_new_allocation_and_preserves_old_one(self):
        class FailingBuffer(_Buffer):
            def upload(self, values):
                raise RuntimeError("upload failed")

        class FailingExecutor(_Executor):
            def create_resident_buffer(self, capacity):
                buffer = FailingBuffer(capacity)
                self.created.append(buffer)
                return buffer

        logical = TieredCognitiveMemory()
        logical.put("x", "logical")
        executor = _Executor()
        store = ResidentMemoryStore(executor, logical)
        first = store.allocate("x", 4)
        failing = FailingExecutor()
        store.executor = failing
        with self.assertRaisesRegex(RuntimeError, "upload failed"):
            store.allocate("x", 4, data=[1])
        self.assertTrue(failing.created[0].closed)
        self.assertIs(store.get("x"), first)


if __name__ == "__main__":
    unittest.main()
