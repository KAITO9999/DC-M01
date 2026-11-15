import unittest

from src.foundations.compute.placement_ledger import PlacementLedger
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


    def test_empty_resident_allocation_is_registered_and_remains_accessible(self):
        logical = TieredCognitiveMemory()
        logical.put("scratch", "logical")
        ledger = PlacementLedger()
        store = ResidentMemoryStore(_Executor(), logical, placement_ledger=ledger)
        buffer = store.allocate("scratch", 4)
        self.assertIs(store.get("scratch"), buffer)
        state = ledger.describe("scratch")
        self.assertEqual(state["generation"], 0)
        self.assertEqual(state["byte_size"], 0)

    def test_placement_ledger_commits_device_mirror_after_successful_upload(self):
        logical = TieredCognitiveMemory()
        logical.put("weights", "logical")
        ledger = PlacementLedger()
        store = ResidentMemoryStore(_Executor(), logical, placement_ledger=ledger)
        store.allocate("weights", 4, data=[1, 2, 3, 4], element_size_bytes=4)
        report = ledger.describe("weights")
        self.assertEqual(report["canonical_owner"], "CPU")
        self.assertEqual(report["versions"]["GPU"], report["generation"])
        self.assertEqual(report["dirty_ranges"]["GPU"], [])
        self.assertEqual(report["transfer_bytes"], 16)

    def test_failed_resident_upload_keeps_device_mirror_stale(self):
        class FailingBuffer(_Buffer):
            def upload(self, values):
                raise RuntimeError("upload failed")

        class FailingExecutor(_Executor):
            def create_resident_buffer(self, capacity):
                buffer = FailingBuffer(capacity)
                self.created.append(buffer)
                return buffer

        logical = TieredCognitiveMemory()
        logical.put("weights", "logical")
        ledger = PlacementLedger()
        store = ResidentMemoryStore(FailingExecutor(), logical, placement_ledger=ledger)
        with self.assertRaisesRegex(RuntimeError, "upload failed"):
            store.allocate("weights", 4, data=[1, 2, 3, 4], element_size_bytes=4)
        report = ledger.describe("weights")
        self.assertEqual(report["canonical_owner"], "CPU")
        self.assertIsNone(report["versions"]["GPU"])
        self.assertEqual(report["dirty_ranges"]["GPU"], [{"offset": 0, "length": 16}])
        self.assertEqual(report["failed_sync_count"], 1)


    def test_stale_resident_mirror_cannot_be_read_after_host_write_or_release(self):
        logical = TieredCognitiveMemory()
        logical.put("weights", "logical")
        ledger = PlacementLedger()
        store = ResidentMemoryStore(_Executor(), logical, placement_ledger=ledger)
        store.allocate("weights", 4, data=[1, 2, 3, 4], element_size_bytes=4)
        self.assertIsNotNone(store.get("weights"))
        ledger.mark_write("weights", "CPU", offset=0, length=4)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            store.get("weights")
        self.assertTrue(store.release("weights"))
        report = ledger.describe("weights")
        self.assertIsNone(report["versions"]["GPU"])


    def test_failed_replacement_upload_prevents_reading_the_old_stale_buffer(self):
        class SwitchableBuffer(_Buffer):
            def __init__(self, capacity):
                super().__init__(capacity)
                self.fail_upload = False

            def upload(self, values):
                if self.fail_upload:
                    raise RuntimeError("replacement upload failed")
                super().upload(values)

        class SwitchableExecutor(_Executor):
            def __init__(self):
                super().__init__()
                self.fail_next = False

            def create_resident_buffer(self, capacity):
                buffer = SwitchableBuffer(capacity)
                buffer.fail_upload = self.fail_next
                self.fail_next = False
                self.created.append(buffer)
                return buffer

        logical = TieredCognitiveMemory()
        logical.put("weights", "logical")
        ledger = PlacementLedger()
        executor = SwitchableExecutor()
        store = ResidentMemoryStore(executor, logical, placement_ledger=ledger)
        store.allocate("weights", 4, data=[1, 2, 3, 4], element_size_bytes=4)
        executor.fail_next = True
        with self.assertRaisesRegex(RuntimeError, "replacement upload failed"):
            store.allocate("weights", 4, data=[4, 3, 2, 1], element_size_bytes=4)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            store.get("weights")

    def test_initialized_resident_cannot_be_replaced_by_an_empty_buffer(self):
        logical = TieredCognitiveMemory()
        logical.put("weights", "logical")
        ledger = PlacementLedger()
        executor = _Executor()
        store = ResidentMemoryStore(executor, logical, placement_ledger=ledger)
        original = store.allocate("weights", 4, data=[1, 2, 3, 4], element_size_bytes=4)
        with self.assertRaisesRegex(ValueError, "replacement requires initialized data"):
            store.allocate("weights", 4)
        self.assertIs(store.get("weights"), original)
        self.assertFalse(original.closed)

    def test_resident_owner_must_be_downloaded_before_release(self):
        logical = TieredCognitiveMemory()
        logical.put("weights", "logical")
        ledger = PlacementLedger()
        store = ResidentMemoryStore(_Executor(), logical, placement_ledger=ledger)
        store.allocate("weights", 4, data=[1, 2, 3, 4], element_size_bytes=4)
        ledger.mark_write("weights", "GPU", offset=0, length=16)
        with self.assertRaisesRegex(RuntimeError, "canonical device owner"):
            store.release("weights")
        token = ledger.begin_sync("weights", "GPU", direction="download")
        self.assertTrue(ledger.complete_sync(token, success=True, bytes_transferred=16))
        self.assertTrue(store.release("weights"))


    def test_ledgered_upload_requires_full_buffer_initialization(self):
        logical = TieredCognitiveMemory()
        logical.put("weights", "logical")
        store = ResidentMemoryStore(_Executor(), logical, placement_ledger=PlacementLedger())
        with self.assertRaisesRegex(ValueError, "full resident buffer capacity"):
            store.allocate("weights", 4, data=[1, 2], element_size_bytes=4)

    def test_ledgered_upload_requires_explicit_element_width(self):
        logical = TieredCognitiveMemory()
        logical.put("weights", "logical")
        store = ResidentMemoryStore(_Executor(), logical, placement_ledger=PlacementLedger())
        with self.assertRaisesRegex(ValueError, "element_size_bytes"):
            store.allocate("weights", 4, data=[1, 2, 3, 4])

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
