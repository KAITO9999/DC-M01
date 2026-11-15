from __future__ import annotations

import unittest

from src.foundations.compute.placement_ledger import PlacementLedger


class PlacementLedgerTests(unittest.TestCase):
    def test_upload_commits_mirror_version_only_after_success(self):
        ledger = PlacementLedger()
        ledger.register("hidden", canonical_owner="CPU")
        self.assertEqual(ledger.mark_write("hidden", "CPU", offset=0, length=64), 1)
        token = ledger.begin_sync("hidden", "GPU", direction="upload")
        before = ledger.describe("hidden")
        self.assertIsNone(before["versions"]["GPU"])
        self.assertTrue(ledger.complete_sync(token, success=True, bytes_transferred=64))
        after = ledger.describe("hidden")
        self.assertEqual(after["versions"]["GPU"], 1)
        self.assertEqual(after["dirty_ranges"]["GPU"], [])
        self.assertEqual(after["transfer_bytes"], 64)

    def test_overlapping_dirty_ranges_are_coalesced(self):
        ledger = PlacementLedger()
        ledger.register("weights")
        ledger.mark_write("weights", "CPU", offset=0, length=16)
        ledger.mark_write("weights", "CPU", offset=12, length=16)
        ranges = ledger.describe("weights")["dirty_ranges"]["GPU"]
        self.assertEqual(ranges, [{"offset": 0, "length": 28}])

    def test_failed_sync_does_not_advance_mirror_version(self):
        ledger = PlacementLedger()
        ledger.register("state")
        ledger.mark_write("state", "CPU", offset=8, length=8)
        token = ledger.begin_sync("state", "GPU", direction="upload")
        self.assertFalse(ledger.complete_sync(token, success=False))
        report = ledger.describe("state")
        self.assertIsNone(report["versions"]["GPU"])
        self.assertEqual(report["dirty_ranges"]["GPU"], [{"offset": 8, "length": 8}])

    def test_stale_sync_completion_cannot_overwrite_newer_generation(self):
        ledger = PlacementLedger()
        ledger.register("state")
        ledger.mark_write("state", "CPU", offset=0, length=16)
        token = ledger.begin_sync("state", "GPU", direction="upload")
        ledger.mark_write("state", "CPU", offset=32, length=8)
        self.assertFalse(ledger.complete_sync(token, success=True, bytes_transferred=16))
        report = ledger.describe("state")
        self.assertEqual(report["generation"], 2)
        self.assertIsNone(report["versions"]["GPU"])
        self.assertEqual(report["stale_sync_count"], 1)

    def test_device_write_requires_download_before_cpu_becomes_canonical(self):
        ledger = PlacementLedger()
        ledger.register("state")
        ledger.mark_write("state", "GPU", offset=4, length=12)
        with self.assertRaises(RuntimeError):
            ledger.begin_sync("state", "GPU", direction="upload")
        token = ledger.begin_sync("state", "GPU", direction="download")
        self.assertTrue(ledger.complete_sync(token, success=True, bytes_transferred=12))
        report = ledger.describe("state")
        self.assertEqual(report["canonical_owner"], "CPU")
        self.assertEqual(report["versions"]["CPU"], report["generation"])


    def test_dropping_a_noncanonical_mirror_invalidates_it_and_marks_full_range_dirty(self):
        ledger = PlacementLedger()
        ledger.register("weights")
        ledger.mark_write("weights", "CPU", offset=0, length=64)
        token = ledger.begin_sync("weights", "GPU", direction="upload")
        self.assertTrue(ledger.complete_sync(token, success=True, bytes_transferred=64))
        ledger.drop_mirror("weights", "GPU")
        report = ledger.describe("weights")
        self.assertIsNone(report["versions"]["GPU"])
        self.assertEqual(report["dirty_ranges"]["GPU"], [{"offset": 0, "length": 64}])

    def test_canonical_device_owner_cannot_be_dropped_before_download(self):
        ledger = PlacementLedger()
        ledger.register("state")
        ledger.mark_write("state", "GPU", offset=0, length=16)
        with self.assertRaises(RuntimeError):
            ledger.drop_mirror("state", "GPU")

    def test_sync_tokens_are_single_use_and_bound_to_the_original_payload(self):
        ledger = PlacementLedger()
        ledger.register("state")
        token = ledger.begin_sync("state", "GPU", direction="upload")
        altered = {**token, "generation": 100}
        with self.assertRaises(ValueError):
            ledger.complete_sync(altered, success=True)
        self.assertTrue(ledger.complete_sync(token, success=True))
        with self.assertRaises(ValueError):
            ledger.complete_sync(token, success=True)


if __name__ == "__main__":
    unittest.main()
