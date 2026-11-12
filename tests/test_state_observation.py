import unittest

from src.canonical_weights import CanonicalWeightStore
from src.model import TinyCharGRU
from src.state_observation import (
    SnapshotAcquisitionRoute,
    SnapshotPolicy,
    StateResponseService,
)


class StateObservationTests(unittest.TestCase):
    def test_snapshot_count_accepts_range_and_rejects_outside_values(self):
        policy = SnapshotPolicy(default_count=24)
        self.assertEqual(policy.count, 24)
        self.assertEqual(policy.set_count(12), 12)
        self.assertEqual(policy.set_count(120), 120)
        for invalid in (11, 121, True, 12.5):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                policy.set_count(invalid)

    def test_capture_route_collects_exact_requested_number_without_media_integration(self):
        route = SnapshotAcquisitionRoute()
        captured = route.capture(lambda index, total: {"i": index, "n": total}, count=12)
        self.assertEqual(len(captured["snapshots"]), 12)
        self.assertEqual(captured["snapshots"][0], {"i": 0, "n": 12})
        self.assertEqual(captured["status"], "captured")
        self.assertFalse(captured["video_detector_connected"])
        self.assertFalse(captured["gif_detector_connected"])

    def test_snapshot_route_enforces_per_item_and_total_byte_budgets(self):
        route = SnapshotAcquisitionRoute()
        with self.assertRaisesRegex(ValueError, "per-snapshot"):
            route.capture(lambda index, total: b"x" * 32, count=12, max_snapshot_bytes=16, max_total_bytes=1024)
        with self.assertRaisesRegex(ValueError, "aggregate"):
            route.capture(lambda index, total: b"x" * 8, count=12, max_snapshot_bytes=16, max_total_bytes=80)
        result = route.capture(lambda index, total: b"x" * 4, count=12, max_snapshot_bytes=16, max_total_bytes=64)
        self.assertEqual(result["estimated_bytes"], 48)
        with self.assertRaises(ValueError):
            route.capture(lambda index, total: b"x", count=12, max_total_bytes=0)

    def test_state_response_describes_canonical_state_and_keeps_snapshot_path_disconnected(self):
        store = CanonicalWeightStore(TinyCharGRU(vocab_size=8, embedding_dim=4, hidden_dim=6))
        service = StateResponseService(store, snapshot_policy=SnapshotPolicy(default_count=48))
        response = service.respond()
        self.assertEqual(response["model"]["model_id"], "tiny-char-gru")
        self.assertEqual(response["model"]["revision"], store.snapshot().revision)
        self.assertEqual(response["snapshot_acquisition"]["count"], 48)
        self.assertFalse(response["snapshot_acquisition"]["connected_to_video"])
        self.assertFalse(response["snapshot_acquisition"]["connected_to_gif"])


if __name__ == "__main__":
    unittest.main()
