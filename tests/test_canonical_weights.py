import tempfile
import unittest
from pathlib import Path

import torch

from src.canonical_weights import CanonicalWeightStore
from src.foundations.runtime.feature_freeze import FeatureFreezeController
from src.model import TinyCharGRU
from src.weight_delta import WeightDeltaStore


class CanonicalWeightStoreTests(unittest.TestCase):
    def model(self):
        torch.manual_seed(31)
        return TinyCharGRU(vocab_size=8, embedding_dim=4, hidden_dim=6)

    def test_force_refresh_detects_out_of_band_data_mutations(self):
        torch.manual_seed(23)
        model = TinyCharGRU(vocab_size=8, embedding_dim=4, hidden_dim=6)
        canonical = CanonicalWeightStore(model)
        before = canonical.refresh()
        with torch.no_grad():
            model.output.bias.data.add_(0.5)
        normal = canonical.refresh()
        self.assertFalse(normal["changed"])
        forced = canonical.refresh(force=True)
        self.assertTrue(forced["changed"])
        self.assertNotEqual(forced["fingerprint"], before["fingerprint"])

    def test_snapshot_is_read_only_copy_and_revision_tracks_external_mutations(self):
        model = self.model()
        store = CanonicalWeightStore(model, model_id="tiny-char-gru")
        first = store.snapshot()
        first.state_dict["embedding.weight"].zero_()
        self.assertFalse(torch.equal(first.state_dict["embedding.weight"], model.embedding.weight))
        with torch.no_grad():
            model.embedding.weight[0, 0].add_(0.5)
        second = store.snapshot()
        self.assertGreater(second.revision, first.revision)
        self.assertNotEqual(second.fingerprint, first.fingerprint)
        self.assertEqual(second.device, "cpu")

    def test_delta_updates_canonical_model_and_notifies_invalidation_listener(self):
        model = self.model()
        store = CanonicalWeightStore(model)
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            model.output.bias[0].add_(0.125)
        after = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            policy = FeatureFreezeController(Path(tmp) / "freeze.json")
            policy.set_frozen("model.weight_mutation", False, reason="isolated canonical delta test")
            delta_store = WeightDeltaStore(Path(tmp), freeze_policy=policy)
            delta_store.save_delta("patch", before, after)
            model.load_state_dict(before)
            observed = []
            store.add_invalidation_listener(lambda revision: observed.append(revision))
            result = store.apply_delta("patch", delta_store)
        self.assertEqual(result["status"], "applied")
        self.assertEqual(store.snapshot().fingerprint, delta_store.fingerprint(after))
        self.assertTrue(observed)
        self.assertGreater(store.snapshot().revision, 0)

    def test_canonical_store_rejects_non_cpu_model(self):
        model = self.model()
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable; non-CPU invariant checked only when CUDA exists")
        model.cuda()
        with self.assertRaisesRegex(ValueError, "CPU RAM"):
            CanonicalWeightStore(model)


if __name__ == "__main__":
    unittest.main()
