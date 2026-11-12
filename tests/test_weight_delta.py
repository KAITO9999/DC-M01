import tempfile
import unittest
from pathlib import Path

import torch

from src.foundations.runtime.feature_freeze import FeatureFreezeController
from src.model import TinyCharGRU
from src.weight_delta import WeightDeltaStore


class WeightDeltaStoreTests(unittest.TestCase):
    def setUp(self):
        self.policy_dir = tempfile.TemporaryDirectory()
        self.policy = FeatureFreezeController(Path(self.policy_dir.name) / "freeze.json")
        self.policy.set_frozen("model.weight_mutation", False, reason="isolated weight delta unit test")

    def tearDown(self):
        self.policy_dir.cleanup()

    def _store(self, directory):
        return WeightDeltaStore(Path(directory), freeze_policy=self.policy)
    def _model(self):
        torch.manual_seed(23)
        return TinyCharGRU(vocab_size=8, embedding_dim=4, hidden_dim=6)

    def test_sparse_delta_round_trips_to_exact_target_weights(self):
        model = self._model()
        before = {key: value.detach().clone() for key, value in model.state_dict().items()}
        with torch.no_grad():
            next(model.parameters()).view(-1)[3].add_(0.125)
            list(model.parameters())[-1].view(-1)[0].sub_(0.25)
        expected = {key: value.detach().clone() for key, value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            record = store.save_delta("trial-1", before, expected)
            self.assertGreater(record["changed_value_count"], 0)
            restored = self._model()
            restored.load_state_dict(before)
            applied = store.apply_delta("trial-1", restored)
            self.assertEqual(applied["status"], "applied")
            for key, value in restored.state_dict().items():
                self.assertTrue(torch.equal(value.cpu(), expected[key].cpu()), key)

    def test_delta_apply_is_frozen_by_default_before_model_mutation(self):
        source = self._model()
        before = {key: value.detach().clone() for key, value in source.state_dict().items()}
        with torch.no_grad():
            next(source.parameters()).view(-1)[0].add_(0.125)
        target = {key: value.detach().clone() for key, value in source.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            store = WeightDeltaStore(Path(tmp))
            store.save_delta("blocked", before, target)
            model = self._model()
            model.load_state_dict(before)
            original = {key: value.detach().clone() for key, value in model.state_dict().items()}
            with self.assertRaises(PermissionError):
                store.apply_delta("blocked", model)
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, original[key]), key)

    def test_delta_rejects_wrong_base_without_mutating_model(self):
        source = self._model()
        before = {key: value.detach().clone() for key, value in source.state_dict().items()}
        with torch.no_grad():
            next(source.parameters()).view(-1)[0].add_(0.5)
        target = {key: value.detach().clone() for key, value in source.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            store.save_delta("trial-2", before, target)
            wrong_base_model = self._model()
            wrong_before = {key: value.detach().clone() for key, value in wrong_base_model.state_dict().items()}
            with torch.no_grad():
                next(wrong_base_model.parameters()).view(-1)[1].add_(0.25)
            wrong_before = {key: value.detach().clone() for key, value in wrong_base_model.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "base fingerprint"):
                store.apply_delta("trial-2", wrong_base_model)
            for key, value in wrong_base_model.state_dict().items():
                self.assertTrue(torch.equal(value.cpu(), wrong_before[key].cpu()), key)

    def test_delta_detects_corrupted_patch_before_mutating_model(self):
        model = self._model()
        before = {key: value.detach().clone() for key, value in model.state_dict().items()}
        with torch.no_grad():
            next(model.parameters()).view(-1)[0].add_(0.1)
        target = {key: value.detach().clone() for key, value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            store.save_delta("trial-3", before, target)
            patch_path = Path(tmp) / "trial-3.pt"
            patch = torch.load(patch_path, map_location="cpu", weights_only=False)
            patch["patches"][next(iter(patch["patches"]))]["values"][0] += 1
            torch.save(patch, patch_path)
            model.load_state_dict(before)
            with self.assertRaisesRegex(ValueError, "patch fingerprint"):
                store.apply_delta("trial-3", model)
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value.cpu(), before[key].cpu()), key)


if __name__ == "__main__":
    unittest.main()
