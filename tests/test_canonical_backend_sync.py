import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.canonical_weights import CanonicalWeightStore
from src.model import TinyCharGRU
from src.vulkan_gru_backend import sync_weights_from_canonical


class CanonicalBackendSyncTests(unittest.TestCase):
    def test_vulkan_binary_is_derived_from_live_canonical_ram_and_updates_by_fingerprint(self):
        torch.manual_seed(91)
        model = TinyCharGRU(vocab_size=8, embedding_dim=4, hidden_dim=6)
        canonical = CanonicalWeightStore(model)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights, manifest = root / "weights.bin", root / "manifest.json"
            first = sync_weights_from_canonical(canonical, weights_path=weights, manifest_path=manifest)
            self.assertTrue(first["updated"])
            first_manifest = json.loads(manifest.read_text())
            self.assertEqual(first_manifest["source_fingerprint"], canonical.snapshot().fingerprint)
            initial_bytes = weights.read_bytes()
            self.assertEqual(first_manifest["weight_file_sha256"], hashlib.sha256(initial_bytes).hexdigest())
            with patch.object(canonical, "snapshot", wraps=canonical.snapshot) as snapshot:
                second = sync_weights_from_canonical(canonical, weights_path=weights, manifest_path=manifest)
                self.assertEqual(snapshot.call_count, 0)
            self.assertFalse(second["updated"])
            self.assertEqual(second["sync_path"], "version_counter_no_clone")
            self.assertEqual(weights.read_bytes(), initial_bytes)
            damaged = bytearray(initial_bytes)
            damaged[len(damaged) // 2] ^= 0x01
            weights.write_bytes(damaged)
            recovered = sync_weights_from_canonical(canonical, weights_path=weights, manifest_path=manifest)
            self.assertTrue(recovered["updated"])
            self.assertEqual(weights.read_bytes(), initial_bytes)
            with torch.no_grad():
                model.output.bias[0].add_(0.75)
            third = sync_weights_from_canonical(canonical, weights_path=weights, manifest_path=manifest)
            self.assertTrue(third["updated"])
            self.assertNotEqual(third["canonical_fingerprint"], first["canonical_fingerprint"])
            self.assertNotEqual(weights.read_bytes(), initial_bytes)
            final_manifest = json.loads(manifest.read_text())
            self.assertEqual(final_manifest["source_revision"], third["canonical_revision"])
            self.assertEqual(final_manifest["weight_file_sha256"], hashlib.sha256(weights.read_bytes()).hexdigest())

if __name__ == "__main__":
    unittest.main()
