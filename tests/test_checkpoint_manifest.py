from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.ai.native.checkpoint_manifest import (
    COMPONENTS,
    RESTORE_ORDER,
    NativeCheckpointManifest,
)


class NativeCheckpointManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paths = {}
        for name in COMPONENTS:
            path = self.root / f"{name}.bin"
            path.write_bytes(name.encode())
            self.paths[name] = path

    def test_full_manifest_hashes_all_state_domains_and_defines_restore_order(self):
        manifest = NativeCheckpointManifest.build(
            components=self.paths, code_revision="abc123", architecture_signature="gru-hidden-64",
        )
        self.assertTrue(manifest["full_state_complete"])
        self.assertEqual(manifest["restore_order"], list(RESTORE_ORDER))
        verified = NativeCheckpointManifest.verify(manifest, require_full_state=True)
        self.assertEqual(verified["status"], "verified_full")
        self.assertEqual(len(verified["verified_components"]), len(COMPONENTS))

    def test_partial_manifest_is_explicit_and_cannot_pass_full_restore_gate(self):
        paths = dict(self.paths)
        paths["optimizer"] = None
        paths["workbench"] = None
        paths["task_tree"] = None
        paths["dataset"] = None
        paths["tool_traces"] = None
        manifest = NativeCheckpointManifest.build(
            components=paths, code_revision="abc123", architecture_signature="gru-hidden-64",
        )
        self.assertFalse(manifest["full_state_complete"])
        self.assertTrue(manifest["required_components_present"])
        self.assertEqual(NativeCheckpointManifest.verify(manifest)["status"], "verified_partial")
        with self.assertRaisesRegex(ValueError, "full checkpoint state is incomplete"):
            NativeCheckpointManifest.verify(manifest, require_full_state=True)

    def test_required_missing_component_and_missing_file_are_rejected(self):
        paths = dict(self.paths)
        paths["tokenizer"] = None
        with self.assertRaisesRegex(ValueError, "components"):
            NativeCheckpointManifest.build(components={"model_checkpoint": self.paths["model_checkpoint"]},
                                           code_revision="abc", architecture_signature="sig")
        manifest = NativeCheckpointManifest.build(components=paths, code_revision="abc", architecture_signature="sig")
        with self.assertRaisesRegex(ValueError, "required checkpoint artifacts"):
            NativeCheckpointManifest.verify(manifest)

    def test_artifact_modification_is_detected(self):
        manifest = NativeCheckpointManifest.build(
            components=self.paths, code_revision="abc123", architecture_signature="gru-hidden-64",
        )
        self.paths["model_checkpoint"].write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "changed since"):
            NativeCheckpointManifest.verify(manifest)

    def test_manifest_write_and_read_are_atomic_and_verified(self):
        manifest = NativeCheckpointManifest.build(
            components=self.paths, code_revision="abc123", architecture_signature="gru-hidden-64",
        )
        path = self.root / "manifest.json"
        result = NativeCheckpointManifest.write(path, manifest)
        loaded = NativeCheckpointManifest.read(path, require_full_state=True)
        self.assertTrue(path.is_file())
        self.assertEqual(loaded["code_revision"], "abc123")
        self.assertEqual(result["verification"]["status"], "verified_full")
        self.assertEqual(list(self.root.glob(".manifest.json.*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
