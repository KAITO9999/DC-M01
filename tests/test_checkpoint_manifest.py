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

class NativeCheckpointRestoreCoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paths = {}
        for name in COMPONENTS:
            path = self.root / f"{name}.bin"
            path.write_bytes(name.encode())
            self.paths[name] = path

    def test_restore_runs_in_declared_order_after_full_preflight(self):
        from src.ai.native.checkpoint_manifest import NativeCheckpointRestoreCoordinator

        manifest = NativeCheckpointManifest.build(
            components=self.paths, code_revision="rev-1", architecture_signature="sig-1",
        )
        state = {name: f"old-{name}" for name in COMPONENTS}
        events = []
        loaders = {name: (lambda path, key=name: (events.append(key), state.__setitem__(key, path.read_text())))
                   for name in COMPONENTS}
        snapshotters = {name: (lambda key=name: state[key]) for name in COMPONENTS}
        restorers = {name: (lambda value, key=name: state.__setitem__(key, value)) for name in COMPONENTS}
        result = NativeCheckpointRestoreCoordinator.restore(
            manifest, loaders=loaders, snapshotters=snapshotters, restorers=restorers,
            expected_code_revision="rev-1", expected_architecture_signature="sig-1",
        )
        self.assertEqual(events, [name for name in RESTORE_ORDER if name in COMPONENTS])
        self.assertEqual(result["status"], "restored_full")
        self.assertEqual(state, {name: name for name in COMPONENTS})

    def test_restore_rolls_back_already_loaded_components_on_failure(self):
        from src.ai.native.checkpoint_manifest import NativeCheckpointRestoreCoordinator

        manifest = NativeCheckpointManifest.build(
            components=self.paths, code_revision="rev-1", architecture_signature="sig-1",
        )
        state = {name: f"old-{name}" for name in COMPONENTS}
        first = RESTORE_ORDER[0]
        second = RESTORE_ORDER[1]
        ordered = [name for name in RESTORE_ORDER if name in COMPONENTS]
        fail_name = ordered[2]

        def failing_loader(path):
            raise RuntimeError("injected loader failure")

        loaders = {name: (failing_loader if name == fail_name else
                          (lambda path, key=name: state.__setitem__(key, path.read_text())))
                   for name in COMPONENTS}
        snapshotters = {name: (lambda key=name: state[key]) for name in COMPONENTS}
        restorers = {name: (lambda value, key=name: state.__setitem__(key, value)) for name in COMPONENTS}
        with self.assertRaisesRegex(RuntimeError, "injected loader failure"):
            NativeCheckpointRestoreCoordinator.restore(
                manifest, loaders=loaders, snapshotters=snapshotters, restorers=restorers,
            )
        self.assertEqual(state, {name: f"old-{name}" for name in COMPONENTS})
        self.assertNotEqual(first, second)

    def test_restore_rejects_revision_or_architecture_before_mutation(self):
        from src.ai.native.checkpoint_manifest import NativeCheckpointRestoreCoordinator

        manifest = NativeCheckpointManifest.build(
            components=self.paths, code_revision="rev-1", architecture_signature="sig-1",
        )
        state = {name: f"old-{name}" for name in COMPONENTS}
        loaders = {name: (lambda path, key=name: state.__setitem__(key, path.read_text()))
                   for name in COMPONENTS}
        snapshotters = {name: (lambda key=name: state[key]) for name in COMPONENTS}
        restorers = {name: (lambda value, key=name: state.__setitem__(key, value)) for name in COMPONENTS}
        with self.assertRaisesRegex(ValueError, "code revision"):
            NativeCheckpointRestoreCoordinator.restore(
                manifest, loaders=loaders, snapshotters=snapshotters, restorers=restorers,
                expected_code_revision="rev-2",
            )
        self.assertEqual(state, {name: f"old-{name}" for name in COMPONENTS})
