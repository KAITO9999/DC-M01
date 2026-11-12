from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.foundations.knowledge.expertise import ExpertiseRegistry


class ExpertiseRegistryTests(unittest.TestCase):
    def _package(self, root: Path, *, license_id="0BSD"):
        package = root / "expertise" / "python-testing"
        package.mkdir(parents=True)
        (package / "GUIDE.md").write_text("# Test practices\nPrefer small isolated tests.\n", encoding="utf-8")
        manifest = {
            "schema_version": 1,
            "id": "python-testing",
            "domain": "software-testing",
            "license": license_id,
            "artifacts": [{"path": "GUIDE.md", "kind": "knowledge", "sha256": None}],
            "tags": ["python", "testing"],
            "entrypoints": [],
        }
        (package / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return package

    def test_local_unencumbered_expertise_can_be_registered_and_resolved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = self._package(root)
            registry = ExpertiseRegistry(root / "registry")
            record = registry.register_local(package)
            loaded = registry.resolve("software-testing")
        self.assertEqual(record["license"], "0BSD")
        self.assertIn("Prefer small isolated tests.", loaded[0]["content"])

    def test_rejects_licenses_with_notice_or_attribution_obligations(self):
        with tempfile.TemporaryDirectory() as temp:
            package = self._package(Path(temp), license_id="MIT")
            registry = ExpertiseRegistry(Path(temp) / "registry")
            with self.assertRaises(ValueError):
                registry.register_local(package)

    def test_manifest_hash_mismatch_and_path_traversal_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = self._package(root)
            manifest_path = package / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["artifacts"][0]["path"] = "../outside.txt"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            registry = ExpertiseRegistry(root / "registry")
            with self.assertRaises(PermissionError):
                registry.register_local(package)


if __name__ == "__main__":
    unittest.main()
