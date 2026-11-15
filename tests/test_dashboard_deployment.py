import json
import tempfile
import unittest
from pathlib import Path

from src.dashboard_deployment import MANIFEST_NAME, deploy_dashboard_assets


class DashboardDeploymentTests(unittest.TestCase):
    def _project(self, root):
        dashboard = root / "dashboard"
        dashboard.mkdir(parents=True)
        for name in ("admin.html", "training-status.html", "open.html"):
            (dashboard / name).write_text(f"<html>{name}</html>", encoding="utf-8")

    def test_deploys_and_is_idempotent_with_valid_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root, target = Path(temp) / "project", Path(temp) / "DC-M_AI"
            self._project(root); target.mkdir()
            first = deploy_dashboard_assets(root, target)
            manifest = json.loads((target / MANIFEST_NAME).read_text(encoding="utf-8"))
            second = deploy_dashboard_assets(root, target)
            self.assertEqual(first["status"], "deployed")
            self.assertCountEqual(first["deployed"], ["admin.html", "training-status.html", "open.html"])
            self.assertEqual(set(manifest["files"]), {"admin.html", "training-status.html", "open.html"})
            self.assertEqual(second["status"], "unchanged")

    def test_updates_unchanged_managed_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root, target = Path(temp) / "project", Path(temp) / "DC-M_AI"
            self._project(root); target.mkdir()
            deploy_dashboard_assets(root, target)
            (root / "dashboard" / "training-status.html").write_text("new version", encoding="utf-8")
            result = deploy_dashboard_assets(root, target)
            self.assertIn("training-status.html", result["deployed"])
            self.assertEqual((target / "training-status.html").read_text(), "new version")

    def test_preserves_unmanaged_user_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root, target = Path(temp) / "project", Path(temp) / "DC-M_AI"
            self._project(root); target.mkdir()
            (target / "admin.html").write_text("user-owned", encoding="utf-8")
            result = deploy_dashboard_assets(root, target)
            self.assertEqual((target / "admin.html").read_text(), "user-owned")
            self.assertIn("admin.html:user_file_or_user_modified", result["conflicts"])

    def test_preserves_user_modified_managed_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root, target = Path(temp) / "project", Path(temp) / "DC-M_AI"
            self._project(root); target.mkdir()
            deploy_dashboard_assets(root, target)
            (target / "training-status.html").write_text("user edit", encoding="utf-8")
            (root / "dashboard" / "training-status.html").write_text("new version", encoding="utf-8")
            result = deploy_dashboard_assets(root, target)
            self.assertEqual((target / "training-status.html").read_text(), "user edit")
            self.assertIn("training-status.html:user_file_or_user_modified", result["conflicts"])

    def test_missing_target_is_not_created(self):
        with tempfile.TemporaryDirectory() as temp:
            root, target = Path(temp) / "project", Path(temp) / "missing"
            self._project(root)
            result = deploy_dashboard_assets(root, target)
            self.assertEqual(result["status"], "target_unavailable")
            self.assertFalse(target.exists())

if __name__ == "__main__":
    unittest.main()
