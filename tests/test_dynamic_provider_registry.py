import json
import tempfile
import unittest
from pathlib import Path

from src.core_runtime.providers import (
    builtin_registry,
    load_provider_factory,
    trust_provider,
)


class DynamicProviderRegistryTests(unittest.TestCase):
    def _write_plugin(self, root: Path, source: str = "def create_session(settings, root):\n    return {'provider': 'demo'}\n"):
        folder = root / "providers.d" / "demo"
        folder.mkdir(parents=True)
        (folder / "provider.py").write_text(source, encoding="utf-8")
        (folder / "provider.json").write_text(json.dumps({
            "id": "demo",
            "title": "Demo plugin",
            "family": "external",
            "capabilities": ["chat"],
            "status": "experimental",
            "entrypoint": "provider.py:create_session",
        }), encoding="utf-8")
        return folder

    def test_discovered_plugin_is_not_executable_until_explicitly_trusted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_plugin(root)
            discovered = builtin_registry(root).get("demo")
            self.assertFalse(discovered.trusted)
            self.assertFalse(discovered.runtime_available)
            with self.assertRaisesRegex(RuntimeError, "not trusted"):
                builtin_registry(root).resolve("demo", "chat")
            trust_provider("demo", root)
            registry = builtin_registry(root)
            trusted = registry.resolve("demo", "chat")
            factory = load_provider_factory(trusted, root)
            self.assertEqual(factory({}, root), {"provider": "demo"})

    def test_changed_plugin_code_revokes_existing_hash_trust(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self._write_plugin(root)
            trust_provider("demo", root)
            (folder / "provider.py").write_text("def create_session(settings, root):\n    return {'provider': 'changed'}\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "not trusted"):
                builtin_registry(root).resolve("demo", "chat")

    def test_plugin_can_use_trusted_relative_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = """from .helper import LABEL

def create_session(settings, root):
    return {"provider": LABEL}
"""
            folder = self._write_plugin(root, source)
            (folder / "helper.py").write_text("LABEL = 'from-helper'\n", encoding="utf-8")
            trust_provider("demo", root)
            trusted = builtin_registry(root).resolve("demo", "chat")
            factory = load_provider_factory(trusted, root)
            self.assertEqual(factory({}, root), {"provider": "from-helper"})

    def test_changing_any_helper_file_revokes_package_trust(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self._write_plugin(root)
            (folder / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
            trust_provider("demo", root)
            (folder / "helper.py").write_text("VALUE = 2\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "not trusted"):
                builtin_registry(root).resolve("demo", "chat")

    def test_entrypoint_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self._write_plugin(root)
            manifest_path = folder / "provider.json"
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            data["entrypoint"] = "../../outside.py:create_session"
            manifest_path.write_text(json.dumps(data), encoding="utf-8")
            registry = builtin_registry(root)
            self.assertNotIn("demo", {row["id"] for row in registry.list()})

    def test_builtin_provider_entrypoints_are_provider_factories(self):
        registry = builtin_registry()
        self.assertEqual(
            registry.get("tinychargru").entrypoint,
            "src.ai.native.provider:create_session",
        )
        self.assertEqual(
            registry.get("smollm2-memory").entrypoint,
            "src.ai.external.provider:create_session",
        )


if __name__ == "__main__":
    unittest.main()
