from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.foundations.planning.repository_map import RepositoryMap


class RepositoryMapTests(unittest.TestCase):
    def test_indexes_symbols_and_internal_import_edges_without_importing_code(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / "src"
            src.mkdir()
            (src / "alpha.py").write_text(
                '"""Alpha storage module."""\nfrom src.beta import Beta\n\nclass AlphaStore:\n    pass\n\ndef load_alpha(value: str) -> str:\n    return value\n', encoding="utf-8"
            )
            (src / "beta.py").write_text(
                '"""Beta computation module."""\nclass Beta:\n    pass\n', encoding="utf-8"
            )
            marker = root / "side_effect.txt"
            (src / "bad.py").write_text(
                f'from pathlib import Path\nPath({str(marker)!r}).write_text("executed")\n', encoding="utf-8"
            )
            index = RepositoryMap(root)
            report = index.rebuild()
            self.assertEqual(report["indexed_files"], 3)
            self.assertFalse(marker.exists())
            alpha = index.file_record("src/alpha.py")
            self.assertIn("AlphaStore", [item["name"] for item in alpha["symbols"]])
            self.assertIn("load_alpha", [item["name"] for item in alpha["symbols"]])
            self.assertIn("src.beta", alpha["imports"])

    def test_query_returns_relevant_symbols_with_a_hard_context_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / "src"
            src.mkdir()
            (src / "memory.py").write_text(
                '"""Persistent memory snapshot reader."""\nclass MemorySnapshotStore:\n    def restore_snapshot(self, key: str) -> dict:\n        return {}\n', encoding="utf-8"
            )
            (src / "video.py").write_text(
                '"""Video frame decoder."""\nclass VideoDecoder:\n    pass\n', encoding="utf-8"
            )
            index = RepositoryMap(root)
            index.rebuild()
            result = index.query("persistent memory snapshot restore", limit=5, max_bytes=1024)
            self.assertTrue(result["entries"])
            self.assertEqual(result["entries"][0]["path"], "src/memory.py")
            self.assertLessEqual(result["serialized_bytes"], 1024)
            import json
            self.assertEqual(result["serialized_bytes"], len(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")))

    def test_incremental_rebuild_skips_unchanged_files_and_updates_changed_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / "src"
            src.mkdir()
            target = src / "module.py"
            target.write_text("def first():\n    return 1\n", encoding="utf-8")
            index = RepositoryMap(root)
            first = index.rebuild()
            second = index.rebuild()
            self.assertEqual(first["parsed_files"], 1)
            self.assertEqual(second["parsed_files"], 0)
            target.write_text("def second():\n    return 2\n", encoding="utf-8")
            third = index.rebuild()
            self.assertEqual(third["parsed_files"], 1)
            names = [row["name"] for row in index.file_record("src/module.py")["symbols"]]
            self.assertEqual(names, ["second"])

    def test_nested_internal_imports_are_indexed_and_fan_in_is_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / "src"
            src.mkdir()
            (src / "base.py").write_text("class Base: pass\n", encoding="utf-8")
            (src / "nested.py").write_text(
                "def load():\n    from src.base import Base\n    return Base()\n", encoding="utf-8"
            )
            index = RepositoryMap(root)
            index.rebuild()
            row = index.file_record("src/nested.py")
            self.assertIn("src.base", row["imports"])
            self.assertEqual(index.query("Base", max_bytes=2048)["entries"][0]["fan_in"], 1)

    def test_restore_rejects_non_string_file_keys_with_type_error(self):
        with tempfile.TemporaryDirectory() as directory:
            index = RepositoryMap(Path(directory))
            with self.assertRaises(TypeError):
                index._restore({
                    "schema_version": index.SCHEMA_VERSION,
                    "revision": 0,
                    "records": {1: {}},
                })

    def test_repository_map_persists_and_restores_from_memory_store(self):
        from src.foundations.memory.store import MemoryStore
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            (root / "src" / "one.py").write_text("class One: pass\n", encoding="utf-8")
            store = MemoryStore(root / "map-cache")
            first = RepositoryMap(root, store=store)
            first.rebuild()
            restored = RepositoryMap(root, store=store)
            self.assertEqual(restored.query("One")["entries"][0]["path"], "src/one.py")


if __name__ == "__main__":
    unittest.main()
