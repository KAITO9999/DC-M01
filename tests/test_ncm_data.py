import json
import tempfile
import unittest
from pathlib import Path

from src.ai.native.ncm_data import read_ncm_jsonl, validate_ncm_splits


def row(text, family, source="synthetic", license_id="Internal-Synthetic"):
    return {
        "text": text,
        "family_id": family,
        "source_id": source,
        "license": license_id,
        "provenance": {"kind": "synthetic", "generator": "unit-test"},
        "verified": True,
    }


class NCMDataTests(unittest.TestCase):
    def _write(self, root, name, rows):
        path = root / name
        path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows),
            encoding="utf-8",
        )
        return path

    def test_family_and_text_disjoint_splits_are_manifested(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = self._write(root, "train.jsonl", [row("one", "f1", source="train-source"), row("two", "f2", source="train-source")])
            valid = self._write(root, "valid.jsonl", [row("three", "f3", source="valid-source")])
            test = self._write(root, "test.jsonl", [row("four", "f4", source="test-source")])
            splits, manifest = validate_ncm_splits(train, valid, test)
            self.assertEqual(manifest["row_counts"], {"train": 2, "valid": 1, "test": 1})
            self.assertEqual(len(manifest["corpus_fingerprint"]), 64)
            self.assertEqual(len(splits["test"]), 1)

    def test_template_family_leakage_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = self._write(root, "train.jsonl", [row("train text", "same-family", source="train-source")])
            valid = self._write(root, "valid.jsonl", [row("valid text", "same-family", source="valid-source")])
            test = self._write(root, "test.jsonl", [row("test text", "test-family", source="test-source")])
            with self.assertRaisesRegex(ValueError, "family leakage"):
                validate_ncm_splits(train, valid, test)

    def test_source_leakage_is_rejected_even_when_family_ids_differ(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = self._write(root, "train.jsonl", [row("train source text", "f1", source="shared-source")])
            valid = self._write(root, "valid.jsonl", [row("valid source text", "f2", source="shared-source")])
            test = self._write(root, "test.jsonl", [row("independent test", "f3", source="test-source")])
            with self.assertRaisesRegex(ValueError, "source leakage"):
                validate_ncm_splits(train, valid, test)

    def test_exact_text_leakage_is_rejected_across_different_families(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = self._write(root, "train.jsonl", [row("same text", "f1", source="train-source")])
            valid = self._write(root, "valid.jsonl", [row("same text", "f2", source="valid-source")])
            test = self._write(root, "test.jsonl", [row("other text", "f3", source="test-source")])
            with self.assertRaisesRegex(ValueError, "exact text leakage"):
                validate_ncm_splits(train, valid, test)

    def test_provenance_and_license_are_mandatory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            invalid = row("text", "f1")
            invalid.pop("license")
            path = self._write(root, "broken.jsonl", [invalid])
            with self.assertRaisesRegex(ValueError, "missing fields"):
                read_ncm_jsonl(path)

    def test_duplicate_text_inside_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = self._write(root, "train.jsonl", [row("duplicate", "f1"), row("duplicate", "f2")])
            with self.assertRaisesRegex(ValueError, "duplicates text"):
                read_ncm_jsonl(path)


if __name__ == "__main__":
    unittest.main()
