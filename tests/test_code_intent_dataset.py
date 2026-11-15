import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts.prepare_code_intent_dataset import prepare_dataset


class CodeIntentDatasetTests(unittest.TestCase):
    @staticmethod
    def write_rows(path, rows):
        path.write_text(
            "".join(json.dumps(row) + chr(10) for row in rows),
            encoding="utf-8",
        )

    @staticmethod
    def row(repo, code, *, name="process_item", doc="Processes the supplied item safely."):
        return {
            "repo": repo,
            "path": "src/module.py",
            "func_name": name,
            "language": "Python",
            "code": code,
            "docstring": doc,
            "url": f"https://example.invalid/{repo}",
        }

    def test_generates_random_bounded_repeats_and_preserves_splits(self):
        simple = "def add(a, b):\n    value = a + b\n    return value"
        medium = (
            "def select(items):\n    result = []\n    for item in items:\n"
            "        if item:\n            result.append(item)\n"
            "    return result\n"
        )
        hard = (
            "def group(rows):\n    result = {}\n    for row in rows:\n"
            "        key = row.get('key')\n        if key is None:\n"
            "            continue\n        if key not in result:\n"
            "            result[key] = []\n        for value in row.get('values', []):\n"
            "            if value:\n                result[key].append(value)\n"
            "    return result\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.jsonl"
            valid = root / "valid.jsonl"
            test = root / "test.jsonl"
            self.write_rows(train, [
                self.row("org/simple", simple),
                self.row("org/medium", medium),
                self.row("org/hard", hard),
                self.row("org/another", simple.replace("value", "total")),
            ])
            self.write_rows(valid, [
                self.row("org/valid", simple.replace("add", "subtract")),
            ])
            self.write_rows(test, [
                self.row("org/test", simple.replace("add", "multiply")),
            ])
            output = root / "candidate"
            report = prepare_dataset(
                train, valid, test, output, seed=42,
                max_train_samples=10, max_valid_samples=10, max_test_samples=10,
            )
            self.assertFalse(report["auto_promote"])
            self.assertEqual(report["unique_selected_counts"]["train"], 4)
            self.assertEqual(report["sample_counts"]["valid"], 1)
            self.assertEqual(report["sample_counts"]["test"], 1)
            train_rows = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
            repeats = Counter(row["sample_id"] for row in train_rows)
            self.assertTrue(all(1 <= count <= 3 for count in repeats.values()))
            self.assertTrue(all(row["task_family"] == "code_intent_inference" for row in train_rows))
            self.assertTrue(all(row["target_mode"] == "source_docstring_weak_supervision" for row in train_rows))
            self.assertTrue(all(
                row["source_metadata"]["target_reliability"] == "unverified_source_docstring_weak_label"
                for row in train_rows
            ))
            self.assertTrue(all("Final synthesis:" in row["prompt"] for row in train_rows))
            self.assertTrue(all(row["source_metadata"]["dataset_license"] == "C-UDA" for row in train_rows))
            self.assertTrue(all(
                len(row["prompt"].encode("utf-8")) + len(row["completion"].encode("utf-8")) + 1 <= 1450
                for row in train_rows
            ))
            self.assertEqual(
                set(report["difficulty_distribution"]["train"]),
                {"foundational", "intermediate", "advanced"},
            )
            self.assertTrue((output / "manifest.json").is_file())

    def test_rejects_repository_split_leakage(self):
        code = "def add(a, b):\n    result = a + b\n    return result"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, valid, test = root / "train.jsonl", root / "valid.jsonl", root / "test.jsonl"
            self.write_rows(train, [self.row("same/repo", code)])
            self.write_rows(valid, [self.row("same/repo", code + "\n")])
            self.write_rows(test, [self.row("other/repo", code.replace("add", "sub"))])
            with self.assertRaisesRegex(ValueError, "repository split leakage"):
                prepare_dataset(train, valid, test, root / "out")

    def test_repeat_limit_cannot_exceed_three(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, valid, test = root / "train.jsonl", root / "valid.jsonl", root / "test.jsonl"
            row = self.row("org/repo", "def f():\n    value = 1\n    return value")
            self.write_rows(train, [row])
            self.write_rows(valid, [self.row("org/valid", row["code"])])
            self.write_rows(test, [self.row("org/test", row["code"].replace("f", "g"))])
            with self.assertRaises(ValueError):
                prepare_dataset(train, valid, test, root / "out", max_repeats=4)


if __name__ == "__main__":
    unittest.main()
