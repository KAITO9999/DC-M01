import json
import tempfile
import unittest
from pathlib import Path

from src.ai.native.code_corpus import (
    audit_task_pair_splits,
    build_stage_a_code_dataset,
    sample_repo_balanced,
    sample_repo_balanced_unique,
    select_stage_a_smoke_rows,
    split_repositories,
    split_utf8_code,
)


class CodeCorpusTests(unittest.TestCase):
    def test_repository_splits_are_deterministic_and_disjoint(self):
        names = [f"org/repo-{index}" for index in range(20)]
        first = split_repositories(names, language="Rust", seed=7)
        second = split_repositories(list(reversed(names)), language="Rust", seed=7)
        self.assertEqual(first, second)
        self.assertFalse(set(first["train"]) & set(first["valid"]))
        self.assertFalse(set(first["train"]) & set(first["test"]))
        self.assertFalse(set(first["valid"]) & set(first["test"]))
        self.assertEqual(set().union(*map(set, first.values())), set(names))

    def test_repo_balanced_sampling_caps_each_repository(self):
        rows = [
            {"repo_name": repo, "problem_id": f"{repo}:{index}"}
            for repo, count in (("a", 10), ("b", 4), ("c", 4))
            for index in range(count)
        ]
        selected = sample_repo_balanced(rows, count=12, max_per_repo=4, seed=1)
        counts = {}
        for row in selected:
            counts[row["repo_name"]] = counts.get(row["repo_name"], 0) + 1
        self.assertEqual(len(selected), 12)
        self.assertEqual(counts, {"a": 4, "b": 4, "c": 4})
        with self.assertRaisesRegex(ValueError, "only 12"):
            sample_repo_balanced(rows, count=13, max_per_repo=4, seed=1)

    def test_unique_sampling_skips_pairs_reserved_by_higher_priority_splits(self):
        rows = [
            {"repo_name": "org/a", "problem_id": "a-duplicate", "pair": "holdout"},
            {"repo_name": "org/a", "problem_id": "a-unique", "pair": "train-a"},
            {"repo_name": "org/a", "problem_id": "a-extra", "pair": "train-a-extra"},
            {"repo_name": "org/b", "problem_id": "b-duplicate", "pair": "holdout"},
            {"repo_name": "org/b", "problem_id": "b-unique", "pair": "train-b"},
            {"repo_name": "org/b", "problem_id": "b-extra", "pair": "train-b-extra"},
        ]
        seen = {"holdout"}
        selected, skipped = sample_repo_balanced_unique(
            rows, count=4, max_per_repo=2, seed=1,
            key_fn=lambda row: row["pair"], seen_keys=seen,
        )
        self.assertEqual({row["pair"] for row in selected}, {"train-a", "train-a-extra", "train-b", "train-b-extra"})
        self.assertGreaterEqual(skipped, 1)
        self.assertEqual(len(seen), 5)

    def test_task_pair_audit_detects_within_and_cross_split_duplicates(self):
        pair = {"prompt": "same prompt", "completion": "same completion"}
        report = audit_task_pair_splits({
            "train": [pair, pair],
            "valid": [pair],
            "test": [{"prompt": "other", "completion": "answer"}],
        })
        self.assertEqual(report["within_split_duplicate_rows"]["train"], 1)
        self.assertEqual(report["cross_split_exact_pair_overlaps"]["train:valid"], 1)
        self.assertEqual(report["total_within_split_duplicates"], 1)
        self.assertEqual(report["total_cross_split_overlaps"], 1)

    def test_utf8_split_never_breaks_multibyte_characters(self):
        prefix, suffix = split_utf8_code("a" * 65 + "日本語" * 30, prefix_bytes=67, completion_bytes=80)
        self.assertEqual((prefix + suffix).encode("utf-8"), ("a" * 65 + "日本語" * 30).encode("utf-8")[:len((prefix + suffix).encode("utf-8"))])
        self.assertTrue(prefix.endswith("a"))
        self.assertTrue(suffix)

    def test_smoke_subset_keeps_validation_sidecars_aligned(self):
        train=[]; valid=[]; evaluation=[]
        for language in ("Python", "Java", "Rust"):
            train.extend({"language_labels":[language],"id":f"tr-{language}-{i}"} for i in range(3))
            for i in range(2):
                valid.append({"language_labels":[language],"id":f"va-{language}-{i}"})
                evaluation.append({"ground_truth_languages":[language],"problem_id":f"p-{language}-{i}"})
        result=select_stage_a_smoke_rows(train,valid,evaluation,train_per_language=2,valid_per_language=1)
        self.assertEqual(len(result["train"]),6)
        self.assertEqual(len(result["valid"]),3)
        self.assertEqual(len(result["valid_evaluation"]),3)
        self.assertEqual([row["problem_id"] for row in result["valid_evaluation"]],
                         ["p-Python-0","p-Java-0","p-Rust-0"])

    def test_builds_repo_disjoint_stage_a_train_and_two_holdout_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sample.jsonl"
            rows = []
            for language, extension in (("Python", ".py"), ("Java", ".java"), ("Rust", ".rs")):
                for repo_index in range(5):
                    for file_index in range(3):
                        code = (f"// {language} {repo_index} {file_index}\n" + "x = 1;\n" * 40)
                        if language == "Python":
                            code = f"# {repo_index} {file_index}\n" + "x = 1\n" * 40
                        elif language == "Java":
                            code = f"class C{repo_index}_{file_index} {{ int x = 1; }}\n" * 20
                        else:
                            code = f"fn f{repo_index}_{file_index}() {{ let x = 1; }}\n" * 20
                        rows.append({"text": code, "meta": {
                            "repo_language": language, "repo_name": f"org/{language.lower()}-{repo_index}",
                            "file_name": f"source{file_index}{extension}",
                        }})
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            output = root / "output"
            report = build_stage_a_code_dataset(
                [source], output, train_per_language=2, holdout_per_language=1,
                max_per_repo=3, seed=7, min_code_bytes=64,
            )
            self.assertEqual(report["counts"], {"train": 6, "valid": 3, "test": 3})
            train = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
            valid = [json.loads(line) for line in (output / "valid.jsonl").read_text().splitlines()]
            test = [json.loads(line) for line in (output / "test.jsonl").read_text().splitlines()]
            repos = {
                split: {row["source_metadata"]["template_family"] for row in data}
                for split, data in (("train", train), ("valid", valid), ("test", test))
            }
            self.assertFalse(repos["train"] & repos["valid"])
            self.assertFalse(repos["train"] & repos["test"])
            self.assertFalse(repos["valid"] & repos["test"])
            self.assertTrue((output / "evaluation" / "valid.jsonl").is_file())
            self.assertTrue((output / "dataset_manifest.json").is_file())
            pairs = {
                split: {(row["prompt"], row["completion"]) for row in data}
                for split, data in (("train", train), ("valid", valid), ("test", test))
            }
            self.assertFalse(pairs["train"] & pairs["valid"])
            self.assertFalse(pairs["train"] & pairs["test"])
            self.assertFalse(pairs["valid"] & pairs["test"])


if __name__ == "__main__":
    unittest.main()
