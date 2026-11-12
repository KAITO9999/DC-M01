import json
import tempfile
import unittest
from pathlib import Path

from src.numeric_data import (
    make_numeric_rows,
    write_numeric_dataset,
    write_random_numeric_dataset,
)


class NumericDatasetTests(unittest.TestCase):
    def test_generates_exactly_one_through_one_hundred_as_strings(self):
        rows = make_numeric_rows(1, 100)
        self.assertEqual(len(rows), 100)
        self.assertEqual(rows[0], {"prompt": "数値 1 に対して応答せよ。", "completion": "1"})
        self.assertEqual(rows[-1], {"prompt": "数値 100 に対して応答せよ。", "completion": "100"})
        self.assertTrue(all(isinstance(row["completion"], str) for row in rows))

    def test_dataset_split_has_no_overlap_and_covers_one_to_one_hundred(self):
        with tempfile.TemporaryDirectory() as tmp:
            train_path = Path(tmp) / "train.jsonl"
            valid_path = Path(tmp) / "valid.jsonl"
            write_numeric_dataset(train_path, valid_path, train_end=80)
            train = [line for line in train_path.read_text(encoding="utf-8").splitlines()]
            valid = [line for line in valid_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(train), 80)
            self.assertEqual(len(valid), 20)
            self.assertEqual(len(set(train + valid)), 100)


    def test_random_holdout_split_is_deterministic_disjoint_and_covers_all_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_a, valid_a = root / "train_a.jsonl", root / "valid_a.jsonl"
            train_b, valid_b = root / "train_b.jsonl", root / "valid_b.jsonl"
            counts = write_random_numeric_dataset(train_a, valid_a, seed=42, train_count=80)
            write_random_numeric_dataset(train_b, valid_b, seed=42, train_count=80)
            train_rows = [json.loads(line) for line in train_a.read_text(encoding="utf-8").splitlines()]
            valid_rows = [json.loads(line) for line in valid_a.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(counts, {"train": 80, "valid": 20, "all": 100})
            self.assertEqual(train_a.read_bytes(), train_b.read_bytes())
            self.assertEqual(valid_a.read_bytes(), valid_b.read_bytes())
            train_values = {row["completion"] for row in train_rows}
            valid_values = {row["completion"] for row in valid_rows}
            self.assertFalse(train_values & valid_values)
            self.assertEqual(train_values | valid_values, {str(n) for n in range(1, 101)})

    def test_random_holdout_rejects_invalid_train_count(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            write_random_numeric_dataset(Path(tmp) / "train.jsonl",
                                         Path(tmp) / "valid.jsonl",
                                         train_count=100)



if __name__ == "__main__":
    unittest.main()
