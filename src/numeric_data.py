"""Generate reproducible numeric prompt/completion data for DC-M01."""
from __future__ import annotations

import json
import random
from pathlib import Path


def make_numeric_rows(start: int = 1, end: int = 100) -> list[dict[str, str]]:
    if start < 1 or end < start:
        raise ValueError("Require 1 <= start <= end")
    return [
        {"prompt": f"数値 {number} に対して応答せよ。", "completion": str(number)}
        for number in range(start, end + 1)
    ]


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def write_numeric_dataset(
    train_path: Path,
    valid_path: Path,
    all_path: Path | None = None,
    train_end: int = 80,
) -> dict[str, int]:
    if not 1 <= train_end < 100:
        raise ValueError("train_end must be between 1 and 99")
    train_rows = make_numeric_rows(1, train_end)
    valid_rows = make_numeric_rows(train_end + 1, 100)
    _write_jsonl(train_path, train_rows)
    _write_jsonl(valid_path, valid_rows)
    if all_path is not None:
        _write_jsonl(all_path, make_numeric_rows(1, 100))
    return {"train": len(train_rows), "valid": len(valid_rows), "all": 100}



def write_random_numeric_dataset(
    train_path: Path,
    valid_path: Path,
    *,
    seed: int = 42,
    train_count: int = 80,
    start: int = 1,
    end: int = 100,
    all_path: Path | None = None,
) -> dict[str, int]:
    total = end - start + 1
    if start < 1 or end < start:
        raise ValueError("Require 1 <= start <= end")
    if not 1 <= train_count < total:
        raise ValueError("train_count must leave at least one validation example")
    rows = make_numeric_rows(start, end)
    random.Random(seed).shuffle(rows)
    train_rows = sorted(rows[:train_count], key=lambda row: int(row["completion"]))
    valid_rows = sorted(rows[train_count:], key=lambda row: int(row["completion"]))
    _write_jsonl(train_path, train_rows)
    _write_jsonl(valid_path, valid_rows)
    if all_path is not None:
        _write_jsonl(all_path, make_numeric_rows(start, end))
    return {"train": len(train_rows), "valid": len(valid_rows), "all": total}

def main() -> None:
    root = Path(__file__).resolve().parents[1]
    contiguous = write_numeric_dataset(
        root / "data" / "train.jsonl",
        root / "data" / "valid.jsonl",
        root / "data" / "all_1_100.jsonl",
    )
    random_holdout = write_random_numeric_dataset(
        root / "data" / "train_random_holdout.jsonl",
        root / "data" / "valid_random_holdout.jsonl",
        seed=42,
        train_count=80,
    )
    print(f"Generated numeric strings 1-100: contiguous={contiguous}, random_holdout={random_holdout}")
    print("Contiguous split remains available for range diagnostics; random holdout is the default model-selection split (seed=42).")


if __name__ == "__main__":
    main()
