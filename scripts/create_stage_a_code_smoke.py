"""Create a tiny balanced Stage-A training/validation smoke subset."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ai.native.code_corpus import select_stage_a_smoke_rows


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> int:
    source = Path("data/curriculum/stage_a_code_next_token")
    output = Path("data/curriculum/stage_a_smoke")
    selected = select_stage_a_smoke_rows(
        read_rows(source / "train.jsonl"),
        read_rows(source / "valid.jsonl"),
        read_rows(source / "evaluation" / "valid.jsonl"),
    )
    write_rows(output / "train.jsonl", selected["train"])
    write_rows(output / "valid.jsonl", selected["valid"])
    write_rows(output / "evaluation" / "valid.jsonl", selected["valid_evaluation"])
    print(json.dumps({"train": len(selected["train"]), "valid": len(selected["valid"]),
                      "per_language": selected["counts"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
