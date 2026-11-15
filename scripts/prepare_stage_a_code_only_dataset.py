"""Create a separate code-only SFT dataset from Stage A curriculum rows."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ai.native.code_dataset import load_jsonl, write_code_only_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir", type=Path,
        default=Path("data/curriculum/stage_a_code_next_token_clean"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("data/curriculum/stage_a_code_only_v2"),
    )
    args = parser.parse_args()
    train = load_jsonl(args.source_dir / "train.jsonl")
    valid = load_jsonl(args.source_dir / "valid.jsonl")
    manifest = write_code_only_dataset(
        train, valid, args.output_dir, source_label=str(args.source_dir),
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
