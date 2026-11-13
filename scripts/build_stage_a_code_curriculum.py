"""Build repository-disjoint Stage A code continuation splits from GitHub-CC0 shards."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ai.native.code_corpus import build_stage_a_code_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dir", default="data/external_evaluation/github_cc0")
    parser.add_argument("--output", default="data/curriculum/stage_a_code_next_token")
    parser.add_argument("--train-per-language", type=int, default=200)
    parser.add_argument("--holdout-per-language", type=int, default=100)
    parser.add_argument("--max-per-repo", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261113)
    args = parser.parse_args()
    shards = sorted(Path(args.shard_dir).expanduser().glob("*.zst"))
    if not shards:
        parser.error(f"no .zst shards found in {args.shard_dir}")
    report = build_stage_a_code_dataset(
        shards, args.output,
        train_per_language=args.train_per_language,
        holdout_per_language=args.holdout_per_language,
        max_per_repo=args.max_per_repo,
        seed=args.seed,
    )
    print(json.dumps({"status": report["status"], "counts": report["counts"],
                      "manifest_path": report["manifest_path"], "languages": report["languages"]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
