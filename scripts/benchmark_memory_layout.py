"""Reproduce the bounded logical-memory layout benchmark."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.memory_layout_reasoner import benchmark_layouts

DEFAULT_CASES = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "fixtures"
    / "memory_layout_benchmark_cases.json"
)


def _load_cases(path: Path) -> list[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"could not read benchmark cases: {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"invalid benchmark JSON at line {exc.lineno}: {exc.msg}") from exc
    if not isinstance(data, list):
        raise SystemExit("benchmark case file must contain a JSON array")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--read-budget", type=int, default=3)
    parser.add_argument("--output", type=Path, help="optional JSON report destination")
    args = parser.parse_args()
    report = benchmark_layouts(_load_cases(args.cases), read_budget=args.read_budget)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"report_written={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
