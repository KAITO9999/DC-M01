#!/usr/bin/env python3
"""Create a minimal, validated Qualcomm QAIRT v81 runtime ZIP for DC-M01."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.foundations.compute.qualcomm_npu_runtime import main

if __name__ == "__main__":
    raise SystemExit(main())
