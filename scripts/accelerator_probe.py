#!/usr/bin/env python3
"""Print LiteRT accelerator readiness and Android thermal telemetry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.foundations.compute.litert_npu_sidecar import (
    LiteRTNpuSidecarClient,
    LiteRTNpuSidecarError,
)


def main() -> int:
    client = LiteRTNpuSidecarClient(timeout=15)
    report = {"accelerators": client.probe()}
    try:
        report["thermal"] = client.thermal_snapshot()
    except (LiteRTNpuSidecarError, OSError, TimeoutError, ValueError) as error:
        report["thermal_error"] = str(error)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
