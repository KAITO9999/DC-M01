"""Resource and usefulness policy for lightweight web-search work.

The policy is deliberately provider-neutral. A transport must enforce the returned
bandwidth ceiling; this module evaluates observed usage and produces rounded,
model-facing telemetry without replacing the raw acquisition record.
"""
from __future__ import annotations

import math
from typing import Any


class WebSearchPolicy:
    MAX_WIFI_BANDWIDTH_SHARE = 0.20
    MAX_WORK_PRODUCT_SCALE = 32
    LATENCY_GRACE_SECONDS = 5.0
    LATENCY_PENALTY_PER_GRACE = 0.04
    LATENCY_PENALTY_MAX = 0.30
    CAP_SUSTAINED_THRESHOLD = 0.18
    CAP_SUSTAINED_GRACE_SECONDS = 3.0
    CAP_SUSTAINED_PENALTY_PER_SECOND = 0.004
    CAP_SUSTAINED_PENALTY_MAX = 0.60
    BANDWIDTH_PENALTY_MAX = 0.50

    @staticmethod
    def _finite_number(name: str, value: Any, *, minimum: float = 0.0) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a finite number")
        number = float(value)
        if not math.isfinite(number) or number < minimum:
            raise ValueError(f"{name} must be finite and >= {minimum}")
        return number

    def bandwidth_limit_bytes_per_second(self, wifi_capacity_bytes_per_second: float) -> int:
        """Return the hard per-transfer ceiling: at most 20% of measured Wi-Fi capacity."""
        capacity = self._finite_number(
            "wifi_capacity_bytes_per_second", wifi_capacity_bytes_per_second, minimum=0.000001
        )
        return max(1, math.floor(capacity * self.MAX_WIFI_BANDWIDTH_SHARE))

    def evaluate(
        self,
        *,
        usefulness: float,
        work_product_units: int,
        elapsed_seconds: float,
        downloaded_bytes: int,
        wifi_capacity_bytes_per_second: float,
    ) -> dict[str, Any]:
        """Score one web-search attempt from subjective utility and resource telemetry.

        ``usefulness`` is the model/evaluator's explicit 0..1 assessment of how
        much the returned information helped. ``work_product_units`` measures
        the useful deliverable (not raw bytes), so useful larger outputs can earn
        more while latency and sustained bandwidth use remain penalized.
        """
        utility = self._finite_number("usefulness", usefulness, minimum=0.0)
        if utility > 1.0:
            raise ValueError("usefulness must be in [0, 1]")
        if (isinstance(work_product_units, bool) or not isinstance(work_product_units, int)
                or work_product_units < 0):
            raise ValueError("work_product_units must be a non-negative integer")
        duration = self._finite_number("elapsed_seconds", elapsed_seconds, minimum=0.000001)
        if isinstance(downloaded_bytes, bool) or not isinstance(downloaded_bytes, int) or downloaded_bytes < 0:
            raise ValueError("downloaded_bytes must be a non-negative integer")
        capacity = self._finite_number(
            "wifi_capacity_bytes_per_second", wifi_capacity_bytes_per_second, minimum=0.000001
        )

        limit = self.bandwidth_limit_bytes_per_second(capacity)
        throughput = downloaded_bytes / duration
        share = throughput / capacity

        work_scale = math.log1p(min(work_product_units, self.MAX_WORK_PRODUCT_SCALE)) / math.log1p(
            self.MAX_WORK_PRODUCT_SCALE
        )
        usefulness_reward = utility * (0.25 + 0.75 * work_scale) if work_product_units else 0.0

        latency_over_grace = max(0.0, duration - self.LATENCY_GRACE_SECONDS)
        latency_penalty = min(
            self.LATENCY_PENALTY_MAX,
            self.LATENCY_PENALTY_PER_GRACE * latency_over_grace / self.LATENCY_GRACE_SECONDS,
        )

        excess_share = max(0.0, share / self.MAX_WIFI_BANDWIDTH_SHARE - 1.0)
        bandwidth_penalty = min(self.BANDWIDTH_PENALTY_MAX, excess_share * 0.10)

        sustained_penalty = 0.0
        if share >= self.CAP_SUSTAINED_THRESHOLD:
            sustained_seconds = max(0.0, duration - self.CAP_SUSTAINED_GRACE_SECONDS)
            sustained_penalty = min(
                self.CAP_SUSTAINED_PENALTY_MAX,
                sustained_seconds * self.CAP_SUSTAINED_PENALTY_PER_SECOND,
            )

        reward = usefulness_reward - latency_penalty - bandwidth_penalty - sustained_penalty
        return {
            "reward": round(reward, 4),
            "usefulness_reward": round(usefulness_reward, 4),
            "latency_penalty": round(latency_penalty, 4),
            "bandwidth_penalty": round(bandwidth_penalty, 4),
            "sustained_cap_penalty": round(sustained_penalty, 4),
            "wifi_bandwidth_limit_bytes_per_second": limit,
            "observed_throughput_bytes_per_second": round(throughput),
            "observed_wifi_bandwidth_share": round(share, 4),
            "downloaded_bytes": downloaded_bytes,
            "elapsed_seconds": round(duration, 2),
            "work_product_units": work_product_units,
            "usefulness": round(utility, 3),
        }
