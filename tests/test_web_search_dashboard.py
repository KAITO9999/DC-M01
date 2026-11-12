import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.benchmark_dashboard import control


class WebSearchDashboardTests(unittest.TestCase):
    def test_web_search_score_action_returns_policy_report_and_records_event(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("src.benchmark_dashboard.MODEL_EVENTS", root / "events.jsonl"):
                report = control("web_search_score", {
                    "usefulness": 0.8,
                    "work_product_units": 7,
                    "elapsed_seconds": 4,
                    "downloaded_bytes": 200_000,
                    "wifi_capacity_bytes_per_second": 1_000_000,
                })
                self.assertEqual(report["wifi_bandwidth_limit_bytes_per_second"], 200_000)
                self.assertIn("reward", report)
                event = (root / "events.jsonl").read_text(encoding="utf-8")
                self.assertIn("web_search_resource_reward", event)

    def test_web_search_score_rejects_boolean_or_invalid_usefulness(self):
        for usefulness in (True, -0.1, 1.1, "0.8"):
            with self.subTest(usefulness=usefulness), self.assertRaises(ValueError):
                control("web_search_score", {
                    "usefulness": usefulness,
                    "work_product_units": 1,
                    "elapsed_seconds": 1,
                    "downloaded_bytes": 1,
                    "wifi_capacity_bytes_per_second": 1000,
                })


if __name__ == "__main__":
    unittest.main()
