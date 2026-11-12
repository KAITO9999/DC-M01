import unittest

from src.ai.native.web_search_policy import WebSearchPolicy


class WebSearchPolicyTests(unittest.TestCase):
    def test_bandwidth_ceiling_is_twenty_percent_of_measured_wifi_capacity(self):
        policy = WebSearchPolicy()
        self.assertEqual(policy.bandwidth_limit_bytes_per_second(10_000_000), 2_000_000)

    def test_rejects_invalid_bandwidth_and_utility_values(self):
        policy = WebSearchPolicy()
        with self.assertRaises(ValueError):
            policy.bandwidth_limit_bytes_per_second(0)
        with self.assertRaises(ValueError):
            policy.evaluate(usefulness=1.1, work_product_units=1, elapsed_seconds=1,
                            downloaded_bytes=1, wifi_capacity_bytes_per_second=1000)

    def test_useful_larger_work_product_can_outweigh_baseline_latency_penalty(self):
        policy = WebSearchPolicy()
        small = policy.evaluate(usefulness=0.9, work_product_units=1, elapsed_seconds=12,
                                downloaded_bytes=1000, wifi_capacity_bytes_per_second=100_000)
        large = policy.evaluate(usefulness=0.9, work_product_units=20, elapsed_seconds=12,
                                downloaded_bytes=1000, wifi_capacity_bytes_per_second=100_000)
        self.assertGreater(large["reward"], small["reward"])
        self.assertGreater(large["reward"], 0)

    def test_exceeding_twenty_percent_bandwidth_gets_penalized(self):
        policy = WebSearchPolicy()
        within = policy.evaluate(usefulness=0.8, work_product_units=5, elapsed_seconds=3,
                                 downloaded_bytes=300_000, wifi_capacity_bytes_per_second=1_000_000)
        over = policy.evaluate(usefulness=0.8, work_product_units=5, elapsed_seconds=3,
                               downloaded_bytes=900_000, wifi_capacity_bytes_per_second=1_000_000)
        self.assertGreater(within["reward"], over["reward"])
        self.assertGreater(over["bandwidth_penalty"], 0)

    def test_long_sustained_near_cap_throughput_has_increasing_penalty(self):
        policy = WebSearchPolicy()
        short = policy.evaluate(usefulness=0.8, work_product_units=5, elapsed_seconds=10,
                                downloaded_bytes=1_900_000, wifi_capacity_bytes_per_second=1_000_000)
        long = policy.evaluate(usefulness=0.8, work_product_units=5, elapsed_seconds=120,
                               downloaded_bytes=22_800_000, wifi_capacity_bytes_per_second=1_000_000)
        self.assertGreater(long["sustained_cap_penalty"], short["sustained_cap_penalty"])
        self.assertGreater(short["sustained_cap_penalty"], 0)

    def test_output_is_pre_rounded_and_includes_reward_breakdown(self):
        result = WebSearchPolicy().evaluate(
            usefulness=0.75, work_product_units=3, elapsed_seconds=2.34,
            downloaded_bytes=1234, wifi_capacity_bytes_per_second=50_000,
        )
        self.assertEqual(result["observed_throughput_bytes_per_second"], 527)
        self.assertIn("reward", result)
        self.assertIn("latency_penalty", result)


if __name__ == "__main__":
    unittest.main()
