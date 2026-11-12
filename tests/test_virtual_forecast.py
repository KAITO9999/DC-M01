import unittest

from src.virtual_forecast import ForecastEngine


class VirtualForecastTests(unittest.TestCase):
    def test_forecast_is_pure_and_does_not_mutate_real_ledger(self):
        engine = ForecastEngine()
        current = {"balance": -10.0, "gross_profit": 2.0, "gross_loss": 12.0, "events": 14}
        result = engine.simulate(current, [
            {"expected_reward": 0.8, "cost": 0.1},
            {"expected_reward": -0.5, "cost": 0.1},
        ])
        self.assertEqual(current["balance"], -10.0)
        self.assertEqual(result["points"][0]["balance"], -10.0)
        self.assertAlmostEqual(result["points"][1]["balance"], -9.3)
        self.assertAlmostEqual(result["points"][2]["balance"], -9.9)
        self.assertEqual(result["points"][2]["qat_reward_code"], 1)

    def test_compact_curve_and_detailed_curve_share_the_same_projection(self):
        result = ForecastEngine().simulate(
            {"balance": 0.0, "gross_profit": 0.0, "gross_loss": 0.0, "events": 0},
            [{"expected_reward": 1.0}, {"expected_reward": 0.5}],
        )
        self.assertEqual(result["compact_curve"]["balance"], [0.0, 1.0, 1.5])
        self.assertEqual(result["compact_curve"]["learning_weight"],
                         [p["learning_weight"] for p in result["points"]])
        self.assertGreater(result["points"][1]["learning_weight"], 1.0) if result["points"][1]["balance"] < 0 else None

    def test_invalid_scenarios_are_rejected(self):
        with self.assertRaises(ValueError):
            ForecastEngine().simulate({"balance": 0}, [{"expected_reward": 2.0}])


if __name__ == "__main__":
    unittest.main()
