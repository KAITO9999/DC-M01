import tempfile
import unittest
from pathlib import Path

from src.forecast_visualizer import write_forecast_comparison_svg, write_forecast_svg
from src.learning_economy import LearningRewardLedger
from src.virtual_forecast import ForecastEngine


class LearningEconomyForecastTests(unittest.TestCase):
    def test_reward_and_operational_cost_are_accumulated_as_separate_channels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            ledger = LearningRewardLedger(path)
            state = ledger.record("verified", 1.0, cost=0.25)
            self.assertEqual(state["reward_balance"], 1.0)
            self.assertEqual(state["total_cost"], 0.25)
            self.assertEqual(state["balance"], 0.75)
            task_state = ledger.record_task("verified", 1.0, cost=0.25, correct=True)
            self.assertEqual(task_state["task_balance"], 0.75)
            self.assertEqual(state["gross_profit"] - state["gross_loss"], 0.75)
            self.assertEqual(LearningRewardLedger(path).snapshot()["balance"], 0.75)

    def test_v1_migration_does_not_invent_historical_operating_cost(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            path.write_text(json.dumps({
                "version": 1, "events": 2, "balance": 0.0,
                "gross_profit": 1.0, "gross_loss": 1.0,
                "wins": 1, "losses": 1, "last_event": {"outcome": "old"},
            }), encoding="utf-8")
            ledger = LearningRewardLedger(path)
            state = ledger.snapshot()
            self.assertEqual(state["version"], 6)
            self.assertEqual(state["reward_balance"], 0.0)
            self.assertEqual(state["total_cost"], 0.0)
            self.assertEqual(state["gross_reward"], 1.0)

    def test_probability_forecast_links_expected_accuracy_reward_and_compute_cost(self):
        current = {
            "version": 2, "events": 8, "balance": -7.0,
            "gross_profit": 0.0, "gross_loss": 7.0,
            "reward_balance": -5.0, "total_cost": 2.0,
            "gross_reward": 1.0, "gross_reward_loss": 6.0,
            "wins": 2, "losses": 6, "tasks": 10, "correct": 5,
        }
        original = dict(current)
        result = ForecastEngine().simulate(current, [
            {
                "success_probability": 0.8,
                "execution_failure_probability": 0.05,
                "correct_reward": 1.0, "wrong_reward": -0.5, "failure_reward": -1.0,
                "inference_cost": 0.10, "update_cost": 0.20, "context_cost": 0.05,
            },
            {"expected_reward": 0.4, "expected_updates": 2, "per_update_cost": 0.2},
        ])
        self.assertEqual(current, original)
        first = result["points"][1]
        self.assertAlmostEqual(first["expected_reward"], 0.675)
        self.assertAlmostEqual(first["expected_cost"], 0.35)
        self.assertAlmostEqual(first["balance"], -6.675)
        self.assertAlmostEqual(first["expected_accuracy"], 5.8 / 11.0)
        self.assertEqual(result["live_ledger_modified"], False)
        self.assertEqual(result["compact_curve"]["balance"], [p["balance"] for p in result["points"]])
        self.assertEqual(result["compact_curve"]["qat_reward_code"][1], first["qat_reward_code"])

    def test_task_account_forecast_supports_repetitions_without_mixing_legacy_attempt_balance(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            current = ledger.record_task("verified", 1.0, cost=0.2, correct=True)
            result = ForecastEngine().simulate(current, [{
                "success_probability": 0.7,
                "execution_failure_probability": 0.0,
                "correct_reward": 1.0,
                "wrong_reward": -1.0,
                "inference_cost": 0.1,
                "repetitions": 10,
            }])
            self.assertEqual(result["accounting_basis"], "terminal_task_reward_and_operating_cost_reported_separately")
            self.assertEqual(result["legacy_attempt_balance"], 0.0)
            self.assertEqual(result["projected_task_count"], 11)
            self.assertAlmostEqual(result["points"][1]["expected_reward"], 4.0)
            self.assertAlmostEqual(result["points"][1]["expected_cost"], 1.0)
            self.assertAlmostEqual(result["final"]["balance"], 3.8)
            self.assertEqual(result["compact_curve"]["repetitions"], [0, 10])

    def test_pre_v3_accuracy_can_seed_task_forecast_without_mixing_legacy_profit_loss(self):
        current = LearningRewardLedger(Path("/tmp/dc-m01-forecast-empty-ledger.json")).snapshot()
        current["baseline_task_count"] = 100
        current["baseline_correct"] = 51
        current["baseline_source"] = "legacy status"
        result = ForecastEngine().simulate(current, [{
            "success_probability": 0.6,
            "correct_reward": 1.0,
            "wrong_reward": -1.0,
            "cost": 0.04,
            "repetitions": 10,
        }])
        self.assertEqual(result["baseline_accuracy"], 0.51)
        self.assertEqual(result["baseline_task_count"], 100)
        self.assertEqual(result["projected_task_count"], 110)
        self.assertAlmostEqual(result["final"]["expected_accuracy"], 57 / 110)
        self.assertEqual(result["legacy_attempt_balance"], 0.0)


    def test_forecast_tracks_motivation_separately_from_operating_cost(self):
        engine = ForecastEngine()
        base = {
            "task_balance": -10000.0, "task_reward_balance": 0.0,
            "task_total_cost": 10000.0, "task_gross_profit": 0.0,
            "task_gross_loss": 10000.0, "task_events": 10,
            "task_count": 10, "task_correct": 9, "motivation_score": 20.0,
        }
        result = engine.simulate(base, [{
            "success_probability": 1.0,
            "execution_failure_probability": 0.0,
            "cost": 100000.0,
            "repetitions": 10,
        }])
        self.assertGreater(result["final"]["motivation_score"], base["motivation_score"])
        self.assertGreater(result["final"]["expected_motivation_reward"], 0.0)
        self.assertEqual(result["accounting_basis"],
                         "terminal_task_reward_and_operating_cost_reported_separately")
        self.assertEqual(result["assumptions"]["motivation_objective"],
                         "maximize verified motivation_score; operating cost does not reduce motivation reward or learning drive")
        self.assertIn("motivation_score", result["compact_curve"])

    def test_comparison_svg_contains_three_conditional_curves_and_separate_legacy_account(self):
        comparison = {
            "kind": "dc_m01_forecast_scenario_comparison",
            "measured_baseline": {
                "accuracy": 0.506, "break_even_accuracy": 0.519,
                "legacy_attempt_balance": -42000.0,
            },
            "x_new_tasks": [0, 30000, 60000],
            "balance_curves": {
                "conservative": [0.0, -500.0, 200.0],
                "moderate": [0.0, -500.0, 1000.0],
                "optimistic": [0.0, -500.0, 2000.0],
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = write_forecast_comparison_svg(comparison, Path(directory) / "comparison.svg")
            rendered = path.read_text(encoding="utf-8")
            self.assertIn("Conservative", rendered)
            self.assertIn("Moderate", rendered)
            self.assertIn("Optimistic", rendered)
            self.assertIn("Legacy per-attempt P/L=-42000.00", rendered)

    def test_svg_export_contains_all_three_detailed_curves_and_prediction_label(self):
        result = ForecastEngine().simulate(
            {"balance": -1.0, "gross_profit": 0.0, "gross_loss": 1.0, "events": 1},
            [{"success_probability": 0.7, "execution_failure_probability": 0.1, "cost": 0.2}],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = write_forecast_svg(result, Path(directory) / "forecast.svg")
            output = path.read_text(encoding="utf-8")
            self.assertIn("not measured outcome", output)
            self.assertIn("Net P/L balance", output)
            self.assertIn("Reward balance and operating cost", output)
            self.assertIn("Learning weight and expected accuracy", output)


if __name__ == "__main__":
    unittest.main()
