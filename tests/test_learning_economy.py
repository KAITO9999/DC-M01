import json
import multiprocessing
import tempfile
import unittest
from pathlib import Path

from src.learning_economy import LearningRewardLedger


def _record_tasks_in_process(path: str, correct: bool, count: int) -> None:
    ledger = LearningRewardLedger(path)
    for _ in range(count):
        ledger.record_task("correct" if correct else "wrong", 1.0 if correct else -1.0, correct=correct)


class LearningRewardLedgerTests(unittest.TestCase):
    def test_profit_and_loss_accumulate_without_zero_centering(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "learning_economy.json"
            ledger = LearningRewardLedger(path)
            first = ledger.record("wrong", -1.0)
            second = ledger.record("exact", 1.0)
            third = ledger.record("execution_error", -1.0)

            self.assertEqual(first["balance"], -1.0)
            self.assertEqual(second["balance"], 0.0)
            self.assertEqual(third["balance"], -1.0)
            self.assertEqual(third["gross_profit"], 1.0)
            self.assertEqual(third["gross_loss"], 2.0)
            self.assertEqual(third["events"], 3)

    def test_reward_drive_increases_learning_effort_as_deficit_grows(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "learning_economy.json")
            baseline = ledger.learning_weight()
            self.assertEqual(baseline, 1.25)
            ledger.record("legacy_wrong", -100.0)
            self.assertEqual(ledger.learning_weight(), baseline)
            ledger.record_task("wrong_task", -1.0, correct=False)
            pressured = ledger.learning_weight()
            self.assertGreater(pressured, baseline)
            ledger.record_task("exact_task", 1.0, correct=True)
            recovered = ledger.learning_weight()
            self.assertLess(recovered, pressured)
            self.assertLessEqual(recovered, 1.5)

    def test_monetary_loss_does_not_act_as_unbounded_motivation_signal(self):
        with tempfile.TemporaryDirectory() as directory:
            huge_loss = LearningRewardLedger(Path(directory) / "huge.json")
            ordinary_loss = LearningRewardLedger(Path(directory) / "ordinary.json")
            huge_loss.record_task("wrong", -2083.0, correct=False)
            ordinary_loss.record_task("wrong", -1.0, correct=False)
            self.assertEqual(huge_loss.learning_weight(), ordinary_loss.learning_weight())
            self.assertGreater(huge_loss.learning_weight(), 1.25)
            self.assertLessEqual(huge_loss.learning_weight(), 1.5)

    def test_sustained_verified_failures_reach_bounded_learning_pressure(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "learning_economy.json")
            for _ in range(20):
                state = ledger.record_task("wrong", -1.0, correct=False)
            self.assertEqual(state["learning_weight"], 1.5)

    def test_agent_reward_is_saved_as_four_level_qat_code(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "learning_economy.json")
            state = ledger.record("near_wrong", -0.5)
            self.assertEqual(state["last_event"]["agent_reward_level"], -0.5)
            self.assertEqual(state["last_event"]["qat_reward_code"], 1)

    def test_balance_persists_across_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "learning_economy.json"
            LearningRewardLedger(path).record("wrong", -2.5)
            restored = LearningRewardLedger(path)
            self.assertEqual(restored.snapshot()["balance"], -2.5)
            self.assertEqual(restored.snapshot()["events"], 1)


    def test_inconsistent_profit_loss_snapshot_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "learning_economy.json"
            path.write_text(json.dumps({
                "version": 1, "events": 2, "balance": 0.0,
                "gross_profit": 1.0, "gross_loss": 0.0,
                "wins": 1, "losses": 1, "last_event": None,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "balance"):
                LearningRewardLedger(path)

    def test_v1_ledger_migrates_without_inventing_cost_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "learning_economy.json"
            path.write_text(json.dumps({
                "version": 1, "events": 2, "balance": -1.0,
                "gross_profit": 1.0, "gross_loss": 2.0,
                "wins": 1, "losses": 1, "last_event": {"outcome": "legacy"},
            }), encoding="utf-8")
            migrated = LearningRewardLedger(path).snapshot()
            self.assertEqual(migrated["version"], 6)
            self.assertEqual(migrated["reward_balance"], -1.0)
            self.assertEqual(migrated["total_cost"], 0.0)
            self.assertEqual(migrated["balance"], -1.0)

    def test_v2_migration_preserves_attempt_history_and_starts_separate_task_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            path.write_text(json.dumps({
                "version": 2, "events": 3, "balance": -2.0,
                "gross_profit": 1.0, "gross_loss": 3.0,
                "reward_balance": -1.5, "total_cost": 0.5,
                "gross_reward": 1.0, "gross_reward_loss": 2.5,
                "wins": 1, "losses": 2, "last_event": {"outcome": "old_attempt"},
            }), encoding="utf-8")
            state = LearningRewardLedger(path).snapshot()
            self.assertEqual(state["version"], 6)
            self.assertEqual(state["balance"], -2.0)
            self.assertEqual(state["task_balance"], 0.0)
            self.assertEqual(state["task_count"], 0)
            self.assertEqual(state["attempt_accounting_mode"], "per_attempt_legacy")

    def test_v4_migration_derives_accuracy_ema_without_inventing_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            source = LearningRewardLedger(path)
            for index in range(10):
                source.record_task(
                    "correct" if index < 7 else "wrong",
                    1.0 if index < 7 else -1.0,
                    correct=index < 7,
                )
            state = json.loads(path.read_text(encoding="utf-8"))
            state["version"] = 4
            state.pop("accuracy_ema")
            state.pop("progress_ema")
            path.write_text(json.dumps(state), encoding="utf-8")
            migrated = LearningRewardLedger(path).snapshot()
            self.assertEqual(migrated["version"], 6)
            self.assertAlmostEqual(migrated["accuracy_ema"], 0.7)
            self.assertEqual(migrated["progress_ema"], 0.0)

    def test_task_ledger_records_one_terminal_reward_and_total_cost_per_task(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            state = ledger.record_task("verified", 1.0, cost=0.2, correct=True)
            state = ledger.record_task("retry_limit", -1.0, cost=0.1, correct=False)
            self.assertEqual(state["task_events"], 2)
            self.assertEqual(state["task_count"], 2)
            self.assertEqual(state["task_correct"], 1)
            self.assertAlmostEqual(state["task_balance"], -0.3)
            self.assertEqual(state["task_accuracy"], 0.5)
            self.assertEqual(state["task_gross_profit"], 0.8)
            self.assertEqual(state["task_gross_loss"], 1.1)

    def test_cost_only_event_is_counted_as_net_loss_and_keeps_reward_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            ledger.record("correct", 1.0, cost=0.25)
            state = ledger.record("overhead", 0.0, cost=0.5)
            self.assertEqual(state["reward_balance"], 1.0)
            self.assertEqual(state["total_cost"], 0.75)
            self.assertEqual(state["balance"], 0.25)
            self.assertEqual(state["events"], 2)
            self.assertEqual(state["wins"], 1)
            self.assertEqual(state["losses"], 1)


    def test_motivation_reward_accelerates_with_accuracy_and_correct_streak(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            rewards = []
            for _ in range(200):
                state = ledger.record_task("verified", 1.0, cost=100.0, correct=True)
                rewards.append(state["task_last_event"]["motivation_reward"])
            self.assertGreater(rewards[-1], rewards[0])
            self.assertGreater(state["motivation_score"], 0.0)
            self.assertEqual(state["correct_streak"], 200)
            self.assertEqual(state["best_correct_streak"], 200)
            self.assertEqual(state["cost_role"], "diagnostic_only_not_a_reward_budget")
            self.assertEqual(state["reward_target_accuracy"], 0.99995)
            self.assertEqual(state["accuracy_ema_alpha"], 0.10)
            self.assertGreater(rewards[-1], 0.0)

    def test_only_identical_repeated_wrong_answers_receive_extra_penalty(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            for _ in range(5):
                ledger.record_task("verified", 1.0, correct=True)
            first_wrong = ledger.record_task("wrong_a", -1.0, correct=False)
            self.assertEqual(first_wrong["task_last_event"]["repeat_penalty"], 0.0)
            different_wrong = ledger.record_task("wrong_b", -1.0, correct=False)
            self.assertEqual(different_wrong["task_last_event"]["repeat_penalty"], 0.0)
            repeated_wrong = ledger.record_task(
                "wrong_b_again", -1.0, correct=False, same_error_count=1
            )
            self.assertAlmostEqual(repeated_wrong["task_last_event"]["repeat_penalty"], 0.05)
            self.assertEqual(repeated_wrong["task_last_event"]["same_error_count"], 1)
            self.assertEqual(repeated_wrong["correct_streak"], 0)
            self.assertEqual(repeated_wrong["incorrect_streak"], 3)
            self.assertEqual(repeated_wrong["best_correct_streak"], 5)
            self.assertGreater(repeated_wrong["reward_drive"], 1.0)

    def test_same_error_penalty_is_bounded_and_does_not_escalate_for_unrelated_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            no_repeat = ledger.record_task("wrong_a", -1.0, correct=False, same_error_count=0)
            one_repeat = ledger.record_task("wrong_a_again", -1.0, correct=False, same_error_count=1)
            many_repeats = ledger.record_task("wrong_a_many", -1.0, correct=False, same_error_count=100)
            self.assertEqual(no_repeat["task_last_event"]["repeat_penalty"], 0.0)
            self.assertAlmostEqual(one_repeat["task_last_event"]["repeat_penalty"], 0.05)
            self.assertAlmostEqual(many_repeats["task_last_event"]["repeat_penalty"], 0.20)

    def test_operating_cost_does_not_change_reward_drive(self):
        with tempfile.TemporaryDirectory() as directory:
            a = LearningRewardLedger(Path(directory) / "a.json")
            b = LearningRewardLedger(Path(directory) / "b.json")
            for ledger, cost in ((a, 0.0), (b, 1_000_000.0)):
                ledger.record_task("verified", 1.0, cost=cost, correct=True)
                ledger.record_task("wrong", -1.0, cost=cost, correct=False)
            self.assertEqual(a.reward_drive(), b.reward_drive())
            self.assertEqual(a.snapshot()["motivation_score"], b.snapshot()["motivation_score"])

    def test_v3_migration_preserves_existing_task_account_and_adds_empty_streak_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            state = LearningRewardLedger(path)._empty()
            state["version"] = 3
            for key in ("motivation_score", "correct_streak", "incorrect_streak",
                        "best_correct_streak", "best_incorrect_streak"):
                state.pop(key)
            state["task_events"] = state["task_count"] = 2
            state["task_correct"] = 1
            state["task_reward_balance"] = 0.0
            state["task_total_cost"] = 0.2
            state["task_balance"] = -0.2
            state["task_gross_profit"] = 0.8
            state["task_gross_loss"] = 1.0
            state["task_wins"] = state["task_losses"] = 1
            path.write_text(json.dumps(state), encoding="utf-8")
            migrated = LearningRewardLedger(path).snapshot()
            self.assertEqual(migrated["version"], 6)
            self.assertEqual(migrated["task_count"], 2)
            self.assertEqual(migrated["task_correct"], 1)
            self.assertEqual(migrated["motivation_score"], 0.0)
            self.assertEqual(migrated["correct_streak"], 0)

    def test_verified_earned_credit_only_accumulates_from_host_marked_correct_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            ledger.record("generic positive event", 10.0)
            self.assertEqual(ledger.verified_earned_credit(), 0.0)
            ledger.record_task("incorrect but progress", 3.0, correct=False)
            self.assertEqual(ledger.verified_earned_credit(), 0.0)
            ledger.record_task("externally verified success", 2.0, correct=True)
            self.assertEqual(ledger.verified_earned_credit(), 2.0)

    def test_v5_migration_does_not_infer_verified_credit_from_aggregate_rewards(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            state = LearningRewardLedger(path)._empty()
            state["version"] = 5
            state["task_gross_reward"] = 500.0
            state["task_reward_balance"] = 500.0
            state["task_balance"] = 500.0
            state["task_gross_profit"] = 500.0
            path.write_text(json.dumps(state), encoding="utf-8")
            migrated = LearningRewardLedger(path).snapshot()
            self.assertEqual(migrated["version"], 6)
            self.assertEqual(migrated["task_verified_earned_credit"], 0.0)

    def test_corrupt_state_is_not_silently_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "learning_economy.json"
            path.write_text("{broken", encoding="utf-8")
            with self.assertRaises(ValueError):
                LearningRewardLedger(path)

    def test_separate_processes_do_not_lose_ledger_updates(self):
        if "fork" not in multiprocessing.get_all_start_methods():
            self.skipTest("requires POSIX fork process context")
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "ledger.json")
            context = multiprocessing.get_context("fork")
            workers = [
                context.Process(target=_record_tasks_in_process, args=(path, True, 8)),
                context.Process(target=_record_tasks_in_process, args=(path, False, 8)),
            ]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(20)
            self.assertEqual([worker.exitcode for worker in workers], [0, 0])
            state = LearningRewardLedger(path).snapshot()
            self.assertEqual(state["task_count"], 16)
            self.assertEqual(state["task_correct"], 8)
            self.assertEqual(state["task_reward_balance"], 0.0)

    def test_independent_ledger_instances_do_not_overwrite_each_others_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            first = LearningRewardLedger(path)
            second = LearningRewardLedger(path)
            first.record_task("correct", 1.0, correct=True)
            second.record_task("wrong", -1.0, correct=False)
            state = LearningRewardLedger(path).snapshot()
            self.assertEqual(state["task_count"], 2)
            self.assertEqual(state["task_correct"], 1)
            self.assertEqual(state["task_reward_balance"], 0.0)
            self.assertEqual(state["correct_streak"], 0)
            self.assertEqual(state["incorrect_streak"], 1)


if __name__ == "__main__":
    unittest.main()
