import tempfile
import unittest
from pathlib import Path

from src.self_reflection_worker import SelfReflectionWorker


class FakeLearner:
    def __init__(self): self.rows = []; self.weights = []; self.calls = []
    def learn(self, prompt, correction, **kwargs):
        self.rows.append((prompt, correction))
        self.weights.append(kwargs.get("learning_weight", 1.0))
        self.calls.append(dict(kwargs))
        return {"updated": True, "loss": 0.1}


class RejectingLearner(FakeLearner):
    def learn(self, prompt, correction, **kwargs):
        raise ValueError("correction contains characters outside the active tokenizer vocabulary")


class SelfReflectionWorkerTests(unittest.TestCase):
    def test_batch_seed_answer_is_used_then_correction_recheck_is_sequential(self):
        calls = []
        learner = FakeLearner()
        def infer(prompt):
            calls.append(prompt)
            return "1"
        worker = SelfReflectionWorker(infer, learner,
            [{"prompt": "Q", "completion": "1"}], max_updates_per_task=2)
        result = worker.run_task(0, initial_answer="0")
        self.assertTrue(result["correct"])
        self.assertEqual(result["attempts"][0]["answer"], "0")
        self.assertEqual(calls, ["Q"])

    def test_batch_seed_results_are_counted_and_then_corrected_in_worker_loop(self):
        holder = {}
        class StopAfterTwoCorrections(FakeLearner):
            def learn(self, prompt, correction, **kwargs):
                result = super().learn(prompt, correction)
                if len(self.rows) >= 2:
                    holder["worker"].stop()
                return result
        tasks = [
            {"prompt": "A", "completion": "1"},
            {"prompt": "B", "completion": "2"},
        ]
        batch_calls = []
        worker = SelfReflectionWorker(
            lambda prompt: {"A": "1", "B": "2"}[prompt],
            StopAfterTwoCorrections(), tasks, max_updates_per_task=1,
            infer_batch=lambda prompts: batch_calls.append(list(prompts)) or ["x", "x"],
        )
        holder["worker"] = worker
        worker.run_forever()
        self.assertEqual(batch_calls, [["A", "B"]])
        self.assertEqual(worker.stats["batch_size"], 2)
        self.assertEqual(worker.stats["tasks"], 2)
        self.assertEqual(worker.stats["correct"], 2)
        self.assertEqual(worker.stats["updates"], 2)
    def test_failed_batch_executor_is_disabled_after_safe_fallback(self):
        calls = {"batch": 0, "single": 0}
        class StopAfterFallback(FakeLearner):
            def learn(self, prompt, correction, **kwargs):
                result = super().learn(prompt, correction)
                calls["single"] += 1
                if calls["single"] >= 2:
                    holder["worker"].stop()
                return result
        holder = {}
        tasks = [{"prompt": "A", "completion": "1"}, {"prompt": "B", "completion": "2"}]
        def broken_batch(prompts):
            calls["batch"] += 1
            raise RuntimeError("GPU batch unavailable")
        worker = SelfReflectionWorker(
            lambda prompt: {"A": "0", "B": "0"}[prompt],
            StopAfterFallback(), tasks, max_updates_per_task=1, infer_batch=broken_batch,
        )
        holder["worker"] = worker
        worker.run_forever()
        self.assertEqual(calls["batch"], 1)
        self.assertIsNone(worker.infer_batch)
        self.assertIn("GPU batch unavailable", worker.stats["last_batch_error"])

    def test_worker_records_each_wrong_and_exact_attempt_in_cumulative_ledger(self):
        from src.learning_economy import LearningRewardLedger

        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            answers = iter(["0", "1"])
            worker = SelfReflectionWorker(
                lambda prompt: next(answers), FakeLearner(),
                [{"prompt": "Q", "completion": "1"}],
                max_updates_per_task=1, reward_ledger=ledger, cost_per_compute_second=0.0,
            )
            learner = FakeLearner()
            worker.learner = learner
            result = worker.run_task(0)
            state = ledger.snapshot()
            self.assertGreater(learner.weights[0], 1.0)
            self.assertTrue(result["correct"])
            self.assertEqual(state["balance"], 1.0)
            self.assertEqual(state["gross_profit"], 1.0)
            self.assertEqual(state["gross_loss"], 0.0)
            self.assertEqual(state["events"], 1)
            self.assertEqual(state["task_events"], 1)
            self.assertEqual(state["task_balance"], 1.0)
            self.assertEqual(state["task_correct"], 1)

    def test_task_progress_sums_error_reduction_across_all_attempts(self):
        from src.learning_economy import LearningRewardLedger

        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            answers = iter(["100", "20", "10"])
            worker = SelfReflectionWorker(
                lambda prompt: next(answers), FakeLearner(),
                [{"prompt": "Q", "completion": "10"}],
                max_updates_per_task=2, reward_ledger=ledger,
                cost_per_compute_second=0.0,
            )
            result = worker.run_task(0)
            event = ledger.snapshot()["task_last_event"]
            self.assertTrue(result["correct"])
            self.assertAlmostEqual(event["progress_delta"], 1.0)
            self.assertGreater(event["progress_ema"], 0.0)

    def test_nonconsecutive_recurrence_of_same_wrong_answer_is_penalized(self):
        import tempfile
        from pathlib import Path

        from src.learning_economy import LearningRewardLedger

        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            answers = iter(["100", "20", "100.0"])
            worker = SelfReflectionWorker(
                lambda prompt: next(answers), FakeLearner(),
                [{"prompt": "Q", "completion": "10"}],
                max_updates_per_task=2, reward_ledger=ledger,
                cost_per_compute_second=0.0,
            )
            result = worker.run_task(0)
            event = ledger.snapshot()["task_last_event"]
            self.assertFalse(result["correct"])
            self.assertEqual(event["same_error_count"], 1)
            self.assertAlmostEqual(event["repeat_penalty"], 0.05)

    def test_terminal_wrong_answer_is_penalized_once_after_retry_budget(self):
        from src.learning_economy import LearningRewardLedger

        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            worker = SelfReflectionWorker(
                lambda prompt: "0", FakeLearner(),
                [{"prompt": "Q", "completion": "1"}],
                max_updates_per_task=2, reward_ledger=ledger, cost_per_compute_second=0.0,
            )
            result = worker.run_task(0)
            state = ledger.snapshot()
            self.assertEqual(result["status"], "retry_limit")
            self.assertEqual(len(result["attempts"]), 3)
            self.assertEqual(state["gross_loss"], 1.0)
            self.assertEqual(state["events"], 1)
            self.assertEqual(state["balance"], -1.0)
            self.assertEqual(state["task_balance"], -1.0)
            self.assertEqual(state["task_events"], 1)

    def test_worker_records_inference_exceptions_as_losses_and_retries(self):
        from src.learning_economy import LearningRewardLedger

        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            calls = {"count": 0}
            def infer(prompt):
                calls["count"] += 1
                if calls["count"] == 1:
                    raise RuntimeError("transient backend failure")
                return "1"
            worker = SelfReflectionWorker(
                infer, FakeLearner(), [{"prompt": "Q", "completion": "1"}],
                reward_ledger=ledger, max_execution_retries=1, cost_per_compute_second=0.0,
            )
            result = worker.run_task(0)
            self.assertTrue(result["correct"])
            self.assertEqual(result["execution_failures"], 1)
            self.assertEqual(ledger.snapshot()["balance"], 1.0)
            self.assertEqual(ledger.snapshot()["gross_loss"], 0.0)
            self.assertEqual(ledger.snapshot()["gross_profit"], 1.0)
            self.assertEqual(ledger.snapshot()["task_balance"], 1.0)
            self.assertEqual(ledger.snapshot()["task_correct"], 1)


    def test_failed_learning_update_is_recorded_as_additional_loss(self):
        from src.learning_economy import LearningRewardLedger

        class BrokenLearner(FakeLearner):
            def learn(self, prompt, correction, **kwargs):
                raise RuntimeError("optimizer failure")

        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            worker = SelfReflectionWorker(
                lambda prompt: "0", BrokenLearner(),
                [{"prompt": "Q", "completion": "1"}], reward_ledger=ledger, cost_per_compute_second=0.0,
            )
            result = worker.run_task(0)
            self.assertEqual(result["status"], "learning_update_failed")
            self.assertEqual(ledger.snapshot()["gross_loss"], 1.0)
            self.assertEqual(ledger.snapshot()["balance"], -1.0)
            self.assertEqual(ledger.snapshot()["task_balance"], -1.0)
            self.assertEqual(ledger.snapshot()["task_count"], 1)

    def test_online_update_receives_spread_replay_examples(self):
        learner = FakeLearner()
        tasks = [{"prompt": f"Q{i}", "completion": str(i)} for i in range(12)]
        worker = SelfReflectionWorker(lambda prompt: "wrong", learner, tasks, max_updates_per_task=1)
        result = worker.run_task(4)
        self.assertEqual(result["status"], "retry_limit")
        replay = worker._replay_examples(4)
        self.assertEqual(len(replay), 8)
        self.assertNotIn({"prompt": "Q4", "completion": "4"}, replay)
        self.assertEqual(len({row["prompt"] for row in replay}), 8)

    def test_fast_evidence_weights_use_teacher_reliability_and_keep_replay_alignment(self):
        from src.foundations.learning.evidence_weighting import SourceReliabilityLedger

        ledger = SourceReliabilityLedger()
        for index in range(8):
            ledger.observe(
                "teacher-a::v1", f"a-{index}", correct=True, verifier_id="eval"
            )
            ledger.observe(
                "teacher-b::v1", f"b-{index}", correct=False, verifier_id="eval"
            )
        tasks = []
        for index in range(9):
            teacher = "teacher-a" if index % 2 == 0 else "teacher-b"
            tasks.append({
                "prompt": f"Q{index}",
                "completion": str(index),
                "teacher_artifact_id": f"artifact-{index}",
                "teacher_provenance": {
                    "teacher_id": teacher,
                    "model_version": "v1",
                },
                "validation": {"status": "passed", "validator": "external-eval"},
            })
        learner = FakeLearner()
        worker = SelfReflectionWorker(
            lambda prompt: "wrong", learner, tasks,
            max_updates_per_task=1,
            source_reliability_ledger=ledger,
        )
        worker.run_task(0)
        kwargs = learner.calls[0]
        weights = kwargs["evidence_weights"]
        self.assertEqual(len(weights), 9)
        self.assertGreater(weights[0], weights[1])
        self.assertAlmostEqual(sum(weights) / len(weights), 1.0, places=6)
        self.assertEqual(kwargs["replay_examples"][0]["prompt"], "Q1")

    def test_fast_evidence_weighting_is_inactive_without_a_source_ledger(self):
        learner = FakeLearner()
        tasks = [{
            "prompt": "Q",
            "completion": "1",
            "evidence": [{
                "evidence_id": "e1",
                "source_id": "teacher-a",
                "correlation_group": "family-a",
                "support": 1,
            }],
        }]
        worker = SelfReflectionWorker(
            lambda prompt: "wrong", learner, tasks, max_updates_per_task=1
        )
        worker.run_task(0)
        self.assertNotIn("evidence_weights", learner.calls[0])
        self.assertNotIn("verified_meta_examples", learner.calls[0])

    def test_meta_proxy_examples_are_verified_and_disjoint_from_update_batch(self):
        learner = FakeLearner()
        tasks = [
            {"prompt": f"Q{i}", "completion": str(i)}
            for i in range(12)
        ]
        worker = SelfReflectionWorker(
            lambda prompt: "wrong", learner, tasks, max_updates_per_task=1,
            enable_meta_weighting=True,
        )
        worker.run_task(4)
        call = learner.calls[0]
        replay = call["replay_examples"]
        proxy = call["verified_meta_examples"]
        self.assertEqual(len(replay), 8)
        self.assertEqual(len(proxy), 3)
        update_rows = {(tasks[4]["prompt"], tasks[4]["completion"])}
        update_rows.update((row["prompt"], row["completion"]) for row in replay)
        proxy_rows = {(row["prompt"], row["completion"]) for row in proxy}
        self.assertFalse(update_rows.intersection(proxy_rows))

    def test_learner_without_meta_api_keeps_legacy_replay_contract(self):
        class LegacyLearner:
            def __init__(self):
                self.replay = None

            def learn(self, prompt, correction, *, learning_weight=1.0, replay_examples=None):
                self.replay = replay_examples
                return {"updated": True}

        learner = LegacyLearner()
        tasks = [{"prompt": f"Q{i}", "completion": str(i)} for i in range(4)]
        worker = SelfReflectionWorker(lambda prompt: "wrong", learner, tasks, max_updates_per_task=1)
        result = worker.run_task(1)
        self.assertEqual(result["status"], "retry_limit")
        self.assertEqual(len(learner.replay), 3)

    def test_wrong_answer_is_corrected_and_rechecked_until_exact_match(self):
        attempts = {"n": 0}
        def infer(prompt):
            attempts["n"] += 1
            return "0" if attempts["n"] == 1 else "1"
        learner = FakeLearner()
        worker = SelfReflectionWorker(infer, learner, [{"prompt": "数値 1 に対して応答せよ。", "completion": "1"}], max_updates_per_task=2)
        result = worker.run_task(0)
        self.assertTrue(result["correct"])
        self.assertEqual(result["updates"], 1)
        self.assertEqual(learner.rows, [("数値 1 に対して応答せよ。", "1")])
        self.assertEqual(result["attempts"][-1]["answer"], "1")

    def test_unrepresentable_target_is_counted_and_not_learned(self):
        learner = RejectingLearner()
        worker = SelfReflectionWorker(lambda prompt: "?", learner,
            [{"prompt": "Q", "completion": "未登録"}], max_updates_per_task=2)
        result = worker.run_task(0)
        self.assertEqual(result["status"], "unrepresentable_target")
        self.assertEqual(result["updates"], 0)
        self.assertEqual(learner.rows, [])

    def test_retry_limit_prevents_unbounded_single_task_loop(self):
        learner = FakeLearner()
        worker = SelfReflectionWorker(lambda prompt: "0", learner,
            [{"prompt": "Q", "completion": "1"}], max_updates_per_task=2)
        result = worker.run_task(0)
        self.assertEqual(result["status"], "retry_limit")
        self.assertEqual(result["updates"], 2)
        self.assertEqual(len(result["attempts"]), 3)


    def test_compute_time_is_recorded_as_operational_cost_separately_from_reward(self):
        from src.learning_economy import LearningRewardLedger

        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            worker = SelfReflectionWorker(
                lambda prompt: "1", FakeLearner(),
                [{"prompt": "Q", "completion": "1"}],
                reward_ledger=ledger, cost_per_compute_second=1000.0,
            )
            result = worker.run_task(0)
            state = ledger.snapshot()
            self.assertTrue(result["correct"])
            self.assertEqual(state["reward_balance"], 1.0)
            self.assertGreater(state["total_cost"], 0.0)
            self.assertAlmostEqual(state["balance"], state["reward_balance"] - state["total_cost"])


if __name__ == "__main__": unittest.main()
