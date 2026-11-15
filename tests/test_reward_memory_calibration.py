import math
import random
import statistics
import tempfile
import unittest
from pathlib import Path

from src.adaptive_core import AdaptiveMemory
from src.context_compression import query_aware_trim
from src.learning_economy import LearningRewardLedger
from src.learning_memory import ContextMemoryRegion
from src.reward import answer_error_key, progress_between_answers


class RewardCalibrationTests(unittest.TestCase):
    def test_accuracy_ema_keeps_task_reward_negative_below_quality_target(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            wrong = ledger.record_task("wrong", -1.0, correct=False)
            self.assertLess(wrong["task_last_event"]["motivation_reward"], 0.0)
            self.assertLess(wrong["task_last_event"]["accuracy_ema"], 0.95)

    def test_progress_is_a_separate_signal_and_does_not_turn_wrong_answer_positive(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            state = ledger.record_task(
                "improved_but_wrong", -0.5, correct=False,
                progress_delta=0.4, same_error_count=0,
            )
            event = state["task_last_event"]
            self.assertGreater(event["progress_delta"], 0.0)
            self.assertLess(event["motivation_reward"], 0.0)

    def test_only_same_repeated_error_increases_repeat_penalty(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            first = ledger.record_task("wrong", -0.5, correct=False, same_error_count=0)
            second = ledger.record_task("different_wrong", -0.5, correct=False, same_error_count=0)
            repeated = ledger.record_task("same_wrong_again", -0.5, correct=False, same_error_count=2)
            self.assertEqual(first["task_last_event"]["repeat_penalty"], 0.0)
            self.assertEqual(second["task_last_event"]["repeat_penalty"], 0.0)
            self.assertGreater(repeated["task_last_event"]["repeat_penalty"], 0.0)

    def test_monte_carlo_margin_requires_near_perfect_accuracy(self):
        alpha = LearningRewardLedger.ACCURACY_EMA_ALPHA
        target = LearningRewardLedger.REWARD_TARGET_ACCURACY
        self.assertEqual(alpha, 0.10)
        self.assertEqual(target, 0.99995)
        means = {}
        for true_accuracy in (0.95, 0.98, 0.99, 1.0):
            episode_means = []
            for episode in range(240):
                rng = random.Random(20261104 + episode)
                ema = 0.5
                total_reward = 0.0
                reward_count = 0
                for step in range(2000):
                    correct = true_accuracy == 1.0 or rng.random() < true_accuracy
                    ema = alpha * int(correct) + (1.0 - alpha) * ema
                    if step >= 400:
                        total_reward += LearningRewardLedger._performance_margin_reward(ema)
                        reward_count += 1
                episode_means.append(total_reward / reward_count)
            means[true_accuracy] = statistics.mean(episode_means)
        self.assertLess(means[0.95], -0.90)
        self.assertLess(means[0.98], -0.50)
        self.assertGreater(means[0.99], -0.10)
        self.assertLess(means[0.99], 0.0)
        self.assertAlmostEqual(means[1.0], 1.0, places=8)
        self.assertLess(
            math.ceil(math.log((1.0 - target) / (1.0 - 0.5)) / math.log(1.0 - alpha)),
            90,
        )

    def test_ema_alpha_and_target_are_exposed_in_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            state = ledger.record_task("correct", 1.0, correct=True)
            self.assertAlmostEqual(state["accuracy_ema"], 0.55)
            self.assertEqual(state["reward_target_accuracy"], 0.99995)


class MemoryPolicyTests(unittest.TestCase):
    def test_japanese_query_terms_retain_relevant_paragraphs(self):
        source = (
            "天気予報と明日の気温についての記録です。\n\n"
            "チャンク処理の遅延読み込みでは初期スパイクを抑制します。\n\n"
            "音声出力は別系統で管理します。"
        )
        trimmed, report = query_aware_trim(source, "チャンク処理 遅延読み込み", keep_ratio=0.25)
        self.assertIn("チャンク処理", trimmed)
        self.assertNotIn("天気予報", trimmed)
        self.assertTrue(report["lossy"])

    def test_query_trim_never_drops_fenced_code(self):
        code = "~~~python\ncritical_value = 712\n~~~"
        source = "Unrelated explanation paragraph.\n\n" + code + "\n\nOther unrelated note."
        trimmed, _ = query_aware_trim(source, "unrelated", keep_ratio=0.1)
        self.assertIn(code, trimmed)

    def test_context_region_eviction_prefers_verified_important_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            region = ContextMemoryRegion(Path(directory) / "contexts", capacity=3)
            valuable = region.append(
                "important durable method",
                metadata={"importance": 1.0, "outcome_score": 1.0, "task_family": "coding"},
                timestamp=1.0,
            )
            region.append("low value note one", metadata={"importance": 0.0, "outcome_score": -1.0}, timestamp=2.0)
            region.append("low value note two", metadata={"importance": 0.0, "outcome_score": -1.0}, timestamp=3.0)
            region.append("new low value note", metadata={"importance": 0.0, "outcome_score": -1.0}, timestamp=4.0)
            self.assertIsNotNone(region.inspect(valuable["id"]))

    def test_context_retrieval_ranks_query_relevance_not_just_recency(self):
        with tempfile.TemporaryDirectory() as directory:
            region = ContextMemoryRegion(Path(directory) / "contexts", capacity=5)
            relevant = region.append(
                "データベースの再試行回数は3回までに制限する",
                metadata={"task_family": "coding", "importance": 0.8},
                timestamp=1.0,
            )
            region.append(
                "天気予報と休日の予定について",
                metadata={"task_family": "coding", "importance": 0.8},
                timestamp=99.0,
            )
            found = region.retrieve_recent(task_family="coding", query="データベース 再試行", limit=1)
            self.assertEqual(found[0]["id"], relevant["id"])

    def test_context_retrieval_score_is_independent_of_record_age(self):
        with tempfile.TemporaryDirectory() as directory:
            region = ContextMemoryRegion(Path(directory) / "contexts", capacity=4)
            old = region.append(
                "same coding context with bounded retry",
                metadata={"task_family": "coding", "importance": 0.8, "outcome_score": 0.5},
                timestamp=1.0,
            )
            new = region.append(
                "same coding context with bounded retry",
                metadata={"task_family": "coding", "importance": 0.8, "outcome_score": 0.5},
                timestamp=1_000_000_000.0,
            )
            rows = region.retrieve_recent(task_family="coding", query="bounded retry", limit=2)
            by_id = {row["id"]: row for row in rows}
            self.assertEqual(by_id[old["id"]]["retrieval_score"], by_id[new["id"]]["retrieval_score"])

    def test_context_access_cost_is_separate_from_learning_outcome(self):
        with tempfile.TemporaryDirectory() as directory:
            region = ContextMemoryRegion(Path(directory) / "contexts")
            handle = region.append("useful context")
            region.read(handle["id"])
            observed = region.observe_outcome(handle["id"], 0.8)
            self.assertAlmostEqual(observed["net_score"], 0.8)
            self.assertGreater(observed["context_access_penalty"], 0.0)
            self.assertLess(observed["resource_adjusted_score"], 0.8)
            self.assertAlmostEqual(observed["outcome_ema"], 0.8)
            second = region.observe_outcome(handle["id"], -0.8)
            self.assertAlmostEqual(second["outcome_ema"], 0.48)
            self.assertEqual(second["outcome_samples"], 2)
            self.assertAlmostEqual(region.inspect(handle["id"])["metadata"]["outcome_score"], 0.48)

    def test_core_memories_are_not_evicted_by_active_capacity(self):
        memory = AdaptiveMemory(capacity=1, archive_capacity=4)
        memory.write("core", "must remain active", importance=1.0, reward=1.0,
                     retention_class="core")
        with self.assertRaises(MemoryError):
            memory.write("second_core", "cannot displace core", importance=1.0,
                         reward=1.0, retention_class="core")
        self.assertEqual(memory.inspect("core")["value"], "must remain active")
        self.assertIsNone(memory.inspect("second_core"))

    def test_archive_retention_prunes_low_utility_before_valuable_records(self):
        memory = AdaptiveMemory(capacity=1, archive_capacity=1)
        memory.write("valuable", "high value", importance=0.95, reward=0.9)
        memory.write("weak", "low value", importance=0.1, reward=-0.9)
        memory.write("medium", "medium value", importance=0.4, reward=0.2)
        found = {row["key"]: row for row in memory.retrieve(now=3, top_k=5)}
        self.assertIn("valuable", found)
        self.assertIn("medium", found)
        self.assertNotIn("weak", found)
        self.assertTrue(found["medium"]["archived"])

    def test_capacity_reconfiguration_rolls_back_when_core_records_cannot_fit(self):
        memory = AdaptiveMemory(capacity=2, archive_capacity=2)
        memory.write("core_a", "A", retention_class="core")
        memory.write("core_b", "B", retention_class="core")
        with self.assertRaises(MemoryError):
            memory.reconfigure_capacity(capacity=1, archive_capacity=1)
        self.assertEqual(memory.capacity, 2)
        self.assertEqual(memory.size, 2)
        self.assertEqual(memory.inspect("core_a")["value"], "A")
        self.assertEqual(memory.inspect("core_b")["value"], "B")

    def test_archive_retrieval_is_available_without_manual_restore(self):
        memory = AdaptiveMemory(capacity=2, archive_capacity=4)
        memory.write("archived_fact", "useful archived fact", importance=0.9,
                     reward=0.9, work_units=10)
        memory.compress("archived_fact")
        matches = memory.retrieve(now=10.0, top_k=5)
        archived = next(row for row in matches if row["key"] == "archived_fact")
        self.assertTrue(archived["archived"])
        self.assertEqual(archived["value"], "useful archived fact")


class ProgressSignalTests(unittest.TestCase):
    def test_error_key_normalizes_numeric_format_and_harmless_text_spacing(self):
        self.assertEqual(answer_error_key("12"), answer_error_key("12.0"))
        self.assertEqual(answer_error_key("-0"), answer_error_key("0.000"))
        self.assertEqual(answer_error_key("  Wrong   ANSWER "), answer_error_key("wrong answer"))
        self.assertNotEqual(answer_error_key("wrong A"), answer_error_key("wrong B"))

    def test_progress_delta_detects_movement_toward_ground_truth(self):
        self.assertGreater(progress_between_answers("75", "8", "7"), 0.0)
        self.assertLess(progress_between_answers("8", "75", "7"), 0.0)
        self.assertEqual(progress_between_answers(None, "75", "7"), 0.0)


if __name__ == "__main__":
    unittest.main()
