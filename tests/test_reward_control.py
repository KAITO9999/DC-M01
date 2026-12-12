import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.reward_control import (
    RewardCurveController,
    RewardReserve,
    conservative_update_decision,
    progress_reward_from_potential,
)


class ProgressRewardTests(unittest.TestCase):
    def test_progress_reward_is_nonnegative_and_floored_at_zero(self):
        improvement = progress_reward_from_potential(0.2, 0.8)
        regression = progress_reward_from_potential(0.8, 0.2)
        self.assertGreater(improvement["progress_reward"], 0.0)
        self.assertEqual(regression["progress_reward"], 0.0)
        self.assertGreaterEqual(regression["progress_reward"], 0.0)

    def test_first_observation_has_no_target_derived_bonus(self):
        self.assertEqual(progress_reward_from_potential(None, 0.9)["progress_reward"], 0.0)

    def test_invalid_potential_is_rejected(self):
        with self.assertRaises(ValueError):
            progress_reward_from_potential(0.2, 1.1)


class ConservativeUpdateTests(unittest.TestCase):
    def setUp(self):
        self.reference = {
            "valid_exact_matches": 18,
            "valid_total_reward": 0.75,
            "valid_loss": 0.14,
        }

    def test_rejects_exact_accuracy_regression(self):
        candidate = {**self.reference, "valid_exact_matches": 17, "valid_total_reward": 0.95}
        result = conservative_update_decision(self.reference, candidate)
        self.assertFalse(result["accepted"])
        self.assertIn("exact_matches", result["regressions"])

    def test_rejects_invalid_exact_counts_and_negative_validation_loss(self):
        for exact in (True, 1.5, -1):
            with self.subTest(exact=exact), self.assertRaises(ValueError):
                conservative_update_decision(self.reference, {**self.reference, "valid_exact_matches": exact})
        with self.assertRaises(ValueError):
            conservative_update_decision(self.reference, {**self.reference, "valid_loss": -0.01})

    def test_accepts_non_regressing_verified_improvement(self):
        candidate = {**self.reference, "valid_total_reward": 0.80}
        result = conservative_update_decision(self.reference, candidate)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["reason"], "verified_non_regressing_improvement")

    def test_rejects_raw_spike_when_smoothed_reward_regresses(self):
        reference = {
            **self.reference,
            "valid_smoothed_reward": 0.70,
        }
        candidate = {
            **self.reference,
            "valid_total_reward": 0.99,
            "valid_smoothed_reward": 0.60,
        }
        result = conservative_update_decision(reference, candidate)
        self.assertFalse(result["accepted"])
        self.assertIn("smoothed_reward", result["regressions"])


class RewardCurveControllerTests(unittest.TestCase):
    def test_detects_large_drop_and_reduces_learning_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(
                Path(tmp) / "curve.json",
                dataset_fingerprint="dataset-a",
                warmup=3,
                absolute_drop_floor=0.01,
            )
            for _ in range(4):
                controller.observe(0.759, sample_count=20)
            result = controller.observe(0.6945, sample_count=20)
            self.assertTrue(result["anomaly"])
            self.assertLess(result["learning_rate_scale"], 1.0)
            self.assertEqual(result["drop_threshold"], 0.0375)

    def test_detects_large_spike_and_reduces_learning_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(
                Path(tmp) / "curve.json", dataset_fingerprint="dataset",
                warmup=3, absolute_drop_floor=0.01,
            )
            for _ in range(4):
                controller.observe(0.759, sample_count=20)
            result = controller.observe(0.95, sample_count=20)
            self.assertTrue(result["anomaly"])
            self.assertEqual(result["anomaly_direction"], "spike")
            self.assertTrue(result["reward_spike"])
            self.assertLess(result["learning_rate_scale"], 1.0)

    def test_curve_observation_rejects_boolean_and_invalid_sample_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(Path(tmp) / "curve.json", dataset_fingerprint="dataset")
            for invalid in (True, "0.5"):
                with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                    controller.observe(invalid)
            with self.assertRaises(ValueError):
                controller.observe(float("nan"))
            for invalid_count in (True, 1.5):
                with self.subTest(invalid_count=invalid_count), self.assertRaises(TypeError):
                    controller.observe(0.5, sample_count=invalid_count)
            for invalid_count in (0, -1):
                with self.subTest(invalid_count=invalid_count), self.assertRaises(ValueError):
                    controller.observe(0.5, sample_count=invalid_count)
            for invalid_epoch in (True, 1.5):
                with self.subTest(invalid_epoch=invalid_epoch), self.assertRaises(TypeError):
                    controller.observe(0.5, epoch=invalid_epoch)
            with self.assertRaises(ValueError):
                controller.observe(0.5, epoch=-1)

    def test_preview_reward_matches_next_ema_without_mutating_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(Path(tmp) / "curve.json", dataset_fingerprint="dataset")
            controller.observe(0.5, sample_count=20)
            before = dict(controller.state)
            preview = controller.preview_reward(1.0)
            self.assertAlmostEqual(preview, 0.6)
            self.assertEqual(controller.state, before)

    def test_rejected_policy_update_reduces_next_learning_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(Path(tmp) / "curve.json", dataset_fingerprint="dataset")
            self.assertEqual(controller.register_rejected_update(), 0.5)
            self.assertEqual(controller.register_rejected_update(), 0.25)
            self.assertEqual(controller.register_rejected_update(), 0.25)

    def test_repeated_anomalies_do_not_inflate_their_own_detection_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(
                Path(tmp) / "curve.json", dataset_fingerprint="dataset", warmup=3,
                absolute_drop_floor=0.01,
            )
            for _ in range(4):
                controller.observe(0.8, sample_count=20)
            results = [controller.observe(0.7, sample_count=20) for _ in range(4)]
            self.assertTrue(all(item["anomaly"] for item in results))
            self.assertLess(controller.state["variance"], 1e-10)
            self.assertEqual(controller.state["lr_scale"], 0.25)

    def test_baseline_persists_across_controller_instances(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "curve.json"
            first = RewardCurveController(path, dataset_fingerprint="dataset-a")
            self.assertAlmostEqual(first.update_rollout_baseline(-0.5), -0.5)
            self.assertAlmostEqual(first.update_rollout_baseline(0.5), -0.4)
            second = RewardCurveController(path, dataset_fingerprint="dataset-a")
            self.assertAlmostEqual(second.rollout_baseline(), -0.4)

    def test_progress_reward_balance_never_decreases_and_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "curve.json"
            controller = RewardCurveController(path, dataset_fingerprint="dataset")
            first = controller.observe_progress(0.3, key="task")
            lower = controller.observe_progress(0.2, key="task")
            higher = controller.observe_progress(0.6, key="task")
            same = controller.observe_progress(0.4, key="task")
            self.assertAlmostEqual(first["progress_reward"], 0.015)
            self.assertEqual(lower["progress_reward"], first["progress_reward"])
            self.assertEqual(lower["progress_reward_delta"], 0.0)
            self.assertAlmostEqual(higher["progress_reward"], 0.03)
            self.assertAlmostEqual(higher["progress_reward_delta"], 0.015)
            self.assertEqual(same["progress_reward"], higher["progress_reward"])
            self.assertEqual(same["progress_reward_delta"], 0.0)
            restored = RewardCurveController(path, dataset_fingerprint="dataset")
            self.assertEqual(
                restored.observe_progress(0.1, key="task")["progress_reward"],
                higher["progress_reward"],
            )
            self.assertGreaterEqual(restored.state["progress_reserves"]["task"]["progress_reward_balance"], 0.0)

    def test_preview_and_rollout_baseline_reject_non_numeric_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(Path(tmp) / "curve.json", dataset_fingerprint="dataset")
            for value in (True, "0.5"):
                with self.subTest(value=value), self.assertRaises(TypeError):
                    controller.preview_reward(value)
                with self.subTest(value=value), self.assertRaises(TypeError):
                    controller.update_rollout_baseline(value)

    def test_progress_reserve_key_count_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(
                Path(tmp) / "curve.json", dataset_fingerprint="dataset", max_progress_keys=2
            )
            controller.observe_progress(0.2, key="first")
            controller.observe_progress(0.3, key="second")
            with self.assertRaisesRegex(ValueError, "existing high-water balances are retained"):
                controller.observe_progress(0.4, key="third")
            self.assertEqual(set(controller.state["progress_reserves"]), {"first", "second"})
            self.assertAlmostEqual(
                controller.observe_progress(0.1, key="first")["progress_reward"], 0.01
            )

    def test_corrupt_curve_state_fails_closed_without_erasing_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "curve.json"
            path.write_text("{broken", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "state is unreadable"):
                RewardCurveController(path, dataset_fingerprint="dataset-a")
            self.assertEqual(path.read_text(encoding="utf-8"), "{broken")

    def test_dataset_change_resets_curve_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "curve.json"
            first = RewardCurveController(path, dataset_fingerprint="dataset-a")
            first.observe(0.7)
            second = RewardCurveController(path, dataset_fingerprint="dataset-b")
            self.assertEqual(second.state["observations"], 0)
            import hashlib
            archive_tag = hashlib.sha256(b"dataset-a").hexdigest()[:12]
            archive = Path(tmp) / f"curve.{archive_tag}.json"
            self.assertTrue(archive.is_file())
            archived = json.loads(archive.read_text(encoding="utf-8"))
            self.assertEqual(archived["dataset_fingerprint"], "dataset-a")
            self.assertEqual(archived["observations"], 1)


    def test_attainment_progress_is_convex_and_full_success_has_a_terminal_reward(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(Path(tmp) / "curve.json", dataset_fingerprint="dataset")
            controller.observe_attainment(0.2, key="low", observation_id="low-1", evaluator_id="host-eval")
            low = controller.observe_attainment(0.3, key="low", observation_id="low-2", evaluator_id="host-eval")
            controller.observe_attainment(0.8, key="high", observation_id="high-1", evaluator_id="host-eval")
            high = controller.observe_attainment(0.9, key="high", observation_id="high-2", evaluator_id="host-eval")
            self.assertGreater(high["progress_reward"], low["progress_reward"])
            complete = controller.observe_attainment(1.0, key="complete", observation_id="done-1", evaluator_id="host-eval")
            self.assertAlmostEqual(complete["terminal_success_reward"], 0.05)
            self.assertGreater(complete["net_reward_adjustment"], 0.0)
            repeated = controller.observe_attainment(1.0, key="complete", observation_id="done-2", evaluator_id="host-eval")
            self.assertEqual(repeated["terminal_success_reward"], 0.0)

    def test_small_positive_improvements_after_long_plateau_are_still_rewarded(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(Path(tmp) / "curve.json", dataset_fingerprint="dataset")
            controller.observe_attainment(0.90, key="task", observation_id="a", evaluator_id="host-eval")
            progress = controller.observe_attainment(
                0.94, key="task", observation_id="b", evaluator_id="host-eval"
            )
            for index in range(20):
                plateau = controller.observe_attainment(
                    0.94, key="task", observation_id=f"plateau-{index}", evaluator_id="host-eval"
                )
            self.assertGreater(plateau["stagnation_count"], 0)
            self.assertLess(plateau["reward_balance"], progress["reward_balance"])
            small_progress = controller.observe_attainment(
                0.941, key="task", observation_id="c", evaluator_id="host-eval"
            )
            self.assertEqual(small_progress["movement"], "progress")
            self.assertGreater(small_progress["progress_reward"], 0.0)
            self.assertGreater(small_progress["net_reward_adjustment"], 0.0)
            self.assertEqual(small_progress["plateau_decay_penalty"], 0.0)
            self.assertEqual(small_progress["stagnation_count"], 0)

    def test_plateau_decays_reward_and_regression_penalty_grows_farther_below_goal(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(Path(tmp) / "curve.json", dataset_fingerprint="dataset")
            controller.observe_attainment(0.6, key="task", observation_id="a", evaluator_id="host-eval")
            progress = controller.observe_attainment(0.9, key="task", observation_id="b", evaluator_id="host-eval")
            plateau = controller.observe_attainment(0.9, key="task", observation_id="c", evaluator_id="host-eval")
            self.assertGreater(progress["reward_balance"], 0.0)
            self.assertLess(plateau["reward_balance"], progress["reward_balance"])
            self.assertGreater(plateau["plateau_decay_penalty"], 0.0)
            self.assertEqual(plateau["stagnation_count"], 1)
            small_drop = controller.observe_attainment(0.8, key="task", observation_id="d", evaluator_id="host-eval")
            large_drop = controller.observe_attainment(0.6, key="task", observation_id="e", evaluator_id="host-eval")
            self.assertGreater(large_drop["regression_penalty"], small_drop["regression_penalty"])
            self.assertLess(large_drop["reward_balance"], small_drop["reward_balance"])
            self.assertEqual(large_drop["high_water_attainment"], 0.9)

    def test_attainment_observation_is_idempotent_and_conflicting_reuse_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(Path(tmp) / "curve.json", dataset_fingerprint="dataset")
            first = controller.observe_attainment(0.5, key="task", observation_id="stable-id", evaluator_id="host-eval")
            before = json.loads(json.dumps(controller.state))
            replay = controller.observe_attainment(0.5, key="task", observation_id="stable-id", evaluator_id="host-eval")
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["net_reward_adjustment"], first["net_reward_adjustment"])
            self.assertEqual(controller.state, before)
            with self.assertRaisesRegex(ValueError, "different attainment"):
                controller.observe_attainment(0.6, key="task", observation_id="stable-id", evaluator_id="host-eval")

    def test_attainment_state_persists_across_restart_and_evaluator_identity_is_fixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "curve.json"
            first = RewardCurveController(path, dataset_fingerprint="dataset")
            first.observe_attainment(0.7, key="task", observation_id="a", evaluator_id="host-eval")
            progress = first.observe_attainment(0.85, key="task", observation_id="b", evaluator_id="host-eval")
            restored = RewardCurveController(path, dataset_fingerprint="dataset")
            replay = restored.observe_attainment(0.85, key="task", observation_id="b", evaluator_id="host-eval")
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["reward_balance"], progress["reward_balance"])
            with self.assertRaisesRegex(ValueError, "evaluator identity changed"):
                restored.observe_attainment(0.9, key="task", observation_id="c", evaluator_id="other-eval")

    def test_attainment_rejects_invalid_scores_and_identifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(Path(tmp) / "curve.json", dataset_fingerprint="dataset")
            for value in (True, -0.1, 1.1, float("nan")):
                with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                    controller.observe_attainment(value, key="task", observation_id="a", evaluator_id="host-eval")
            with self.assertRaisesRegex(ValueError, "observation_id"):
                controller.observe_attainment(0.5, key="task", observation_id="", evaluator_id="host-eval")


    def test_legacy_curve_state_without_attainment_section_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "curve.json"
            initial = RewardCurveController(path, dataset_fingerprint="dataset")
            initial.observe(0.0)
            state = json.loads(path.read_text(encoding="utf-8"))
            state.pop("attainment_curves", None)
            path.write_text(json.dumps(state), encoding="utf-8")
            restored = RewardCurveController(path, dataset_fingerprint="dataset")
            self.assertEqual(restored.state["attainment_curves"], {})
            result = restored.observe_attainment(
                1.0, key="task", observation_id="first", evaluator_id="host-eval"
            )
            self.assertEqual(result["terminal_success_reward"], 0.05)

    def test_corrupt_attainment_curve_state_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "curve.json"
            controller = RewardCurveController(path, dataset_fingerprint="dataset")
            state = dict(controller.state)
            state["attainment_curves"] = {"task": {"unexpected": True}}
            path.write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid attainment record"):
                RewardCurveController(path, dataset_fingerprint="dataset")

class RewardReserveTests(unittest.TestCase):
    @staticmethod
    def checkpoint(epoch, weight):
        return {
            "epoch": epoch,
            "model_state_dict": {"weight": torch.tensor([weight], dtype=torch.float32)},
        }

    def test_reserve_rejects_invalid_exact_count_or_negative_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            reserve = RewardReserve(Path(tmp) / "reserve", dataset_fingerprint="dataset")
            checkpoint = self.checkpoint(1, 0.1)
            invalid_metrics = (
                {"valid_exact_matches": True, "valid_total_reward": 0.5, "valid_loss": 0.2},
                {"valid_exact_matches": 1.5, "valid_total_reward": 0.5, "valid_loss": 0.2},
                {"valid_exact_matches": -1, "valid_total_reward": 0.5, "valid_loss": 0.2},
                {"valid_exact_matches": 1, "valid_total_reward": 0.5, "valid_loss": -0.2},
            )
            for metrics in invalid_metrics:
                with self.subTest(metrics=metrics), self.assertRaises(ValueError):
                    reserve.consider(checkpoint, metrics)

    def test_promotes_better_candidate_and_keeps_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            reserve = RewardReserve(Path(tmp) / "reserve", dataset_fingerprint="dataset")
            first = reserve.consider(
                self.checkpoint(1, 0.1),
                {"valid_exact_matches": 10, "valid_total_reward": 0.4, "valid_loss": 0.5},
            )
            self.assertTrue(first["selected"])
            second = reserve.consider(
                self.checkpoint(2, 0.2),
                {"valid_exact_matches": 11, "valid_total_reward": 0.3, "valid_loss": 0.6},
            )
            self.assertTrue(second["selected"])
            self.assertTrue((Path(tmp) / "reserve" / "previous.pt").is_file())
            self.assertEqual(reserve.summary()["evaluation"]["valid_exact_matches"], 11)

    def test_reserve_prefers_smoothed_reward_over_single_raw_spike(self):
        with tempfile.TemporaryDirectory() as tmp:
            reserve = RewardReserve(Path(tmp) / "reserve", dataset_fingerprint="dataset")
            reserve.consider(
                self.checkpoint(1, 0.1),
                {
                    "valid_exact_matches": 10,
                    "valid_total_reward": 0.95,
                    "valid_smoothed_reward": 0.55,
                    "valid_loss": 0.2,
                },
            )
            result = reserve.consider(
                self.checkpoint(2, 0.2),
                {
                    "valid_exact_matches": 10,
                    "valid_total_reward": 0.70,
                    "valid_smoothed_reward": 0.65,
                    "valid_loss": 0.3,
                },
            )
            self.assertTrue(result["selected"])
            self.assertAlmostEqual(reserve.summary()["evaluation"]["valid_smoothed_reward"], 0.65)

    def test_does_not_reserve_candidate_without_exact_validation_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            reserve = RewardReserve(Path(tmp) / "reserve", dataset_fingerprint="dataset")
            result = reserve.consider(
                self.checkpoint(1, 0.1),
                {"valid_exact_matches": 0, "valid_total_reward": 0.99, "valid_loss": 0.01},
            )
            self.assertFalse(result["selected"])
            self.assertEqual(result["reason"], "no_verified_exact_success")
            self.assertFalse(reserve.summary()["available"])

    def test_corrupt_champion_recovers_previous_checkpoint_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "reserve"
            reserve = RewardReserve(root, dataset_fingerprint="dataset")
            reserve.consider(
                self.checkpoint(1, 0.1),
                {"valid_exact_matches": 10, "valid_total_reward": 0.4, "valid_loss": 0.5},
            )
            reserve.consider(
                self.checkpoint(2, 0.2),
                {"valid_exact_matches": 11, "valid_total_reward": 0.3, "valid_loss": 0.6},
            )
            (root / "champion.pt").write_bytes(b"corrupt")
            recovered = reserve.summary()
            self.assertTrue(recovered["available"])
            self.assertTrue(recovered["recovered_from_previous"])
            self.assertEqual(recovered["evaluation"]["valid_exact_matches"], 10)
            restored = torch.load(root / "champion.pt", map_location="cpu", weights_only=False)
            self.assertEqual(restored["epoch"], 1)

    def test_rejects_worse_candidate_and_verifies_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "reserve"
            reserve = RewardReserve(root, dataset_fingerprint="dataset")
            reserve.consider(
                self.checkpoint(1, 0.1),
                {"valid_exact_matches": 10, "valid_total_reward": 0.4, "valid_loss": 0.5},
            )
            rejected = reserve.consider(
                self.checkpoint(2, 0.2),
                {"valid_exact_matches": 9, "valid_total_reward": 0.9, "valid_loss": 0.1},
            )
            self.assertFalse(rejected["selected"])
            (root / "champion.pt").write_bytes(b"corrupt")
            self.assertFalse(reserve.summary()["available"])


if __name__ == "__main__":
    unittest.main()
