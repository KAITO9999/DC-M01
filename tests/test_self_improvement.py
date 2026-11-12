import tempfile
import unittest
from pathlib import Path

import torch

from src.adaptive_core import ModelSelfAccess
from src.foundations.runtime.feature_freeze import FeatureFreezeController
from src.model import TinyCharGRU
from src.self_improvement import (
    SelfImprovementManager,
    SelfTuningConfig,
    analyze_group_bias,
)


class SelfImprovementTests(unittest.TestCase):
    def setUp(self):
        self.policy_dir = tempfile.TemporaryDirectory()
        self.policy = FeatureFreezeController(Path(self.policy_dir.name) / "freeze.json")
        self.policy.set_frozen("model.student_training", False, reason="isolated self-improvement unit test")
        self.policy.set_frozen("model.weight_mutation", False, reason="isolated self-improvement unit test")

    def tearDown(self):
        self.policy_dir.cleanup()

    def _manager(self, model, root):
        return SelfImprovementManager(model, root, freeze_policy=self.policy)

    def _access(self, model):
        return ModelSelfAccess(model, freeze_policy=self.policy)
    def _model(self):
        torch.manual_seed(7)
        return TinyCharGRU(vocab_size=8, embedding_dim=4, hidden_dim=6)

    def test_regression_rolls_back_and_preserves_candidate_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._model()
            original = {k: v.clone() for k, v in model.state_dict().items()}
            calls = {"n": 0}
            def evaluate():
                calls["n"] += 1
                return {"exact_match": 0.8 if calls["n"] == 1 else 0.2}
            result = self._manager(model, tmp).run_candidate(
                lambda: next(model.parameters()).data.add_(0.01), evaluate)
            self.assertTrue(result["rolled_back"])
            self.assertTrue(Path(result["paths"]["candidate"]).is_file())
            self.assertTrue(Path(result["paths"]["rollback"]).is_file())
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value.cpu(), original[key].cpu()), key)
            self.assertTrue(Path(tmp, "diffs", f"{result['attempt_id']}.json").is_file())

    def test_improvement_is_accepted_and_diff_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._model()
            calls = {"n": 0}
            def evaluate():
                calls["n"] += 1
                return {"exact_match": 0.2 if calls["n"] == 1 else 0.9}
            result = self._manager(model, tmp).run_candidate(
                lambda: next(model.parameters()).data.add_(0.01), evaluate)
            self.assertEqual(result["status"], "improved")
            self.assertFalse(result["rolled_back"])
            self.assertTrue(Path(result["paths"]["accepted"]).is_file())
            self.assertGreater(result["weight_diff"]["changed_value_count"], 0)
            delta = result["weight_delta"]
            self.assertIsNotNone(delta)
            self.assertTrue(Path(delta["path"]).is_file())
            baseline = self._model()
            access = self._access(baseline)
            access.state_cache.put("prefix", "old-revision", {"hidden": [1, 2]})
            applied = access.apply_saved_weight_delta(
                result["attempt_id"], Path(tmp) / "weight_deltas")
            self.assertEqual(access.state_cache.size, 0)
            self.assertEqual(applied["status"], "applied")
            for key, value in baseline.state_dict().items():
                self.assertTrue(torch.equal(value.cpu(), model.state_dict()[key].cpu()), key)

    def test_primary_gain_cannot_hide_guard_metric_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._model()
            calls = {"n": 0}
            def evaluate():
                calls["n"] += 1
                if calls["n"] == 1:
                    return {"exact_match": 0.5, "group_b_accuracy": 0.8, "loss": 0.4}
                return {"exact_match": 0.7, "group_b_accuracy": 0.6, "loss": 0.3}
            result = self._manager(model, tmp).run_candidate(
                lambda: next(model.parameters()).data.add_(0.01), evaluate,
                metric_directions={"exact_match": True, "group_b_accuracy": True, "loss": False})
            self.assertTrue(result["rolled_back"])
            self.assertIn("group_b_accuracy", result["guard_regressions"])

    def test_self_access_parameter_edit_uses_transaction_manager(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._model()
            access = self._access(model)
            calls = {"n": 0}
            def evaluate():
                calls["n"] += 1
                return {"exact_match": 1.0 if calls["n"] == 1 else 0.0}
            name = next(iter(dict(model.named_parameters())))
            result = access.apply_evaluated_edit(name, 1e-4, evaluate, checkpoint_dir=tmp)
            self.assertTrue(result["rolled_back"])

    def test_self_improvement_is_frozen_without_host_grants(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._model()
            before = {key: value.detach().clone() for key, value in model.state_dict().items()}
            frozen = SelfImprovementManager(model, tmp)
            with self.assertRaises(PermissionError):
                frozen.run_candidate(lambda: next(model.parameters()).data.add_(0.01),
                                     lambda: {"exact_match": 1.0})
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, before[key]), key)

    def test_group_bias_monitor_flags_measured_disparity(self):
        report = analyze_group_bias({"group_a": 0.95, "group_b": 0.60}, disparity_threshold=0.1)
        self.assertTrue(report["potential_bias_flag"])
        self.assertEqual(report["lowest_group"], "group_b")
        self.assertEqual(report["interpretation"], "measured_group_disparity_not_a_causal_finding")
        with self.assertRaises(ValueError):
            analyze_group_bias({"invalid": 1.2})

    def test_tuning_settings_validate_and_persist_housekeeping_knobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = SelfTuningConfig(Path(tmp) / "self_tuning.json")
            values = config.update({"context_prune_every_n_turns": 12, "memory_active_capacity": 96})
            self.assertEqual(values["context_prune_every_n_turns"], 12)
            self.assertEqual(config.load()["memory_active_capacity"], 96)
            with self.assertRaises(ValueError):
                config.update({"context_prune_every_n_turns": 0})
            with self.assertRaises(KeyError):
                config.update({"unbounded_magic": 1})

    def test_automatic_condition_signature_is_not_eligible_as_cross_condition_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._model()
            calls = {"n": 0}

            def evaluate():
                calls["n"] += 1
                return {"exact_match": 0.1 if calls["n"] == 1 else 0.9}

            result = self._manager(model, tmp).run_candidate(
                lambda: next(model.parameters()).data.add_(0.01), evaluate
            )
            self.assertFalse(result["delta_progression"]["eligible"])
            self.assertIn("condition_metadata_incomplete", result["delta_progression"]["reasons"])
            self.assertEqual(result["delta_progression"]["incomplete_condition_observations"], 1)

    def test_condition_metadata_requires_all_condition_dimensions_before_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._model()
            before = {key: value.clone() for key, value in model.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "condition_metadata missing"):
                self._manager(model, tmp).run_candidate(
                    lambda: next(model.parameters()).data.add_(0.01),
                    lambda: {"exact_match": 0.5},
                    condition_metadata={"backend": "cpu"},
                )
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value.cpu(), before[key].cpu()), key)

    def test_condition_metadata_is_canonicalized_into_condition_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._model()
            calls = {"n": 0}

            def evaluate():
                calls["n"] += 1
                return {"exact_match": 0.1 if calls["n"] == 1 else 0.9}

            result = self._manager(model, tmp).run_candidate(
                lambda: next(model.parameters()).data.add_(0.01),
                evaluate,
                condition_metadata={
                    "task_input_family": "heldout-numeric-v1",
                    "backend": "cpu",
                    "state_schema": "gru-hidden-v1",
                    "precision": "fp32",
                    "evaluator_revision": "exact-match-v1",
                },
            )
            fingerprint = result["delta_progression_evidence"]["condition_fingerprint"]
            self.assertTrue(fingerprint.startswith("condition-v1:"))
            self.assertEqual(result["delta_progression"]["incomplete_condition_observations"], 0)

    def test_candidate_outcome_is_added_to_delta_progression_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._model()
            calls = {"n": 0}

            def evaluate():
                calls["n"] += 1
                return {"exact_match": 0.1 if calls["n"] == 1 else 0.9}

            result = self._manager(model, tmp).run_candidate(
                lambda: next(model.parameters()).data.add_(0.01),
                evaluate,
                condition_fingerprint="heldout-set-v1-cpu-fp32",
            )
            self.assertEqual(result["status"], "improved")
            self.assertIn("delta_progression", result)
            self.assertEqual(result["delta_progression"]["successful_observations"], 1)
            self.assertFalse(result["delta_progression"]["eligible"])


if __name__ == "__main__":
    unittest.main()
