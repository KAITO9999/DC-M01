import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.train_hnet_lite import (
    TrainingSafetyStop,
    _apply_training_load_policy,
    _resource_guard,
    masked_token_loss,
    prepare_rows,
    read_jsonl,
    train,
)
from src.ai.native.model import ByteTokenizer
from src.foundations.execution.cpu_core_policy import plan_cpu_core_policy


class HNetLiteTrainingTests(unittest.TestCase):
    def test_prepare_rows_retains_completion_supervision_and_reports_truncation(self):
        tokenizer = ByteTokenizer()
        rows = [
            {"prompt": "A" * 20, "completion": "target"},
            {"prompt": "B" * 5, "completion": "tail"},
        ]
        examples, report = prepare_rows(rows, tokenizer, max_sequence_tokens=18)
        self.assertEqual(len(examples), 2)
        self.assertEqual(report["truncated_rows"], 1)
        self.assertTrue(all(any(row["loss_mask"]) for row in examples))
        self.assertTrue(all(len(row["input_ids"]) <= 18 for row in examples))

    def test_long_completion_keeps_its_tail_when_truncated(self):
        tokenizer = ByteTokenizer()
        completion = "0123456789abcdefghijklmnopqrstuv"
        examples, report = prepare_rows(
            [{"prompt": "old prompt", "completion": completion}],
            tokenizer,
            max_sequence_tokens=18,
        )
        self.assertEqual(report["truncated_rows"], 1)
        expected_tail = tokenizer.encode(completion)[-17:]
        self.assertEqual(examples[0]["input_ids"], expected_tail)

    def test_completed_epoch_checkpoint_resumes_after_validation_safety_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.jsonl"
            valid_path = root / "valid.jsonl"
            row = {"prompt": "def add(a,b):", "completion": " return a+b"}
            train_path.write_text(json.dumps(row) + chr(10), encoding="utf-8")
            valid_path.write_text(json.dumps(row) + chr(10), encoding="utf-8")
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "experiment_name": "resume-test",
                "seed": 17,
                "model": {
                    "embedding_dim": 8,
                    "hidden_dim": 8,
                    "boundary_threshold": 0.27,
                    "boundary_target_density": 0.18,
                    "boundary_aux_coefficient": 0.05,
                },
                "optimizer": {"learning_rate": 0.0005, "weight_decay": 0.01},
                "batch_size": 1,
                "epochs": 1,
                "max_sequence_tokens": 128,
                "train_data": str(train_path),
                "valid_data": str(valid_path),
                "output_dir": str(root / "run"),
                "cpu_threads": 1,
                "cpu_core_allocation_ratio": 0.25,
                "cpu_core_distribution_ratio": 0.75,
                "log_interval": 1,
            }), encoding="utf-8")
            safe = {
                "pressure_level": "normal",
                "ram_available_bytes": 2 * 1024**3,
                "storage_free_bytes": 8 * 1024**3,
                "temperature_by_domain_c": {"battery": 30.0},
            }
            with patch(
                "scripts.train_hnet_lite._resource_guard",
                side_effect=[safe, TrainingSafetyStop("test stop after epoch checkpoint")],
            ):
                stopped = train(config_path)
            checkpoint = root / "run" / "candidate.pt"
            self.assertEqual(stopped["status"], "safety_stopped")
            self.assertEqual(stopped["epochs_completed"], 1)
            self.assertEqual(stopped["cpu_core_policy"]["allocation_ratio"], 0.25)
            self.assertEqual(stopped["cpu_core_policy"]["distribution_ratio"], 0.75)
            self.assertEqual(stopped["cpu_core_policy"]["active_slots"], 1)
            self.assertEqual(stopped["cpu_core_policy"]["effective_cpu_threads"], 1)
            self.assertTrue(stopped["cpu_affinity_restored"])
            self.assertTrue(checkpoint.is_file())
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual(saved["schema_version"], 3)
            self.assertEqual(saved["architecture"], "HNetLiteSharedGRU")
            self.assertEqual(saved["architecture_version"], 2)
            self.assertEqual(saved["tokenizer_kind"], "byte")
            self.assertEqual(saved["model_config"]["recurrent_core"], "single_shared_gru")
            self.assertEqual(saved["model_config"]["dechunk_method"], "causal_ema")
            self.assertTrue(saved["validation_pending"])
            self.assertEqual(saved["epoch"], 1)

            with patch("scripts.train_hnet_lite._resource_guard", return_value=safe):
                resumed = train(config_path, resume_checkpoint_path=checkpoint)
            self.assertEqual(resumed["status"], "completed")
            self.assertEqual(resumed["epochs_completed"], 1)
            self.assertEqual(len(resumed["epoch_metrics"]), 1)
            self.assertTrue(resumed["epoch_metrics"][0]["validation_recovered_after_resume"])
            final_checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertFalse(final_checkpoint["validation_pending"])
            self.assertEqual(final_checkpoint["epoch"], 1)

            next_train = root / "next_train.jsonl"
            next_valid = root / "next_valid.jsonl"
            next_row = {"prompt": "def multiply(a,b):", "completion": " return a*b"}
            next_train.write_text(json.dumps(next_row) + chr(10), encoding="utf-8")
            next_valid.write_text(json.dumps(next_row) + chr(10), encoding="utf-8")
            next_config = json.loads(config_path.read_text(encoding="utf-8"))
            next_config["train_data"] = str(next_train)
            next_config["valid_data"] = str(next_valid)
            next_config["output_dir"] = str(root / "next_run")
            next_config_path = root / "next_config.json"
            next_config_path.write_text(json.dumps(next_config), encoding="utf-8")
            with patch("scripts.train_hnet_lite._resource_guard", return_value=safe):
                initialized = train(
                    next_config_path,
                    initialize_from_checkpoint_path=checkpoint,
                )
            self.assertEqual(initialized["status"], "completed")
            self.assertEqual(initialized["epochs_completed"], 1)
            self.assertEqual(initialized["initialized_from_checkpoint"], str(checkpoint))

    def test_battery_temperature_reduces_training_load_instead_of_stopping_at_40c(self):
        safe_snapshot = {
            "pressure_level": "normal",
            "storage_free_bytes": 8 * 1024**3,
            "ram_available_bytes": 2 * 1024**3,
            "temperature_by_domain_c": {"battery": 39.0, "device": 50.0},
        }
        with patch("scripts.train_hnet_lite.read_resource_pressure", return_value=safe_snapshot):
            warm = _resource_guard(base_cpu_threads=4)
        self.assertEqual(warm["battery_temperature_c"], 39.0)
        self.assertEqual(warm["device_sensor_temperature_c"], 50.0)
        self.assertIn("not_verified_as_exterior", warm["device_sensor_semantics"])
        self.assertLess(warm["recommended_cpu_threads"], 4)

        hot_battery = {
            **safe_snapshot,
            "temperature_by_domain_c": {"battery": 40.0, "device": 50.0},
        }
        with patch("scripts.train_hnet_lite.read_resource_pressure", return_value=hot_battery):
            throttled = _resource_guard(base_cpu_threads=4)
        self.assertEqual(throttled["battery_temperature_c"], 40.0)
        self.assertEqual(throttled["recommended_cpu_threads"], 1)
        self.assertGreater(throttled["cooldown_delay_s"], 0.0)
        self.assertIn("no_battery_40c_stop", throttled["thermal_policy"])

    def test_android_thermal_headroom_reduces_training_parallelism(self):
        snapshot = {
            "pressure_level": "normal",
            "storage_free_bytes": 8 * 1024**3,
            "ram_available_bytes": 2 * 1024**3,
            "temperature_by_domain_c": {"battery": 36.0, "cpu": 60.0},
            "android_thermal": {
                "thermal_status": 2,
                "thermal_status_name": "moderate",
                "thermal_headroom_30s": 0.96,
            },
        }
        with patch("scripts.train_hnet_lite.read_resource_pressure", return_value=snapshot):
            policy = _resource_guard(base_cpu_threads=4)
        self.assertEqual(policy["recommended_cpu_threads"], 2)
        self.assertGreaterEqual(policy["cooldown_delay_s"], 0.25)

    def test_device_zone_and_missing_android_thermal_data_reduce_load_conservatively(self):
        snapshot = {
            "pressure_level": "normal",
            "storage_free_bytes": 8 * 1024**3,
            "ram_available_bytes": 2 * 1024**3,
            "temperature_by_domain_c": {"battery": 37.0, "device": 42.0, "cpu": 43.0},
            "android_thermal": None,
            "android_thermal_error": "ConnectionRefusedError",
        }
        with patch("scripts.train_hnet_lite.read_resource_pressure", return_value=snapshot):
            policy = _resource_guard(base_cpu_threads=4)
        self.assertLess(policy["thermal_throttle_scale"], 1.0)
        self.assertLess(policy["recommended_cpu_threads"], 4)
        self.assertGreaterEqual(policy["cooldown_delay_s"], 0.25)
        self.assertIsNone(policy["exterior_temperature_c"])
        self.assertFalse(policy["exterior_temperature_verified"])
        self.assertIn("telemetry_degraded", policy["thermal_policy_flags"])

    def test_dynamic_thermal_policy_reduces_allocation_but_preserves_distribution(self):
        base = plan_cpu_core_policy(
            allowed_cpus=(0, 1, 2, 3),
            allocation_ratio=0.75,
            distribution_ratio=0.75,
            max_worker_slots=4,
        )
        policy = {
            "recommended_cpu_threads": 1,
            "thermal_throttle_scale": 0.5,
            "cooldown_delay_s": 0.0,
        }
        with (
            patch("scripts.train_hnet_lite.torch.set_num_threads") as set_threads,
            patch("scripts.train_hnet_lite._set_process_thread_affinity", return_value=(3, None)) as set_affinity,
        ):
            applied = _apply_training_load_policy(
                policy, base_cpu_threads=3, base_core_policy=base,
            )
        set_threads.assert_called_once_with(1)
        set_affinity.assert_called_once_with((0, 2, 3))
        self.assertEqual(applied["active_slots"], 1)
        self.assertEqual(applied["distribution_ratio"], 0.75)
        self.assertEqual(applied["effective_allocation_ratio"], 0.375)

    def test_critical_resource_pressure_still_stops_training(self):
        critical = {
            "pressure_level": "critical",
            "storage_free_bytes": 8 * 1024**3,
            "temperature_by_domain_c": {"battery": 35.0},
        }
        with (
            patch("scripts.train_hnet_lite.read_resource_pressure", return_value=critical),
            self.assertRaises(TrainingSafetyStop),
        ):
            _resource_guard()

    def test_masked_token_loss_ignores_prompt_positions(self):
        logits = torch.zeros((1, 4, 8), dtype=torch.float32)
        targets = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        mask = torch.tensor([[False, False, True, True]])
        baseline = masked_token_loss(logits, targets, mask)
        changed = logits.clone()
        changed[:, :2, :] = 1000.0
        changed_loss = masked_token_loss(changed, targets, mask)
        torch.testing.assert_close(baseline, changed_loss)

    def test_jsonl_reader_rejects_non_object_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text("[]" + chr(10), encoding="utf-8")
            with self.assertRaises(TypeError):
                read_jsonl(path)


if __name__ == "__main__":
    unittest.main()
