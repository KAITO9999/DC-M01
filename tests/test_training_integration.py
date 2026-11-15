import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src import train_sft
from src.elite_snapshots import EliteSnapshotPool
from src.model import CharTokenizer, TinyCharGRU
from tests.training_test_policy import training_enabled_for_test


class TrainingIntegrationTests(unittest.TestCase):
    def test_sft_plus_reinforce_workflow_records_metrics_and_saves_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "data").mkdir()
            rows = [
                {"prompt": "x:", "completion": "a", "progress_potential": 0.6, "progress_key": "task-x"},
                {"prompt": "y:", "completion": "b", "progress_potential": 0.6, "progress_key": "task-y"},
            ]
            for name in ("train.jsonl", "valid.jsonl"):
                (root / "data" / name).write_text(
                    "".join(json.dumps(row) + "\n" for row in rows),
                    encoding="utf-8",
                )
            config = {
                "experiment_name": "integration-test",
                "seed": 3,
                "embedding_dim": 8,
                "hidden_dim": 12,
                "adaptive_width": {
                    "enabled": True,
                    "candidate_widths": [12, 16],
                    "max_latency_ms": 100000.0,
                    "max_memory_bytes": 1000000000,
                    "repeats": 1,
                    "warmup_steps": 0,
                },
                "batch_size": 2,
                "learning_rate": 0.003,
                "log_interval": 1,
                "train_data": "data/train.jsonl",
                "valid_data": "data/valid.jsonl",
                "elite_snapshot_capacity": 2,
                "rl_steps": 1,
                "rl_samples_per_step": 2,
                "rl_temperature": 1.0,
                "rl_entropy_coefficient": 0.01,
            }
            config_path = root / "experiment.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            arguments = [
                "train_sft.py",
                "--config", str(config_path),
                "--epochs", "1",
                "--rl-steps", "1",
                "--qat-stage", "4",
                "--qat-chunk-size", "16",
                "--qat-chunks-per-step", "1",
            ]
            with (
                training_enabled_for_test(root),
                patch.object(train_sft, "ROOT", root),
                patch.object(sys, "argv", arguments),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train_sft.main()

            latest = root / "checkpoints" / "dc_m01_tiny.pt"
            best = root / "checkpoints" / "dc_m01_tiny_best.pt"
            history = root / "logs" / "train_history.jsonl"
            manifest = root / "checkpoints" / "elite" / "manifest.json"
            self.assertTrue(latest.is_file())
            self.assertTrue(best.is_file())
            self.assertTrue(history.is_file())
            records = [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records), 2)
            self.assertNotEqual(records[0].get("phase", "sft"), "reinforce")
            self.assertEqual(records[1]["phase"], "reinforce")
            self.assertIn("conservative_update", records[1])
            self.assertIn("reward_curve", records[0])
            curve_state = json.loads((root / "logs" / "reward_curve_state.json").read_text(encoding="utf-8"))
            self.assertEqual(curve_state["dataset_fingerprint"], train_sft._dataset_fingerprint(rows, rows))
            self.assertEqual(curve_state["rollout_observations"], 1)
            self.assertIn("valid_exact_matches", records[0])
            self.assertEqual(records[0]["dataset_fingerprint"],
                             train_sft._dataset_fingerprint(rows, rows))
            self.assertEqual(records[1]["dataset_fingerprint"],
                             train_sft._dataset_fingerprint(rows, rows))
            self.assertIn("policy_loss", records[1])
            # Dataset-embedded progress values are metadata, not trusted evaluator output.
            self.assertIn("validation_loss_progress_reward", records[1])
            self.assertGreaterEqual(records[1]["validation_loss_progress_reward"], 0.0)
            self.assertIn("elite_selection_reason", records[0])
            self.assertIn("elite_selection_reason", records[1])
            active = torch.load(latest, map_location="cpu", weights_only=False)
            self.assertEqual(active["phase"], "reinforce")
            self.assertEqual(active["dataset_fingerprint"],
                             train_sft._dataset_fingerprint(rows, rows))
            self.assertIn("adaptive_width_selection", records[0])
            self.assertIn(records[0]["adaptive_width_selection"]["selected_hidden_dim"], {12, 16})
            self.assertEqual(active["adaptive_width_selection"]["selected_hidden_dim"],
                             records[0]["adaptive_width_selection"]["selected_hidden_dim"])
            self.assertEqual(records[0]["qat"]["stage"], 4)
            self.assertEqual(records[0]["qat"]["target_bits"], 4)
            self.assertEqual(records[0]["qat_validation"]["selection_basis"], "float_master")
            self.assertIsNotNone(records[0]["qat_validation"]["valid_loss"])
            self.assertEqual(active["qat_config"]["stage"], 4)
            self.assertEqual(active["qat_config"]["target_bits"], 4)
            self.assertEqual(active["tq4_state_dict"]["format_id"], "DCM01_TQ4_PROXY_V1")
            self.assertGreater(active["tq4_state_dict"]["tensor_count"], 0)
            self.assertTrue(manifest.is_file())
            archive = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertLessEqual(len(archive["entries"]), 2)
            self.assertTrue(all(entry["evaluation"]["valid_exact_matches"] >= 1 for entry in archive["entries"]))



    def test_latent_moe_epoch_metrics_aggregate_all_padded_batches(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "data").mkdir()
            rows = [
                {"prompt": "short:", "completion": "a"},
                {"prompt": "longer prompt:", "completion": "bc"},
                {"prompt": "third:", "completion": "d"},
            ]
            for name in ("train.jsonl", "valid.jsonl"):
                (root / "data" / name).write_text(
                    "".join(json.dumps(row) + "\n" for row in rows),
                    encoding="utf-8",
                )
            config = {
                "experiment_name": "latent-moe-metrics-integration-test",
                "seed": 31,
                "embedding_dim": 8,
                "hidden_dim": 12,
                "batch_size": 2,
                "learning_rate": 0.003,
                "log_interval": 1,
                "train_data": "data/train.jsonl",
                "valid_data": "data/valid.jsonl",
                "elite_snapshot_capacity": 1,
                "rl_steps": 0,
                "latent_moe": {
                    "enabled": True,
                    "expert_count": 3,
                    "top_k": 2,
                    "auxiliary_loss_coefficient": 0.01,
                },
            }
            config_path = root / "experiment.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            arguments = [
                "train_sft.py", "--config", str(config_path),
                "--epochs", "1", "--rl-steps", "0",
            ]
            with (
                training_enabled_for_test(root),
                patch.object(train_sft, "ROOT", root),
                patch.object(sys, "argv", arguments),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train_sft.main()

            record = json.loads(
                (root / "logs" / "train_history.jsonl")
                .read_text(encoding="utf-8").splitlines()[0]
            )
            moe = record["latent_moe"]
            epoch_stats = moe["epoch_stats"]
            self.assertTrue(moe["enabled"])
            self.assertEqual(epoch_stats["batch_count"], 2)
            self.assertGreater(epoch_stats["valid_token_count"], 0)
            self.assertEqual(
                epoch_stats["assignment_count"],
                epoch_stats["valid_token_count"] * moe["top_k"],
            )
            self.assertEqual(sum(epoch_stats["load"]), epoch_stats["assignment_count"])
            self.assertEqual(len(epoch_stats["importance"]), moe["expert_count"])
            self.assertEqual(len(epoch_stats["load_fraction"]), moe["expert_count"])

    def test_sft_evidence_weighting_uses_verified_teacher_history(self):
        from src.ai.native.teacher_data import TeacherDataset

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            data_dir.mkdir()
            base_rows = [{"prompt": "base:", "completion": "a"}]
            valid_rows = [{"prompt": "valid:", "completion": "b"}]
            (data_dir / "train.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in base_rows),
                encoding="utf-8",
            )
            (data_dir / "valid.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in valid_rows),
                encoding="utf-8",
            )

            teacher_dataset = TeacherDataset(data_dir / "teacher_candidates.jsonl")

            def add_reviewed(teacher_id, index, *, correct):
                expected = f"answer-{index}" if correct else f"expected-{index}"
                answer = expected if correct else f"wrong-{index}"
                row = teacher_dataset.ingest(
                    prompt=f"teacher-{teacher_id}-{index}:",
                    answer=answer,
                    teacher_id=teacher_id,
                    model_version="v1",
                    source="integration-test",
                    task_id=f"{teacher_id}-{index}",
                    metadata={"expected_answer": expected},
                )
                evaluated = teacher_dataset.evaluate(row["id"])
                if correct:
                    teacher_dataset.promote(row["id"], validation=evaluated["validation"])

            for index in range(6):
                add_reviewed("teacher-a", index, correct=True)
            for index in range(6):
                add_reviewed("teacher-b", index, correct=False)
            add_reviewed("teacher-b", 99, correct=True)

            config = {
                "experiment_name": "evidence-weighting-test",
                "seed": 19,
                "embedding_dim": 8,
                "hidden_dim": 12,
                "batch_size": 16,
                "learning_rate": 0.003,
                "log_interval": 1,
                "train_data": "data/train.jsonl",
                "valid_data": "data/valid.jsonl",
                "elite_snapshot_capacity": 1,
                "rl_steps": 0,
            }
            config_path = root / "experiment.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            arguments = [
                "train_sft.py",
                "--config", str(config_path),
                "--epochs", "1",
                "--include-approved-teachers",
                "--evidence-weighting",
            ]
            with (
                training_enabled_for_test(root),
                patch.object(train_sft, "ROOT", root),
                patch.object(sys, "argv", arguments),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train_sft.main()

            history = [
                json.loads(line)
                for line in (root / "logs" / "train_history.jsonl")
                .read_text(encoding="utf-8").splitlines()
            ]
            weighting = history[0]["evidence_weighting"]
            self.assertTrue(weighting["enabled"])
            self.assertEqual(weighting["weighted_batches"], 1)
            self.assertEqual(weighting["source_history_synced"], 13)
            self.assertGreater(weighting["mean_batch_weight_spread"], 0.1)
            ledger = json.loads(
                (root / "logs" / "source_reliability.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                len(ledger["sources"]["teacher-a::v1"]["observations"]), 6
            )
            self.assertEqual(
                len(ledger["sources"]["teacher-b::v1"]["observations"]), 7
            )

    def test_existing_checkpoint_from_another_dataset_split_is_not_admitted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint_dir = root / "checkpoints"
            checkpoint_dir.mkdir()
            rows = [{"prompt": "x:", "completion": "a"}]
            tokenizer = CharTokenizer.from_texts(["x:", "a"])
            model = TinyCharGRU(tokenizer.vocab_size, embedding_dim=8, hidden_dim=12)
            torch.save({
                "tokenizer_vocab": tokenizer.id_to_char,
                "model_config": {"vocab_size": tokenizer.vocab_size, "embedding_dim": 8, "hidden_dim": 12},
                "model_state_dict": model.state_dict(),
                "dataset_fingerprint": "old-training-split",
            }, checkpoint_dir / "old.pt")
            pool = EliteSnapshotPool(checkpoint_dir / "elite", capacity=2)
            fake_scores = {
                "micro": 1.0, "correct": 1.0, "total": 1.0,
                "far_penalty": 0.0, "repeat_penalty": 0.0,
                "exact": 1, "count": 1,
            }
            with patch.object(train_sft, "evaluate_loss", return_value=0.0), \
                 patch.object(train_sft, "score_validation", return_value=fake_scores):
                results = train_sft.snapshot_existing_successes(
                    [checkpoint_dir / "old.pt"], rows, tokenizer, 1, pool,
                    dataset_fingerprint="new-training-split",
                )
            self.assertEqual(results[0]["reason"], "dataset_fingerprint_mismatch")
            self.assertEqual(pool.summary()["count"], 0)

    def test_existing_checkpoint_without_dataset_provenance_is_not_admitted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint_dir = root / "checkpoints"
            checkpoint_dir.mkdir()
            rows = [{"prompt": "x:", "completion": "a"}]
            tokenizer = CharTokenizer.from_texts(["x:", "a"])
            model = TinyCharGRU(tokenizer.vocab_size, embedding_dim=8, hidden_dim=12)
            torch.save({
                "tokenizer_vocab": tokenizer.id_to_char,
                "model_config": {"vocab_size": tokenizer.vocab_size, "embedding_dim": 8, "hidden_dim": 12},
                "model_state_dict": model.state_dict(),
            }, checkpoint_dir / "legacy.pt")
            pool = EliteSnapshotPool(checkpoint_dir / "elite", capacity=2)
            fake_scores = {
                "micro": 1.0, "correct": 1.0, "total": 1.0,
                "far_penalty": 0.0, "repeat_penalty": 0.0,
                "exact": 1, "count": 1,
            }
            with patch.object(train_sft, "evaluate_loss", return_value=0.0), \
                 patch.object(train_sft, "score_validation", return_value=fake_scores):
                results = train_sft.snapshot_existing_successes(
                    [checkpoint_dir / "legacy.pt"], rows, tokenizer, 1, pool,
                    dataset_fingerprint="new-training-split",
                )
            self.assertEqual(results[0]["reason"], "dataset_provenance_missing")
            self.assertEqual(pool.summary()["count"], 0)



    def test_qat_proxy_is_diagnostic_and_does_not_select_float_deployment_weights(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "data").mkdir()
            rows = [
                {"prompt": "x:", "completion": "a"},
                {"prompt": "y:", "completion": "b"},
            ]
            for name in ("train.jsonl", "valid.jsonl"):
                (root / "data" / name).write_text(
                    "".join(json.dumps(row) + "\n" for row in rows),
                    encoding="utf-8",
                )
            config = {
                "experiment_name": "qat-selection-contract",
                "seed": 3,
                "embedding_dim": 8,
                "hidden_dim": 12,
                "batch_size": 2,
                "learning_rate": 0.003,
                "log_interval": 1,
                "train_data": "data/train.jsonl",
                "valid_data": "data/valid.jsonl",
                "elite_snapshot_capacity": 2,
                "rl_steps": 0,
                "qat": {"enabled": True, "stage": 4, "chunk_size": 16, "chunks_per_step": 1},
            }
            config_path = root / "experiment.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            arguments = ["train_sft.py", "--config", str(config_path), "--epochs", "1"]

            def fake_quantized_copy(model, *, group_size):
                clone = copy.deepcopy(model)
                clone._qat_test_clone = True
                return clone

            def fake_score(model, valid_rows, tokenizer, *, max_examples=None, **_diagnostic_options):
                exact = 1 if getattr(model, "_qat_test_clone", False) else 0
                count = len(valid_rows) if max_examples is None else min(max_examples, len(valid_rows))
                return {
                    "rows": [], "micro": float(exact), "correct": float(exact),
                    "total": float(exact), "far_penalty": 0.0,
                    "repeat_penalty": 0.0, "exact": exact, "count": count,
                    "total_examples": len(valid_rows), "full_evaluation": count == len(valid_rows),
                }

            with (
                training_enabled_for_test(root),
                patch.object(train_sft, "ROOT", root),
                patch.object(sys, "argv", arguments),
                patch.object(train_sft, "quantized_model_copy", side_effect=fake_quantized_copy),
                patch.object(train_sft, "score_validation", side_effect=fake_score),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train_sft.main()

            history = root / "logs" / "train_history.jsonl"
            record = json.loads(history.read_text(encoding="utf-8").splitlines()[0])
            manifest = json.loads((root / "checkpoints" / "elite" / "manifest.json").read_text())
            self.assertEqual(record["valid_exact_matches"], 0)
            self.assertEqual(record["qat_validation"]["valid_exact_matches"], 1)
            self.assertEqual(record["qat_validation"]["selection_basis"], "float_master")
            self.assertEqual(manifest["entries"], [])



    def test_training_main_initializes_from_active_checkpoint_and_expands_vocab(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "data").mkdir()
            rows = [
                {"prompt": "x:", "completion": "a"},
                {"prompt": "z:", "completion": "new"},
            ]
            for name in ("train.jsonl", "valid.jsonl"):
                (root / "data" / name).write_text(
                    "".join(json.dumps(row) + "\n" for row in rows),
                    encoding="utf-8",
                )
            old_tokenizer = CharTokenizer.from_texts(["x:", "a"])
            old_model = TinyCharGRU(old_tokenizer.vocab_size, embedding_dim=8, hidden_dim=12)
            initial_path = root / "initial.pt"
            torch.save({
                "model_type": "tiny_char_gru",
                "model_config": {
                    "vocab_size": old_tokenizer.vocab_size,
                    "embedding_dim": 8,
                    "hidden_dim": 12,
                    "attention_io_mode": False,
                },
                "tokenizer_vocab": old_tokenizer.id_to_char,
                "model_state_dict": old_model.state_dict(),
            }, initial_path)
            config = {
                "experiment_name": "checkpoint-transfer-integration",
                "seed": 13,
                "embedding_dim": 8,
                "hidden_dim": 12,
                "batch_size": 2,
                "learning_rate": 0.001,
                "log_interval": 1,
                "train_data": "data/train.jsonl",
                "valid_data": "data/valid.jsonl",
                "elite_snapshot_capacity": 2,
                "rl_steps": 0,
                "qat": {"enabled": False},
                "attention_io_mode": False,
            }
            config_path = root / "experiment.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            arguments = [
                "train_sft.py", "--config", str(config_path), "--epochs", "1",
                "--init-checkpoint", str(initial_path),
            ]
            with (
                training_enabled_for_test(root),
                patch.object(train_sft, "ROOT", root),
                patch.object(sys, "argv", arguments),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train_sft.main()

            candidate = torch.load(
                root / "checkpoints" / "dc_m01_tiny.pt",
                map_location="cpu",
                weights_only=False,
            )
            transfer = candidate["initialization"]
            self.assertEqual(transfer["mode"], "character-aware checkpoint continuation with vocabulary expansion")
            self.assertEqual(transfer["source_checkpoint_sha256"], __import__("hashlib").sha256(initial_path.read_bytes()).hexdigest())
            self.assertEqual(transfer["shared_token_count"], len(old_tokenizer.id_to_char))
            self.assertGreater(transfer["target_vocab_size"], transfer["source_vocab_size"])


if __name__ == "__main__":
    unittest.main()
