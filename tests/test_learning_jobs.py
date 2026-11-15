import hashlib
import json
import os
import signal
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.ai.native.learning_jobs import LearningJobManager
from src.ai.native.model import ByteTokenizer, CharTokenizer, TinyCharGRU
from src.foundations.runtime.feature_freeze import (
    FeatureFrozenError,
)


class LearningJobManagerTests(unittest.TestCase):
    @staticmethod
    def _enable_training(manager):
        manager.freeze_policy.set_frozen(
            "model.student_training", False, reason="isolated unit test approval"
        )
        manager.freeze_policy.set_frozen(
            "model.weight_mutation", False, reason="isolated unit test approval"
        )

    @staticmethod
    def _enable_promotion(manager):
        manager.freeze_policy.set_frozen(
            "model.student_promotion", False, reason="isolated unit test approval"
        )
        manager.freeze_policy.set_frozen(
            "model.weight_mutation", False, reason="isolated unit test approval"
        )

    def test_manager_honors_isolated_feature_freeze_path_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            override = Path(tmp) / "isolated-freeze.json"
            with patch.dict(os.environ, {"DCM01_FEATURE_FREEZE_PATH": str(override)}):
                manager = LearningJobManager(root)
                manager.freeze_policy.set_frozen(
                    "model.student_training", False, reason="isolated override test",
                )
            self.assertEqual(manager.freeze_policy.path, override.resolve())
            self.assertTrue(override.is_file())
            self.assertFalse((root / "configs" / "feature_freeze.json").exists())

    def test_training_job_start_is_blocked_by_default_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            with self.assertRaises(FeatureFrozenError):
                manager.start_job(job["id"])
            self.assertEqual(manager.get(job["id"])["state"], "queued")

    def _write_valid_checkpoint(self, path: Path) -> bytes:
        tokenizer = CharTokenizer.from_texts(["seed"])
        model = TinyCharGRU(tokenizer.vocab_size, embedding_dim=4, hidden_dim=8)
        checkpoint = {
            "model_type": "tiny_char_gru",
            "model_config": {
                "vocab_size": tokenizer.vocab_size,
                "embedding_dim": 4,
                "hidden_dim": 8,
                "attention_io_mode": False,
            },
            "tokenizer_vocab": tokenizer.id_to_char,
            "model_state_dict": model.state_dict(),
        }
        torch.save(checkpoint, path)
        return path.read_bytes()

    def test_create_job_writes_valid_frozen_config_when_active_checkpoint_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "checkpoints" / "dc_m01_tiny.pt"
            active.parent.mkdir(parents=True)
            self._write_valid_checkpoint(active)
            source_config = root / "config.json"
            source_config.write_text(json.dumps({"embedding_dim": 32, "hidden_dim": 64}), encoding="utf-8")
            manager = LearningJobManager(root)

            job = manager.create_job(config_path=source_config, epochs=1)
            frozen = json.loads(Path(job["config_path"]).read_text(encoding="utf-8"))

            self.assertEqual(frozen["embedding_dim"], 4)
            self.assertEqual(frozen["hidden_dim"], 8)
            self.assertFalse(frozen["attention_io_mode"])
            self.assertEqual(job["initial_checkpoint_sha256"], hashlib.sha256(active.read_bytes()).hexdigest())

    def test_create_jobs_keep_candidate_checkpoints_separate_from_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=2)
            self.assertEqual(job["state"], "queued")
            self.assertNotEqual(Path(job["checkpoint_dir"]), root / "checkpoints")
            self.assertFalse((root / "checkpoints").exists())
            self.assertTrue(Path(job["job_dir"]).is_dir())
            self.assertIsNone(job["initial_checkpoint_sha256"])

    def test_promotion_and_rollback_restore_the_exact_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "checkpoints" / "dc_m01_tiny.pt"
            active.parent.mkdir(parents=True)
            previous_bytes = self._write_valid_checkpoint(active)
            manager = LearningJobManager(root)
            self._enable_promotion(manager)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            initial_snapshot = Path(job["initial_checkpoint"])
            self.assertTrue(initial_snapshot.is_file())
            self.assertEqual(hashlib.sha256(initial_snapshot.read_bytes()).hexdigest(), job["initial_checkpoint_sha256"])
            candidate = Path(job["checkpoint_dir"]) / "dc_m01_tiny.pt"
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(b"candidate checkpoint v2")
            manager.update_job(job["id"], state="evaluated", evaluation={"passed": True})
            promoted = manager.promote(job["id"])
            self.assertEqual(promoted["state"], "promoted")
            expected = hashlib.sha256(b"candidate checkpoint v2").hexdigest()
            self.assertEqual(promoted["promoted_sha256"], expected)
            self.assertEqual(active.read_bytes(), b"candidate checkpoint v2")
            rollback = manager.rollback(job["id"])
            self.assertEqual(rollback["state"], "rolled_back")
            self.assertEqual(active.read_bytes(), previous_bytes)

    def test_rollback_refuses_to_overwrite_a_newer_unrelated_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "checkpoints" / "dc_m01_tiny.pt"
            active.parent.mkdir(parents=True)
            self._write_valid_checkpoint(active)
            manager = LearningJobManager(root)
            self._enable_promotion(manager)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            candidate = Path(job["checkpoint_dir"]) / "dc_m01_tiny.pt"
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(b"v2")
            manager.update_job(job["id"], state="evaluated", evaluation={"passed": True})
            manager.promote(job["id"])
            active.write_bytes(b"some newer model")
            with self.assertRaisesRegex(RuntimeError, "changed after promotion"):
                manager.rollback(job["id"])
            self.assertEqual(active.read_bytes(), b"some newer model")

    def test_promotion_refuses_a_job_based_on_a_stale_active_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "checkpoints" / "dc_m01_tiny.pt"
            active.parent.mkdir(parents=True)
            self._write_valid_checkpoint(active)
            manager = LearningJobManager(root)
            self._enable_promotion(manager)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            candidate = Path(job["candidate_checkpoint"])
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(b"candidate")
            manager.update_job(job["id"], state="evaluated", evaluation={"passed": True})
            active.write_bytes(b"new active checkpoint from another job")
            with self.assertRaisesRegex(RuntimeError, "stale promotion"):
                manager.promote(job["id"])

    def test_promotion_requires_both_promotion_and_weight_mutation_grants(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            candidate = Path(job["candidate_checkpoint"])
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(b"candidate")
            manager.update_job(job["id"], state="evaluated", evaluation={"passed": True})
            manager.freeze_policy.set_frozen(
                "model.student_promotion", False, reason="explicit host grant for promotion"
            )
            with self.assertRaises(FeatureFrozenError):
                manager.promote(job["id"])
            self.assertFalse(manager.active_checkpoint.exists())


    def test_start_job_does_not_overwrite_a_worker_that_finishes_before_parent_records_pid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            self._enable_training(manager)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)

            def finish_before_parent_update(*args, **kwargs):
                manager.update_job(
                    job["id"], state="evaluated", evaluation={"passed": True},
                    finished_at_unix=123.0,
                )
                return SimpleNamespace(pid=4321)

            with patch("src.ai.native.learning_jobs.subprocess.Popen", side_effect=finish_before_parent_update):
                started = manager.start_job(job["id"])

            self.assertEqual(started["state"], "evaluated")
            self.assertEqual(started["pid"], 4321)
            self.assertEqual(started["evaluation"], {"passed": True})

    def test_evaluation_prefers_cached_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            self._enable_training(manager)
            tokenizer = CharTokenizer.from_texts(["seed"])
            model = TinyCharGRU(tokenizer.vocab_size, embedding_dim=4, hidden_dim=8)
            checkpoint = root / "candidate.pt"
            torch.save({
                "model_type": "tiny_char_gru",
                "model_config": {
                    "vocab_size": tokenizer.vocab_size,
                    "embedding_dim": 4,
                    "hidden_dim": 8,
                    "attention_io_mode": False,
                },
                "tokenizer_vocab": tokenizer.id_to_char,
                "model_state_dict": model.state_dict(),
            }, checkpoint)
            validation = root / "valid.jsonl"
            expected = "x" * 48
            validation.write_text(json.dumps({"prompt": "s", "completion": expected}) + "\n", encoding="utf-8")
            config = root / "config.json"
            config.write_text(json.dumps({"valid_data": str(validation)}), encoding="utf-8")

            with (
                patch.object(TinyCharGRU, "generate_cached", return_value=expected) as cached,
                patch.object(TinyCharGRU, "generate", side_effect=AssertionError("uncached generation used")),
            ):
                report = manager._evaluate(checkpoint, config)

            self.assertEqual(report["exact_matches"], 1)
            cached.assert_called_once()
            self.assertEqual(cached.call_args.kwargs["max_new_tokens"], len(expected) + 2)



    def test_evaluation_migrates_baseline_checkpoint_to_configured_byte_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            self._enable_training(manager)
            source_tokenizer = CharTokenizer.from_texts(["seed", "abc"])
            source_model = TinyCharGRU(source_tokenizer.vocab_size, embedding_dim=4, hidden_dim=8)
            checkpoint = root / "source.pt"
            torch.save({
                "model_type": "tiny_char_gru",
                "model_config": {
                    "vocab_size": source_tokenizer.vocab_size,
                    "embedding_dim": 4,
                    "hidden_dim": 8,
                    "attention_io_mode": False,
                    "latent_moe_enabled": False,
                    "expert_count": 4,
                    "expert_top_k": 2,
                },
                "tokenizer_vocab": source_tokenizer.id_to_char,
                "model_state_dict": source_model.state_dict(),
            }, checkpoint)
            validation = root / "valid.jsonl"
            validation.write_text(json.dumps({"prompt": "abc", "completion": "abc"}) + "\n", encoding="utf-8")
            config = root / "config.json"
            config.write_text(json.dumps({"valid_data": str(validation), "tokenizer_kind": "byte"}), encoding="utf-8")

            report = manager._evaluate(checkpoint, config)

            self.assertEqual(report["examples"], 1)
            self.assertEqual(report["tokenizer_kind"], "byte")
            self.assertGreater(report["tokenizer_vocab_size"], source_tokenizer.vocab_size)

    def test_evaluation_rebuilds_hybrid_unicode_vocab_from_training_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            self._enable_training(manager)
            source_tokenizer = CharTokenizer.from_texts(["seedabcし"])
            source_model = TinyCharGRU(source_tokenizer.vocab_size, embedding_dim=4, hidden_dim=8)
            checkpoint = root / "source.pt"
            torch.save({
                "model_type": "tiny_char_gru",
                "model_config": {
                    "vocab_size": source_tokenizer.vocab_size,
                    "embedding_dim": 4,
                    "hidden_dim": 8,
                    "attention_io_mode": False,
                    "latent_moe_enabled": False,
                    "expert_count": 4,
                    "expert_top_k": 2,
                },
                "tokenizer_vocab": source_tokenizer.id_to_char,
                "model_state_dict": source_model.state_dict(),
            }, checkpoint)
            train_path = root / "train.jsonl"
            valid_path = root / "valid.jsonl"
            train_path.write_text(json.dumps({"prompt": "しあああ", "completion": "x"}) + "\n", encoding="utf-8")
            valid_path.write_text(json.dumps({"prompt": "しああ", "completion": "x"}) + "\n", encoding="utf-8")
            config = root / "config.json"
            config.write_text(json.dumps({
                "train_data": str(train_path),
                "valid_data": str(valid_path),
                "tokenizer_kind": "byte",
                "hybrid_char_min_frequency": 2,
                "hybrid_char_max_tokens": 1,
            }), encoding="utf-8")

            with patch.object(TinyCharGRU, "generate_cached", return_value="x"):
                report = manager._evaluate(checkpoint, config)

            self.assertEqual(report["tokenizer_kind"], "byte_hybrid")
            self.assertEqual(report["tokenizer_vocab_size"], ByteTokenizer().vocab_size + 2)
            self.assertEqual(report["exact_matches"], 1)

    def test_queued_job_can_be_cancelled_without_spawning_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)

            cancelled = manager.cancel_job(job["id"])

            self.assertEqual(cancelled["state"], "cancelled")
            self.assertIsNotNone(cancelled["finished_at_unix"])

    def test_running_job_cancellation_targets_only_its_worker_process_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            manager.update_job(job["id"], state="running", pid=os.getpid())

            with patch("src.ai.native.learning_jobs.os.killpg") as killpg:
                cancelled = manager.cancel_job(job["id"])

            self.assertEqual(cancelled["state"], "cancelling")
            killpg.assert_called_once_with(os.getpid(), signal.SIGTERM)

    def test_dead_worker_is_reconciled_to_failed_and_cancelled_worker_does_not_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            self._enable_training(manager)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            manager.update_job(job["id"], state="running", pid=999999)
            with patch.object(manager, "_pid_is_alive", return_value=False):
                reconciled = manager.get(job["id"])
            self.assertEqual(reconciled["state"], "failed")
            self.assertEqual(reconciled["error"], "worker_process_exited_without_final_status")

            queued = manager.create_job(config_path=config, epochs=1)
            manager.update_job(queued["id"], state="cancelling")
            with patch("src.ai.native.learning_jobs.subprocess.run") as train:
                cancelled = manager.run_worker(queued["id"])
            self.assertEqual(cancelled["state"], "cancelled")
            train.assert_not_called()


    def test_worker_reuses_saved_full_candidate_evaluation_and_only_evaluates_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "checkpoints" / "dc_m01_tiny.pt"
            active.parent.mkdir(parents=True)
            self._write_valid_checkpoint(active)
            train_rows = [{"prompt": "s", "completion": "x"}]
            valid_rows = [{"prompt": "s", "completion": "x"}]
            train_path = root / "train.jsonl"
            valid_path = root / "valid.jsonl"
            train_path.write_text(json.dumps(train_rows[0]) + "\n", encoding="utf-8")
            valid_path.write_text(json.dumps(valid_rows[0]) + "\n", encoding="utf-8")
            config = root / "config.json"
            config.write_text(json.dumps({"train_data": str(train_path), "valid_data": str(valid_path)}), encoding="utf-8")
            manager = LearningJobManager(root)
            self._enable_training(manager)
            job = manager.create_job(config_path=config, epochs=1)
            manager.update_job(job["id"], state="starting", pid=os.getpid())
            commands = []
            from src.ai.native.train_sft import _dataset_fingerprint
            fingerprint = _dataset_fingerprint(train_rows, valid_rows)

            def fake_train(command, **kwargs):
                commands.append(command)
                kwargs["stdout"].write(b"trained\n")
                kwargs["stderr"].write(b"")
                candidate_path = Path(job["candidate_checkpoint"])
                self._write_valid_checkpoint(candidate_path)
                checkpoint = torch.load(candidate_path, map_location="cpu", weights_only=False)
                checkpoint["epoch"] = 1
                checkpoint["dataset_fingerprint"] = fingerprint
                torch.save(checkpoint, candidate_path)
                history = Path(job["logs_dir"]) / "train_history.jsonl"
                history.write_text(json.dumps({
                    "epoch": 1,
                    "dataset_fingerprint": fingerprint,
                    "valid_loss": 0.8,
                    "valid_exact_matches": 1,
                    "valid_examples": 1,
                    "valid_generation_evaluation": {
                        "scope": "full",
                        "examples_evaluated": 1,
                        "examples_total": 1,
                        "full_exact_check_performed": True,
                        "full_exact_matches": 1,
                    },
                }) + "\n", encoding="utf-8")
                return SimpleNamespace(returncode=0)

            baseline_report = {"loss": 1.0, "exact_matches": 0, "exact_match_ratio": 0.0}
            with (
                patch("src.ai.native.learning_jobs.subprocess.run", side_effect=fake_train),
                patch.object(manager, "_evaluate", return_value=baseline_report) as evaluate,
            ):
                result = manager.run_worker(job["id"])

            self.assertEqual(result["state"], "evaluated")
            self.assertTrue(result["evaluation"]["passed"])
            self.assertEqual(result["evaluation"]["candidate"]["loss"], 0.8)
            self.assertEqual(result["evaluation"]["candidate"]["exact_matches"], 1)
            self.assertEqual(result["evaluation"]["baseline"], baseline_report)
            evaluate.assert_called_once_with(Path(job["initial_checkpoint"]), Path(job["config_path"]))
            self.assertNotIn("--promote-best", commands[0])
            self.assertIn(str(Path(job["checkpoint_dir"])), commands[0])
            self.assertEqual((Path(job["logs_dir"]) / "train_stdout.log").read_bytes(), b"trained\n")
            self.assertEqual(active.read_bytes(), Path(job["initial_checkpoint"]).read_bytes())

    def test_training_worker_reports_signal_exit_and_keeps_streamed_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            self._enable_training(manager)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=20)
            manager.update_job(job["id"], state="starting", pid=os.getpid())

            def killed(command, **kwargs):
                kwargs["stdout"].write(b"last trainer line\n")
                kwargs["stderr"].write(b"native allocator failed\n")
                return SimpleNamespace(returncode=-9)

            with patch("src.ai.native.learning_jobs.subprocess.run", side_effect=killed):
                result = manager.run_worker(job["id"])

            self.assertEqual(result["state"], "failed")
            self.assertEqual(result["process_returncode"], -9)
            self.assertIn("SIGKILL (9)", result["error"])
            self.assertIn("native allocator failed", result["error"])
            self.assertEqual((Path(job["logs_dir"]) / "train_stdout.log").read_bytes(), b"last trainer line\n")

    def test_checkpoint_promotion_is_blocked_while_resident_runtime_is_alive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "checkpoints" / "dc_m01_tiny.pt"
            active.parent.mkdir(parents=True)
            old_bytes = self._write_valid_checkpoint(active)
            manager = LearningJobManager(root)
            self._enable_promotion(manager)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            candidate = Path(job["candidate_checkpoint"])
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(b"candidate")
            manager.update_job(job["id"], state="evaluated", evaluation={"passed": True})
            lock_path = root / "runtime" / "agent.lock"
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock_path.write_text(str(os.getpid()), encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "stop the resident runtime"):
                manager.promote(job["id"])
            self.assertEqual(active.read_bytes(), old_bytes)

    def test_auto_promote_gate_is_checked_before_worker_spawns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            self._enable_training(manager)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1, auto_promote=True)
            with (
                patch("src.ai.native.learning_jobs.subprocess.Popen") as popen,
                self.assertRaises(FeatureFrozenError),
            ):
                manager.start_job(job["id"])
            popen.assert_not_called()
            self.assertEqual(manager.get(job["id"])["state"], "queued")

    def test_promotion_requires_a_passed_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            self._enable_promotion(manager)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=1)
            candidate = Path(job["checkpoint_dir"]) / "dc_m01_tiny.pt"
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(b"candidate")
            manager.update_job(job["id"], state="evaluated", evaluation={"passed": False})
            with self.assertRaisesRegex(ValueError, "passed evaluation"):
                manager.promote(job["id"])


    def test_explicit_width_expansion_config_is_preserved_for_candidate_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "checkpoints" / "dc_m01_tiny.pt"
            active.parent.mkdir(parents=True)
            self._write_valid_checkpoint(active)
            config = root / "config.json"
            config.write_text(json.dumps({
                "embedding_dim": 8,
                "hidden_dim": 16,
                "attention_io_mode": False,
                "checkpoint_transfer": {
                    "allow_width_expansion": True,
                    "allow_attention_disable": True,
                },
            }), encoding="utf-8")
            manager = LearningJobManager(root)
            job = manager.create_job(config_path=config, epochs=20)
            frozen = json.loads(Path(job["config_path"]).read_text(encoding="utf-8"))
            self.assertEqual(frozen["embedding_dim"], 8)
            self.assertEqual(frozen["hidden_dim"], 16)
            self.assertFalse(frozen["attention_io_mode"])
            self.assertTrue(frozen["checkpoint_transfer"]["allow_width_expansion"])

    def test_job_status_exposes_latest_training_progress_from_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = LearningJobManager(root)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            job = manager.create_job(config_path=config, epochs=20)
            history = Path(job["logs_dir"]) / "train_history.jsonl"
            history.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                {
                    "epoch": 1, "train_loss": 3.0, "valid_loss": 2.9,
                    "valid_exact_matches": 0, "valid_examples": 6,
                    "valid_generation_evaluation": {"scope": "stratified_sample"},
                },
                {
                    "epoch": 2, "train_loss": 2.5, "valid_loss": 2.4,
                    "valid_exact_matches": 1, "valid_examples": 284,
                    "valid_generation_evaluation": {
                        "scope": "full", "full_exact_check_performed": True,
                        "full_exact_matches": 1, "examples_total": 284,
                    },
                },
            ]
            history.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            status = manager.get(job["id"])
            self.assertEqual(status["progress"]["epoch"], 2)
            self.assertEqual(status["progress"]["epochs"], 20)
            self.assertTrue(status["progress"]["full_exact_check_performed"])
            self.assertEqual(status["progress"]["full_exact_matches"], 1)


if __name__ == "__main__":
    unittest.main()
