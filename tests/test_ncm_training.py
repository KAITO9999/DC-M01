import argparse
import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.ai.native.ncm_training import train_codec, train_generator


def _row(text, family, source):
    return {
        "text": text,
        "family_id": family,
        "source_id": source,
        "license": "Internal-Synthetic",
        "provenance": {"kind": "synthetic-test", "fixture": "ncm-training"},
        "verified": True,
    }


class NCMTrainingPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.train = self._write("train.jsonl", [
            _row("alpha byte codec sample", "train-a", "src-a"),
            _row("bravo codec learning sample", "train-b", "src-b"),
            _row("charlie hierarchy sample", "train-c", "src-c"),
            _row("delta residual code sample", "train-d", "src-d"),
        ])
        self.valid = self._write("valid.jsonl", [
            _row("echo validation sample", "valid-a", "src-e"),
            _row("foxtrot heldout sample", "valid-b", "src-f"),
        ])
        self.test = self._write("test.jsonl", [
            _row("golf hidden test sample", "test-a", "src-g"),
            _row("hotel independent test", "test-b", "src-h"),
        ])
        self.config = {
            "sequence_length": 64,
            "batch_size": 2,
            "epochs": 1,
            "seed": 17,
            "checkpoint_interval_steps": 1,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "max_grad_norm": 1.0,
            "codec": {
                "vocab_size": 260,
                "latent_dim": 16,
                "codebook_sizes": [8, 8, 8, 8],
                "level_fractions": [0.125, 0.25, 0.5, 1.0],
                "compression_factor": 4,
                "commitment_beta": 0.25,
                "nested_dropout": True,
                "pad_id": 0,
                "max_sequence_length": 64,
            },
            "generator": {
                "hidden_dim": 24,
                "max_positions": 16,
                "corruption_rates": [0.1, 0.15, 0.2, 0.25],
                "corruption_mode": "replace",
                "level_loss_alpha": 1.0,
            },
        }
        self.code_revision = "test-immutable-revision"

    def tearDown(self):
        self.temp.cleanup()

    def _write(self, name, rows):
        path = self.root / name
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        return path

    def _args(self, output_dir, *, phase, resume=False, max_steps=None, codec_checkpoint=None):
        return argparse.Namespace(
            train_jsonl=str(self.train),
            valid_jsonl=str(self.valid),
            test_jsonl=str(self.test),
            output_dir=str(output_dir),
            phase=phase,
            device="cpu",
            resume=resume,
            max_steps=max_steps,
            code_revision=self.code_revision,
            codec_checkpoint=None if codec_checkpoint is None else str(codec_checkpoint),
            training_overrides={},
        )

    def test_codec_and_generator_candidate_pipelines_finish_without_promotion(self):
        codec_dir = self.root / "codec"
        codec_result = train_codec(
            self._args(codec_dir, phase="codec"), raw_config=self.config
        )
        self.assertTrue(codec_result["candidate_only"])
        self.assertEqual(codec_result["code_revision"], self.code_revision)
        codec_path = Path(codec_result["checkpoint"])
        self.assertTrue(codec_path.is_file())
        codec_manifest = json.loads((codec_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertFalse(codec_manifest["promoted"])
        self.assertEqual(codec_manifest["code_revision"], self.code_revision)
        self.assertGreater(codec_manifest["metrics"][0]["validation"]["evaluated_tokens"], 0)

        generator_dir = self.root / "generator"
        generator_result = train_generator(
            self._args(generator_dir, phase="generator", codec_checkpoint=codec_path),
            raw_config=self.config,
        )
        self.assertTrue(generator_result["candidate_only"])
        generator_path = Path(generator_result["checkpoint"])
        self.assertTrue(generator_path.is_file())
        generator_state = torch.load(generator_path, map_location="cpu", weights_only=False)
        self.assertEqual(generator_state["phase"], "generator_candidate")
        self.assertEqual(generator_state["codec_code_revision"], self.code_revision)
        self.assertEqual(generator_state["code_revision"], self.code_revision)
        self.assertEqual(generator_state["generator_config"]["recurrent_core_count"], 1)
        self.assertEqual(generator_state["generator_config"]["position_mode"], "parallel")
        generator_manifest = json.loads(
            (generator_dir / "run_manifest.json").read_text(encoding="utf-8")
        )
        self.assertFalse(generator_manifest["promoted"])
        validation = generator_manifest["metrics"][0]["validation"]
        self.assertIn("generated_token_accuracy", validation)
        self.assertIn("generated_exact_sequence_accuracy", validation)

        sequential_config = dict(self.config)
        sequential_config["generator"] = dict(self.config["generator"], position_mode="sequential")
        sequential_dir = self.root / "generator-sequential"
        sequential_result = train_generator(
            self._args(sequential_dir, phase="generator", codec_checkpoint=codec_path),
            raw_config=sequential_config,
        )
        sequential_state = torch.load(
            sequential_result["checkpoint"], map_location="cpu", weights_only=False
        )
        self.assertEqual(sequential_state["generator_config"]["position_mode"], "sequential")

    def test_codec_resume_matches_uninterrupted_training(self):
        uninterrupted_dir = self.root / "uninterrupted"
        uninterrupted = train_codec(
            self._args(uninterrupted_dir, phase="codec"), raw_config=self.config
        )
        interrupted_dir = self.root / "interrupted"
        stopped = train_codec(
            self._args(interrupted_dir, phase="codec", max_steps=1),
            raw_config=self.config,
        )
        self.assertEqual(stopped["status"], "interrupted")
        self.assertEqual(stopped["global_step"], 1)
        self.assertFalse(stopped["candidate_ready"])
        resumed = train_codec(
            self._args(interrupted_dir, phase="codec", resume=True),
            raw_config=self.config,
        )
        self.assertEqual(resumed["global_step"], uninterrupted["global_step"])

        full_state = torch.load(uninterrupted["checkpoint"], map_location="cpu", weights_only=False)
        resumed_state = torch.load(resumed["checkpoint"], map_location="cpu", weights_only=False)
        self.assertEqual(full_state["global_step"], resumed_state["global_step"])
        self.assertEqual(full_state["metrics"], resumed_state["metrics"])
        for key, value in full_state["codec_state"].items():
            self.assertTrue(torch.equal(value, resumed_state["codec_state"][key]), key)

    def test_generator_resume_matches_uninterrupted_training(self):
        codec_dir = self.root / "codec-resume"
        codec_result = train_codec(
            self._args(codec_dir, phase="codec"), raw_config=self.config
        )
        codec_path = Path(codec_result["checkpoint"])

        full_dir = self.root / "generator-full"
        full = train_generator(
            self._args(full_dir, phase="generator", codec_checkpoint=codec_path),
            raw_config=self.config,
        )
        interrupted_dir = self.root / "generator-interrupted"
        stopped = train_generator(
            self._args(interrupted_dir, phase="generator", max_steps=1,
                       codec_checkpoint=codec_path),
            raw_config=self.config,
        )
        self.assertEqual(stopped["status"], "interrupted")
        self.assertFalse(stopped["candidate_ready"])
        resumed = train_generator(
            self._args(interrupted_dir, phase="generator", resume=True,
                       codec_checkpoint=codec_path),
            raw_config=self.config,
        )
        full_state = torch.load(full["checkpoint"], map_location="cpu", weights_only=False)
        resumed_state = torch.load(resumed["checkpoint"], map_location="cpu", weights_only=False)
        self.assertEqual(full_state["global_step"], resumed_state["global_step"])
        self.assertEqual(full_state["metrics"], resumed_state["metrics"])
        for key, value in full_state["generator_state"].items():
            self.assertTrue(torch.equal(value, resumed_state["generator_state"][key]), key)

    def test_code_revision_is_mandatory_and_sequence_limit_is_consistent(self):
        args = self._args(self.root / "bad", phase="codec")
        args.code_revision = None
        with self.assertRaisesRegex(ValueError, "immutable --code-revision"):
            train_codec(args, raw_config=self.config)
        invalid = dict(self.config)
        invalid["codec"] = dict(self.config["codec"], max_sequence_length=32)
        with self.assertRaisesRegex(ValueError, "max_sequence_length"):
            train_codec(self._args(self.root / "bad-length", phase="codec"), raw_config=invalid)


if __name__ == "__main__":
    unittest.main()
