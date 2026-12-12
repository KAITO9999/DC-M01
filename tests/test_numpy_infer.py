import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.ai.native.model import SEP_ID, CharTokenizer, TinyCharGRU
from src.ai.native.numpy_infer import (
    NumpyExportError,
    NumpyTinyCharGRU,
    StaleExportError,
    export_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ["<pad>", "<eos>", "<sep>", "<unk>", " ", "0", "1", "2", "3", "7", "答", "値"]


def make_checkpoint(directory: Path, **config) -> Path:
    torch.manual_seed(11)
    settings = {"vocab_size": len(VOCAB), "embedding_dim": 8, "hidden_dim": 16, **config}
    model = TinyCharGRU(**settings)
    path = directory / "model.pt"
    torch.save({
        "model_config": settings,
        "model_state_dict": model.state_dict(),
        "tokenizer_vocab": VOCAB,
    }, path)
    return path


class NumpyInferTests(unittest.TestCase):
    def check_parity(self, **config):
        with tempfile.TemporaryDirectory() as raw:
            checkpoint = make_checkpoint(Path(raw), **config)
            export = export_checkpoint(checkpoint)
            candidate = NumpyTinyCharGRU.load(export, checkpoint_path=checkpoint)
            data = torch.load(checkpoint, weights_only=False)
            reference = TinyCharGRU(**data["model_config"])
            reference.load_state_dict(data["model_state_dict"])
            reference.eval()
            tokenizer = CharTokenizer.from_vocab(VOCAB)
            rng = random.Random(3)
            for _ in range(60):
                prompt = "".join(rng.choice(VOCAB[4:] + ["x"]) for _ in range(rng.randint(0, 10)))
                ids = torch.tensor([tokenizer.encode(prompt) + [SEP_ID]])
                with torch.no_grad():
                    expected = reference(ids)[0, -1].numpy()
                self.assertTrue(np.allclose(expected, candidate.last_logits(prompt), atol=1e-4))
                self.assertEqual(
                    reference.generate(prompt, tokenizer, max_new_tokens=6),
                    candidate.generate(prompt, max_new_tokens=6),
                )

    def test_plain_gru_matches_torch(self):
        self.check_parity()

    def test_attention_io_matches_torch(self):
        self.check_parity(attention_io_mode=True)

    def test_stale_export_is_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            checkpoint = make_checkpoint(Path(raw))
            export = export_checkpoint(checkpoint)
            checkpoint.write_bytes(checkpoint.read_bytes() + b"\0")
            with self.assertRaises(StaleExportError):
                NumpyTinyCharGRU.load(export, checkpoint_path=checkpoint)

    def test_latent_moe_checkpoint_is_refused(self):
        with tempfile.TemporaryDirectory() as raw:
            checkpoint = make_checkpoint(Path(raw), latent_moe_enabled=True)
            with self.assertRaises(NumpyExportError):
                export_checkpoint(checkpoint)

    def test_numpy_generation_stops_on_long_exact_cycle(self):
        with tempfile.TemporaryDirectory() as raw:
            checkpoint = make_checkpoint(Path(raw))
            data = torch.load(checkpoint, weights_only=False)
            state = data["model_state_dict"]
            state["output.weight"].zero_()
            state["output.bias"].fill_(-1.0)
            repeated_id = VOCAB.index("a") if "a" in VOCAB else VOCAB.index("答")
            state["output.bias"][repeated_id] = 1.0
            torch.save(data, checkpoint)
            export = export_checkpoint(checkpoint)
            candidate = NumpyTinyCharGRU.load(export, checkpoint_path=checkpoint)

            output = candidate.generate("prompt", max_new_tokens=300)

            self.assertEqual(output, VOCAB[repeated_id] * 256)
            self.assertEqual(
                candidate.last_generation_stop_reason["reason"],
                "pathological_exact_token_cycle",
            )
            self.assertFalse(candidate.last_generation_stop_reason["logit_penalty_applied"])

    def test_numpy_cycle_guard_preserves_repeated_multiline_output(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            vocab = VOCAB + ["\n"]
            settings = {"vocab_size": len(vocab), "embedding_dim": 8, "hidden_dim": 16}
            model = TinyCharGRU(**settings)
            state = model.state_dict()
            state["output.weight"].zero_()
            state["output.bias"].fill_(-1.0)
            newline_id = vocab.index("\n")
            state["output.bias"][newline_id] = 1.0
            model.load_state_dict(state)
            checkpoint = directory / "multiline.pt"
            torch.save({
                "model_config": settings,
                "model_state_dict": model.state_dict(),
                "tokenizer_vocab": vocab,
            }, checkpoint)
            export = export_checkpoint(checkpoint)
            candidate = NumpyTinyCharGRU.load(export, checkpoint_path=checkpoint)

            output = candidate.generate("prompt", max_new_tokens=300)

            self.assertEqual(output, "\n" * 300)
            self.assertIsNone(candidate.last_generation_stop_reason)

    def test_module_does_not_import_torch(self):
        code = (
            "import sys; import src.ai.native.numpy_infer as m; "
            "assert 'torch' not in sys.modules, 'torch was imported'"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], check=False, cwd=ROOT, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
