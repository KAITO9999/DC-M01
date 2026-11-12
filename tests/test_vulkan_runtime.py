import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import src.vulkan_gru_backend as backend
from src.canonical_weights import CanonicalWeightStore
from src.model import CharTokenizer, TinyCharGRU
from src.vulkan_gru_backend import EXECUTABLE, SHADER, export_weights, generate


@unittest.skipUnless(EXECUTABLE.is_file() and SHADER.is_file(), "Vulkan backend has not been built")
class VulkanInferenceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.checkpoint = torch.load(
            root / "checkpoints" / "dc_m01_tiny.pt",
            map_location="cpu",
            weights_only=False,
        )
        cls.tokenizer = CharTokenizer.from_vocab(cls.checkpoint["tokenizer_vocab"])
        cls.model = TinyCharGRU(**cls.checkpoint["model_config"])
        cls.model.load_state_dict(cls.checkpoint["model_state_dict"])
        cls.model.eval()

    def test_vulkan_gru_refuses_attention_mode_it_does_not_implement(self):
        if not self.model.attention_io_mode:
            self.skipTest("active checkpoint does not enable attention")
        with self.assertRaisesRegex(RuntimeError, "attention_io_mode"):
            generate("数値 99 に対して応答せよ。", max_new_tokens=8)

    def test_canonical_route_also_refuses_unsupported_attention_mode(self):
        if not self.model.attention_io_mode:
            self.skipTest("active checkpoint does not enable attention")
        canonical = CanonicalWeightStore(self.model)
        with self.assertRaisesRegex(RuntimeError, "attention_io_mode"):
            generate(
                "数値 99 に対して応答せよ。",
                max_new_tokens=8,
                canonical_store=canonical,
                tokenizer=self.tokenizer,
            )

    def test_vulkan_gru_matches_cpu_greedy_generation_for_supported_non_attention_model(self):
        model_config = dict(self.checkpoint["model_config"])
        model_config["attention_io_mode"] = False
        model = TinyCharGRU(**model_config)
        model.load_state_dict(self.checkpoint["model_state_dict"])
        model.eval()
        with tempfile.TemporaryDirectory() as temp_dir:
            weights = Path(temp_dir) / "weights.bin"
            manifest = Path(temp_dir) / "manifest.json"
            export_weights(
                model.state_dict(),
                model_config,
                weights_path=weights,
                manifest_path=manifest,
            )
            patched_checkpoint = dict(self.checkpoint)
            patched_checkpoint["model_config"] = model_config
            with (
                patch.object(backend, "_load_model",
                             return_value=(patched_checkpoint, self.tokenizer, model)),
                patch.object(backend, "_ensure_ready"),
                patch.object(backend, "WEIGHTS", weights),
                patch.object(backend, "EXECUTABLE", EXECUTABLE),
                patch.object(backend, "SHADER", SHADER),
            ):
                prompts = [
                    "数値 7 に対して応答せよ。",
                    "数値 12 に対して応答せよ。",
                    "数値 99 に対して応答せよ。",
                ]
                with torch.inference_mode():
                    for prompt in prompts:
                        with self.subTest(prompt=prompt):
                            expected = model.generate(prompt, self.tokenizer, max_new_tokens=8)
                            actual, details = generate(prompt, max_new_tokens=8)
                            self.assertEqual(details["status"], "OK")
                            # The Vulkan loader may expose physical mobile GPUs or a
                            # software implementation such as llvmpipe. The device
                            # identity must be reported, but a vendor is not portable.
                            self.assertTrue(details["device"].strip())
                            self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
