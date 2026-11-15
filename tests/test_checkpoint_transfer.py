import tempfile
import unittest
from pathlib import Path

import torch

from src.ai.native.checkpoint_transfer import extend_tokenizer, transfer_checkpoint
from src.ai.native.model import (
    ByteTokenizer,
    CharTokenizer,
    HybridByteTokenizer,
    TinyCharGRU,
)
from src.ai.native.subword_tokenizer import ByteBPETokenizer, ByteUnigramTokenizer
from src.ai.native.train_sft import build_example, build_tokenizer
from src.foundations.runtime.feature_freeze import (
    FeatureFreezeController,
    FeatureFrozenError,
)


class CheckpointTransferTests(unittest.TestCase):
    def setUp(self):
        self.policy_dir = tempfile.TemporaryDirectory()
        self.policy = FeatureFreezeController(Path(self.policy_dir.name) / "freeze.json")
        self.policy.set_frozen("model.student_training", False, reason="isolated test approval")
        self.policy.set_frozen("model.weight_mutation", False, reason="isolated test approval")

    def tearDown(self):
        self.policy_dir.cleanup()

    def transfer(self, model, tokenizer, path):
        return transfer_checkpoint(model, tokenizer, path, freeze_policy=self.policy)

    def test_checkpoint_transfer_is_blocked_by_default_freeze_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "active.pt"
            tokenizer = CharTokenizer.from_texts(["ab"])
            source = TinyCharGRU(tokenizer.vocab_size, embedding_dim=6, hidden_dim=10)
            torch.save({
                "model_type": "tiny_char_gru",
                "model_config": {
                    "vocab_size": tokenizer.vocab_size,
                    "embedding_dim": 6,
                    "hidden_dim": 10,
                    "attention_io_mode": False,
                },
                "tokenizer_vocab": tokenizer.id_to_char,
                "model_state_dict": source.state_dict(),
            }, path)
            target = TinyCharGRU(tokenizer.vocab_size, embedding_dim=6, hidden_dim=10)
            before = {name: value.detach().clone() for name, value in target.state_dict().items()}
            with self.assertRaises(FeatureFrozenError):
                transfer_checkpoint(target, tokenizer, path)
            for name, value in target.state_dict().items():
                torch.testing.assert_close(value, before[name])
    def test_shared_token_weights_and_gru_are_retained_when_vocab_expands(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "active.pt"
            old_tokenizer = CharTokenizer.from_texts(["ab", "seed"])
            old_model = TinyCharGRU(old_tokenizer.vocab_size, embedding_dim=6, hidden_dim=10)
            old_checkpoint = {
                "model_type": "tiny_char_gru",
                "model_config": {
                    "vocab_size": old_tokenizer.vocab_size,
                    "embedding_dim": 6,
                    "hidden_dim": 10,
                    "attention_io_mode": False,
                },
                "tokenizer_vocab": old_tokenizer.id_to_char,
                "model_state_dict": old_model.state_dict(),
            }
            torch.save(old_checkpoint, path)

            rows = [{"prompt": "ab?", "completion": "new"}]
            new_tokenizer = extend_tokenizer(rows, old_tokenizer.id_to_char)
            new_model = TinyCharGRU(new_tokenizer.vocab_size, embedding_dim=6, hidden_dim=10)
            report = self.transfer(new_model, new_tokenizer, path)

            self.assertEqual(report["shared_token_count"], len(old_tokenizer.id_to_char))
            self.assertGreater(report["new_token_count"], 0)
            self.assertEqual(len(report["source_checkpoint_sha256"]), 64)
            for char in old_tokenizer.id_to_char:
                old_id = old_tokenizer.char_to_id[char]
                new_id = new_tokenizer.char_to_id[char]
                torch.testing.assert_close(
                    new_model.embedding.weight[new_id], old_model.embedding.weight[old_id]
                )
                torch.testing.assert_close(
                    new_model.output.weight[new_id], old_model.output.weight[old_id]
                )
                torch.testing.assert_close(
                    new_model.output.bias[new_id], old_model.output.bias[old_id]
                )
            for name, tensor in old_model.state_dict().items():
                if name in {"embedding.weight", "output.weight", "output.bias"}:
                    continue
                torch.testing.assert_close(new_model.state_dict()[name], tensor)

    def test_byte_checkpoint_transfers_base_rows_into_byte_subword_tokenizers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "byte.pt"
            old_tokenizer = ByteTokenizer()
            old_model = TinyCharGRU(old_tokenizer.vocab_size, embedding_dim=6, hidden_dim=10)
            torch.save({
                "model_type": "tiny_char_gru",
                "model_config": {
                    "vocab_size": old_tokenizer.vocab_size,
                    "embedding_dim": 6,
                    "hidden_dim": 10,
                    "attention_io_mode": False,
                },
                "tokenizer_vocab": old_tokenizer.id_to_char,
                "model_state_dict": old_model.state_dict(),
            }, path)
            tokenizers = (
                ByteBPETokenizer.train(["repeat repeat repeat " * 5], vocab_size=280),
                ByteUnigramTokenizer.train(["repeat repeat repeat " * 5], vocab_size=280),
            )
            for new_tokenizer in tokenizers:
                with self.subTest(algorithm=new_tokenizer.algorithm):
                    new_model = TinyCharGRU(new_tokenizer.vocab_size, embedding_dim=6, hidden_dim=10)
                    report = self.transfer(new_model, new_tokenizer, path)
                    self.assertEqual(report["shared_token_count"], old_tokenizer.vocab_size)
                    self.assertEqual(report["tokenizer_transfer_mode"], "byte_subword_checkpoint_resume")
                    for token in old_tokenizer.id_to_char:
                        old_id = old_tokenizer.char_to_id[token]
                        new_id = new_tokenizer.char_to_id[token]
                        torch.testing.assert_close(new_model.embedding.weight[new_id], old_model.embedding.weight[old_id])
                        torch.testing.assert_close(new_model.output.weight[new_id], old_model.output.weight[old_id])

    def test_character_checkpoint_transfers_ascii_rows_into_byte_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pt"
            old_tokenizer = CharTokenizer.from_texts(["01a", "あ"])
            old_model = TinyCharGRU(old_tokenizer.vocab_size, embedding_dim=6, hidden_dim=10)
            with torch.no_grad():
                for token_id in old_tokenizer.char_to_id.values():
                    old_model.embedding.weight[token_id].fill_(float(token_id))
                    old_model.output.weight[token_id].fill_(float(token_id) + 0.5)
                    old_model.output.bias[token_id] = float(token_id) + 1.0
            torch.save({
                "model_type": "tiny_char_gru",
                "model_config": {"vocab_size": old_tokenizer.vocab_size, "embedding_dim": 6,
                                 "hidden_dim": 10, "attention_io_mode": False},
                "tokenizer_vocab": old_tokenizer.id_to_char,
                "model_state_dict": old_model.state_dict(),
            }, path)
            new_tokenizer = ByteTokenizer()
            new_model = TinyCharGRU(new_tokenizer.vocab_size, embedding_dim=6, hidden_dim=10)
            report = self.transfer(new_model, new_tokenizer, path)
            for char in "01a":
                old_id = old_tokenizer.char_to_id[char]
                new_id = new_tokenizer.char_to_id[f"<0x{ord(char):02X}>"]
                torch.testing.assert_close(new_model.embedding.weight[new_id], old_model.embedding.weight[old_id])
                torch.testing.assert_close(new_model.output.weight[new_id], old_model.output.weight[old_id])
                torch.testing.assert_close(new_model.output.bias[new_id], old_model.output.bias[old_id])
            self.assertIn("あ", report["unmapped_source_tokens"])
            self.assertEqual(report["tokenizer_transfer_mode"], "char_to_utf8_byte")
            for name, tensor in old_model.state_dict().items():
                if name in {"embedding.weight", "output.weight", "output.bias"}:
                    continue
                torch.testing.assert_close(new_model.state_dict()[name], tensor)

    def test_hybrid_byte_tokenizer_preserves_original_japanese_rows_and_byte_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy-japanese.pt"
            old_tokenizer = CharTokenizer.from_texts(["01a", "しせて日本語"])
            old_model = TinyCharGRU(old_tokenizer.vocab_size, embedding_dim=6, hidden_dim=10)
            with torch.no_grad():
                for token_id in range(old_tokenizer.vocab_size):
                    old_model.embedding.weight[token_id].fill_(float(token_id))
                    old_model.output.weight[token_id].fill_(float(token_id) + 0.5)
                    old_model.output.bias[token_id] = float(token_id) + 1.0
            torch.save({
                "model_type": "tiny_char_gru",
                "model_config": {
                    "vocab_size": old_tokenizer.vocab_size,
                    "embedding_dim": 6,
                    "hidden_dim": 10,
                    "attention_io_mode": False,
                },
                "tokenizer_vocab": old_tokenizer.id_to_char,
                "model_state_dict": old_model.state_dict(),
            }, path)

            tokenizer = build_tokenizer(
                [{"prompt": "し", "completion": "日本語"}],
                old_tokenizer.id_to_char,
                tokenizer_kind="byte",
            )
            self.assertIsInstance(tokenizer, HybridByteTokenizer)
            self.assertEqual(tokenizer.id_to_char[:ByteTokenizer().vocab_size], ByteTokenizer().id_to_char)
            self.assertTrue(set("しせて日本語").issubset(tokenizer.char_to_id))
            self.assertEqual(tokenizer.decode(tokenizer.encode("しA日本語")), "しA日本語")
            reloaded = CharTokenizer.from_vocab(tokenizer.id_to_char)
            self.assertIsInstance(reloaded, HybridByteTokenizer)
            self.assertEqual(reloaded.encode("しA日本語"), tokenizer.encode("しA日本語"))
            resumed = build_tokenizer(
                [], tokenizer.id_to_char, tokenizer_kind="byte",
                hybrid_char_min_frequency=20, hybrid_char_max_tokens=32,
            )
            self.assertEqual(resumed.id_to_char, tokenizer.id_to_char)
            with self.assertRaisesRegex(ValueError, "single characters"):
                HybridByteTokenizer(["not-a-single-character"])
            self.assertNotIn("A", tokenizer.char_to_id)
            self.assertEqual(tokenizer.encode("A"), [tokenizer.char_to_id["<0x41>"]])

            new_model = TinyCharGRU(tokenizer.vocab_size, embedding_dim=6, hidden_dim=10)
            inputs, targets, loss_mask = build_example(
                {"prompt": "しA日本語", "completion": "def"}, tokenizer,
            )
            logits = new_model(inputs.unsqueeze(0))
            self.assertEqual(tuple(logits.shape[:2]), (1, targets.numel()))
            self.assertEqual(loss_mask.numel(), targets.numel())
            report = self.transfer(new_model, tokenizer, path)
            self.assertEqual(report["unmapped_source_tokens"], [])
            self.assertEqual(report["tokenizer_transfer_mode"], "char_to_hybrid_utf8_byte")
            for char in "しせて日本語":
                old_id = old_tokenizer.char_to_id[char]
                new_id = tokenizer.char_to_id[char]
                torch.testing.assert_close(new_model.embedding.weight[new_id], old_model.embedding.weight[old_id])
                torch.testing.assert_close(new_model.output.weight[new_id], old_model.output.weight[old_id])
                torch.testing.assert_close(new_model.output.bias[new_id], old_model.output.bias[old_id])
            for char in "01a":
                old_id = old_tokenizer.char_to_id[char]
                new_id = tokenizer.char_to_id[f"<0x{ord(char):02X}>"]
                torch.testing.assert_close(new_model.embedding.weight[new_id], old_model.embedding.weight[old_id])

    def test_hybrid_byte_tokenizer_adds_only_frequent_training_characters(self):
        source = CharTokenizer.from_texts(["seedし"])
        rows = [{"prompt": "あ" * 10 + "い" * 5 + "う" * 4, "completion": "あい"}]
        tokenizer = build_tokenizer(
            rows,
            source.id_to_char,
            tokenizer_kind="byte",
            hybrid_char_min_frequency=5,
            hybrid_char_max_tokens=2,
        )

        self.assertIsInstance(tokenizer, HybridByteTokenizer)
        self.assertIn("し", tokenizer.char_to_id)
        self.assertIn("あ", tokenizer.char_to_id)
        self.assertIn("い", tokenizer.char_to_id)
        self.assertNotIn("う", tokenizer.char_to_id)
        self.assertEqual(len(tokenizer.encode("あ")), 1)
        self.assertEqual(len(tokenizer.encode("う")), 3)

    def test_legacy_checkpoint_can_start_an_opt_in_latent_moe_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pt"
            tokenizer = CharTokenizer.from_texts(["seed", "prompt", "answer"])
            legacy = TinyCharGRU(tokenizer.vocab_size, embedding_dim=6, hidden_dim=10)
            torch.save({
                "model_type": "tiny_char_gru",
                "model_config": {
                    "vocab_size": tokenizer.vocab_size,
                    "embedding_dim": 6,
                    "hidden_dim": 10,
                    "attention_io_mode": False,
                },
                "tokenizer_vocab": tokenizer.id_to_char,
                "model_state_dict": legacy.state_dict(),
            }, path)
            extended = extend_tokenizer(
                [{"prompt": "new", "completion": "answer"}],
                tokenizer.id_to_char,
            )
            moe = TinyCharGRU(
                extended.vocab_size, embedding_dim=6, hidden_dim=10,
                latent_moe_enabled=True, expert_count=3, expert_top_k=2,
            )
            report = self.transfer(moe, extended, path)
            self.assertTrue(report["newly_initialized_expert_parameters"])
            self.assertTrue(any(
                name.startswith("expert_pool.")
                for name in report["newly_initialized_expert_parameters"]
            ))

    def test_trained_moe_checkpoint_cannot_be_silently_loaded_without_experts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "moe.pt"
            tokenizer = CharTokenizer.from_texts(["seed"])
            moe = TinyCharGRU(
                tokenizer.vocab_size, embedding_dim=6, hidden_dim=10,
                latent_moe_enabled=True, expert_count=3, expert_top_k=2,
            )
            torch.save({
                "model_type": "tiny_char_gru",
                "model_config": {
                    "vocab_size": tokenizer.vocab_size,
                    "embedding_dim": 6,
                    "hidden_dim": 10,
                    "attention_io_mode": False,
                    "latent_moe_enabled": True,
                    "expert_count": 3,
                    "expert_top_k": 2,
                },
                "tokenizer_vocab": tokenizer.id_to_char,
                "model_state_dict": moe.state_dict(),
            }, path)
            legacy = TinyCharGRU(
                tokenizer.vocab_size, embedding_dim=6, hidden_dim=10,
                latent_moe_enabled=False,
            )
            with self.assertRaisesRegex(ValueError, "drop trained latent experts"):
                self.transfer(legacy, tokenizer, path)

    def test_rejects_incompatible_model_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "active.pt"
            tokenizer = CharTokenizer.from_texts(["ab"])
            model = TinyCharGRU(tokenizer.vocab_size, embedding_dim=6, hidden_dim=10)
            torch.save({
                "model_type": "tiny_char_gru",
                "model_config": {
                    "vocab_size": tokenizer.vocab_size,
                    "embedding_dim": 6,
                    "hidden_dim": 10,
                    "attention_io_mode": False,
                },
                "tokenizer_vocab": tokenizer.id_to_char,
                "model_state_dict": model.state_dict(),
            }, path)
            incompatible = TinyCharGRU(tokenizer.vocab_size, embedding_dim=7, hidden_dim=10)
            with self.assertRaisesRegex(ValueError, "embedding_dim"):
                self.transfer(incompatible, tokenizer, path)


    def test_width_expansion_and_attention_removal_require_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "active.pt"
            source_tokenizer = CharTokenizer.from_texts(["ascii seed"])
            source_model = TinyCharGRU(
                source_tokenizer.vocab_size, embedding_dim=6, hidden_dim=10,
                attention_io_mode=True,
            )
            torch.save({
                "model_type": "tiny_char_gru",
                "model_config": {
                    "vocab_size": source_tokenizer.vocab_size,
                    "embedding_dim": 6, "hidden_dim": 10,
                    "attention_io_mode": True,
                    "latent_moe_enabled": False,
                },
                "tokenizer_vocab": source_tokenizer.id_to_char,
                "model_state_dict": source_model.state_dict(),
            }, path)

            target_tokenizer = ByteTokenizer()
            target_model = TinyCharGRU(
                target_tokenizer.vocab_size, embedding_dim=8, hidden_dim=16,
                attention_io_mode=False,
            )
            before = {name: value.detach().clone() for name, value in target_model.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "width expansion requires explicit opt-in"):
                transfer_checkpoint(target_model, target_tokenizer, path, freeze_policy=self.policy)
            for name, value in target_model.state_dict().items():
                torch.testing.assert_close(value, before[name])

            with self.assertRaisesRegex(ValueError, "attention removal requires explicit opt-in"):
                transfer_checkpoint(
                    target_model, target_tokenizer, path,
                    allow_width_expansion=True, freeze_policy=self.policy,
                )

            report = transfer_checkpoint(
                target_model, target_tokenizer, path,
                allow_width_expansion=True, allow_attention_disable=True,
                freeze_policy=self.policy,
            )
            self.assertEqual(report["architecture_transfer"]["width_expanded"], True)
            self.assertEqual(report["architecture_transfer"]["attention_disabled"], True)
            self.assertEqual(report["architecture_transfer"]["source_hidden_dim"], 10)
            self.assertEqual(report["architecture_transfer"]["target_hidden_dim"], 16)

            old_ids = torch.tensor([[source_tokenizer.char_to_id["a"], source_tokenizer.char_to_id["s"]]])
            new_ids = torch.tensor([[target_tokenizer.char_to_id["<0x61>"], target_tokenizer.char_to_id["<0x73>"]]])
            old_states, _ = source_model.gru(source_model.embedding(old_ids))
            new_states, _ = target_model.gru(target_model.embedding(new_ids))
            torch.testing.assert_close(new_states[:, :, :10], old_states, rtol=1e-5, atol=1e-6)

    def test_checkpoint_transfer_rejects_width_shrink_even_with_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "active.pt"
            tokenizer = CharTokenizer.from_texts(["seed"])
            source = TinyCharGRU(tokenizer.vocab_size, embedding_dim=8, hidden_dim=16)
            torch.save({
                "model_type": "tiny_char_gru",
                "model_config": {
                    "vocab_size": tokenizer.vocab_size,
                    "embedding_dim": 8, "hidden_dim": 16,
                    "attention_io_mode": False,
                },
                "tokenizer_vocab": tokenizer.id_to_char,
                "model_state_dict": source.state_dict(),
            }, path)
            smaller = TinyCharGRU(tokenizer.vocab_size, embedding_dim=6, hidden_dim=10)
            with self.assertRaisesRegex(ValueError, "cannot shrink"):
                transfer_checkpoint(
                    smaller, tokenizer, path, allow_width_expansion=True,
                    freeze_policy=self.policy,
                )


if __name__ == "__main__":
    unittest.main()
