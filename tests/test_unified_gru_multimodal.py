import unittest

import torch
from torch import nn

from src.ai.native.model import ByteTokenizer, CharTokenizer, TinyCharGRU
from src.ai.native.train_sft import build_example, build_tokenizer


class UnifiedTinyCharGRUTests(unittest.TestCase):
    def test_byte_tokenizer_round_trips_code_and_multilingual_text(self):
        sample = "def add(a: int, b: int) -> int:\n    return a + b  # 日本語"
        tokenizer = ByteTokenizer()
        self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)
        self.assertEqual(tokenizer.vocab_size, 260)

    def test_sft_can_select_byte_tokenizer_and_reload_it_from_checkpoint_vocab(self):
        rows = [{"prompt": "def f(x):\n", "completion": "    return x + 1"}]
        tokenizer = build_tokenizer(rows, tokenizer_kind="byte")
        self.assertIsInstance(tokenizer, ByteTokenizer)
        restored = CharTokenizer.from_vocab(tokenizer.id_to_char)
        self.assertIsInstance(restored, ByteTokenizer)
        self.assertEqual(restored.decode(restored.encode("日本語 + lambda")), "日本語 + lambda")

    def test_byte_tokenizer_runs_code_through_the_existing_sft_objective(self):
        tokenizer = ByteTokenizer()
        row = {
            "prompt": "Implement add(a, b):\n",
            "completion": "def add(a, b):\n    return a + b",
        }
        inputs, targets, loss_mask = build_example(row, tokenizer)
        model = TinyCharGRU(vocab_size=tokenizer.vocab_size, embedding_dim=8, hidden_dim=12)
        logits = model(inputs.unsqueeze(0))[0]
        loss = torch.nn.functional.cross_entropy(logits[loss_mask], targets[loss_mask])
        loss.backward()
        self.assertGreater(float(model.gru.weight_ih_l0.grad.abs().sum()), 0.0)
        self.assertTrue(bool((targets < tokenizer.vocab_size).all()))

    def test_sft_can_migrate_character_checkpoint_vocab_to_byte_tokenizer(self):
        legacy_vocab = CharTokenizer.from_texts(["123"]).id_to_char
        migrated = build_tokenizer([], retained_vocab=legacy_vocab, tokenizer_kind="byte")
        self.assertIsInstance(migrated, ByteTokenizer)
        self.assertEqual(migrated.vocab_size, 260)

    def test_sft_rejects_tokenizer_kind_mismatch_with_checkpoint(self):
        vocab = ByteTokenizer().id_to_char
        with self.assertRaisesRegex(ValueError, "conflicts"):
            build_tokenizer([], retained_vocab=vocab, tokenizer_kind="char")

    def test_text_and_image_share_exactly_one_gru_core(self):
        model = TinyCharGRU(
            vocab_size=260,
            embedding_dim=8,
            hidden_dim=12,
            multimodal_enabled=True,
            visual_patch_size=4,
        )
        gru_modules = [module for module in model.modules() if isinstance(module, nn.GRU)]
        self.assertEqual(len(gru_modules), 1)
        text_logits = model(torch.tensor([[4, 5, 6]], dtype=torch.long))
        image = torch.rand(2, 3, 8, 12)
        reconstructed, states, final_state = model.forward_image(image, return_states=True)
        self.assertEqual(tuple(text_logits.shape), (1, 3, 260))
        self.assertEqual(tuple(reconstructed.shape), tuple(image.shape))
        self.assertEqual(tuple(states.shape), (2, 6, 12))
        self.assertEqual(tuple(final_state.shape), (1, 2, 12))

    def test_joint_text_image_loss_updates_the_same_recurrent_core(self):
        model = TinyCharGRU(
            vocab_size=260,
            embedding_dim=8,
            hidden_dim=12,
            multimodal_enabled=True,
            visual_patch_size=4,
        )
        text = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
        image = torch.rand(1, 3, 8, 8)
        text_loss = model(text).square().mean()
        image_loss = (model.forward_image(image) - image).square().mean()
        (text_loss + image_loss).backward()
        self.assertIsNotNone(model.gru.weight_ih_l0.grad)
        self.assertGreater(float(model.gru.weight_ih_l0.grad.abs().sum()), 0.0)

    def test_visual_reconstruction_loss_decreases_on_a_tiny_training_sample(self):
        torch.manual_seed(7)
        model = TinyCharGRU(
            vocab_size=260, embedding_dim=8, hidden_dim=16,
            multimodal_enabled=True, visual_patch_size=2,
        )
        image = torch.rand(1, 3, 4, 4)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
        with torch.no_grad():
            initial_loss = (model.forward_image(image) - image).square().mean().item()
        for _ in range(40):
            optimizer.zero_grad()
            loss = (model.forward_image(image) - image).square().mean()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            final_loss = (model.forward_image(image) - image).square().mean().item()
        self.assertLess(final_loss, initial_loss * 0.25)

    def test_visual_patch_tokens_receive_distinct_2d_coordinates(self):
        positions = TinyCharGRU._visual_position_encoding(
            2, 3, 8, device=torch.device("cpu"), dtype=torch.float32
        )
        self.assertEqual(tuple(positions.shape), (2, 3, 8))
        self.assertFalse(torch.equal(positions[0, 0], positions[0, 1]))
        self.assertFalse(torch.equal(positions[0, 0], positions[1, 0]))

    def test_image_path_rejects_invalid_shape_and_disabled_model(self):
        model = TinyCharGRU(vocab_size=16, embedding_dim=8, hidden_dim=12)
        with self.assertRaisesRegex(RuntimeError, "multimodal"):
            model.forward_image(torch.rand(1, 3, 8, 8))
        enabled = TinyCharGRU(
            vocab_size=16, embedding_dim=8, hidden_dim=12, multimodal_enabled=True
        )
        with self.assertRaisesRegex(ValueError, "RGB"):
            enabled.forward_image(torch.rand(1, 1, 8, 8))


if __name__ == "__main__":
    unittest.main()
