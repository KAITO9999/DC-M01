import unittest

from src.model import UNK_ID
from src.train_sft import build_tokenizer


class TrainingTokenizerIntegrityTests(unittest.TestCase):
    def test_validation_only_characters_do_not_enter_training_vocabulary(self):
        rows = [{"prompt": "x:", "completion": "a"}]
        tokenizer = build_tokenizer(rows)
        self.assertEqual(tokenizer.encode("z"), [UNK_ID])
        self.assertNotIn("z", tokenizer.char_to_id)


if __name__ == "__main__":
    unittest.main()
