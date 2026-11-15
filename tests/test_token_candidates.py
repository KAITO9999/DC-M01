import json
import tempfile
import unittest
from pathlib import Path

from src.ai.native.token_candidates import TokenCandidateStore
from src.ai.native.train_sft import build_tokenizer


class TokenCandidateStoreTests(unittest.TestCase):
    def test_manual_tokens_are_pending_until_explicit_approval(self):
        with tempfile.TemporaryDirectory() as directory:
            store = TokenCandidateStore(Path(directory) / "tokens.jsonl")
            added = store.add(["import", "Tensor", "λx"])
            self.assertEqual(len(added["added"]), 3)
            self.assertEqual(store.approved_tokens(), [])
            store.approve(added["added"][0]["id"])
            self.assertEqual(store.approved_tokens(), ["import"])

    def test_duplicate_add_is_idempotent_and_rejection_is_terminal(self):
        with tempfile.TemporaryDirectory() as directory:
            store = TokenCandidateStore(Path(directory) / "tokens.jsonl")
            first = store.add(["numpy"])["added"][0]
            second = store.add(["numpy"])
            self.assertEqual(second["added"], [])
            self.assertEqual(second["duplicates"], ["numpy"])
            rejected = store.reject(first["id"], reason="not useful")
            self.assertEqual(rejected["status"], "rejected")
            self.assertEqual(store.approved_tokens(), [])

    def test_rejects_special_tokens_empty_and_control_character_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            store = TokenCandidateStore(Path(directory) / "tokens.jsonl")
            for tokens in (["<pad>"], [""], ["a"], ["line\nbreak"], ["\x00"]):
                with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                    store.add(tokens)

    def test_approved_store_candidates_are_the_only_candidates_passed_to_training_tokenizer(self):
        with tempfile.TemporaryDirectory() as directory:
            store = TokenCandidateStore(Path(directory) / "tokens.jsonl")
            added = store.add(["numpy", "pandas"])["added"]
            store.approve(added[0]["id"])
            tokenizer = build_tokenizer(
                [{"prompt": "import numpy", "completion": "numpy"}],
                tokenizer_kind="char",
                manual_tokens=store.approved_tokens(),
            )
            self.assertIn("numpy", tokenizer.id_to_char)
            self.assertNotIn("pandas", tokenizer.id_to_char)
            self.assertEqual(tokenizer.manual_tokens_used, ["numpy"])

    def test_only_approved_tokens_present_in_training_rows_enter_tokenizer(self):
        tokenizer = build_tokenizer(
            [{"prompt": "Use pathlib.Path.read_text", "completion": "read_text"}],
            tokenizer_kind="char",
            manual_tokens=["Path.read_text", "not_present", "pathlib"],
        )
        self.assertIn("Path.read_text", tokenizer.id_to_char)
        self.assertIn("pathlib", tokenizer.id_to_char)
        self.assertNotIn("not_present", tokenizer.id_to_char)
        self.assertEqual(tokenizer.decode(tokenizer.encode("Path.read_text")), "Path.read_text")

    def test_training_row_merge_deduplicates_prompt_and_completion_pairs(self):
        from src.ai.native.train_sft import merge_candidate_rows

        base = [{"prompt": "A", "completion": "B", "source": "base"}]
        candidates = [
            {"prompt": "A", "completion": "B", "source": "duplicate"},
            {"prompt": "C", "completion": "D", "source": "demo"},
        ]
        merged, added = merge_candidate_rows(base, candidates)
        self.assertEqual(added, 1)
        self.assertEqual([(row["prompt"], row["completion"]) for row in merged], [("A", "B"), ("C", "D")])
        self.assertEqual(merged[1]["source"], "demo")

    def test_malformed_json_record_with_unhashable_status_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens.jsonl"
            path.write_text(json.dumps({
                "schema_version": 1,
                "id": "candidate-id",
                "token": "numpy",
                "token_sha256": "0" * 64,
                "source": "manual",
                "status": [],
                "reason": None,
            }) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                TokenCandidateStore(path).list()

    def test_greedy_piece_encoding_uses_manual_piece_as_one_token(self):
        tokenizer = build_tokenizer(
            [{"prompt": "import numpy", "completion": "numpy"}],
            tokenizer_kind="char",
            manual_tokens=["numpy"],
        )
        encoded = tokenizer.encode("numpy")
        self.assertEqual(len(encoded), 1)
        self.assertEqual(tokenizer.decode(encoded), "numpy")

    def test_byte_tokenizer_can_use_approved_manual_pieces_with_byte_fallback(self):
        tokenizer = build_tokenizer(
            [{"prompt": "import numpy λ", "completion": "numpy λ"}],
            tokenizer_kind="byte",
            manual_tokens=["numpy"],
        )
        encoded = tokenizer.encode("numpy λ")
        self.assertEqual(tokenizer.decode(encoded), "numpy λ")
        self.assertEqual(encoded[0], tokenizer.char_to_id["numpy"])


if __name__ == "__main__":
    unittest.main()
