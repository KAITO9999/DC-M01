import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agent_runtime import PersistentAgentRuntime, run_console
from src.markdown_history_cache import MarkdownHistoryCache
from src.model import CharTokenizer


class FakeLearner:
    def __init__(self):
        self.rows = []

    def learn(self, prompt, correction):
        self.rows.append((prompt, correction))
        return {"updated": True, "loss": 0.42, "updates_this_session": len(self.rows)}


class FakeFeedbackStore:
    def __init__(self):
        self.rows = []

    def record(self, event, score, *, details=None):
        row = {"event": event, "raw_score": score, "display_level": 1.0 if score > 0 else -1.0, "details": details or {}}
        self.rows.append(row)
        return row


class PersistentAgentRuntimeTests(unittest.TestCase):
    def test_memory_first_response_uses_workspace_and_preserves_answer(self):
        seen = []
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md")
            runtime = PersistentAgentRuntime(lambda prompt: seen.append(prompt) or "答え",
                                             memory_first=True,
                                             audit_path=Path(directory) / "audit.jsonl",
                                             markdown_cache=cache)
            answer = runtime.respond("質問")
            self.assertEqual(answer, "答え")
            self.assertEqual(seen, ["質問"])
            self.assertEqual(runtime.workspace.read("prompt"), "質問")
            self.assertEqual(runtime.workspace.read("answer"), "答え")
            self.assertEqual(runtime.turn_count, 1)
            self.assertEqual(cache.recent_sessions(), [("質問", "答え")])
    def test_runtime_context_scoring_and_answer_commit_are_owned_by_memory_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md")
            cache.append_session("database retry policy", "bounded retry after error")
            runtime = PersistentAgentRuntime(
                lambda prompt: "memory answer", memory_first=True,
                audit_path=Path(directory) / "audit.jsonl", markdown_cache=cache,
            )
            self.assertEqual(runtime.respond("database retry policy"), "memory answer")
            graph = runtime.reasoner.memory_core.inspect()
            self.assertEqual(graph["owner"], "memory_graph")
            self.assertTrue(any(row["phase"] == "score" for row in graph["trace"]))
            self.assertTrue(any(row["phase"] == "commit" and row["answer_verified"] for row in graph["trace"]))
            self.assertEqual(graph["snapshot"]["cells"]["answer"]["value"], "memory answer")

    def test_curiosity_pulse_runs_after_response_without_changing_answer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = PersistentAgentRuntime(
                lambda prompt: "回答",
                memory_first=True,
                audit_path=root / "audit.jsonl",
                markdown_cache=MarkdownHistoryCache(root / "md"),
                curiosity_enabled=True,
                curiosity_budget=1,
                curiosity_directory=root / "curiosity",
            )
            answer = runtime.respond("未知の条件AとBを分解して理解したい")
            self.assertEqual(answer, "回答")
            self.assertIsNotNone(runtime.last_curiosity)
            self.assertTrue(runtime.last_curiosity["plan"]["selected_actions"])
            self.assertTrue((root / "curiosity" / "curiosity_events.jsonl").is_file())

    def test_curiosity_is_opt_in_for_direct_runtime_construction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = PersistentAgentRuntime(
                lambda prompt: "回答",
                memory_first=True,
                audit_path=root / "audit.jsonl",
                markdown_cache=MarkdownHistoryCache(root / "md"),
            )
            self.assertEqual(runtime.respond("未知の条件"), "回答")
            self.assertIsNone(runtime.last_curiosity)

    def test_console_stays_alive_and_supports_correction_driven_online_learning(self):
        output = io.StringIO()
        seen = []
        learner = FakeLearner()
        feedback = FakeFeedbackStore()
        with tempfile.TemporaryDirectory() as directory:
            runtime = PersistentAgentRuntime(
                lambda prompt: seen.append(prompt) or f"返答:{prompt}",
                memory_first=True,
                audit_path=Path(directory) / "audit.jsonl",
                online_learner=learner,
                feedback_store=feedback,
                markdown_cache=MarkdownHistoryCache(Path(directory) / "md"),
            )
            with patch("builtins.input", side_effect=["一つ目", ":feedback bad", ":correct 正解", "二つ目", ":quit"]):
                run_console(runtime, output=output)
        self.assertIn("返答:一つ目", output.getvalue())
        self.assertIn("一つ目 正解", seen[1])
        self.assertTrue(seen[1].endswith("二つ目"))
        self.assertIn("オンライン学習更新", output.getvalue())
        self.assertEqual(learner.rows, [("一つ目", "正解")])
        self.assertEqual([row["raw_score"] for row in feedback.rows], [-1.0, 1.0])
        self.assertEqual(runtime.turn_count, 2)

    def test_model_input_uses_only_training_vocabulary_and_rejects_unknown_prompt_chars(self):
        tokenizer = CharTokenizer.from_texts(["数値 1 に対して応答せよ。", "1"])
        seen = []
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md")
            runtime = PersistentAgentRuntime(
                lambda prompt: seen.append(prompt) or "1",
                memory_first=True, audit_path=Path(directory) / "audit.jsonl",
                markdown_cache=cache, tokenizer=tokenizer,
            )
            answer = runtime.respond("数値 1 に対して応答せよ。")
            self.assertEqual(answer, "1")
            self.assertEqual(runtime.last_input_coverage["unknown_count"], 0)
            self.assertEqual(len(seen), 1)
            self.assertTrue(all(char in tokenizer.char_to_id for char in seen[0]))

            rejected = runtime.respond("ユーザー: 1")
            self.assertIn("推論をスキップ", rejected)
            self.assertGreater(runtime.last_input_coverage["unknown_count"], 0)
            self.assertEqual(len(seen), 1)
            self.assertEqual(cache.recent_sessions()[-1][0], "ユーザー: 1")

    def test_unknown_character_correction_is_rejected_before_learning(self):
        tokenizer = CharTokenizer.from_texts(["数値 1 に対して応答せよ。", "1"])
        learner = FakeLearner()
        with tempfile.TemporaryDirectory() as directory:
            runtime = PersistentAgentRuntime(
                lambda prompt: "1", memory_first=True, online_learner=learner,
                audit_path=Path(directory) / "audit.jsonl",
                markdown_cache=MarkdownHistoryCache(Path(directory) / "md"),
                tokenizer=tokenizer,
            )
            runtime.respond("数値 1 に対して応答せよ。")
            with self.assertRaisesRegex(ValueError, "語彙外"):
                runtime.correct_last_answer("正解")
        self.assertEqual(learner.rows, [])

    def test_correction_before_any_answer_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = PersistentAgentRuntime(lambda prompt: "unexpected", memory_first=True,
                                             online_learner=FakeLearner(),
                                             audit_path=Path(directory) / "audit.jsonl",
                                             markdown_cache=MarkdownHistoryCache(Path(directory) / "md"))
        with self.assertRaisesRegex(ValueError, "訂正対象"):
            runtime.correct_last_answer("正解")

    def test_empty_prompts_are_ignored_and_exit_alias_is_supported(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            runtime = PersistentAgentRuntime(lambda prompt: "unexpected", memory_first=True,
                                             audit_path=Path(directory) / "audit.jsonl",
                                             markdown_cache=MarkdownHistoryCache(Path(directory) / "md"))
        with patch("builtins.input", side_effect=["", "   ", "exit"]):
            run_console(runtime, output=output)
        self.assertEqual(runtime.turn_count, 0)


if __name__ == "__main__":
    unittest.main()

class PersistentAgentBatchRuntimeTests(unittest.TestCase):
    def test_respond_many_overlaps_next_memory_prepare_with_current_batch_inference(self):
        import threading
        from unittest.mock import patch

        from src.pattern_reasoning import MemoryRegionReasoner

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            second_prepare_started = threading.Event()
            release_second_prepare = threading.Event()
            second_prepare_finished = threading.Event()
            calls = []
            original_prepare = MemoryRegionReasoner.prepare

            def slow_prepare(reasoner, prompt, history):
                if prompt == 'second task':
                    second_prepare_started.set()
                    if not release_second_prepare.wait(3):
                        raise TimeoutError('overlap gate was not released')
                    second_prepare_finished.set()
                return original_prepare(reasoner, prompt, history)

            def infer_batch(prompts):
                calls.append(list(prompts))
                if len(calls) == 1:
                    self.assertTrue(second_prepare_started.wait(1), 'next chunk did not start during inference')
                    self.assertFalse(second_prepare_finished.is_set(), 'next preparation finished before inference began')
                    release_second_prepare.set()
                return [f'answer:{len(calls) - 1}']

            runtime = PersistentAgentRuntime(
                lambda prompt: 'single', infer_batch=infer_batch,
                memory_first=True, batch_size=1,
                audit_path=root / 'audit.jsonl',
                markdown_cache=MarkdownHistoryCache(root / 'md'),
            )
            try:
                with patch.object(MemoryRegionReasoner, 'prepare', slow_prepare):
                    answers = runtime.respond_many(['first task', 'second task'])
            finally:
                release_second_prepare.set()

            self.assertEqual(answers, ['answer:0', 'answer:1'])
            self.assertEqual(len(calls), 2)
            self.assertEqual(runtime.turn_count, 2)
            self.assertEqual(runtime.last_prompt, 'second task')
            self.assertEqual(runtime.last_answer, 'answer:1')
            self.assertEqual(runtime.workspace.read('answer'), 'answer:1')
            self.assertTrue(runtime.last_batch_metadata['overlap_used'])
            self.assertEqual(runtime.last_batch_metadata['batch_sizes'], [1, 1])
            self.assertEqual(runtime.markdown_cache.recent_sessions(limit=2), [
                ('first task', 'answer:0'), ('second task', 'answer:1'),
            ])
