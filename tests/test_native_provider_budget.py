import unittest
from pathlib import Path
from typing import ClassVar

from src.ai.native.model import CharTokenizer
from src.ai.native.provider import NativeProviderSession
from src.foundations.runtime.context_budget import ContextBudgetSettings


class FakeRuntime:
    turn_count = 3
    last_input_coverage: ClassVar[dict[str, int]] = {"known": 2}
    last_curiosity: ClassVar[dict[str, bool]] = {"skipped": True}

    def __init__(self, answer):
        self.answer = answer
        self.received = None

    def respond(self, prompt):
        self.received = prompt
        return self.answer

    def close(self):
        return None

    def correct_last_answer(self, answer):
        return answer

    def record_feedback(self, positive):
        return {"positive": positive}


class NativeProviderBudgetTests(unittest.TestCase):
    def test_status_exposes_user_context_budget(self):
        runtime = FakeRuntime("answer")
        tokenizer = CharTokenizer.from_texts(["hello answer"])
        settings = ContextBudgetSettings()
        session = NativeProviderSession(
            runtime,
            backend="CPU",
            route="DC_MEMORY",
            model_id="test",
            checkpoint_path=Path("checkpoint.pt"),
            tokenizer=tokenizer,
            budget_settings=settings,
        )
        status = session.handle({"action": "status"})
        self.assertEqual(status["context_budget"]["context_display"], "4K")
        self.assertEqual(status["context_budget"]["input_tokens"], 1536)

    def test_status_exposes_native_state_bridge_without_claiming_accelerator_dispatch(self):
        class FakeBridge:
            def describe(self):
                return {"state_domains_are_distinct": True, "accelerator_dispatch_verified": False}

        session = NativeProviderSession(
            FakeRuntime("answer"), backend="CPU", route="DC_MEMORY",
            model_id="test", checkpoint_path=Path("checkpoint.pt"),
            native_memory_bridge=FakeBridge(),
        )
        status = session.handle({"action": "status"})
        self.assertTrue(status["native_memory_state_bridge"]["state_domains_are_distinct"])
        self.assertFalse(status["native_memory_state_bridge"]["accelerator_dispatch_verified"])
        self.assertTrue(status["native_memory_state_bridge"]["active_for_inference"])

    def test_native_memory_bridge_is_not_claimed_active_on_gpu_or_model_native_routes(self):
        class FakeBridge:
            def describe(self):
                return {"state_domains_are_distinct": True}

        for backend, route in (("GPU", "DC_MEMORY"), ("CPU", "MODEL_NATIVE")):
            session = NativeProviderSession(
                FakeRuntime("answer"), backend=backend, route=route,
                model_id="test", checkpoint_path=Path("checkpoint.pt"),
                native_memory_bridge=FakeBridge(),
            )
            status = session.handle({"action": "status"})
            self.assertFalse(status["native_memory_state_bridge"]["active_for_inference"])

    def test_chat_compresses_output_and_returns_diagnostic_context_data(self):
        answer = (
            "Main answer: preserve the three retry attempts.\n\n"
            "Secondary detail about unrelated weather and historical trivia.\n\n"
            + ("Additional unrelated material. " * 400)
        )
        tokenizer = CharTokenizer.from_texts(["topic Main answer preserve retry attempts"])
        settings = ContextBudgetSettings(
            input_tokens=512, output_tokens=512, context_tokens=4096,
            output_draft_leverage=2.0,
        )
        runtime = FakeRuntime(answer)
        session = NativeProviderSession(
            runtime,
            backend="CPU",
            route="DC_MEMORY",
            model_id="test",
            checkpoint_path=Path("checkpoint.pt"),
            tokenizer=tokenizer,
            budget_settings=settings,
            context_metrics=lambda: {"token_count": 128, "exact": True},
        )
        result = session.handle({"action": "chat", "prompt": "topic"})
        self.assertIn("Main answer", result["answer"])
        self.assertLessEqual(result["context_budget"]["output"]["output_tokens"]["token_count"], 512)
        self.assertTrue(result["context_budget"]["output"]["diagnostic_only"])
        self.assertEqual(result["context_budget"]["input"]["token_count"], 128)
        self.assertEqual(runtime.received, "topic")

    def test_readonly_web_search_is_exposed_as_query_only_host_action(self):
        class FakeSearch:
            def __init__(self):
                self.received = None

            def search(self, query, **kwargs):
                self.received = (query, kwargs)
                return {"query": query, "preview": [{"title": "result"}], "network_access_performed": True}

        search = FakeSearch()
        session = NativeProviderSession(
            FakeRuntime("unused"), backend="CPU", route="DC_MEMORY",
            model_id="test", checkpoint_path=Path("checkpoint.pt"),
            web_search=search,
        )
        result = session.handle({"action": "web_search", "query": "Python GRU code"})
        self.assertEqual(result["query"], "Python GRU code")
        self.assertEqual(search.received[0], "Python GRU code")
        self.assertEqual(search.received[1]["operation"], "search")
        self.assertEqual(search.received[1]["input_surface"], "search_query")

    def test_readonly_web_search_rejects_non_query_fields(self):
        session = NativeProviderSession(
            FakeRuntime("unused"), backend="CPU", route="DC_MEMORY",
            model_id="test", checkpoint_path=Path("checkpoint.pt"),
            web_search=object(),
        )
        with self.assertRaisesRegex(PermissionError, "rejects non-query fields"):
            session.handle({"action": "web_search", "query": "docs", "url": "https://example.com"})

    def test_chat_runs_inside_resource_execution_slot_and_reports_governor_state(self):
        from contextlib import contextmanager

        class FakeResourceController:
            entered = False

            @contextmanager
            def execution_slot(self):
                self.entered = True
                yield {"worker_scale": 0.5, "recommended_worker_slots": 1, "unknown_backends": ["GPU", "NPU"]}

            def describe(self):
                return {"enabled": True, "max_worker_slots": 2}

        resource_controller = FakeResourceController()
        runtime = FakeRuntime("resource guarded answer")
        session = NativeProviderSession(
            runtime, backend="CPU", route="DC_MEMORY", model_id="test",
            checkpoint_path=Path("checkpoint.pt"), resource_execution_controller=resource_controller,
        )
        status = session.handle({"action": "status"})
        result = session.handle({"action": "chat", "prompt": "hello"})
        self.assertTrue(status["resource_execution_control"]["enabled"])
        self.assertTrue(resource_controller.entered)
        self.assertEqual(result["answer"], "resource guarded answer")
        self.assertEqual(result["resource_control"]["recommended_worker_slots"], 1)

    def test_output_without_tokenizer_keeps_legacy_response(self):
        runtime = FakeRuntime("unchanged")
        session = NativeProviderSession(
            runtime,
            backend="CPU",
            route="MODEL_NATIVE",
            model_id="test",
            checkpoint_path=Path("checkpoint.pt"),
        )
        result = session.handle({"action": "chat", "prompt": "prompt"})
        self.assertEqual(result["answer"], "unchanged")
        self.assertIsNone(result["context_budget"]["output"])


if __name__ == "__main__":
    unittest.main()
