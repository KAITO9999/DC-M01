from __future__ import annotations

import importlib
import unittest
from pathlib import Path


class FoundationBoundaryTests(unittest.TestCase):
    def test_native_and_external_model_packages_are_separate(self):
        native = importlib.import_module("src.ai.native.model")
        external = importlib.import_module("src.ai.external.llama_cpp")
        self.assertEqual(native.TinyCharGRU.__module__, "src.ai.native.model")
        self.assertTrue(hasattr(external, "ExternalLLMRunner"))
        self.assertNotEqual(native.__package__, external.__package__)
        trainer = importlib.import_module("src.ai.native.train_sft")
        self.assertEqual(trainer.ROOT.resolve(), Path(__file__).resolve().parents[1])

    def test_model_agnostic_foundations_have_explicit_packages(self):
        modules = (
            "src.foundations.memory.store",
            "src.foundations.memory.reasoning",
            "src.foundations.memory.workspace",
            "src.foundations.compute.executor",
            "src.foundations.learning.memory",
            "src.foundations.learning.economy",
            "src.foundations.execution.actions",
        )
        for module_name in modules:
            with self.subTest(module=module_name):
                self.assertIsNotNone(importlib.import_module(module_name))

    def test_legacy_imports_are_identity_preserving_compatibility_paths(self):
        pairs = (
            ("src.model", "src.ai.native.model"),
            ("src.train_sft", "src.ai.native.train_sft"),
            ("src.online_learning", "src.ai.native.online_learning"),
            ("src.external_llm", "src.ai.external.llama_cpp"),
            ("src.model_inference", "src.ai.external.llama_inference"),
            ("src.smol_memory_runtime", "src.ai.external.memory_runtime"),
            ("src.memory_store", "src.foundations.memory.store"),
            ("src.memory_reasoning", "src.foundations.memory.reasoning"),
            ("src.self_memory", "src.foundations.memory.workspace"),
            ("src.compute_executor", "src.foundations.compute.executor"),
            ("src.learning_memory", "src.foundations.learning.memory"),
            ("src.learning_economy", "src.foundations.learning.economy"),
            ("src.agent_actions", "src.foundations.execution.actions"),
        )
        for legacy_name, canonical_name in pairs:
            with self.subTest(legacy=legacy_name):
                self.assertIs(
                    importlib.import_module(legacy_name),
                    importlib.import_module(canonical_name),
                )

    def test_external_memory_runtime_uses_shared_memory_foundation(self):
        external_memory = importlib.import_module("src.ai.external.memory_runtime")
        memory_store = importlib.import_module("src.foundations.memory.store")
        memory_reasoning = importlib.import_module("src.foundations.memory.reasoning")
        self.assertIs(external_memory.MemoryStore, memory_store.MemoryStore)
        self.assertIs(external_memory.MemoryReasoningCore, memory_reasoning.MemoryReasoningCore)


if __name__ == "__main__":
    unittest.main()
