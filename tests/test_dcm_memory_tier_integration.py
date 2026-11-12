import tempfile
import unittest

from src.ai.external.dcm_memory_runtime import DCM01MemoryRuntime


class DCM01MemoryTierIntegrationTests(unittest.TestCase):
    @staticmethod
    def profile():
        return {
            "schema_version": 1,
            "model": {
                "id": "qwen35-tier-test", "architecture": "qwen35", "sha256": "b" * 64,
                "metadata_policy": {
                    "immutable": True, "history_eligible": False,
                    "moe_routing_eligible": False, "adaptive_transform_eligible": False,
                    "weight_mutation_eligible": False,
                },
            },
            "control": {"system_prompt": "test", "reasoning": "off"},
            "generation": {"max_tokens": 64, "temperature": 0.0, "top_p": 1.0,
                           "top_k": 1, "presence_penalty": 0.0, "seed": 1},
            "memory": {"max_history": 8, "max_context_bytes": 12000},
        }

    def test_interaction_history_is_mirrored_into_hot_warm_tiers_and_rebuilt(self):
        with tempfile.TemporaryDirectory() as root:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **kwargs: {"text": "記録しました。", "finish_reason": "stop"},
                memory_root=root, profile=self.profile(),
            )
            for index in range(5):
                runtime.respond(f"固有トピック{index}について記録してください。")
            self.assertEqual(runtime.cognitive_memory.describe()["counts"]["HOT"], 4)
            self.assertEqual(runtime.cognitive_memory.describe()["counts"]["WARM"], 1)
            self.assertEqual(runtime.cognitive_memory.get("1"), runtime.history[0])

            restored = DCM01MemoryRuntime(
                chat=lambda messages, **kwargs: {"text": "続行します。", "finish_reason": "stop"},
                memory_root=root, profile=self.profile(),
            )
            counts = restored.cognitive_memory.describe()["counts"]
            self.assertEqual(counts["HOT"], 4)
            self.assertEqual(counts["WARM"], 1)
            self.assertEqual(counts["COLD"], 0)

    def test_relevant_warm_memory_can_be_promoted_without_changing_history(self):
        with tempfile.TemporaryDirectory() as root:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **kwargs: {"text": "了解しました。", "finish_reason": "stop"},
                memory_root=root, profile=self.profile(),
            )
            for index in range(5):
                runtime.respond(f"独自ラベル{index}に関するメモです。")
            self.assertEqual(runtime.cognitive_memory.describe()["counts"]["WARM"], 1)
            # Explicit promotion is a memory policy operation, not a device transfer.
            runtime.cognitive_memory.get("1", promote=True)
            self.assertEqual(runtime.cognitive_memory.describe()["counts"]["HOT"], 4)
            self.assertEqual(runtime.cognitive_memory.describe()["counts"]["WARM"], 1)
            self.assertEqual(runtime.cognitive_memory.describe()["entries"][0]["tier"], "HOT")
            # Tier promotion is not discarded by a subsequent history synchronization.
            runtime._sync_cognitive_memory(runtime.history)
            self.assertEqual(runtime.cognitive_memory.describe()["entries"][0]["tier"], "HOT")
            self.assertEqual(len(runtime.history), 5)


if __name__ == "__main__":
    unittest.main()
