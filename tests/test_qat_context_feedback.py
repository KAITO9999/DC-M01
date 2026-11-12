import itertools
import tempfile
import unittest
from pathlib import Path

import torch

from src.adaptive_core import AdaptiveMemory
from src.context_value_policy import ContextValuePolicy
from src.learning_memory import (
    ContextMemoryRegion,
    FeedbackHistoryStore,
    encode_feedback_qat,
    quantize_feedback_level,
)
from src.learning_runtime import sanitize_legacy_result_memory
from src.qat import (
    ChunkedQATController,
    fake_quantize_tensor,
    pack_model_state_dict,
    pack_tq4_payload,
    quantized_model_copy,
    unpack_model_state_dict,
    unpack_tq4_payload,
)


class QuantizationAwareTrainingTests(unittest.TestCase):
    def test_four_stage_schedule_ends_at_four_bit_target(self):
        controller = ChunkedQATController(stage=4, chunk_size=4, chunks_per_step=1)
        self.assertEqual(controller.bits, 4)
        self.assertEqual(ChunkedQATController(stage=1).bits, 8)
        self.assertEqual(ChunkedQATController(stage=2).bits, 6)
        self.assertEqual(ChunkedQATController(stage=3).bits, 5)

    def test_fake_quantization_uses_ste_for_gradient_flow(self):
        value = torch.tensor([-1.0, -0.3, 0.0, 0.7, 1.0], requires_grad=True)
        result = fake_quantize_tensor(value, bits=4, group_size=5)
        result.sum().backward()
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.equal(value.grad, torch.ones_like(value)))

    def test_packed_tq4_payload_roundtrips_within_quantization_error(self):
        value = torch.linspace(-1.0, 1.0, 37).reshape(1, 37)
        payload = pack_tq4_payload(value, group_size=8)
        restored = unpack_tq4_payload(payload)
        self.assertEqual(payload["format_id"], "DCM01_TQ4_PROXY_V1")
        self.assertEqual(payload["bits_per_value"], 4)
        self.assertEqual(tuple(restored.shape), tuple(value.shape))
        self.assertLess(float((restored - value).abs().max()), 0.09)

    def test_model_state_dict_can_be_exported_to_and_reconstructed_from_tq4_proxy(self):
        state = {"weight": torch.linspace(-1.0, 1.0, 35).reshape(5, 7), "integer_buffer": torch.tensor([1, 2])}
        payload = pack_model_state_dict(state, group_size=8)
        restored = unpack_model_state_dict(payload)
        self.assertEqual(payload["tensor_count"], 1)
        self.assertGreater(payload["float_master_bytes"], 0)
        self.assertGreater(payload["serialized_payload_bytes"], payload["packed_nibble_bytes"])
        self.assertGreater(payload["serialized_bits_per_value"], 4.0)
        self.assertEqual(set(restored), {"weight"})
        self.assertLess(float((restored["weight"] - state["weight"]).abs().max()), 0.09)

    def test_controller_quantizes_only_selected_parameter_chunks_and_backpropagates(self):
        model = torch.nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.linspace(-1.0, 1.0, 16).reshape(4, 4))
        controller = ChunkedQATController(stage=4, chunk_size=4, chunks_per_step=1)
        inputs = torch.ones(1, 4)
        result = controller.forward(model, inputs)
        self.assertEqual(tuple(result.shape), (1, 4))
        result.sum().backward()
        self.assertIsNotNone(model.weight.grad)
        self.assertGreater(controller.summary()["steps"], 0)
        self.assertEqual(len(controller.summary()["last_selected_chunks"]), 1)
        controller.forward(model, inputs)
        self.assertEqual(controller.summary()["unique_chunks_quantized"], 2)
        self.assertEqual(controller.summary()["active_quantized_chunks"], 2)
        self.assertEqual(len(controller.summary()["new_chunks_this_step"]), 1)
        controller.forward(model, inputs)
        controller.forward(model, inputs)
        controller.forward(model, inputs)
        self.assertEqual(controller.summary()["active_quantized_chunks"], controller.summary()["total_chunks"])

    def test_quantized_model_copy_is_independent_and_has_4bit_approximated_weights(self):
        model = torch.nn.Linear(8, 4, bias=True)
        clone = quantized_model_copy(model, group_size=4)
        for original, copied in zip(model.parameters(), clone.parameters()):
            self.assertTrue(torch.equal(original, original.clone()))
            self.assertFalse(copied.data_ptr() == original.data_ptr())
            self.assertTrue(torch.isfinite(copied).all())


class LearningMemoryTests(unittest.TestCase):
    def test_feedback_level_is_monotone_and_zero_maps_negative_half(self):
        values = [-1.0, -0.8, -0.2, 0.0, 0.2, 0.8, 1.0]
        levels = [quantize_feedback_level(value) for value in values]
        self.assertEqual(levels, [-1.0, -1.0, -0.5, -0.5, 0.5, 1.0, 1.0])
        self.assertTrue(all(a <= b for a, b in itertools.pairwise(levels)))

    def test_qat_reward_encoding_uses_nearest_centroid_and_stable_codes(self):
        values = [-1.0, -0.75, -0.5, 0.0, 0.5, 0.75, 1.0]
        encoded = [encode_feedback_qat(value) for value in values]
        self.assertEqual([row["level"] for row in encoded], [-1.0, -1.0, -0.5, -0.5, 0.5, 0.5, 1.0])
        self.assertEqual([row["qat_code"] for row in encoded], [0, 0, 1, 1, 2, 2, 3])
        self.assertAlmostEqual(encoded[3]["quantization_error"], 0.5)

    def test_raw_feedback_is_separate_and_public_view_exposes_only_quantized_levels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = FeedbackHistoryStore(Path(temp_dir) / "learning_vault")
            store.record("numeric_answer", 0.0, details={"raw_prediction": "75"})
            public = store.public_history()
            self.assertEqual(public[0]["level"], -0.5)
            self.assertNotIn("raw_score", public[0])
            self.assertNotIn("details", public[0])
            self.assertTrue((Path(temp_dir) / "learning_vault" / "raw_feedback.jsonl").is_file())
            self.assertFalse((Path(temp_dir) / "memory" / "adaptive_memory.json").exists())
            self.assertEqual(Path(temp_dir, "learning_vault", "raw_feedback.jsonl").stat().st_mode & 0o777, 0o600)

    def test_context_region_preserves_raw_text_and_model_selected_precision(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            class Tokenizer:
                def encode(self, text):
                    return [4 + (ord(char) % 3) for char in text]
            class TinyModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.embedding = torch.nn.Embedding(7, 4)
                    self.gru = torch.nn.GRU(4, 4, batch_first=True)
                def forward(self, input_ids):
                    embedded = self.embedding(input_ids)
                    return self.gru(embedded)[0]
            region = ContextMemoryRegion(Path(temp_dir) / "contexts", capacity="auto")
            model = TinyModel()
            tokenizer = Tokenizer()
            record = region.append("raw context alpha", model=model, tokenizer=tokenizer)
            self.assertEqual(region.read(record["id"])["raw_text"], "raw context alpha")
            stored = region.inspect(record["id"])
            self.assertIsNotNone(stored["precision_payload"])
            self.assertIn(stored["memory_precision"], ("fp32", "fp16", "fp8"))
            self.assertEqual(stored["precision_payload"]["format_id"], "DCM01_FLOAT_MEMORY_V1")
            restored = region.read_representation(record["id"])
            self.assertEqual(tuple(restored.shape), (len(tokenizer.encode("raw context alpha")), 4))
            self.assertIsNone(stored["tq4_payload"])
            self.assertEqual(record["memory_precision"], stored["memory_precision"])
            self.assertIn(stored["capacity"], (3, 4, 5))

    def test_context_record_tracks_character_tokenizer_unknown_coverage(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            class Tokenizer:
                unk_id = 3
                def encode(self, text):
                    return [4, 3, 5, 3]
            class TinyModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.embedding = torch.nn.Embedding(7, 4)
                    self.gru = torch.nn.GRU(4, 4, batch_first=True)
                def forward(self, input_ids):
                    return self.gru(self.embedding(input_ids))[0]
            region = ContextMemoryRegion(Path(temp_dir) / "contexts")
            record = region.append("raw Japanese context", model=TinyModel(), tokenizer=Tokenizer())
            stored = region.inspect(record["id"])
            self.assertEqual(stored["raw_text"], "raw Japanese context")
            coverage = stored["metadata"]["text_encoding"]
            self.assertEqual(coverage["unknown_count"], 2)
            self.assertEqual(coverage["known_ratio"], 0.5)

    def test_context_penalty_grows_exponentially_but_is_capped(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            region = ContextMemoryRegion(
                Path(temp_dir) / "contexts", capacity=3,
                base_penalty=0.0005, growth_factor=1.5, max_penalty=0.01,
            )
            record = region.append("context")
            penalties = [region.read(record["id"])["access_penalty"] for _ in range(8)]
            self.assertAlmostEqual(penalties[0], 0.0005)
            self.assertGreater(penalties[1], penalties[0])
            self.assertGreater(penalties[2] / penalties[1], 1.49)
            self.assertLessEqual(max(penalties), 0.01)
            latest = region.inspect(record["id"])
            self.assertLessEqual(latest["total_access_penalty"], 0.05)


    def test_context_penalty_saturates_safely_after_very_many_accesses(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            region = ContextMemoryRegion(Path(temp_dir) / "contexts")
            handle = region.append("context")
            records = region._load()
            records[0]["access_count"] = 100_000
            region._save(records)
            result = region.read(handle["id"])
            self.assertAlmostEqual(result["access_penalty"], 0.01)
            self.assertLessEqual(result["cumulative_access_penalty"], 0.05)



    def test_context_capacity_is_bounded_between_three_and_five(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(ValueError):
                ContextMemoryRegion(Path(temp_dir) / "bad", capacity=2)
            small = ContextMemoryRegion(Path(temp_dir) / "small", capacity="auto")
            rec = small.append("short")
            self.assertIn(small.read(rec["id"])["capacity"], (3, 4, 5))


class LegacyFeedbackMigrationTests(unittest.TestCase):
    def test_legacy_raw_answers_are_migrated_and_scrubbed_from_active_and_archive_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            memory_path = root / "adaptive_memory.json"
            private_root = root / "private_learning"
            memory = AdaptiveMemory(capacity=8, archive_capacity=8)
            memory.write(
                "result:legacy-active",
                {
                    "prompt": "private prompt",
                    "expected": "7",
                    "answer": "75",
                    "exact_match": False,
                    "reward_raw": -0.2,
                    "reward_after_latency_decay": -0.2,
                    "backend": "CPU",
                    "route": "MODEL_NATIVE",
                },
                reward=-0.2,
            )
            memory.write(
                "result:legacy-archive",
                {
                    "prompt": "private prompt 2",
                    "expected": "7",
                    "answer": "76",
                    "exact_match": False,
                    "reward_raw": -0.4,
                },
                reward=-0.4,
            )
            memory.compress("result:legacy-archive")
            memory.save(memory_path)

            loaded = AdaptiveMemory.load(memory_path)
            migrated = sanitize_legacy_result_memory(loaded, memory_path, private_root)
            self.assertEqual(migrated, 2)
            self.assertNotIn("answer", loaded.inspect("result:legacy-active")["value"])
            self.assertNotIn("expected", loaded.inspect("result:legacy-active")["value"])
            self.assertIn(loaded.inspect("result:legacy-active")["reward"], {-1.0, -0.5, 0.5, 1.0})
            self.assertTrue(loaded.restore("result:legacy-archive"))
            archived = loaded.inspect("result:legacy-archive")
            self.assertNotIn("answer", archived["value"])
            self.assertNotIn("prompt", archived["value"])
            public = FeedbackHistoryStore(private_root).public_history()
            self.assertEqual(len(public), 2)
            self.assertTrue(all("details" not in row and "raw_score" not in row for row in public))

            reloaded = AdaptiveMemory.load(memory_path)
            migrated_again = sanitize_legacy_result_memory(reloaded, memory_path, private_root)
            self.assertEqual(migrated_again, 0)
            self.assertEqual(len(FeedbackHistoryStore(private_root).public_history()), 2)




class ContextValuePolicyTests(unittest.TestCase):
    def test_long_horizon_value_can_override_small_immediate_context_cost(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            policy = ContextValuePolicy(Path(temp_dir) / "private", exploration_interval=5)
            immediate = policy.decide("multi_step", immediate_penalty=0.001)
            long_horizon = policy.decide(
                "multi_step", immediate_penalty=0.001, expected_reuse_value=0.1
            )
            self.assertFalse(immediate["use_context"])
            self.assertTrue(long_horizon["use_context"])
            self.assertEqual(long_horizon["feedback_level"], 0.5)

    def test_paired_context_comparisons_update_value_estimate_without_exposing_raw_scores(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            policy = ContextValuePolicy(Path(temp_dir) / "private")
            observed = policy.observe_comparison(
                "multi_step", score_without_context=0.1, score_with_context=0.4, difficulty=0.8
            )
            decision = policy.decide("multi_step", immediate_penalty=0.01)
            public = policy.public_summary()
            raw = (Path(temp_dir) / "private" / "context_value_policy.json").read_text(encoding="utf-8")
            self.assertEqual(observed["benefit_level"], 0.5)
            self.assertTrue(decision["use_context"])
            self.assertNotIn("sum_context_benefit", public)
            self.assertIn("sum_context_benefit", raw)


    def test_select_context_composes_prompt_only_when_policy_chooses_to_use_it(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            region = ContextMemoryRegion(root / "contexts", capacity=5)
            stored = region.append(
                "previous verified method",
                metadata={"task_family": "multi_step"},
            )
            current = region.append(
                "continue solving", metadata={"task_family": "multi_step"}
            )
            policy = ContextValuePolicy(root / "private", exploration_interval=1)
            policy.observe_comparison(
                "multi_step", score_without_context=0.1,
                score_with_context=0.8, difficulty=0.7,
            )
            selected = policy.select_context(
                region, "multi_step", "continue solving",
                immediate_penalty=0.001, current_record_id=current["id"],
                max_context_records=2,
            )
            self.assertTrue(selected["use_context"])
            self.assertEqual(selected["context_record_ids"], [stored["id"]])
            self.assertIn("previous verified method", selected["composed_prompt"])
            self.assertIn("現在の依頼:", selected["composed_prompt"])
            self.assertGreater(selected["realized_access_penalty"], 0.0)
            self.assertEqual(region.inspect(stored["id"])["access_count"], 1)
            self.assertEqual(region.inspect(current["id"])["total_access_penalty"],
                             selected["realized_access_penalty"])

            not_selected = policy.select_context(
                region, "unknown_family", "fresh task",
                immediate_penalty=0.5,
            )
            self.assertFalse(not_selected["use_context"])
            self.assertEqual(not_selected["composed_prompt"], "fresh task")
            self.assertEqual(not_selected["context_selected_count"], 0)

    def test_selected_context_can_be_used_on_an_explicit_high_difficulty_exploration_trial(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            region = ContextMemoryRegion(root / "contexts", capacity=5)
            stored = region.append("high-difficulty reference", metadata={"task_family": "hard"})
            policy = ContextValuePolicy(root / "private", exploration_interval=1)
            result = policy.select_context(
                region, "hard", "new hard task",
                immediate_penalty=0.9, difficulty=0.95,
                allow_high_difficulty_exploration=True,
            )
            self.assertTrue(result["use_context"])
            self.assertEqual(result["mode"], "high_difficulty_exploration")
            self.assertIn(stored["id"], result["context_record_ids"])
            self.assertIn("high-difficulty reference", result["composed_prompt"])



    def test_high_difficulty_exploration_is_explicit_and_rate_limited(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            policy = ContextValuePolicy(Path(temp_dir) / "private", exploration_interval=2)
            first = policy.decide(
                "hard_task", immediate_penalty=0.1, difficulty=0.95,
                allow_high_difficulty_exploration=True,
            )
            second = policy.decide(
                "hard_task", immediate_penalty=0.1, difficulty=0.95,
                allow_high_difficulty_exploration=True,
            )
            self.assertFalse(first["use_context"])
            self.assertTrue(second["use_context"])
            self.assertEqual(second["mode"], "high_difficulty_exploration")




if __name__ == "__main__":
    unittest.main()
