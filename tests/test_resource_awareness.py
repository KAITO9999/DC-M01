from __future__ import annotations

import unittest

from src.foundations.execution.resource_awareness import (
    build_runtime_awareness,
    format_awareness_context,
    model_context_compatibility,
)


class FakeTokenizer:
    def __init__(self, supported):
        self.supported = set(supported)

    def encode(self, text):
        return [1 if char in self.supported else 3 for char in text]


class ResourceAwarenessTests(unittest.TestCase):
    def test_snapshot_has_thinking_cognition_memory_model_and_device_domains(self):
        snapshot = build_runtime_awareness(
            thinking={"turn_count": 7, "phase": "inference"},
            cognition={"known_ratio": 0.9, "uncertainty": 0.1},
            memory={"kv_cache": {"size": 2, "capacity": 8}},
            model={"model_id": "tiny-test", "vocab_size": 26},
            device={"cpu_count": 4, "gpu_status": "unavailable"},
        )
        for domain in ("thinking", "cognition", "memory", "model", "device"):
            self.assertIn(domain, snapshot)
            self.assertEqual(snapshot[domain]["status"], "observed")
        self.assertFalse(snapshot["thinking"]["private_chain_of_thought_collected"])

    def test_missing_telemetry_is_unavailable_not_zero(self):
        snapshot = build_runtime_awareness()
        self.assertEqual(snapshot["device"]["status"], "unavailable")
        self.assertIsNone(snapshot["device"]["cpu_count"])
        self.assertEqual(snapshot["memory"]["status"], "unavailable")

    def test_context_compatibility_detects_current_vocab_gap(self):
        snapshot = build_runtime_awareness(
            thinking={"phase": "inference"},
            cognition={"known_ratio": 1.0},
            memory={"active_bytes": 123},
            model={"model_id": "tiny", "vocab_size": 26},
            device={"cpu_count": 4},
        )
        result = model_context_compatibility(snapshot, FakeTokenizer("0123456789値数対応"))
        self.assertFalse(result["ready"])
        self.assertGreater(result["unknown_characters"], 0)
        self.assertEqual(result["status"], "checkpoint_vocabulary_insufficient")

    def test_context_compatibility_accepts_full_coverage(self):
        snapshot = build_runtime_awareness(
            thinking={"phase": "推論"},
            cognition={"state": "値"},
            memory={"active_bytes": 12},
            model={"model_id": "x"},
            device={"cpu_count": 2},
        )
        text = format_awareness_context(snapshot)
        result = model_context_compatibility(snapshot, FakeTokenizer(text))
        self.assertTrue(result["ready"])
        self.assertEqual(result["coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
